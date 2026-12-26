// Batched 1D branched Kelly-Lochbaum vocal-tract waveguide compute shader (WGSL).
// Includes the 3-port velopharyngeal nasal branch matching `glottis-core/src/tract.rs`.
// Each workgroup thread simulates one voice in a batch (e.g., for real-time polyphony
// or parallel CMA-ES anatomical voice fitting).

struct Params {
    batch_size: u32,
    tract_segments: u32,
    nasal_segments: u32,
    velum_index: u32,
    wall_retention: f32,
    lip_reflection: f32,
    nostril_reflection: f32,
    velum_open: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> areas: array<f32>;
@group(0) @binding(2) var<storage, read> excitation: array<f32>;
@group(0) @binding(3) var<storage, read_write> fwd_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> bwd_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> fwd_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> bwd_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> lip_output: array<f32>;
@group(0) @binding(8) var<storage, read> nasal_areas: array<f32>;
@group(0) @binding(9) var<storage, read_write> nasal_fwd_in: array<f32>;
@group(0) @binding(10) var<storage, read_write> nasal_bwd_in: array<f32>;
@group(0) @binding(11) var<storage, read_write> nasal_fwd_out: array<f32>;
@group(0) @binding(12) var<storage, read_write> nasal_bwd_out: array<f32>;

@compute @workgroup_size(64)
fn step_waveguide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let voice_idx = gid.x;
    if (voice_idx >= params.batch_size) {
        return;
    }

    let n = params.tract_segments;
    let n_nasal = params.nasal_segments;
    if (n < 2u || n_nasal < 2u) {
        return;
    }

    let base = voice_idx * n;
    let nasal_base = voice_idx * n_nasal;
    let velum = min(params.velum_index, n - 2u);
    let damp = params.wall_retention;

    // Glottal boundary condition (partially reflective glottis).
    fwd_out[base] = excitation[voice_idx] + bwd_in[base] * 0.75;

    // 2-port Kelly-Lochbaum scattering along the main vocal tract.
    for (var i: u32 = 0u; i < n - 1u; i = i + 1u) {
        if (i == velum) {
            continue; // Handled by the 3-port velopharyngeal junction below.
        }
        let idx = base + i;
        let a_left = max(areas[idx], 0.0001);
        let a_right = max(areas[idx + 1u], 0.0001);
        let k = (a_left - a_right) / (a_left + a_right);

        let f = fwd_in[idx];
        let b = bwd_in[idx + 1u];
        let w = k * (f - b);

        fwd_out[idx + 1u] = (f + w) * damp;
        bwd_out[idx] = (b + w) * damp;
    }

    // 3-port velopharyngeal junction connecting pharynx (velum), oral (velum + 1), and nasal (0).
    let v_idx = base + velum;
    let a_pharynx = max(areas[v_idx], 0.0001);
    let a_oral = max(areas[v_idx + 1u], 0.0001);
    let a_nasal_port = max(clamp(params.velum_open, 0.0, 1.0) * nasal_areas[nasal_base], 0.0001);
    let a_sum = a_pharynx + a_oral + a_nasal_port;

    let alpha_p = (2.0 * a_pharynx) / a_sum;
    let alpha_o = (2.0 * a_oral) / a_sum;
    let alpha_n = (2.0 * a_nasal_port) / a_sum;

    let fwd_pharynx = fwd_in[v_idx];
    let bwd_oral = bwd_in[v_idx + 1u];
    let bwd_nasal = nasal_bwd_in[nasal_base];
    let junction_p = alpha_p * fwd_pharynx + alpha_o * bwd_oral + alpha_n * bwd_nasal;

    bwd_out[v_idx] = (junction_p - fwd_pharynx) * damp;
    fwd_out[v_idx + 1u] = (junction_p - bwd_oral) * damp;
    nasal_fwd_out[nasal_base] = (junction_p - bwd_nasal) * damp;

    // 2-port scattering along the branching nasal cavity.
    for (var j: u32 = 0u; j < n_nasal - 1u; j = j + 1u) {
        let n_idx = nasal_base + j;
        let a_left = max(nasal_areas[n_idx], 0.0001);
        let a_right = max(nasal_areas[n_idx + 1u], 0.0001);
        let k = (a_left - a_right) / (a_left + a_right);

        let f = nasal_fwd_in[n_idx];
        let b = nasal_bwd_in[n_idx + 1u];
        let w = k * (f - b);

        nasal_fwd_out[n_idx + 1u] = (f + w) * damp;
        nasal_bwd_out[n_idx] = (b + w) * damp;
    }

    // Open-end lip and nostril boundary reflections & combined acoustic output tap.
    let last = base + n - 1u;
    let lip_wave = fwd_in[last];
    bwd_out[last] = lip_wave * params.lip_reflection;

    let nasal_last = nasal_base + n_nasal - 1u;
    let nostril_wave = nasal_fwd_in[nasal_last];
    nasal_bwd_out[nasal_last] = nostril_wave * params.nostril_reflection;

    lip_output[voice_idx] = lip_wave * 0.85 + nostril_wave * 0.35;
}
