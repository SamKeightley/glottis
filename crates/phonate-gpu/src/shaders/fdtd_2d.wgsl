// 2D staggered Yee FDTD acoustic vocal-tract solver (WGSL).
// Two compute entry points:
// - `step_velocity`: advances staggered particle velocities `ux`, `uy` from pressure gradients.
// - `step_pressure`: advances acoustic pressure `p` from velocity divergence, injects primary
//   glottal and optional secondary (syrinx/turbulence) excitation, applies wall/PML absorption,
//   and taps microphone pressure at `(lip_x, lip_y)`.

struct FdtdParams {
    width: u32,
    height: u32,
    dx: f32,
    dt: f32,
    c2_dt_over_dx: f32,
    dt_over_rho_dx: f32,
    glottis_x: u32,
    glottis_y: u32,
    lip_x: u32,
    lip_y: u32,
    glottis_excitation: f32,
    _pad: f32,
    syrinx_x: u32,
    syrinx_y: u32,
    syrinx_excitation: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: FdtdParams;
@group(0) @binding(1) var<storage, read_write> p: array<f32>;
@group(0) @binding(2) var<storage, read_write> ux: array<f32>;
@group(0) @binding(3) var<storage, read_write> uy: array<f32>;
@group(0) @binding(4) var<storage, read> wall_mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> mic_out: array<f32>;

fn pml_damping(x: u32, y: u32, w: u32, h: u32) -> f32 {
    let pml_cells = 8.0;
    let dist_x = min(f32(x), f32(w - 1u - x));
    let dist_y = min(f32(y), f32(h - 1u - y));
    let dist = min(dist_x, dist_y);
    if (dist >= pml_cells) {
        return 0.0;
    }
    let ratio = (pml_cells - dist) / pml_cells;
    return 0.35 * ratio * ratio;
}

@compute @workgroup_size(8, 8, 1)
fn step_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w = params.width;
    let h = params.height;
    if (x >= w || y >= h) {
        return;
    }

    let idx = y * w + x;
    let pml = pml_damping(x, y, w, h);

    // Update horizontal velocity ux on face (x + 1/2, y).
    if (x + 1u < w) {
        let mask_x = max(wall_mask[idx], wall_mask[idx + 1u]);
        if (mask_x >= 0.99) {
            ux[idx] = 0.0;
        } else {
            let sigma = pml + mask_x * 0.45;
            let grad_p = p[idx + 1u] - p[idx];
            ux[idx] = (ux[idx] - params.dt_over_rho_dx * grad_p) / (1.0 + sigma);
        }
    } else {
        ux[idx] = 0.0;
    }

    // Update vertical velocity uy on face (x, y + 1/2).
    if (y + 1u < h) {
        let mask_y = max(wall_mask[idx], wall_mask[idx + w]);
        if (mask_y >= 0.99) {
            uy[idx] = 0.0;
        } else {
            let sigma = pml + mask_y * 0.45;
            let grad_p = p[idx + w] - p[idx];
            uy[idx] = (uy[idx] - params.dt_over_rho_dx * grad_p) / (1.0 + sigma);
        }
    } else {
        uy[idx] = 0.0;
    }
}

@compute @workgroup_size(8, 8, 1)
fn step_pressure(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w = params.width;
    let h = params.height;
    if (x >= w || y >= h) {
        return;
    }

    let idx = y * w + x;

    // Outer absorbing boundary condition.
    if (x == 0u || y == 0u || x + 1u >= w || y + 1u >= h) {
        p[idx] = 0.0;
        return;
    }

    let mask = wall_mask[idx];
    if (mask >= 0.99) {
        p[idx] = 0.0;
    } else {
        let sigma = pml_damping(x, y, w, h) + mask * 0.45;
        let div_u = (ux[idx] - ux[idx - 1u]) + (uy[idx] - uy[idx - w]);
        var p_next = (p[idx] - params.c2_dt_over_dx * div_u) / (1.0 + sigma);

        // Soft acoustic pressure source at the glottis.
        if (x == params.glottis_x && y == params.glottis_y) {
            p_next = p_next + params.glottis_excitation;
        }

        // Secondary soft acoustic source (avian dual-source syrinx or constriction turbulence).
        if (params.syrinx_excitation != 0.0 && x == params.syrinx_x && y == params.syrinx_y) {
            p_next = p_next + params.syrinx_excitation;
        }

        p[idx] = p_next;
    }

    // Record radiated acoustic pressure at the lip microphone tap.
    if (x == params.lip_x && y == params.lip_y) {
        mic_out[0] = p[idx];
    }
}
