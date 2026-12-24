//! Blandin, Arnela, Félix, Doc & Birkholz (IEEE Access 2022) Multimodal 3D Cross-Mode
//! Vocal-Tract Waveguide Solver.
//!
//! Models `N_MODES = 3` acoustic waveguide modes per longitudinal segment along the vocal tract:
//! - Mode 0 `(0,0)`: 1D plane wave (cutoff `0 Hz`, propagates at all frequencies).
//! - Mode 1 `(1,0)`: first horizontal/transverse cross-mode with exact Bessel-derivative cutoff
//!   `f_{c,10}(x) = j'_{1,1} * c / (2 * pi * r_eff(x))` (`j'_{1,1} = 1.84118`), evanescent below
//!   cutoff and propagating above ~4.0–5.5 kHz in a wide oral or buccal cavity.
//! - Mode 2 `(0,1)`: second transverse/vertical cross-mode with exact cutoff
//!   `f_{c,01}(x) = j'_{2,1} * c / (2 * pi * r_eff(x))` (`j'_{2,1} = 3.05424`), capturing
//!   hard-palate / tongue-groove vertical cross-modes.
//!
//! Provides both:
//! - A strictly passive time-domain 3-mode Kelly–Lochbaum waveguide with orthogonal Givens
//!   inter-mode scattering, per-segment cutoff high-pass / evanescent filtering, and 3D
//!   flanged-piston multimodal lip radiation ([`Multimodal3dSolver::step_sample`] /
//!   [`Multimodal3dSolver::render_block`]).
//! - An exact frequency-domain 3×3 complex modal scattering-matrix cascade evaluator
//!   ([`Multimodal3dSolver::compute_transfer_response`]) that stays unconditionally finite across
//!   deeply evanescent regimes with zero exponential overflow.

use core::f32::consts::{PI, SQRT_2, TAU};
use core::f64::consts::{PI as PI_F64, TAU as TAU_F64};

use glottis_core::tract::DEFAULT_TRACT_SEGMENTS;

/// Number of acoustic waveguide modes modeled per longitudinal segment: `(0,0)`, `(1,0)`, `(0,1)`.
pub const N_MODES: usize = 3;
/// First zero of the derivative of the Bessel function `J'_1` (cutoff root for mode `(1,0)`).
const J_PRIME_11: f32 = 1.84118;
/// First zero of the derivative of the Bessel function `J'_2` (cutoff root for mode `(0,1)`).
const J_PRIME_21: f32 = 3.05424;
/// Minimum clamped vocal-tract cross-sectional area (cm²).
const MIN_AREA_CM2: f32 = 0.05;
/// Maximum clamped vocal-tract cross-sectional area (cm²).
const MAX_AREA_CM2: f32 = 50.0;
/// Open-end flanged-piston lip reflection for the plane wave `(0,0)`.
const LIP_REFL_00: f32 = -0.82;
/// Open-end modal lip reflection for transverse mode `(1,0)`.
const LIP_REFL_10: f32 = -0.72;
/// Open-end modal lip reflection for transverse mode `(0,1)`.
const LIP_REFL_01: f32 = -0.68;
/// High-impedance closed-glottis reflection for the plane wave `(0,0)`.
const GLOTTIS_REFL_00: f32 = 0.75;
/// Laryngeal back-wall reflection for transverse cross-modes `(1,0)` and `(0,1)`.
const GLOTTIS_REFL_CROSS: f32 = 0.50;
/// Far-field 3D flanged-piston lip radiation weight for mode `(1,0)`.
const LIP_RAD_WEIGHT_10: f32 = 0.42;
/// Far-field 3D flanged-piston lip radiation weight for mode `(0,1)`.
const LIP_RAD_WEIGHT_01: f32 = 0.28;

/// Physical parameters for the 3-mode 3D vocal-tract waveguide solver ([`Multimodal3dSolver`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultimodalConfig {
    /// Audio sampling rate in Hz (default `44_100.0`).
    pub sample_rate_hz: f32,
    /// Total physical vocal-tract length in centimeters (default `17.5`).
    pub tract_length_cm: f32,
    /// Speed of sound of the vocal-tract gas medium in cm/s (default `35_000.0`).
    pub gas_sound_speed_cm_s: f32,
    /// Per-segment soft-tissue wall damping factor (default `0.008`).
    pub wall_damping: f32,
    /// Cross-sectional elliptical oral-cavity asymmetry in `[0.0, 0.7]` coupling the plane wave
    /// into `(1,0)` and `(0,1)` transverse modes (default `0.30`).
    pub eccentricity: f32,
    /// Inter-mode scattering strength at area discontinuities in `[0.0, 1.0]` (default `0.35`).
    pub cross_mode_coupling: f32,
}

impl Default for MultimodalConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 44_100.0,
            tract_length_cm: 17.5,
            gas_sound_speed_cm_s: 35_000.0,
            wall_damping: 0.008,
            eccentricity: 0.30,
            cross_mode_coupling: 0.35,
        }
    }
}

impl MultimodalConfig {
    /// Returns a sanitized copy with all fields finite and clamped to physical ranges.
    #[must_use]
    fn sanitized(self) -> Self {
        let finite = |v: f32, fb: f32| if v.is_finite() { v } else { fb };
        Self {
            sample_rate_hz: finite(self.sample_rate_hz, 44_100.0).clamp(8_000.0, 192_000.0),
            tract_length_cm: finite(self.tract_length_cm, 17.5).clamp(4.0, 60.0),
            gas_sound_speed_cm_s: finite(self.gas_sound_speed_cm_s, 35_000.0)
                .clamp(8_000.0, 150_000.0),
            wall_damping: finite(self.wall_damping, 0.008).clamp(0.0005, 0.25),
            eccentricity: finite(self.eccentricity, 0.30).clamp(0.0, 0.7),
            cross_mode_coupling: finite(self.cross_mode_coupling, 0.35).clamp(0.0, 1.0),
        }
    }
}

/// Strictly passive 2-pole Butterworth high-pass biquad (Transposed Direct Form II) enforcing
/// local transverse modal cutoff (`|H(z)| <= 1.0` at all frequencies).
#[derive(Debug, Clone, Copy)]
struct ModalCutoffHpf {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    /// When `true`, `fc` exceeds the audio Nyquist transition and the segment is purely evanescent.
    pure_evanescent: bool,
    /// Direct evanescent decay factor `exp(-j'_{m,1} * dx / r)` used when `pure_evanescent`.
    evanescent_gain: f32,
}

impl ModalCutoffHpf {
    const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            pure_evanescent: true,
            evanescent_gain: 0.2,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn configure(&mut self, cutoff_hz: f32, j_prime: f32, dx_cm: f32, radius_cm: f32, sr: f32) {
        let evan = (-j_prime * dx_cm / radius_cm.max(0.05))
            .exp()
            .clamp(0.01, 0.98);
        self.evanescent_gain = evan;

        // If the transverse cutoff lies near or above Nyquist, the entire discrete band is
        // evanescent; apply direct physical exponential attenuation with zero HPF warping artifacts.
        if cutoff_hz >= sr * 0.45 {
            self.pure_evanescent = true;
            self.b0 = evan;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }

        self.pure_evanescent = false;
        // Scale the per-segment 2-pole Butterworth corner by 0.62 so cascading across a ~4-8
        // segment oral cavity places the cavity-wide -3 dB onset right at the physical Bessel
        // cutoff `fc`, giving lossless propagation above `fc` and steep evanescent decay below.
        let fc = (cutoff_hz * 0.62).clamp(80.0, sr * 0.45);
        let w0 = TAU * fc / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);

        let one_plus_cos = 1.0 + cos_w0;
        self.b0 = 0.5 * one_plus_cos * inv_a0;
        self.b1 = -one_plus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        if self.pure_evanescent {
            self.z1 = 0.0;
            self.z2 = 0.0;
            return input * self.evanescent_gain;
        }
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
        out
    }
}

/// Precomputed junction parameters connecting segment `i` to segment `i + 1`.
#[derive(Debug, Clone, Copy)]
struct JunctionParams {
    /// Area-step Kelly–Lochbaum reflection coefficient `(A_i - A_{i+1}) / (A_i + A_{i+1})`.
    refl: f32,
    /// Givens rotation angle (radians) coupling plane mode `(0,0)` <-> `(1,0)`.
    phi_01: f32,
    /// Givens rotation angle (radians) coupling plane mode `(0,0)` <-> `(0,1)`.
    phi_02: f32,
    /// Givens rotation angle (radians) coupling cross-modes `(1,0)` <-> `(0,1)`.
    phi_12: f32,
}

/// Computes exact circular-equivalent modal cutoff frequencies `(f_{c,10}, f_{c,01})` in Hz
/// from segment area `area_cm2` and sound speed `c_cm_s`.
#[inline]
fn compute_segment_cutoffs(area_cm2: f32, c_cm_s: f32) -> (f32, f32) {
    let radius = (area_cm2.clamp(MIN_AREA_CM2, MAX_AREA_CM2) / PI).sqrt();
    let denom = TAU * radius;
    (J_PRIME_11 * c_cm_s / denom, J_PRIME_21 * c_cm_s / denom)
}

/// Computes orthogonal 3-mode Givens rotation angles `(phi_01, phi_02, phi_12)` at junction `idx`
/// out of `num_junctions`, driven by area discontinuity, vocal-tract bend, and elliptical
/// eccentricity.
#[inline]
fn compute_junction_angles(
    area_left: f32,
    area_right: f32,
    idx: usize,
    num_junctions: usize,
    config: MultimodalConfig,
    dx_cm: f32,
) -> JunctionParams {
    let a0 = area_left.clamp(MIN_AREA_CM2, MAX_AREA_CM2);
    let a1 = area_right.clamp(MIN_AREA_CM2, MAX_AREA_CM2);
    let refl = ((a0 - a1) / (a0 + a1)).clamp(-0.98, 0.98);
    let delta = (a1 - a0) / (a1 + a0);

    // Smooth anatomical palatal/velar bend profile along the tract (peaking around mid-tract
    // velar curvature while retaining mild elliptical coupling throughout the oral cavity).
    let pos = if num_junctions > 1 {
        (idx as f32) / ((num_junctions - 1) as f32)
    } else {
        0.5
    };
    let bend = 0.25 + 0.75 * (PI * pos).sin();

    // Scale down cross-mode injection in narrow constrictions where the cross-modes are deeply
    // cut off across the entire audio band.
    let avg_r = (f32::midpoint(a0, a1) / PI).sqrt();
    let (fc_10, fc_01) =
        compute_segment_cutoffs(f32::midpoint(a0, a1), config.gas_sound_speed_cm_s);
    let nyq_guard = config.sample_rate_hz * 0.45;
    let open_10 = if fc_10 < nyq_guard {
        1.0
    } else {
        (-J_PRIME_11 * dx_cm / avg_r).exp().clamp(0.05, 1.0)
    };
    let open_01 = if fc_01 < nyq_guard {
        1.0
    } else {
        (-J_PRIME_21 * dx_cm / avg_r).exp().clamp(0.05, 1.0)
    };

    let cpl = config.cross_mode_coupling;
    let ecc = config.eccentricity;
    let phi_01 = (cpl * (0.45 * delta + 0.24 * ecc * bend) * open_10).clamp(-0.45, 0.45);
    let phi_02 = (cpl * (0.30 * delta + 0.16 * ecc * bend) * open_01).clamp(-0.35, 0.35);
    let phi_12 = (cpl * 0.18 * ecc * delta * open_10.min(open_01)).clamp(-0.25, 0.25);

    JunctionParams {
        refl,
        phi_01,
        phi_02,
        phi_12,
    }
}

/// Applies an exact energy-preserving 3×3 orthogonal Givens rotation `Q(phi_01, phi_02, phi_12)`
/// to modal wave triplet `(x0, x1, x2)`.
#[inline]
fn apply_mode_rotation(
    x0: f32,
    x1: f32,
    x2: f32,
    phi_01: f32,
    phi_02: f32,
    phi_12: f32,
) -> [f32; N_MODES] {
    let (s01, c01) = phi_01.sin_cos();
    let u0 = c01 * x0 - s01 * x1;
    let u1 = s01 * x0 + c01 * x1;

    let (s02, c02) = phi_02.sin_cos();
    let v0 = c02 * u0 - s02 * x2;
    let v2 = s02 * u0 + c02 * x2;

    let (s12, c12) = phi_12.sin_cos();
    let w1 = c12 * u1 - s12 * v2;
    let w2 = s12 * u1 + c12 * v2;

    [v0, w1, w2]
}

/// Applies the exact transpose `Q^T` of [`apply_mode_rotation`] (inverse orthogonal rotation)
/// to backward-traveling modal waves so junction scattering remains strictly reciprocal.
#[inline]
fn apply_mode_rotation_transpose(
    x0: f32,
    x1: f32,
    x2: f32,
    phi_01: f32,
    phi_02: f32,
    phi_12: f32,
) -> [f32; N_MODES] {
    let (s12, c12) = phi_12.sin_cos();
    let u1 = c12 * x1 + s12 * x2;
    let v2 = -s12 * x1 + c12 * x2;

    let (s02, c02) = phi_02.sin_cos();
    let u0 = c02 * x0 + s02 * v2;
    let w2 = -s02 * x0 + c02 * v2;

    let (s01, c01) = phi_01.sin_cos();
    let w0 = c01 * u0 + s01 * u1;
    let w1 = -s01 * u0 + c01 * u1;

    [w0, w1, w2]
}

/// 3-mode 3D multimodal vocal-tract waveguide solver implementing the Blandin et al. (2022)
/// multimodal method in both the time domain and exact 3×3 frequency-domain scattering matrices.
#[derive(Debug, Clone)]
pub struct Multimodal3dSolver {
    config: MultimodalConfig,
    areas: Vec<f32>,
    cutoffs_10: Vec<f32>,
    cutoffs_01: Vec<f32>,
    junctions: Vec<JunctionParams>,
    fwd: [Vec<f32>; N_MODES],
    bwd: [Vec<f32>; N_MODES],
    next_fwd: [Vec<f32>; N_MODES],
    next_bwd: [Vec<f32>; N_MODES],
    fwd_hpf_10: Vec<ModalCutoffHpf>,
    bwd_hpf_10: Vec<ModalCutoffHpf>,
    fwd_hpf_01: Vec<ModalCutoffHpf>,
    bwd_hpf_01: Vec<ModalCutoffHpf>,
    prev_lip_rad: f32,
    last_cross_mode_energy: f32,
}

impl Multimodal3dSolver {
    /// Creates a new 3-mode multimodal 3D waveguide solver initialized with `config` and segment
    /// cross-sectional `areas` (cm²).
    ///
    /// If `areas` is empty, defaults to a neutral 44-segment `2.5 cm²` profile. If `areas` has a
    /// single element, replicates it across 2 segments so at least one acoustic junction exists.
    #[must_use]
    pub fn new(config: MultimodalConfig, areas: &[f32]) -> Self {
        let safe_cfg = config.sanitized();
        let initial_areas = normalize_areas(areas);
        let n = initial_areas.len();
        let mut solver = Self {
            config: safe_cfg,
            areas: initial_areas,
            cutoffs_10: vec![0.0; n],
            cutoffs_01: vec![0.0; n],
            junctions: Vec::with_capacity(n.saturating_sub(1)),
            fwd: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            bwd: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            next_fwd: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            next_bwd: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            fwd_hpf_10: vec![ModalCutoffHpf::new(); n],
            bwd_hpf_10: vec![ModalCutoffHpf::new(); n],
            fwd_hpf_01: vec![ModalCutoffHpf::new(); n],
            bwd_hpf_01: vec![ModalCutoffHpf::new(); n],
            prev_lip_rad: 0.0,
            last_cross_mode_energy: 0.0,
        };
        solver.rebuild_geometry();
        solver
    }

    /// Updates the vocal-tract cross-sectional area profile (cm²), recomputing modal radii,
    /// Bessel cutoffs, junction reflection coefficients, and inter-mode coupling angles.
    ///
    /// Preserves wave state when the segment count is unchanged for smooth articulation; resizes
    /// and clears state if the segment count changes.
    pub fn set_areas(&mut self, areas: &[f32]) {
        if areas.is_empty() {
            return;
        }
        let next_areas = normalize_areas(areas);
        let n = next_areas.len();
        if n == self.areas.len() {
            self.areas.copy_from_slice(&next_areas);
            self.rebuild_geometry();
        } else {
            self.areas = next_areas;
            self.cutoffs_10.resize(n, 0.0);
            self.cutoffs_01.resize(n, 0.0);
            for mode in 0..N_MODES {
                self.fwd[mode] = vec![0.0; n];
                self.bwd[mode] = vec![0.0; n];
                self.next_fwd[mode] = vec![0.0; n];
                self.next_bwd[mode] = vec![0.0; n];
            }
            self.fwd_hpf_10 = vec![ModalCutoffHpf::new(); n];
            self.bwd_hpf_10 = vec![ModalCutoffHpf::new(); n];
            self.fwd_hpf_01 = vec![ModalCutoffHpf::new(); n];
            self.bwd_hpf_01 = vec![ModalCutoffHpf::new(); n];
            self.prev_lip_rad = 0.0;
            self.last_cross_mode_energy = 0.0;
            self.rebuild_geometry();
        }
    }

    /// Clears all modal traveling-wave buffers, cutoff filter states, and energy accumulators.
    pub fn reset(&mut self) {
        for mode in 0..N_MODES {
            self.fwd[mode].fill(0.0);
            self.bwd[mode].fill(0.0);
            self.next_fwd[mode].fill(0.0);
            self.next_bwd[mode].fill(0.0);
        }
        for flt in &mut self.fwd_hpf_10 {
            flt.reset();
        }
        for flt in &mut self.bwd_hpf_10 {
            flt.reset();
        }
        for flt in &mut self.fwd_hpf_01 {
            flt.reset();
        }
        for flt in &mut self.bwd_hpf_01 {
            flt.reset();
        }
        self.prev_lip_rad = 0.0;
        self.last_cross_mode_energy = 0.0;
    }

    /// Returns the active sanitized solver configuration.
    #[must_use]
    pub const fn config(&self) -> MultimodalConfig {
        self.config
    }

    /// Returns the number of longitudinal vocal-tract segments currently configured.
    #[must_use]
    pub fn num_segments(&self) -> usize {
        self.areas.len()
    }

    /// Returns the exact transverse modal cutoff frequencies `(f_{c,10}, f_{c,01})` in Hz for
    /// `segment` (clamped to the valid segment range):
    /// - `f_{c,10} = 1.84118 * c / (2 * pi * r_eff)`
    /// - `f_{c,01} = 3.05424 * c / (2 * pi * r_eff)`
    #[must_use]
    pub fn mode_cutoffs_hz(&self, segment: usize) -> (f32, f32) {
        let idx = segment.min(self.areas.len().saturating_sub(1));
        (self.cutoffs_10[idx], self.cutoffs_01[idx])
    }

    /// Returns the mean total acoustic energy (potential + kinetic) stored in transverse
    /// cross-modes `(1,0)` and `(0,1)` after the most recent [`Self::step_sample`] call.
    #[must_use]
    pub const fn last_cross_mode_energy(&self) -> f32 {
        self.last_cross_mode_energy
    }

    /// Advances the 3-mode vocal-tract waveguide by one audio sample, injecting glottal
    /// `excitation` at segment `0` and optional turbulent dipole `frication_seg`
    /// `(segment_index, amplitude)`, and returns the 3D flanged-piston radiated lip sample.
    pub fn step_sample(&mut self, excitation: f32, frication_seg: Option<(usize, f32)>) -> f32 {
        let n = self.areas.len();
        let last = n - 1;
        let retention = (1.0 - self.config.wall_damping).clamp(0.75, 0.9995);
        let exc = if excitation.is_finite() {
            excitation
        } else {
            0.0
        };

        // Optional in-tract dipole frication injection (asymmetrically excites transverse modes
        // near dental/alveolar constrictions in addition to the plane wave).
        if let Some((seg_idx, amp)) = frication_seg
            && amp.is_finite()
        {
            let idx = seg_idx.min(last);
            self.fwd[0][idx] += amp;
            self.bwd[0][idx] -= amp;
            let cross_amp = amp * self.config.cross_mode_coupling * 0.45;
            self.fwd[1][idx] += cross_amp;
            self.bwd[1][idx] -= cross_amp;
            self.fwd[2][idx] += 0.65 * cross_amp;
            self.bwd[2][idx] -= 0.65 * cross_amp;
        }

        // 1. Glottal boundary (segment 0): plane-wave volume-velocity source + passive reflection.
        self.next_fwd[0][0] = (exc + GLOTTIS_REFL_00 * self.bwd[0][0]) * retention;
        self.next_fwd[1][0] =
            self.fwd_hpf_10[0].process(GLOTTIS_REFL_CROSS * self.bwd[1][0]) * retention;
        self.next_fwd[2][0] =
            self.fwd_hpf_01[0].process(GLOTTIS_REFL_CROSS * self.bwd[2][0]) * retention;

        // 2. Interior junctions (0..last): Kelly–Lochbaum scattering + orthogonal 3×3 inter-mode
        //    Givens rotation + per-segment modal cutoff filtering.
        for i in 0..last {
            let junc = self.junctions[i];
            let r = junc.refl;

            let mut rightward = [0.0_f32; N_MODES];
            let mut leftward = [0.0_f32; N_MODES];
            for mode in 0..N_MODES {
                let f_in = self.fwd[mode][i];
                let b_in = self.bwd[mode][i + 1];
                let w = r * (f_in - b_in);
                rightward[mode] = f_in + w;
                leftward[mode] = b_in + w;
            }

            let scattered_right = apply_mode_rotation(
                rightward[0],
                rightward[1],
                rightward[2],
                junc.phi_01,
                junc.phi_02,
                junc.phi_12,
            );
            let scattered_left = apply_mode_rotation_transpose(
                leftward[0],
                leftward[1],
                leftward[2],
                junc.phi_01,
                junc.phi_02,
                junc.phi_12,
            );

            self.next_fwd[0][i + 1] = scattered_right[0] * retention;
            self.next_bwd[0][i] = scattered_left[0] * retention;

            self.next_fwd[1][i + 1] =
                self.fwd_hpf_10[i + 1].process(scattered_right[1]) * retention;
            self.next_bwd[1][i] = self.bwd_hpf_10[i].process(scattered_left[1]) * retention;

            self.next_fwd[2][i + 1] =
                self.fwd_hpf_01[i + 1].process(scattered_right[2]) * retention;
            self.next_bwd[2][i] = self.bwd_hpf_01[i].process(scattered_left[2]) * retention;
        }

        // 3. Lip boundary (segment `last`): 3D flanged-piston modal reflection and radiation.
        let lip_f0 = self.fwd[0][last];
        let lip_f1 = self.fwd[1][last];
        let lip_f2 = self.fwd[2][last];

        self.next_bwd[0][last] = lip_f0 * LIP_REFL_00 * retention;
        self.next_bwd[1][last] = self.bwd_hpf_10[last].process(lip_f1 * LIP_REFL_10) * retention;
        self.next_bwd[2][last] = self.bwd_hpf_01[last].process(lip_f2 * LIP_REFL_01) * retention;

        // Swap ping-pong buffers and track total (potential + kinetic) cross-mode energy.
        for mode in 0..N_MODES {
            core::mem::swap(&mut self.fwd[mode], &mut self.next_fwd[mode]);
            core::mem::swap(&mut self.bwd[mode], &mut self.next_bwd[mode]);
        }

        let mut cm_energy = 0.0_f32;
        for i in 0..n {
            let f1 = self.fwd[1][i];
            let b1 = self.bwd[1][i];
            let f2 = self.fwd[2][i];
            let b2 = self.bwd[2][i];
            cm_energy += f1 * f1 + b1 * b1 + f2 * f2 + b2 * b2;
        }
        self.last_cross_mode_energy = cm_energy / (n as f32);

        // Multimodal flanged-piston lip radiation: rad = rad_00 + w_10 * rad_10 + w_01 * rad_01.
        let rad_00 = (1.0 + LIP_REFL_00) * lip_f0;
        let rad_10 = (1.0 + LIP_REFL_10) * lip_f1;
        let rad_01 = (1.0 + LIP_REFL_01) * lip_f2;
        let rad_combined = rad_00 + LIP_RAD_WEIGHT_10 * rad_10 + LIP_RAD_WEIGHT_01 * rad_01;

        let out = rad_combined - 0.90 * self.prev_lip_rad;
        self.prev_lip_rad = rad_combined;
        out
    }

    /// Renders a block of audio samples driven by glottal `excitation`.
    pub fn render_block(&mut self, excitation: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(excitation.len());
        for &exc in excitation {
            out.push(self.step_sample(exc, None));
        }
        out
    }

    /// Evaluates the exact frequency-domain multimodal vocal-tract transfer function magnitude in
    /// decibels (`dB`) at each frequency in `freqs_hz` for cross-sectional `areas` (cm²), using a
    /// strictly contractive backward 3×3 complex modal scattering-matrix recursion (Blandin et al.
    /// 2022).
    ///
    /// Because all evanescent factors appear solely as decaying exponentials `exp(-alpha * dx)`,
    /// the recursion remains unconditionally finite even for deeply cut-off modes and long tracts.
    #[must_use]
    pub fn compute_transfer_response(&self, areas: &[f32], freqs_hz: &[f32]) -> Vec<f32> {
        let eval_areas = if areas.is_empty() {
            self.areas.clone()
        } else {
            normalize_areas(areas)
        };
        let n = eval_areas.len();
        let dx_cm = f64::from(self.config.tract_length_cm) / (n as f64);
        let c_cm_s = f64::from(self.config.gas_sound_speed_cm_s);
        let wall_alpha = f64::from(self.config.wall_damping) / dx_cm.max(1e-4);

        let radii: Vec<f64> = eval_areas
            .iter()
            .map(|&a| (f64::from(a) / PI_F64).sqrt())
            .collect();

        // Precompute real 3×3 orthogonal modal overlap matrices `F_i` for every interior junction.
        let num_junc = n.saturating_sub(1);
        let mut f_mats = Vec::with_capacity(num_junc);
        let mut f_transposes = Vec::with_capacity(num_junc);
        for i in 0..num_junc {
            let jp = compute_junction_angles(
                eval_areas[i],
                eval_areas[i + 1],
                i,
                num_junc,
                self.config,
                dx_cm as f32,
            );
            let f_mat = Mat3::from_givens(
                f64::from(jp.phi_01),
                f64::from(jp.phi_02),
                f64::from(jp.phi_12),
            );
            f_transposes.push(f_mat.transpose());
            f_mats.push(f_mat);
        }

        let mut response_db = Vec::with_capacity(freqs_hz.len());
        for &freq_raw in freqs_hz {
            let freq = if freq_raw.is_finite() {
                f64::from(freq_raw.max(1.0))
            } else {
                1.0
            };
            response_db.push(evaluate_transfer_freq_db(
                &eval_areas,
                &radii,
                &f_mats,
                &f_transposes,
                dx_cm,
                c_cm_s,
                wall_alpha,
                freq,
            ));
        }

        response_db
    }

    /// Recomputes per-segment modal cutoffs, cutoff filters, and junction parameters.
    fn rebuild_geometry(&mut self) {
        let n = self.areas.len();
        let dx_cm = self.config.tract_length_cm / (n as f32);
        let c = self.config.gas_sound_speed_cm_s;
        let sr = self.config.sample_rate_hz;

        for i in 0..n {
            let area = self.areas[i];
            let radius = (area / PI).sqrt();
            let (fc_10, fc_01) = compute_segment_cutoffs(area, c);
            self.cutoffs_10[i] = fc_10;
            self.cutoffs_01[i] = fc_01;

            self.fwd_hpf_10[i].configure(fc_10, J_PRIME_11, dx_cm, radius, sr);
            self.bwd_hpf_10[i].configure(fc_10, J_PRIME_11, dx_cm, radius, sr);
            self.fwd_hpf_01[i].configure(fc_01, J_PRIME_21, dx_cm, radius, sr);
            self.bwd_hpf_01[i].configure(fc_01, J_PRIME_21, dx_cm, radius, sr);
        }

        let num_junc = n.saturating_sub(1);
        self.junctions.clear();
        self.junctions.reserve(num_junc);
        for i in 0..num_junc {
            self.junctions.push(compute_junction_angles(
                self.areas[i],
                self.areas[i + 1],
                i,
                num_junc,
                self.config,
                dx_cm,
            ));
        }
    }
}

/// Evaluates the exact 3×3 multimodal volume-velocity transfer function `|U_lip / U_glottis|`
/// in dB at a single frequency `freq_hz` using a strictly contractive backward scattering-matrix
/// cascade.
#[allow(clippy::too_many_arguments)]
fn evaluate_transfer_freq_db(
    eval_areas: &[f32],
    radii: &[f64],
    f_mats: &[Mat3],
    f_transposes: &[Mat3],
    dx_cm: f64,
    c_cm_s: f64,
    wall_alpha: f64,
    freq_hz: f64,
) -> f32 {
    let n = eval_areas.len();
    let r_lip_cm = radii[n - 1];
    let k = (TAU_F64 * freq_hz) / c_cm_s;
    // Mild viscothermal high-frequency wall attenuation added to baseline soft-tissue loss.
    let alpha_w = wall_alpha + 1.2e-4 * freq_hz.sqrt();

    // Flanged-piston multimodal lip reflection matrix R_lip (contractive: |r| < 1).
    let kr = k * r_lip_cm;
    let kr2 = kr * kr;
    let z_rad_0 = Complex::new(
        kr2 / (2.0 + kr2),
        (8.0 * kr) / (3.0 * PI_F64 * (1.0 + 0.5 * kr)),
    );
    let r_lip_0 = (z_rad_0 - Complex::ONE).div(z_rad_0 + Complex::ONE);
    let r_lip_1 = Complex::new(f64::from(LIP_REFL_10), 0.0);
    let r_lip_2 = Complex::new(f64::from(LIP_REFL_01), 0.0);

    let mut refl = Mat3::diag([r_lip_0, r_lip_1, r_lip_2]);
    // Open-end volume velocity is proportional to `(I - R_lip) * a_lip`.
    let mut trans = Mat3::IDENTITY.sub(refl);

    let mut prev_adm = segment_admittance(f64::from(eval_areas[n - 1]), radii[n - 1], k, alpha_w);

    for i in (0..n).rev() {
        let prop = segment_propagation(radii[i], dx_cm, k, alpha_w);
        let p_diag = Mat3::diag(prop);
        refl = p_diag.mul(refl).mul(p_diag);
        trans = trans.mul(p_diag);

        if i > 0 {
            let left_adm =
                segment_admittance(f64::from(eval_areas[i - 1]), radii[i - 1], k, alpha_w);
            let right_adm = prev_adm;

            let f_mat = f_mats[i - 1];
            let f_t = f_transposes[i - 1];

            let y_left = Mat3::diag(left_adm);
            let y_right = Mat3::diag(right_adm);
            let ft_yr = f_t.mul(y_right);
            let ft_yr_f = ft_yr.mul(f_mat);

            // Exact multimodal junction scattering matrices (Blandin et al. 2022):
            //   M    = (Y_L + F^T Y_R F)^{-1}
            //   S_11 = M (Y_L - F^T Y_R F)
            //   S_12 = 2 M F^T Y_R
            //   S_21 = 2 F M Y_L
            //   S_22 = F S_12 - I
            let m_mat = y_left.add(ft_yr_f).inv();
            let s11 = m_mat.mul(y_left.sub(ft_yr_f));
            let s12 = m_mat.mul(ft_yr).scale(2.0);
            let s21 = f_mat.mul(m_mat).mul(y_left).scale(2.0);
            let s22 = f_mat.mul(s12).sub(Mat3::IDENTITY);

            let w_mat = Mat3::IDENTITY.sub(s22.mul(refl)).inv();
            let w_s21 = w_mat.mul(s21);
            trans = trans.mul(w_s21);
            refl = s11.add(s12.mul(refl).mul(w_s21));

            prev_adm = left_adm;
        }
    }

    // High-impedance glottal termination driven by unit plane-wave volume velocity `[1, 0, 0]`.
    let r_glot = Mat3::diag([
        Complex::new(f64::from(GLOTTIS_REFL_00), 0.0),
        Complex::new(f64::from(GLOTTIS_REFL_CROSS), 0.0),
        Complex::new(f64::from(GLOTTIS_REFL_CROSS), 0.0),
    ]);
    let a0 = Mat3::IDENTITY.sub(r_glot.mul(refl)).inv().mul_vec([
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
    ]);
    let u_lip = trans.mul_vec(a0);

    let modal_sum = u_lip[0]
        + u_lip[1].scale(f64::from(LIP_RAD_WEIGHT_10))
        + u_lip[2].scale(f64::from(LIP_RAD_WEIGHT_01));
    let mag = modal_sum.norm().max(1e-12);
    let db = (20.0 * mag.log10()) as f32;
    if db.is_finite() { db } else { -240.0 }
}

/// Normalizes an input area slice to at least 2 finite segments in `[MIN_AREA_CM2, MAX_AREA_CM2]`.
fn normalize_areas(areas: &[f32]) -> Vec<f32> {
    if areas.is_empty() {
        return vec![2.5; DEFAULT_TRACT_SEGMENTS];
    }
    let sanitize = |a: f32| {
        if a.is_finite() {
            a.clamp(MIN_AREA_CM2, MAX_AREA_CM2)
        } else {
            2.5
        }
    };
    if areas.len() == 1 {
        let v = sanitize(areas[0]);
        return vec![v, v];
    }
    areas.iter().map(|&a| sanitize(a)).collect()
}

/// Computes passive modal propagation constant `gamma = alpha + j * beta` with `Re(gamma) > 0`
/// and `Im(gamma) >= 0`, ensuring `|exp(-gamma * dx)| <= 1.0`.
#[inline]
fn modal_gamma(k_cutoff: f64, k: f64, alpha_w: f64) -> Complex {
    // gamma^2 = k_c^2 - (k - j alpha_w)^2 = (k_c^2 - k^2 + alpha_w^2) + j (2 k alpha_w)
    let re = k_cutoff * k_cutoff - k * k + alpha_w * alpha_w;
    let im = 2.0 * k * alpha_w;
    Complex::new(re, im).sqrt_first_quadrant()
}

/// Computes diagonal modal propagation factors `[p_00, p_10, p_01]` across a segment of length
/// `dx_cm` and radius `radius_cm`.
#[inline]
fn segment_propagation(radius_cm: f64, dx_cm: f64, k: f64, alpha_w: f64) -> [Complex; N_MODES] {
    let g0 = Complex::new(alpha_w, k);
    let g1 = modal_gamma(f64::from(J_PRIME_11) / radius_cm, k, alpha_w);
    let g2 = modal_gamma(f64::from(J_PRIME_21) / radius_cm, k, alpha_w);
    [
        g0.scale(-dx_cm).exp(),
        g1.scale(-dx_cm).exp(),
        g2.scale(-dx_cm).exp(),
    ]
}

/// Computes diagonal normalized modal characteristic admittances `Y_m = A * gamma_m / (j k)`.
#[inline]
fn segment_admittance(area_cm2: f64, radius_cm: f64, k: f64, alpha_w: f64) -> [Complex; N_MODES] {
    let jk = Complex::new(0.0, k.max(1e-9));
    let g0 = Complex::new(alpha_w, k);
    let g1 = modal_gamma(f64::from(J_PRIME_11) / radius_cm, k, alpha_w);
    let g2 = modal_gamma(f64::from(J_PRIME_21) / radius_cm, k, alpha_w);
    [
        g0.div(jk).scale(area_cm2),
        g1.div(jk).scale(area_cm2),
        g2.div(jk).scale(area_cm2),
    ]
}

/// Minimal `f64` complex number type (zero external dependencies).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let denom = rhs.norm_sq().max(1e-30);
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )
    }

    #[inline]
    fn exp(self) -> Self {
        let r = self.re.clamp(-60.0, 60.0).exp();
        let (s, c) = self.im.sin_cos();
        Self::new(r * c, r * s)
    }

    /// Principal square root lying in the first quadrant (`re >= 0, im >= 0` for `self.im >= 0`).
    #[inline]
    fn sqrt_first_quadrant(self) -> Self {
        let r = self.norm();
        let u = f64::midpoint(r, self.re).max(0.0).sqrt();
        let v = f64::midpoint(r, -self.re).max(0.0).sqrt();
        Self::new(u, if self.im < 0.0 { -v } else { v })
    }
}

impl core::ops::Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl core::ops::Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl core::ops::Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

/// Minimal 3×3 complex matrix for exact multimodal scattering-matrix algebra.
#[derive(Debug, Clone, Copy)]
struct Mat3 {
    m: [[Complex; N_MODES]; N_MODES],
}

impl Mat3 {
    const IDENTITY: Self = Self {
        m: [
            [Complex::ONE, Complex::ZERO, Complex::ZERO],
            [Complex::ZERO, Complex::ONE, Complex::ZERO],
            [Complex::ZERO, Complex::ZERO, Complex::ONE],
        ],
    };

    #[inline]
    const fn diag(d: [Complex; N_MODES]) -> Self {
        Self {
            m: [
                [d[0], Complex::ZERO, Complex::ZERO],
                [Complex::ZERO, d[1], Complex::ZERO],
                [Complex::ZERO, Complex::ZERO, d[2]],
            ],
        }
    }

    /// Builds the exact real 3×3 orthogonal Givens rotation matching [`apply_mode_rotation`].
    fn from_givens(phi_01: f64, phi_02: f64, phi_12: f64) -> Self {
        let (s01, c01) = phi_01.sin_cos();
        let (s02, c02) = phi_02.sin_cos();
        let (s12, c12) = phi_12.sin_cos();

        let g01 = Self {
            m: [
                [
                    Complex::new(c01, 0.0),
                    Complex::new(-s01, 0.0),
                    Complex::ZERO,
                ],
                [
                    Complex::new(s01, 0.0),
                    Complex::new(c01, 0.0),
                    Complex::ZERO,
                ],
                [Complex::ZERO, Complex::ZERO, Complex::ONE],
            ],
        };
        let g02 = Self {
            m: [
                [
                    Complex::new(c02, 0.0),
                    Complex::ZERO,
                    Complex::new(-s02, 0.0),
                ],
                [Complex::ZERO, Complex::ONE, Complex::ZERO],
                [
                    Complex::new(s02, 0.0),
                    Complex::ZERO,
                    Complex::new(c02, 0.0),
                ],
            ],
        };
        let g12 = Self {
            m: [
                [Complex::ONE, Complex::ZERO, Complex::ZERO],
                [
                    Complex::ZERO,
                    Complex::new(c12, 0.0),
                    Complex::new(-s12, 0.0),
                ],
                [
                    Complex::ZERO,
                    Complex::new(s12, 0.0),
                    Complex::new(c12, 0.0),
                ],
            ],
        };
        g12.mul(g02).mul(g01)
    }

    #[inline]
    fn transpose(self) -> Self {
        let mut out = [[Complex::ZERO; N_MODES]; N_MODES];
        for r in 0..N_MODES {
            for c in 0..N_MODES {
                out[r][c] = self.m[c][r];
            }
        }
        Self { m: out }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut out = [[Complex::ZERO; N_MODES]; N_MODES];
        for r in 0..N_MODES {
            for c in 0..N_MODES {
                out[r][c] = self.m[r][c] + rhs.m[r][c];
            }
        }
        Self { m: out }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut out = [[Complex::ZERO; N_MODES]; N_MODES];
        for r in 0..N_MODES {
            for c in 0..N_MODES {
                out[r][c] = self.m[r][c] - rhs.m[r][c];
            }
        }
        Self { m: out }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        let mut out = [[Complex::ZERO; N_MODES]; N_MODES];
        for r in 0..N_MODES {
            for c in 0..N_MODES {
                out[r][c] = self.m[r][c].scale(s);
            }
        }
        Self { m: out }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [[Complex::ZERO; N_MODES]; N_MODES];
        for r in 0..N_MODES {
            for c in 0..N_MODES {
                out[r][c] = self.m[r][0] * rhs.m[0][c]
                    + self.m[r][1] * rhs.m[1][c]
                    + self.m[r][2] * rhs.m[2][c];
            }
        }
        Self { m: out }
    }

    #[inline]
    fn mul_vec(self, v: [Complex; N_MODES]) -> [Complex; N_MODES] {
        [
            self.m[0][0] * v[0] + self.m[0][1] * v[1] + self.m[0][2] * v[2],
            self.m[1][0] * v[0] + self.m[1][1] * v[1] + self.m[1][2] * v[2],
            self.m[2][0] * v[0] + self.m[2][1] * v[1] + self.m[2][2] * v[2],
        ]
    }

    /// Exact 3×3 cofactor matrix inverse with Tikhonov fallback for near-singular inputs.
    fn inv(self) -> Self {
        let a = self.m;
        let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
        let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];

        let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
        if det.norm_sq() < 1e-24 {
            return Self::diag([
                Complex::ONE.div(a[0][0] + Complex::new(1e-6, 0.0)),
                Complex::ONE.div(a[1][1] + Complex::new(1e-6, 0.0)),
                Complex::ONE.div(a[2][2] + Complex::new(1e-6, 0.0)),
            ]);
        }

        let c10 = a[0][2] * a[2][1] - a[0][1] * a[2][2];
        let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
        let c12 = a[0][1] * a[2][0] - a[0][0] * a[2][1];

        let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
        let c21 = a[0][2] * a[1][0] - a[0][0] * a[1][2];
        let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];

        Self {
            m: [
                [c00.div(det), c10.div(det), c20.div(det)],
                [c01.div(det), c11.div(det), c21.div(det)],
                [c02.div(det), c12.div(det), c22.div(det)],
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_cutoffs_match_exact_bessel_zero_physics() {
        let cfg = MultimodalConfig::default();
        let areas = vec![2.0_f32, 6.0_f32, 12.5_f32, 16.0_f32];
        let solver = Multimodal3dSolver::new(cfg, &areas);

        for (seg, &area) in areas.iter().enumerate() {
            let r = (area / PI).sqrt();
            let expected_10 = J_PRIME_11 * cfg.gas_sound_speed_cm_s / (TAU * r);
            let expected_01 = J_PRIME_21 * cfg.gas_sound_speed_cm_s / (TAU * r);
            let (fc_10, fc_01) = solver.mode_cutoffs_hz(seg);
            assert!(
                (fc_10 - expected_10).abs() < 1e-2,
                "seg {seg} f_c10 mismatch: got {fc_10}, expected {expected_10}"
            );
            assert!(
                (fc_01 - expected_01).abs() < 1e-2,
                "seg {seg} f_c01 mismatch: got {fc_01}, expected {expected_01}"
            );
            assert!(fc_01 > fc_10 * 1.6);
        }

        // Wider cavities have strictly lower transverse cutoff frequencies.
        let (narrow_10, _) = solver.mode_cutoffs_hz(0);
        let (wide_10, _) = solver.mode_cutoffs_hz(3);
        assert!(wide_10 < narrow_10 * 0.4);
    }

    #[test]
    fn low_frequency_stays_evanescent_while_high_frequency_excites_cross_modes() {
        let cfg = MultimodalConfig {
            sample_rate_hz: 44_100.0,
            tract_length_cm: 17.5,
            gas_sound_speed_cm_s: 35_000.0,
            wall_damping: 0.008,
            eccentricity: 0.40,
            cross_mode_coupling: 0.45,
        };

        // Pharynx (2.5 cm²) opening into a wide oral/buccal cavity (14.5 cm², f_{c,10} ≈ 4770 Hz).
        let mut areas = vec![2.5_f32; DEFAULT_TRACT_SEGMENTS];
        for area in &mut areas[16..40] {
            *area = 14.5;
        }
        for area in &mut areas[40..44] {
            *area = 9.0;
        }

        let measure_cross_mode_energy = |freq_hz: f32| -> f32 {
            let mut solver = Multimodal3dSolver::new(cfg, &areas);
            let mut avg_cm_energy = 0.0_f32;
            let total_steps = 2048_usize;
            let warmup = 512_usize;
            for n in 0..total_steps {
                let exc = (TAU * freq_hz * (n as f32) / cfg.sample_rate_hz).sin();
                let y = solver.step_sample(exc, None);
                assert!(y.is_finite());
                if n >= warmup {
                    avg_cm_energy += solver.last_cross_mode_energy();
                }
            }
            avg_cm_energy / ((total_steps - warmup) as f32)
        };

        let low_cm = measure_cross_mode_energy(500.0);
        let high_cm = measure_cross_mode_energy(6500.0);

        assert!(
            low_cm < 1e-4,
            "expected evanescent cross-mode energy at 500 Hz to be negligible, got {low_cm}"
        );
        assert!(
            high_cm > 2e-4 && high_cm > low_cm * 1000.0,
            "expected strong cross-mode excitation at 6500 Hz above cutoff (>30 dB over 500 Hz): high={high_cm}, low={low_cm}"
        );

        // Verify in-tract high-frequency frication injection directly excites oral cross-modes.
        let mut fric_solver = Multimodal3dSolver::new(cfg, &areas);
        let mut fric_cm = 0.0_f32;
        for n in 0..1024 {
            let jet = (TAU * 6500.0 * (n as f32) / cfg.sample_rate_hz).sin();
            let y = fric_solver.step_sample(0.0, Some((32, jet)));
            assert!(y.is_finite());
            if n >= 256 {
                fric_cm += fric_solver.last_cross_mode_energy();
            }
        }
        fric_cm /= 768.0;
        assert!(
            fric_cm > 5e-3,
            "expected anterior sibilant frication to strongly excite oral cross-modes, got {fric_cm}"
        );
    }

    #[test]
    fn render_block_and_transfer_response_are_passive_and_finite() {
        let cfg = MultimodalConfig::default();
        let mut areas = vec![2.4_f32; DEFAULT_TRACT_SEGMENTS];
        for (i, area) in areas.iter_mut().enumerate() {
            let u = (i as f32) / ((DEFAULT_TRACT_SEGMENTS - 1) as f32);
            *area = if u < 0.45 {
                2.0 + 1.2 * u
            } else {
                3.5 + 9.5 * ((u - 0.45) / 0.55).sin().max(0.0)
            };
        }

        let mut solver = Multimodal3dSolver::new(cfg, &areas);

        // Drive an impulse + long silent ring-down (16,384 samples) to verify strict passivity.
        let mut excitation = vec![0.0_f32; 16_384];
        excitation[0] = 1.0;
        let out = solver.render_block(&excitation);
        assert_eq!(out.len(), excitation.len());
        assert!(out.iter().all(|v| v.is_finite()));

        let early_rms = (out[..1024].iter().map(|v| v * v).sum::<f32>() / 1024.0).sqrt();
        let tail_rms = (out[14_336..].iter().map(|v| v * v).sum::<f32>() / 2048.0).sqrt();
        assert!(
            early_rms > 1e-4,
            "expected non-trivial impulse response: {early_rms}"
        );
        assert!(
            tail_rms < early_rms * 1e-2,
            "expected passive exponential ring-down: early={early_rms}, tail={tail_rms}"
        );

        // Verify exact 3×3 frequency-domain transfer response across 100 Hz .. 12 kHz.
        let freqs: Vec<f32> = (0..240).map(|i| 100.0 + (i as f32) * 50.0).collect();
        let resp_3d = solver.compute_transfer_response(&areas, &freqs);
        assert_eq!(resp_3d.len(), freqs.len());
        assert!(
            resp_3d
                .iter()
                .all(|v| v.is_finite() && (-240.0..=80.0).contains(v))
        );

        // Uniform 17.5 cm tube should display its first quarter-wave resonance near 500 Hz.
        let uniform = vec![3.0_f32; DEFAULT_TRACT_SEGMENTS];
        let low_freqs: Vec<f32> = (200..=1800).step_by(20).map(|f| f as f32).collect();
        let resp_uni = solver.compute_transfer_response(&uniform, &low_freqs);
        let peak_f1 = low_freqs
            .iter()
            .zip(&resp_uni)
            .filter(|(f, _)| **f <= 900.0)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0.0, |(&f, _)| f);
        assert!(
            (420.0..=580.0).contains(&peak_f1),
            "expected uniform 17.5 cm tube F1 near 500 Hz, got {peak_f1} Hz"
        );

        // Turning on cross-mode coupling measurably alters high-frequency (>4.5 kHz) transfer
        // response in a wide oral cavity compared to pure 1D (`cross_mode_coupling = 0.0`).
        let cfg_1d = MultimodalConfig {
            cross_mode_coupling: 0.0,
            ..cfg
        };
        let solver_1d = Multimodal3dSolver::new(cfg_1d, &areas);
        let resp_1d = solver_1d.compute_transfer_response(&areas, &freqs);
        let hf_max_diff = freqs
            .iter()
            .zip(resp_3d.iter().zip(&resp_1d))
            .filter(|&(&f, _)| f >= 4500.0)
            .map(|(_, (&a, &b))| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            hf_max_diff > 0.25,
            "expected >4.5 kHz multimodal cross-mode scattering difference vs 1D, got {hf_max_diff} dB"
        );
    }

    #[test]
    fn givens_matrix_and_complex_inverse_are_exact() {
        let q = Mat3::from_givens(0.28, -0.19, 0.14);
        let prod = q.transpose().mul(q);
        let inv_prod = q.mul(q.inv());
        for r in 0..N_MODES {
            for c in 0..N_MODES {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!((prod.m[r][c].re - target).abs() < 1e-12);
                assert!(prod.m[r][c].im.abs() < 1e-12);
                assert!((inv_prod.m[r][c].re - target).abs() < 1e-12);
                assert!(inv_prod.m[r][c].im.abs() < 1e-12);
            }
        }
    }
}
