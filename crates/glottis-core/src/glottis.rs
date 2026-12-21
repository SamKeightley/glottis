//! Self-oscillating asymmetric Story–Titze (1995) 3-mass body–cover vocal-fold solver
//! (left/right lower mucosal cover, upper mucosal cover, and coupled vocalis body) and
//! Titze–Hunter 2D 12-strip anterior-to-posterior elastic continuum ribbon solver with
//! Ishizaka–Flanagan / Steinecke–Herzel aerodynamics, Strouhal vortex-shedding dipole jet,
//! bidirectional subglottal–supraglottal impedance, ventricular false-fold collision, vocal
//! fatigue, presbyphonic bowing, gas-density aerodynamics, pitch-synchronous aspiration,
//! and calibrated Klatt flow-derivative output.

use std::f32::consts::{PI, TAU};

use crate::profile::{Anatomy, SpeakingHabits};
use crate::rng::{PinkNoise, Rng};

/// Reference air density in warm humid vocal-tract air (g/cm³).
const RHO_AIR: f32 = 0.001_14;
/// Minimum clamped gas density (g/cm³) for Bernoulli stability.
const MIN_GAS_DENSITY: f32 = 0.000_05;
/// Maximum clamped gas density (g/cm³) for Bernoulli stability.
const MAX_GAS_DENSITY: f32 = 0.02;
/// Default estimated vocal-tract first formant frequency `F1` in Hz for Titze (2008) coupling.
const DEFAULT_TRACT_F1_HZ: f32 = 550.0;
/// Normalization scale (cm³/s²) mapping physical Bernoulli `dU_g/dt` onto the calibrated
/// `~[-1.0, +0.5]` excitation range of `LfGlottis::last_flow_derivative()` without saturating
/// the elastic closure edge or overpowering unvoiced parallel consonants.
const DERIV_NORM_CM3_S2: f32 = 860_000.0;
/// Gentle 1-pole anti-aliasing low-pass cutoff (Hz) softening mechanical collision edges in
/// `flow_derivative` while preserving crisp `3.5–7.5 kHz` closure harmonics.
const DERIV_AA_CUTOFF_HZ: f32 = 7_800.0;
/// Gentle 1-pole DC blocker cutoff (Hz) eliminating DC drift on `flow_derivative`.
const DERIV_DC_BLOCK_HZ: f32 = 25.0;
/// Smooth 1-pole envelope cutoff (Hz) shaping `open_phase_norm` for click-free intra-cycle
/// formant-tract bandwidth modulation.
const OPEN_PHASE_SMOOTH_HZ: f32 = 1_800.0;
/// Default Drugman DSM / Stylianou HNM maximum voiced frequency `F_m` in Hz for modal speech.
pub(crate) const DEFAULT_MAX_VOICED_FREQ_HZ: f32 = 3_450.0;
/// Lower physical bound on Drugman DSM / Stylianou HNM maximum voiced frequency `F_m` (Hz).
const MIN_MAX_VOICED_FREQ_HZ: f32 = 2_000.0;
/// Upper physical bound on Drugman DSM / Stylianou HNM maximum voiced frequency `F_m` (Hz).
const MAX_MAX_VOICED_FREQ_HZ: f32 = 4_800.0;
/// Gentle 2-pole Butterworth ultrasonic roll-off cutoff (Hz) on Band 3 stochastic glottal jet
/// noise (`10.2 kHz`) balancing silky voiced upper air with accurate `5.5 kHz` power matching.
const DSM_ULTRASONIC_LPF_HZ: f64 = 10_200.0;
/// One-pole spectral-tilt corner (Hz) shaping stochastic jet noise to match the `-6 dB/oct`
/// upper-band slope of the glottal flow derivative across `0.8–11.8 kHz`.
const DSM_JET_TILT_HZ: f64 = 1_950.0;
/// Number of anterior-to-posterior elastic vocal-fold continuum strips in [`ContinuumGlottis`]
/// (`0` = pinned anterior commissure, `RIBBON_STRIPS - 1` = posterior arytenoid vocal process).
pub const RIBBON_STRIPS: usize = 12;
/// Base center frequencies (Hz) of the 4 cascaded unity-magnitude glottal closure allpass stages.
const DSM_ALLPASS_BASE_HZ: [f64; 4] = [850.0, 1_550.0, 2_400.0, 3_350.0];
/// Physiological mucosal-wave quality factors of the 4 cascaded unity-magnitude glottal closure
/// allpass stages (`H1–H4` rock-steady at `850 Hz`, harmonic-order-progressive upper mucosal
/// phase dispersion across `1.55 / 2.40 / 3.35 kHz`, zero metallic phaser coloration).
const DSM_ALLPASS_BASE_Q: [f64; 4] = [0.42, 0.62, 0.72, 0.78];
/// Center frequencies (Hz) of the 4 static unity-magnitude golden-spaced phase-dispersion
/// allpass stages breaking impulsive closure harmonic alignment across `1.1–3.9 kHz`.
const DSM_STATIC_AP_HZ: [f64; 4] = [1_120.0, 1_880.0, 2_780.0, 3_920.0];
/// Quality factors of the 4 static unity-magnitude phase-dispersion allpass stages (`Q <= 1.20`
/// for short `< 1.5 ms` group-delay spread with zero metallic ringing).
const DSM_STATIC_AP_Q: [f64; 4] = [0.85, 1.05, 1.20, 1.15];
/// Harmonic-order-progressive stochastic mucosal-wave phase-wander depths for `phase_ap[1..4]`
/// (`H5–H15` micro-wander from unsteady glottal-jet eddies while keeping `H1–H4` locked).
const DSM_ALLPASS_JITTER_DEPTH: [f64; 3] = [0.18, 0.24, 0.30];
/// Incommensurate 2-pole `C¹`-smooth low-pass wander bandwidths (Hz) for `phase_ap[1..4]`.
const DSM_ALLPASS_JITTER_BW_HZ: [f64; 3] = [38.0, 52.0, 68.0];
/// Relative lower crossover corner `f_c1 / F_m` for the continuous 4-band `D4C` split.
const D4C_BAND1_RATIO: f64 = 0.28;
/// Relative mid crossover corner `f_c2 / F_m` for the continuous 4-band `D4C` split.
const D4C_BAND2_RATIO: f64 = 0.62;

/// Normalized damped-resonator supraglottal acoustic reactance `X(F0/F1)` (Titze 2008 Fig. 2).
///
/// Positive (inertive) when `F0 < F1`, crosses zero at `F0 == F1`, and negative (compliant)
/// above `F1`.
#[inline]
fn supraglottal_reactance(ratio: f32) -> f32 {
    let r2 = ratio * ratio;
    let num = 1.0 - r2;
    let denom = num * num + (0.28 * ratio) * (0.28 * ratio);
    (num / denom.max(1e-4)).clamp(-1.0, 1.4)
}

/// Computes Titze (2008) Fig. 6 `F0`–`F1` register-crossing destabilization strength in `[0, 1]`.
///
/// Strictly `0.0` for normal modal speech (`F0 <= 240 Hz` against `F1 >= 300 Hz`), engaging as
/// `F0` crosses `0.85..=1.15 * F1` (and gently at `2*F0 ≈ F1` for high pitches above `245 Hz`),
/// stabilized by strong epilaryngeal twang or low vocal effort.
#[inline]
fn register_break_intensity(f0_hz: f32, f1_hz: f32, twang: f32, effort: f32) -> f32 {
    let f1 = f1_hz.max(180.0);
    let ratio = f0_hz / f1;
    let primary = (1.0 - ((ratio - 1.0).abs() / 0.15)).clamp(0.0, 1.0);
    let harmonic2 = if f0_hz > 245.0 {
        let r2 = (2.0 * f0_hz) / f1;
        (1.0 - ((r2 - 1.0).abs() / 0.12)).clamp(0.0, 1.0) * 0.30
    } else {
        0.0
    };
    let proximity = primary.max(harmonic2);
    if proximity <= 1e-6 {
        return 0.0;
    }
    let twang_stab = (1.0 - 0.72 * twang.clamp(0.0, 1.0)).clamp(0.20, 1.0);
    let effort_drive = ((effort.clamp(0.0, 1.0) - 0.25) / 0.75).clamp(0.0, 1.0);
    (proximity * twang_stab * effort_drive).clamp(0.0, 1.0)
}

/// Mechanical state of one side (left or right) of the coupled Story–Titze (1995) 3-mass
/// body–cover vocal fold (lower mucosal cover, upper mucosal cover, and vocalis body).
#[derive(Debug, Clone, Copy)]
struct FoldSide {
    /// Lower mucosal-cover mass displacement (cm).
    x1: f32,
    /// Upper mucosal-cover mass displacement (cm).
    x2: f32,
    /// Deeper vocalis-muscle body mass displacement (cm).
    x_b: f32,
    /// Lower mucosal-cover velocity (cm/s).
    v1: f32,
    /// Upper mucosal-cover velocity (cm/s).
    v2: f32,
    /// Vocalis-muscle body velocity (cm/s).
    v_b: f32,
}

/// Mechanical parameters for one Story–Titze (1995) 3-mass body–cover vocal-fold side
/// in CGS units (g, dyn/cm).
#[derive(Debug, Clone, Copy)]
struct FoldParams {
    /// Lower mucosal-cover mass `m1` (g).
    m1: f32,
    /// Upper mucosal-cover mass `m2` (g).
    m2: f32,
    /// Vocalis-muscle body mass `m_b` (g).
    m_b: f32,
    /// Lower cover-to-body elastic shear spring `k_1b` (dyn/cm).
    k1b: f32,
    /// Upper cover-to-body elastic shear spring `k_2b` (dyn/cm).
    k2b: f32,
    /// Vertical lower-to-upper mucosal-cover coupling spring `k_c` (dyn/cm).
    kc: f32,
    /// Vocalis body-to-thyroid-cartilage spring `k_b` (dyn/cm).
    kb: f32,
}

/// Instantaneous aerodynamic and collision forces applied to a single vocal-fold side.
#[derive(Debug, Clone, Copy)]
struct FoldForces {
    f1: f32,
    f2: f32,
    col1: f32,
    col2: f32,
    closed1: bool,
    closed2: bool,
    visc_scale: f32,
}

impl FoldSide {
    /// Initializes a fold side near rest with a tiny convergent perturbation to initiate
    /// self-sustained mucosal-wave oscillation.
    const fn new() -> Self {
        Self {
            x1: 0.002,
            x2: 0.001,
            x_b: 0.0005,
            v1: 0.0,
            v2: 0.0,
            v_b: 0.0,
        }
    }

    /// Advances this fold side's Story–Titze (1995) 3-mass body–cover ODE by one sub-step `sub_dt`.
    #[inline]
    fn step_ode(&mut self, params: FoldParams, forces: FoldForces, sub_dt: f32) {
        // Internal mucosal cover-to-body viscous shear damping & thyroarytenoid body damping.
        let damp_lower_ratio = (0.056 * forces.visc_scale).min(0.42);
        let damp_upper_ratio = (0.130 * forces.visc_scale).min(0.60);
        let damp_body_ratio = (0.10 * forces.visc_scale).min(0.55);

        let damp_lower = damp_lower_ratio * (params.m1 * params.k1b).sqrt();
        let damp_upper = damp_upper_ratio * (params.m2 * params.k2b).sqrt();
        let damp_body = damp_body_ratio * (params.m_b * params.kb).sqrt();

        // Midline mucosal collision impact damping acts on absolute surface velocity at contact.
        let col_damp_lower = if forces.closed1 {
            1.05 * (params.m1 * params.k1b).sqrt()
        } else {
            0.0
        };
        let col_damp_upper = if forces.closed2 {
            1.00 * (params.m2 * params.k2b).sqrt()
        } else {
            0.0
        };

        // Cover-to-body elastic + viscous shear forces (equal and opposite reaction on body).
        let shear_lower = params.k1b * (self.x1 - self.x_b) + damp_lower * (self.v1 - self.v_b);
        let shear_upper = params.k2b * (self.x2 - self.x_b) + damp_upper * (self.v2 - self.v_b);
        // Vertical lower-to-upper mucosal-cover coupling sustaining the traveling mucosal wave.
        let cover_couple = params.kc * (self.x1 - self.x2);

        let acc1 = (forces.f1 - shear_lower - cover_couple - col_damp_lower * self.v1 + forces.col1)
            / params.m1;
        let acc2 = (forces.f2 - shear_upper + cover_couple - col_damp_upper * self.v2 + forces.col2)
            / params.m2;
        let acc_body = (shear_lower + shear_upper - damp_body * self.v_b - params.kb * self.x_b)
            / params.m_b;

        self.v1 = (self.v1 + acc1 * sub_dt).clamp(-200.0, 200.0);
        self.v2 = (self.v2 + acc2 * sub_dt).clamp(-200.0, 200.0);
        self.v_b = (self.v_b + acc_body * sub_dt).clamp(-120.0, 120.0);
        self.x1 = (self.x1 + self.v1 * sub_dt).clamp(-0.25, 0.35);
        self.x2 = (self.x2 + self.v2 * sub_dt).clamp(-0.25, 0.35);
        self.x_b = (self.x_b + self.v_b * sub_dt).clamp(-0.18, 0.22);
    }
}

/// Smooth aerodynamic soft-bounding: strictly linear for `|x| <= 1.75` and `C¹`-continuous
/// hyperbolic tangent compression approaching `±2.5` asymptotically above `1.75`, eliminating
/// brick-wall clipping aliasing when `Rd` is tight or vocal effort is high.
#[inline]
pub(crate) fn aerodynamic_soft_bound(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 1.75 {
        x
    } else {
        let excess = (ax - 1.75) / 0.75;
        x.signum() * (1.75 + 0.75 * excess.tanh())
    }
}

/// Computes the exact Klatt & Klatt (1990) first-order glottal spectral-tilt pole `a` in
/// `[0.0, 0.985]` for the unity-DC filter `y[n] = (1 - a) * x[n] + a * y[n - 1]` whose
/// attenuation at `3000 Hz` equals `tilt_db` dB at sample period `dt = 1 / sample_rate`.
///
/// Solves `|H(w)|^2 = (1 - a)^2 / (1 + a^2 - 2 a cos(w)) = 10^(-tilt_db / 10)` analytically via
/// the numerically stable rationalized quadratic root.
#[inline]
pub(crate) fn klatt_tilt_pole(tilt_db: f32, dt: f32) -> f32 {
    if !tilt_db.is_finite() || tilt_db <= 0.05 || !dt.is_finite() || dt <= 0.0 {
        return 0.0;
    }
    let db = f64::from(tilt_db.clamp(0.0, 28.0));
    let g2 = 10.0_f64.powf(-db / 10.0);
    let omega = (std::f64::consts::TAU * 3_000.0 * f64::from(dt))
        .clamp(1e-4, std::f64::consts::PI);
    let cos_w = omega.cos();
    let a_coeff = 1.0 - g2;
    let b_coeff = 1.0 - g2 * cos_w;
    let disc = (g2 * (1.0 - cos_w) * (2.0 - g2 * (1.0 + cos_w))).max(0.0);
    let pole = a_coeff / (b_coeff + disc.sqrt()).max(1e-12);
    (pole as f32).clamp(0.0, 0.985)
}

/// Fine-grained Klatt & Klatt (1990) glottal voice-quality controls overriding or augmenting
/// the speaker's baseline `Rd` parameter.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GlottalVoiceQuality {
    /// Optional explicit open quotient `OQ = t_e` in `0.25..=0.88` (`None` = derive from `Rd`).
    pub oq_override: Option<f32>,
    /// Optional explicit speed quotient `SQ = t_p / (t_e - t_p)` in `1.0..=5.0` (`None` = derive from `Rd`).
    pub sq_override: Option<f32>,
    /// Independent Klatt & Klatt (1990) first-order glottal spectral tilt in dB at 3 kHz
    /// (`0.0..=28.0`; `0.0` = no extra tilt beyond LF `Ra`, `6..12` = warm modal, `16..26` = velvety soft).
    pub tilt_db: f32,
    /// Glottalization / creaky-voice irregular double-pulsing drive (`0.0..=1.0`), active on
    /// phrase endings and stressed word-initial vowel onsets.
    pub glottalization: f32,
}

impl GlottalVoiceQuality {
    /// Returns a sanitized copy with non-finite values replaced by safe defaults and all fields
    /// clamped to their physical operating ranges.
    #[inline]
    #[must_use]
    pub(crate) fn sanitized(self) -> Self {
        Self {
            oq_override: self
                .oq_override
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(0.25, 0.88)),
            sq_override: self
                .sq_override
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(1.0, 5.0)),
            tilt_db: if self.tilt_db.is_finite() {
                self.tilt_db.clamp(0.0, 28.0)
            } else {
                0.0
            },
            glottalization: if self.glottalization.is_finite() {
                self.glottalization.clamp(0.0, 1.0)
            } else {
                0.0
            },
        }
    }
}

/// Pitch-synchronous intra-cycle glottal state exposed every sample to drive sub-millisecond
/// vocal-tract coupling (`ΔB1(φ)`, `ΔB2(φ)`, subglottal tracheal pole–zero coupling, and
/// pitch-synchronous aspiration modulation).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlottalCycleState {
    /// Normalized voiced glottal flow derivative `E(t) = dU_g/dt` (tilt-filtered, zero DC,
    /// including pitch-synchronous voiced aspiration and false-fold rasp).
    pub flow_derivative: f32,
    /// Normalized instantaneous glottal open-phase envelope in `[0.0, 1.0]` (`0.0` during
    /// closed phase, peaking smoothly near `1.0` at peak glottal opening `φ ≈ t_p`).
    pub open_phase_norm: f32,
    /// Normalized instantaneous glottal aperture in `[0.0, 1.0]`.
    pub glottal_area_norm: f32,
    /// Pitch-synchronous turbulence modulation envelope in `[0.25, 1.25]` peaking during
    /// maximum glottal airflow (`φ ≈ t_p`).
    pub aspiration_mod: f32,
    /// GCI-synchronized Hilbert-enveloped turbulent glottal jet component above `F_m`
    /// (power-matched to upper glottal harmonics, zero DC).
    pub stochastic_glottal: f32,
    /// Instantaneous Drugman DSM / Stylianou HNM maximum voiced frequency `F_m` in Hz
    /// (`2_000.0..=4_800.0`).
    pub max_voiced_freq_hz: f32,
}

/// Double-precision Direct Form II Transposed biquad filter for zero-allocation, click-free
/// DSM crossover, unity-magnitude glottal closure phase dispersion, and HNM aspiration bands.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Biquad64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad64 {
    /// Creates a unity pass-through biquad with zeroed delay states.
    #[must_use]
    pub(crate) const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Configures this biquad as a 2-pole Butterworth low-pass filter (`Q = 1/sqrt(2)`).
    fn set_butterworth_lowpass(&mut self, cutoff_hz: f64, sample_rate_hz: f64) {
        let omega = std::f64::consts::TAU * (cutoff_hz / sample_rate_hz).clamp(1e-4, 0.44);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w * std::f64::consts::FRAC_1_SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        let one_minus_cos = 1.0 - cos_w;
        self.b0 = 0.5 * one_minus_cos * inv_a0;
        self.b1 = one_minus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cos_w * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// Configures this biquad as a 2nd-order allpass phase-dispersion section with exact unity
    /// magnitude `|H(omega)| == 1.0` at every frequency and `+1.0` DC polarity.
    fn set_allpass(&mut self, center_hz: f64, quality: f64, sample_rate_hz: f64) {
        let omega = std::f64::consts::TAU * (center_hz / sample_rate_hz).clamp(1e-4, 0.42);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * quality.clamp(0.25, 4.0));
        let inv_a0 = 1.0 / (1.0 + alpha);
        let pole_r2 = (1.0 - alpha) * inv_a0;
        let pole_cos = -2.0 * cos_w * inv_a0;
        self.b0 = pole_r2;
        self.b1 = pole_cos;
        self.b2 = 1.0;
        self.a1 = pole_cos;
        self.a2 = pole_r2;
    }

    /// Configures this biquad as a 2nd-order constant-peak-gain bandpass resonator (exact zero
    /// DC and zero Nyquist, unity gain at `center_hz`).
    pub(crate) fn set_bandpass(&mut self, center_hz: f64, quality: f64, sample_rate_hz: f64) {
        let omega = std::f64::consts::TAU * (center_hz / sample_rate_hz).clamp(1e-4, 0.44);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * quality.clamp(0.5, 8.0));
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.b0 = alpha * inv_a0;
        self.b1 = 0.0;
        self.b2 = -self.b0;
        self.a1 = -2.0 * cos_w * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// Filters one sample through Direct Form II Transposed state equations.
    #[inline]
    pub(crate) fn process(&mut self, input: f64) -> f64 {
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        out
    }
}

/// Physical Strouhal vortex-shedding dipole jet (`St ≈ 0.20`, `f_st = 0.20 * v_jet / d_eff`)
/// modeled as a band-limited (`400–4800 Hz`) damped bandpass resonator excited by turbulent
/// glottal-exit Reynolds velocity above `Re_crit ≈ 1200`.
#[derive(Debug, Clone, Copy)]
struct StrouhalVortexJet {
    bp_filter: Biquad64,
    smoothed_st_hz: f64,
    cached_st_hz: f64,
    cached_sr_hz: f64,
    last_strouhal_hz: f32,
}

impl StrouhalVortexJet {
    /// Creates a quiet Strouhal vortex-shedding dipole resonator initialized at `1200 Hz`.
    #[must_use]
    const fn new() -> Self {
        Self {
            bp_filter: Biquad64::identity(),
            smoothed_st_hz: 1_200.0,
            cached_st_hz: 0.0,
            cached_sr_hz: 0.0,
            last_strouhal_hz: 1_200.0,
        }
    }

    /// Returns the most recent band-limited Strouhal shedding center frequency in Hz.
    #[must_use]
    const fn last_strouhal_hz(&self) -> f32 {
        self.last_strouhal_hz
    }

    /// Steps the Reynolds-excited Strouhal vortex-shedding dipole jet by one sample.
    fn step(
        &mut self,
        flow_cm3_s: f32,
        area_cm2: f32,
        rho: f32,
        gain: f32,
        rng: &mut Rng,
        dt: f32,
    ) -> f32 {
        if !dt.is_finite() || dt <= 1e-7 {
            return 0.0;
        }
        let dt64 = f64::from(dt);
        let sr_hz = (1.0 / dt64).clamp(8_000.0, 192_000.0);
        let flow = if flow_cm3_s.is_finite() {
            flow_cm3_s.max(0.0)
        } else {
            0.0
        };
        let area = if area_cm2.is_finite() {
            area_cm2.max(0.0)
        } else {
            0.0
        };

        // Effective hydraulic exit jet diameter `d_eff = 2 * sqrt(A / pi)` in cm.
        let d_eff = (2.0 * (area / PI).sqrt()).clamp(0.06, 0.45);
        let v_jet = if area > 1e-4 {
            (flow / area.max(0.008)).clamp(0.0, 5_500.0)
        } else {
            0.0
        };

        // Strouhal shedding frequency `St = 0.20`, band-limited `400..=4_800 Hz`.
        let target_st_hz = if v_jet > 10.0 {
            f64::from((0.20 * v_jet / d_eff).clamp(400.0, 4_800.0))
        } else {
            self.smoothed_st_hz
        };
        let st_alpha = (dt64 / (0.000_45 + dt64)).clamp(0.0, 1.0);
        self.smoothed_st_hz = (self.smoothed_st_hz
            + (target_st_hz - self.smoothed_st_hz) * st_alpha)
            .clamp(400.0, 4_800.0);
        self.last_strouhal_hz = self.smoothed_st_hz as f32;

        let sr_changed = (sr_hz - self.cached_sr_hz).abs() > 1.0;
        if sr_changed || (self.smoothed_st_hz - self.cached_st_hz).abs() > 12.0 {
            self.bp_filter
                .set_bandpass(self.smoothed_st_hz.min(sr_hz * 0.42), 2.2, sr_hz);
            self.cached_st_hz = self.smoothed_st_hz;
            self.cached_sr_hz = sr_hz;
        }

        // Glottal-exit Reynolds number excitation (`nu_air ≈ 0.16 cm²/s`, `Re_crit ≈ 1200`).
        let rho_safe = if rho.is_finite() {
            rho.clamp(MIN_GAS_DENSITY, MAX_GAS_DENSITY)
        } else {
            RHO_AIR
        };
        let kin_visc = 0.16 * (RHO_AIR / rho_safe).clamp(0.15, 6.0);
        let reynolds = (v_jet * d_eff) / kin_visc.max(1e-3);
        let re_excess = ((reynolds - 1_200.0).max(0.0) / 4_500.0).clamp(0.0, 1.5);
        let sr_noise_scale = (sr_hz / 44_100.0).sqrt().clamp(0.5, 2.5);
        let rho_scale = f64::from((rho_safe / RHO_AIR).sqrt().clamp(0.4, 2.0));
        let white = f64::from(rng.next_bipolar()) * sr_noise_scale;
        let drive = white * f64::from(re_excess) * f64::from(gain.clamp(0.0, 1.0)) * rho_scale;
        let out = self.bp_filter.process(drive) as f32;
        if out.is_finite() {
            out.clamp(-0.6, 0.6)
        } else {
            0.0
        }
    }
}

/// Compact unity-magnitude 2nd-order allpass section (`b0 = a2 = pole_r2`, `b1 = a1 = pole_cos`,
/// `b2 = 1.0`, exact `|H(ω)| == 1.0` and `+1.0` DC polarity) in `f64` precision.
#[derive(Debug, Clone, Copy)]
struct Allpass64 {
    pole_r2: f64,
    pole_cos: f64,
    z1: f64,
    z2: f64,
}

impl Allpass64 {
    /// Creates a unity pass-through allpass section with zeroed delay states.
    #[must_use]
    const fn identity() -> Self {
        Self {
            pole_r2: 0.0,
            pole_cos: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Configures this section as a 2nd-order allpass phase-dispersion filter.
    fn set_allpass(&mut self, center_hz: f64, quality: f64, sample_rate_hz: f64) {
        let omega = std::f64::consts::TAU * (center_hz / sample_rate_hz).clamp(1e-4, 0.42);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * quality.clamp(0.25, 4.0));
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.pole_r2 = (1.0 - alpha) * inv_a0;
        self.pole_cos = -2.0 * cos_w * inv_a0;
    }

    /// Filters one sample through Direct Form II Transposed allpass state equations.
    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let out = self.pole_r2 * input + self.z1;
        self.z1 = self.pole_cos * (input - out) + self.z2;
        self.z2 = input - self.pole_r2 * out;
        out
    }
}

/// Compact 4th-order Linkwitz–Riley (`LR4`) cascaded Butterworth pair sharing one set of
/// biquad coefficients across two `f64` Direct Form II Transposed filter stages.
#[derive(Debug, Clone, Copy)]
struct Lr4Pair64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1a: f64,
    z2a: f64,
    z1b: f64,
    z2b: f64,
}

impl Lr4Pair64 {
    /// Creates an identity-initialized cascaded biquad pair with zeroed delay states.
    #[must_use]
    const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1a: 0.0,
            z2a: 0.0,
            z1b: 0.0,
            z2b: 0.0,
        }
    }

    /// Configures both cascaded stages as 2-pole Butterworth low-pass filters (`LR4 LP`).
    fn set_lowpass(&mut self, cutoff_hz: f64, sample_rate_hz: f64) {
        let omega = std::f64::consts::TAU * (cutoff_hz / sample_rate_hz).clamp(1e-4, 0.44);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w * std::f64::consts::FRAC_1_SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        let one_minus_cos = 1.0 - cos_w;
        self.b0 = 0.5 * one_minus_cos * inv_a0;
        self.b1 = one_minus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cos_w * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// Configures both cascaded stages as 2-pole Butterworth high-pass filters (`LR4 HP`).
    fn set_highpass(&mut self, cutoff_hz: f64, sample_rate_hz: f64) {
        let omega = std::f64::consts::TAU * (cutoff_hz / sample_rate_hz).clamp(1e-4, 0.44);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w * std::f64::consts::FRAC_1_SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        let one_plus_cos = 1.0 + cos_w;
        self.b0 = 0.5 * one_plus_cos * inv_a0;
        self.b1 = -one_plus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cos_w * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// Filters one sample through both cascaded stages.
    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let mid = self.b0 * input + self.z1a;
        self.z1a = self.b1 * input - self.a1 * mid + self.z2a;
        self.z2a = self.b2 * input - self.a2 * mid;
        let out = self.b0 * mid + self.z1b;
        self.z1b = self.b1 * mid - self.a1 * out + self.z2b;
        self.z2b = self.b2 * mid - self.a2 * out;
        out
    }
}

/// Phase-aligned 4-band 4th-order Linkwitz–Riley (`LR4`, `-24 dB/oct`) crossover splitting an
/// `f64` stream across `fc1 < fc2 < fc3` with exact unity-magnitude allpass reconstruction
/// (`|band0 + band1 + band2 + band3| == 1.0` at every frequency from DC to Nyquist).
#[derive(Debug, Clone, Copy)]
struct Lr4BandSplit {
    /// Stage-1 mid crossover (`f_c2`) low-pass cascade (`LP4`).
    lp2: Lr4Pair64,
    /// Stage-1 mid crossover (`f_c2`) high-pass cascade (`HP4`).
    hp2: Lr4Pair64,
    /// Allpass phase match at `f_c3` (`Q = 1/sqrt(2)`) aligning low half to upper split.
    ap_c3: Biquad64,
    /// Allpass phase match at `f_c1` (`Q = 1/sqrt(2)`) aligning high half to lower split.
    ap_c1: Biquad64,
    /// Lower split (`f_c1`) low-pass cascade (`Band 0: < f_c1`).
    lp1: Lr4Pair64,
    /// Lower split (`f_c1`) high-pass cascade (`Band 1: f_c1..f_c2`).
    hp1: Lr4Pair64,
    /// Upper split (`f_c3`) low-pass cascade (`Band 2: f_c2..f_c3`).
    lp3: Lr4Pair64,
    /// Upper split (`f_c3`) high-pass cascade (`Band 3: > f_c3`).
    hp3: Lr4Pair64,
}

impl Lr4BandSplit {
    /// Creates an identity-initialized 4-band crossover with zeroed delay states.
    #[must_use]
    const fn new() -> Self {
        Self {
            lp2: Lr4Pair64::identity(),
            hp2: Lr4Pair64::identity(),
            ap_c3: Biquad64::identity(),
            ap_c1: Biquad64::identity(),
            lp1: Lr4Pair64::identity(),
            hp1: Lr4Pair64::identity(),
            lp3: Lr4Pair64::identity(),
            hp3: Lr4Pair64::identity(),
        }
    }

    /// Programs all 8 `f64` crossover stages for ordered corners `fc1 < fc2 < fc3`.
    fn set_cutoffs(&mut self, fc1: f64, fc2: f64, fc3: f64, sr_hz: f64) {
        self.lp2.set_lowpass(fc2, sr_hz);
        self.hp2.set_highpass(fc2, sr_hz);

        self.ap_c3
            .set_allpass(fc3, std::f64::consts::FRAC_1_SQRT_2, sr_hz);
        self.ap_c1
            .set_allpass(fc1, std::f64::consts::FRAC_1_SQRT_2, sr_hz);

        self.lp1.set_lowpass(fc1, sr_hz);
        self.hp1.set_highpass(fc1, sr_hz);

        self.lp3.set_lowpass(fc3, sr_hz);
        self.hp3.set_highpass(fc3, sr_hz);
    }

    /// Splits one `f64` sample into `[band0, band1, band2, band3]`.
    #[inline]
    fn process_all(&mut self, input: f64) -> [f64; 4] {
        let low_half = self.lp2.process(input);
        let high_half = self.hp2.process(input);

        let low_aligned = self.ap_c3.process(low_half);
        let high_aligned = self.ap_c1.process(high_half);

        let band0 = self.lp1.process(low_aligned);
        let band1 = self.hp1.process(low_aligned);
        let band2 = self.lp3.process(high_aligned);
        let band3 = self.hp3.process(high_aligned);
        [band0, band1, band2, band3]
    }

    /// Splits one `f64` sample into upper bands `[band1, band2, band3]` (omitting Band 0 when
    /// stochastic glottal jet energy below `f_c1` is strictly zero).
    #[inline]
    fn process_upper_three(&mut self, input: f64) -> [f64; 3] {
        let low_half = self.lp2.process(input);
        let high_half = self.hp2.process(input);

        let low_aligned = self.ap_c3.process(low_half);
        let high_aligned = self.ap_c1.process(high_half);

        let band1 = self.hp1.process(low_aligned);
        let band2 = self.lp3.process(high_aligned);
        let band3 = self.hp3.process(high_aligned);
        [band1, band2, band3]
    }
}

/// Instantaneous speaker and phonation parameters steering [`DsmExcitationStage`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DsmParams {
    /// Effective Fant `Rd` waveshape parameter (`0.3..=2.7`).
    pub rd: f32,
    /// Effective voiced breathiness / glottal chink turbulence level (`0.0..=1.0`).
    pub breathiness: f32,
    /// Vocal effort (`0.0` = intimate whisper-soft, `0.5` = modal, `1.0` = shouting).
    pub vocal_effort: f32,
    /// Laver phonation tension (`-1.0` = slack, `0.0` = modal, `+1.0` = pressed).
    pub phonation_tension: f32,
    /// Epilarynx twang / singer's-formant constriction (`0.0..=1.0`).
    pub epilarynx_twang: f32,
    /// Physiological speaker age in years (presbyphonic bowing activates above 55 y).
    pub age_years: f32,
    /// Superior–inferior mucosal-wave ripple amplitude personalizing allpass dispersion.
    pub mucosal_ripple: f32,
    /// Rothenberg / Alku `NAQ` glottal skew bias personalizing allpass dispersion.
    pub glottal_skew_bias: f32,
    /// Breathy voicing-startup transient envelope in `[0.0, 1.0]` lowering `F_m` on onset.
    pub startup_breathy_env: f32,
    /// Instantaneous voicing level in `[0.0, 1.0]` fading stochastic jet to `0.0` in silence.
    pub voicing: f32,
    /// Smooth intra-cycle post-GCI turbulence gate in `[0.0, 1.55]` (`0.50` = unit mean)
    /// shaping the physiological Hilbert envelope right after glottal closure.
    pub closure_gate: f32,
}

/// Computes the instantaneous Drugman DSM / Stylianou HNM maximum voiced frequency `F_m`
/// in Hz (`2_000.0..=4_800.0`) from voice quality, effort, tension, age, and voicing startup.
#[must_use]
pub(crate) fn compute_max_voiced_freq_hz(params: DsmParams) -> f32 {
    let rd = if params.rd.is_finite() {
        params.rd.clamp(0.3, 2.7)
    } else {
        0.85
    };
    let breathiness = if params.breathiness.is_finite() {
        params.breathiness.clamp(0.0, 1.0)
    } else {
        0.05
    };
    let effort = if params.vocal_effort.is_finite() {
        params.vocal_effort.clamp(0.0, 1.0)
    } else {
        0.50
    };
    let tension = if params.phonation_tension.is_finite() {
        params.phonation_tension.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let twang = if params.epilarynx_twang.is_finite() {
        params.epilarynx_twang.clamp(0.0, 1.0)
    } else {
        0.24
    };
    let age = if params.age_years.is_finite() {
        params.age_years.clamp(5.0, 110.0)
    } else {
        32.0
    };
    let startup = if params.startup_breathy_env.is_finite() {
        params.startup_breathy_env.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let rd_delta = if rd > 0.88 {
        -820.0 * (rd - 0.88).clamp(0.0, 1.5)
    } else if rd < 0.72 {
        300.0 * ((0.72 - rd) / 0.42).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let breath_delta = if breathiness > 0.05 {
        -1_800.0 * (breathiness - 0.05).clamp(0.0, 0.55)
    } else {
        40.0 * ((0.05 - breathiness) / 0.05).clamp(0.0, 1.0)
    };
    let effort_delta = if effort < 0.48 {
        -760.0 * ((0.48 - effort) / 0.48).clamp(0.0, 1.0)
    } else if effort > 0.56 {
        440.0 * ((effort - 0.56) / 0.44).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let tension_delta = if tension < 0.0 {
        tension * 500.0
    } else {
        tension * 240.0
    };
    let twang_delta = 240.0 * ((twang - 0.24) / 0.76).clamp(0.0, 1.0);
    let elder_bow = ((age - 55.0) / 40.0).clamp(0.0, 1.0);
    let age_delta = -420.0 * elder_bow;
    let startup_delta = -650.0 * startup;

    (DEFAULT_MAX_VOICED_FREQ_HZ
        + rd_delta
        + breath_delta
        + effort_delta
        + tension_delta
        + twang_delta
        + age_delta
        + startup_delta)
        .clamp(MIN_MAX_VOICED_FREQ_HZ, MAX_MAX_VOICED_FREQ_HZ)
}

/// Computes continuous 4-band Kawahara/Morise `D4C` band aperiodicity weights `[a1, a2, a3]`
/// in `[0.0, 1.0]` for Bands 1 (`f_c1..f_c2`), 2 (`f_c2..f_c3`), and 3 (`> f_c3`, `<= 11.8 kHz`),
/// while Band 0 (`< f_c1`) remains strictly deterministic (`a0 = 0.0`) for clean pitch.
#[must_use]
fn compute_band_aperiodicity(params: DsmParams) -> [f64; 3] {
    let rd = if params.rd.is_finite() {
        f64::from(params.rd.clamp(0.3, 2.7))
    } else {
        0.85
    };
    let breath = if params.breathiness.is_finite() {
        f64::from(params.breathiness.clamp(0.0, 1.0))
    } else {
        0.05
    };
    let effort = if params.vocal_effort.is_finite() {
        f64::from(params.vocal_effort.clamp(0.0, 1.0))
    } else {
        0.50
    };
    let tension = if params.phonation_tension.is_finite() {
        f64::from(params.phonation_tension.clamp(-1.0, 1.0))
    } else {
        0.0
    };
    let twang = if params.epilarynx_twang.is_finite() {
        f64::from(params.epilarynx_twang.clamp(0.0, 1.0))
    } else {
        0.24
    };
    let age = if params.age_years.is_finite() {
        f64::from(params.age_years.clamp(5.0, 110.0))
    } else {
        32.0
    };
    let startup = if params.startup_breathy_env.is_finite() {
        f64::from(params.startup_breathy_env.clamp(0.0, 1.0))
    } else {
        0.0
    };

    // Physiological drivers anchored at core modal male (`rd = 0.85, breath = 0.05, effort = 0.50`).
    let rd_relax = (rd - 0.85).clamp(-0.45, 1.25);
    let breath_excess = (breath - 0.05).clamp(-0.05, 0.45);
    let effort_relax = (0.50 - effort).clamp(-0.50, 0.50);
    let twang_ring = ((twang - 0.24) / 0.76).clamp(0.0, 1.0);
    let elder_bow = ((age - 55.0) / 40.0).clamp(0.0, 1.0);

    let rd_b1 = if rd_relax >= 0.0 {
        0.16 * rd_relax
    } else {
        0.08 * rd_relax
    };
    let breath_b1 = if breath_excess >= 0.0 {
        0.45 * breath_excess
    } else {
        0.25 * breath_excess
    };
    let a1 = (0.075
        + rd_b1
        + breath_b1
        + 0.08 * effort_relax
        - 0.035 * tension
        - 0.025 * twang_ring
        + 0.055 * elder_bow
        + 0.10 * startup)
        .clamp(0.03, 0.34);

    let rd_b2 = if rd_relax >= 0.0 {
        0.26 * rd_relax
    } else {
        0.20 * rd_relax
    };
    let breath_b2 = if breath_excess >= 0.0 {
        0.72 * breath_excess
    } else {
        0.45 * breath_excess
    };
    let a2 = (0.24
        + rd_b2
        + breath_b2
        + 0.16 * effort_relax
        - 0.11 * tension
        - 0.07 * twang_ring
        + 0.08 * elder_bow
        + 0.14 * startup)
        .clamp(0.12, 0.62);

    // Band 3 (`> F_m`): purely stochastic glottal jet (`a3 = 1.0`) above the speaker's dynamic
    // maximum voiced frequency `F_m`, matching Drugman DSM / Stylianou HNM while Bands 1 and 2
    // carry the continuous Kawahara/Morise `D4C` mid-band aperiodicity slope below `F_m`.
    let a3 = 1.0_f64;

    [a1, a2, a3]
}

/// Continuous 4-band Kawahara/Morise `D4C` + Drugman & Dutoit (2012) DSM / Stylianou (2001)
/// HNM excitation stage shared by [`TwoMassGlottis`] and `LfGlottis`.
///
/// Splits both the voiced glottal flow derivative and tilted turbulent glottal jet noise across
/// 3 dynamic crossover corners (`0.28 * F_m`, `0.62 * F_m`, `F_m`) via phase-aligned 4th-order
/// Linkwitz–Riley crossovers (`|band0 + band1 + band2 + band3| == 1.0`), keeps Band 0
/// (`< 0.28 * F_m`) 100% deterministic, blends power-matched stochastic turbulence across Bands
/// 1–3 up to `11.8 kHz`, and applies 4 unity-magnitude allpass closure-dispersion stages with
/// smooth cycle-to-cycle stochastic mucosal-wave phase wander on `phase_ap[1..4]`.
#[derive(Debug, Clone)]
pub(crate) struct DsmExcitationStage {
    /// Exponentially smoothed maximum voiced frequency `F_m` in Hz (`~15 ms` time constant).
    smoothed_fm_hz: f32,
    /// Cached `F_m` (Hz) currently programmed into the 4-band crossovers.
    cached_fm_hz: f32,
    /// Cached sample rate (Hz) currently programmed into all `f64` biquads.
    cached_sr_hz: f64,
    /// Cached speaker allpass center-frequency scale factor.
    cached_ap_freq_scale: f32,
    /// Cached speaker allpass quality-factor offset.
    cached_ap_q_offset: f32,
    /// Cached center frequencies (Hz) currently programmed into `phase_ap[0..4]`.
    cached_ap_hz: [f64; 4],
    /// Elapsed time (s) since the last stochastic allpass coefficient refresh.
    ap_update_elapsed_s: f64,
    /// Exponentially smoothed `D4C` band aperiodicity weights `[a1, a2, a3]` (`~10 ms`).
    smoothed_a: [f64; 3],
    /// Phase-aligned 4-band `LR4` crossover splitting deterministic voiced flow derivative.
    det_split: Lr4BandSplit,
    /// Phase-aligned 4-band `LR4` crossover splitting tilted stochastic glottal jet noise.
    noise_split: Lr4BandSplit,
    /// Extra 2-pole Butterworth stopband low-pass at `1.05 * F_m` applied after phase-aligned
    /// deterministic band summation (`det_b0 + det_upper_weighted`) so `fc2` stays notch-free
    /// while preventing periodic bleed above `F_m` (`-36 dB/oct` combined stopband into `5.5 kHz`).
    det_b2_stop_lpf: Biquad64,
    /// Four unity-magnitude 2nd-order allpass sections dispersing glottal closure phase.
    phase_ap: [Allpass64; 4],
    /// Four static unity-magnitude golden-spaced allpass sections breaking impulsive closure
    /// harmonic alignment across `1.1–3.9 kHz` while preserving exact RMS, DC, and pitch lock.
    static_phase_ap: [Allpass64; 4],
    /// First-stage low-pass states (`~28, 35, 42 Hz`) for stochastic mucosal phase wander.
    ap_jitter_lp1: [f64; 3],
    /// Second-stage `C¹`-smooth low-pass states driving `phase_ap[1..4]` frequency wander.
    ap_jitter_lp2: [f64; 3],
    /// One-pole `-6 dB/oct` tilt filter matching stochastic jet slope to the glottal derivative.
    noise_tilt_lpf: f64,
    /// 2-pole Butterworth low-pass at `11.8 kHz` gently rolling off Band 3 ultrasonic air.
    noise_ul_lpf: Biquad64,
    /// Leaky mean-square envelopes (`~12 ms`) of deterministic Bands 1–3.
    det_band_ms: [f64; 3],
    /// Leaky mean-square envelopes (`~35 ms`) of shaped stochastic jet noise for Bands 1–3.
    noise_band_ms: [f64; 3],
}

impl DsmExcitationStage {
    /// Creates a new zero-allocation 4-band `D4C`/DSM excitation stage initialized for modal speech.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            smoothed_fm_hz: DEFAULT_MAX_VOICED_FREQ_HZ,
            cached_fm_hz: 0.0,
            cached_sr_hz: 0.0,
            cached_ap_freq_scale: 0.0,
            cached_ap_q_offset: 0.0,
            cached_ap_hz: DSM_ALLPASS_BASE_HZ,
            ap_update_elapsed_s: 0.0,
            smoothed_a: [0.07, 0.24, 1.0],
            det_split: Lr4BandSplit::new(),
            noise_split: Lr4BandSplit::new(),
            det_b2_stop_lpf: Biquad64::identity(),
            phase_ap: [Allpass64::identity(); 4],
            static_phase_ap: [Allpass64::identity(); 4],
            ap_jitter_lp1: [0.0; 3],
            ap_jitter_lp2: [0.0; 3],
            noise_tilt_lpf: 0.0,
            noise_ul_lpf: Biquad64::identity(),
            det_band_ms: [0.0; 3],
            noise_band_ms: [0.025, 0.015, 0.012],
        }
    }

    /// Recomputes 4-band crossover and base allpass `f64` biquad coefficients lazily whenever
    /// sample rate, `F_m`, or speaker allpass personalization shifts meaningfully.
    fn update_filters(&mut self, sr_hz: f64, rip: f32, skew: f32) {
        let sr_changed = (sr_hz - self.cached_sr_hz).abs() > 1.0;
        if sr_changed || (self.smoothed_fm_hz - self.cached_fm_hz).abs() > 2.0 {
            let fc3 = f64::from(self.smoothed_fm_hz).min(sr_hz * 0.42);
            let fc1 = (D4C_BAND1_RATIO * fc3).clamp(220.0, fc3 * 0.45);
            let fc2 = (D4C_BAND2_RATIO * fc3).clamp(fc1 * 1.35, fc3 * 0.82);
            self.det_split.set_cutoffs(fc1, fc2, fc3, sr_hz);
            self.noise_split.set_cutoffs(fc1, fc2, fc3, sr_hz);
            self.det_b2_stop_lpf
                .set_butterworth_lowpass((fc3 * 1.05).min(sr_hz * 0.43), sr_hz);
            self.cached_fm_hz = self.smoothed_fm_hz;
        }
        if sr_changed {
            let ultrasonic_cutoff_hz = DSM_ULTRASONIC_LPF_HZ.min(sr_hz * 0.44);
            self.noise_ul_lpf
                .set_butterworth_lowpass(ultrasonic_cutoff_hz, sr_hz);
        }

        let ap_freq_scale = (1.0 + 0.14 * skew + 0.04 * (rip - 0.18)).clamp(0.88, 1.12);
        let ap_q_offset = (0.08 * (rip - 0.18) - 0.10 * skew).clamp(-0.08, 0.08);
        if sr_changed
            || (ap_freq_scale - self.cached_ap_freq_scale).abs() > 1e-3
            || (ap_q_offset - self.cached_ap_q_offset).abs() > 1e-3
        {
            for (idx, stage) in self.phase_ap.iter_mut().enumerate() {
                let stage_hz =
                    (DSM_ALLPASS_BASE_HZ[idx] * f64::from(ap_freq_scale)).min(sr_hz * 0.42);
                let quality = (DSM_ALLPASS_BASE_Q[idx] + f64::from(ap_q_offset)).clamp(0.32, 0.88);
                stage.set_allpass(stage_hz, quality, sr_hz);
                self.cached_ap_hz[idx] = stage_hz;
            }
            for (idx, stage) in self.static_phase_ap.iter_mut().enumerate() {
                let stage_hz =
                    (DSM_STATIC_AP_HZ[idx] * f64::from(ap_freq_scale)).min(sr_hz * 0.42);
                let quality = (DSM_STATIC_AP_Q[idx] + f64::from(ap_q_offset)).clamp(0.65, 1.35);
                stage.set_allpass(stage_hz, quality, sr_hz);
            }
            self.cached_ap_freq_scale = ap_freq_scale;
            self.cached_ap_q_offset = ap_q_offset;
            self.ap_update_elapsed_s = 0.0;
        }
        if sr_changed {
            self.cached_sr_hz = sr_hz;
        }
    }

    /// Advances the 3 `C¹`-smooth harmonic-order-progressive stochastic mucosal-wave phase-wander
    /// states (`38 / 52 / 68 Hz`), smoothly refreshes `phase_ap[1..4]` whenever center frequency
    /// drifts `> 5 Hz` (keeping `phase_ap[0]` at `850 Hz` rock-steady for `H1–H4` phase lock),
    /// and filters `sample` through all 4 exact unity-magnitude allpass stages.
    fn process_phase_dispersion(
        &mut self,
        sample: f64,
        sr_hz: f64,
        dt64: f64,
        rng: &mut Rng,
    ) -> f64 {
        for ((lp1, lp2), &bw_hz) in self
            .ap_jitter_lp1
            .iter_mut()
            .zip(&mut self.ap_jitter_lp2)
            .zip(&DSM_ALLPASS_JITTER_BW_HZ)
        {
            let rc = 1.0 / (std::f64::consts::TAU * bw_hz);
            let alpha = (dt64 / (rc + dt64)).clamp(0.0, 1.0);
            let noise_gain = 0.58 * (6.0 * sr_hz / (std::f64::consts::PI * bw_hz)).sqrt();
            let drive = f64::from(rng.next_bipolar()) * noise_gain;
            *lp1 += (drive - *lp1) * alpha;
            *lp2 += (*lp1 - *lp2) * alpha;
        }

        self.ap_update_elapsed_s += dt64;
        if self.ap_update_elapsed_s >= 0.000_25 {
            self.ap_update_elapsed_s = 0.0;
            let jitter_scale = 0.5 + 0.5 * self.smoothed_a[1];
            let freq_scale = f64::from(self.cached_ap_freq_scale);
            let q_offset = f64::from(self.cached_ap_q_offset);
            for (stage_idx, stage) in self.phase_ap.iter_mut().enumerate().skip(1) {
                let jitter_idx = stage_idx - 1;
                let wander = self.ap_jitter_lp2[jitter_idx].clamp(-1.0, 1.0);
                let depth = DSM_ALLPASS_JITTER_DEPTH[jitter_idx] * jitter_scale;
                let target_hz = (DSM_ALLPASS_BASE_HZ[stage_idx]
                    * freq_scale
                    * (1.0 + depth * wander))
                    .clamp(400.0, sr_hz * 0.42);
                if (target_hz - self.cached_ap_hz[stage_idx]).abs() > 5.0 {
                    let quality = (DSM_ALLPASS_BASE_Q[stage_idx] + q_offset).clamp(0.32, 0.88);
                    stage.set_allpass(target_hz, quality, sr_hz);
                    self.cached_ap_hz[stage_idx] = target_hz;
                }
            }
        }

        let mut out = sample;
        for stage in &mut self.phase_ap {
            out = stage.process(out);
        }
        for stage in &mut self.static_phase_ap {
            out = stage.process(out);
        }
        out
    }

    /// Power-matches stochastic jet bands 1–3 to their deterministic counterparts via leaky
    /// `~12 ms` / `~35 ms` RMS envelopes and returns `(det_upper_weighted, stoch_upper_sum)`.
    fn blend_upper_bands(
        &mut self,
        det_upper: [f64; 3],
        noise_upper: [f64; 3],
        hilbert_env: f64,
        dt64: f64,
    ) -> (f64, f64) {
        let det_rms_alpha = (dt64 / (0.012 + dt64)).clamp(0.0, 1.0);
        let noise_rms_alpha = (dt64 / (0.035 + dt64)).clamp(0.0, 1.0);
        let mut det_sum = 0.0_f64;
        let mut stoch_sum = 0.0_f64;
        for (idx, (&det_s, &noise_s)) in det_upper.iter().zip(&noise_upper).enumerate() {
            self.det_band_ms[idx] += (det_s * det_s - self.det_band_ms[idx]) * det_rms_alpha;
            self.noise_band_ms[idx] +=
                (noise_s * noise_s - self.noise_band_ms[idx]) * noise_rms_alpha;

            let det_rms = self.det_band_ms[idx].max(0.0).sqrt();
            let noise_rms = self.noise_band_ms[idx].max(1e-8).sqrt();
            let power_gain = (det_rms / noise_rms).clamp(0.0, 25.0);

            let ap = self.smoothed_a[idx];
            let det_weight = (1.0 - ap * ap).max(0.0).sqrt();
            // Uncorrelated LR4 crossover power compensation on Band 3 (`> F_m`): coherent LR4
            // bands sum by amplitude (`0.5 + 0.5 = 1.0`), whereas uncorrelated deterministic +
            // stochastic bands sum by power (`sqrt(0.5² + 0.5²) = -3 dB`), so Band 3 stochastic
            // jet restores the exact `sqrt(2)` power balance across `F_m..10.2 kHz`.
            let band_gain = if idx == 2 { 1.45 } else { 1.0 };
            det_sum += det_weight * det_s;
            stoch_sum += ap * noise_s * power_gain * band_gain * hilbert_env;
        }
        (det_sum, stoch_sum)
    }

    /// Processes one sample of deterministic voiced glottal flow derivative `det_raw`, returning
    /// `(voiced_dsm, stochastic_glottal, max_voiced_freq_hz)`.
    pub(crate) fn process(
        &mut self,
        det_raw: f32,
        params: DsmParams,
        rng: &mut Rng,
        dt: f32,
    ) -> (f32, f32, f32) {
        if !dt.is_finite() || dt <= 1e-7 {
            let safe = if det_raw.is_finite() { det_raw } else { 0.0 };
            return (safe, 0.0, self.smoothed_fm_hz);
        }
        let dt64 = f64::from(dt);
        let sr_hz = (1.0 / dt64).clamp(8_000.0, 192_000.0);

        let target_fm = compute_max_voiced_freq_hz(params);
        let target_a = compute_band_aperiodicity(params);
        if self.cached_sr_hz <= 0.0 {
            self.smoothed_fm_hz = target_fm;
            self.smoothed_a = target_a;
        } else {
            let fm_alpha = (dt / (0.015 + dt)).clamp(0.0, 1.0);
            self.smoothed_fm_hz = (self.smoothed_fm_hz
                + (target_fm - self.smoothed_fm_hz) * fm_alpha)
                .clamp(MIN_MAX_VOICED_FREQ_HZ, MAX_MAX_VOICED_FREQ_HZ);
            let a_alpha = (dt64 / (0.010 + dt64)).clamp(0.0, 1.0);
            for (cur, &target) in self.smoothed_a.iter_mut().zip(&target_a) {
                *cur = (*cur + (target - *cur) * a_alpha).clamp(0.0, 1.0);
            }
        }

        let rip = if params.mucosal_ripple.is_finite() {
            params.mucosal_ripple.clamp(0.0, 1.0)
        } else {
            0.18
        };
        let skew = if params.glottal_skew_bias.is_finite() {
            params.glottal_skew_bias.clamp(-0.25, 0.25)
        } else {
            0.0
        };
        self.update_filters(sr_hz, rip, skew);

        // Phase-aligned 4-band LR4 split of deterministic voiced glottal derivative.
        let det_in = if det_raw.is_finite() {
            f64::from(det_raw)
        } else {
            0.0
        };
        let [det_b0, det_b1, det_b2, det_b3] = self.det_split.process_all(det_in);

        // Sample-rate-invariant turbulent glottal jet noise, tilted at -6 dB/oct and split
        // across matching upper bands 1..3 (with Band 3 gently rolled off above 11.8 kHz).
        let sr_noise_scale = (sr_hz / 44_100.0).sqrt().clamp(0.5, 2.5);
        let raw_white = f64::from(rng.next_bipolar()) * sr_noise_scale;
        let tilt_rc = 1.0 / (std::f64::consts::TAU * DSM_JET_TILT_HZ);
        let tilt_alpha = (dt64 / (tilt_rc + dt64)).clamp(0.0, 1.0);
        self.noise_tilt_lpf += (raw_white - self.noise_tilt_lpf) * tilt_alpha;
        let [noise_b1, noise_b2, noise_b3_raw] =
            self.noise_split.process_upper_three(self.noise_tilt_lpf);
        let noise_b3 = self.noise_ul_lpf.process(noise_b3_raw);

        // Physiological bounded post-GCI Hilbert envelope: mean 1.00 at gate = 0.50,
        // open-dome trough 0.55, post-GCI constriction jet burst peak 1.45–1.85.
        let voice_fade = if params.voicing.is_finite() {
            ((params.voicing.clamp(0.0, 1.0) - 0.005).max(0.0) / 0.025).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gate = if params.closure_gate.is_finite() {
            params.closure_gate.clamp(0.0, 1.55)
        } else {
            0.5
        };
        let hilbert_env = (0.55 + 0.90 * f64::from(gate)).clamp(0.45, 1.95);

        let (det_upper_weighted, stoch_sum) = self.blend_upper_bands(
            [det_b1, det_b2, det_b3],
            [noise_b1, noise_b2, noise_b3],
            hilbert_env,
            dt64,
        );
        let det_bandlimited = self.det_b2_stop_lpf.process(det_b0 + det_upper_weighted);
        let det_dispersed =
            self.process_phase_dispersion(det_bandlimited, sr_hz, dt64, rng);
        let stochastic_hi = stoch_sum * f64::from(voice_fade);

        let voiced_dsm = (det_dispersed + stochastic_hi) as f32;
        (voiced_dsm, stochastic_hi as f32, self.smoothed_fm_hz)
    }
}

/// Coupled asymmetric Story–Titze (1995) 3-mass body–cover vocal-fold oscillator (left and
/// right lower cover, upper cover, and vocalis body masses) with ventricular false-fold
/// resonator, dynamic mucosal fatigue state, and calibrated Klatt flow-derivative output.
#[derive(Debug, Clone)]
pub struct TwoMassGlottis {
    /// Left vocal-fold lower cover, upper cover, and vocalis body state.
    left: FoldSide,
    /// Right vocal-fold lower cover, upper cover, and vocalis body state
    /// (detuned by `anatomy.asymmetry`).
    right: FoldSide,
    /// Ventricular (false-fold) secondary resonator displacement (cm).
    vent_x: f32,
    /// Ventricular (false-fold) secondary resonator velocity (cm/s).
    vent_v: f32,
    /// One-pole low-pass state (~1.35 kHz) for ventricular collision rasp.
    vent_rasp_lpf: f32,
    /// One-pole high-pass state (~260 Hz) removing sub-bass rumble from ventricular rasp.
    vent_rasp_hpf: f32,
    /// First-stage aspiration low-pass filter state (`-6 dB/oct`).
    asp_lpf: f32,
    /// Second-stage aspiration low-pass filter state (`-12 dB/oct` combined).
    asp_lpf2: f32,
    /// Dynamic vocal-fold mucosal fatigue level (`0.0` = fresh, `1.0` = heavily fatigued).
    fatigue_level: f32,
    /// Pink noise filter for biological tension jitter.
    jitter_noise: PinkNoise,
    /// Pink noise filter for subglottal pressure shimmer.
    shimmer_noise: PinkNoise,
    /// Low-frequency vocal-fry modulation phase.
    fry_phase: f32,
    /// Estimated vocal-tract first formant `F1` (Hz) for Titze (2008) source–filter coupling.
    tract_f1_hz: f32,
    /// Epilaryngeal acoustic inertance multiplier (`1.0` = neutral baseline).
    epilarynx_inertance: f32,
    /// Backward-traveling subglottal tracheal acoustic pressure in Pascals (`-600..=600`).
    subglottal_bwd_pa: f32,
    /// Inertance-skewed glottal volume velocity state (cm³/s) solving `I_e dU/dt + R_g U = ΔP`.
    inertive_flow: f32,
    /// Subharmonic `F0/2` phase accumulator active during `F0`–`F1` register crossing.
    register_phase: f32,
    /// Pitch-cycle phase tracker updating register-break bifurcation state once per period.
    cycle_phase_est: f32,
    /// Deterministic logistic-map bifurcation state active near `F0 ≈ F1`.
    register_chaos_state: f32,
    /// Cached per-cycle register-break perturbation in `[-1.0, 1.0]`.
    register_bif: f32,
    /// Previous glottal volume velocity (cm³/s) for sample-rate-invariant flow derivative.
    prev_flow_cm3_s: f32,
    /// Whether `prev_flow_cm3_s` has been seeded (prevents startup impulse click on sample 0).
    has_prev_flow: bool,
    /// Gentle 1-pole (~5.5 kHz) anti-aliasing low-pass filter state on `dU_g/dt`.
    deriv_aa_lpf: f32,
    /// Gentle 1-pole (25 Hz) DC-blocker low-pass state on `flow_derivative`.
    deriv_dc_state: f32,
    /// Smooth 1-pole (~1.8 kHz) intra-cycle open-phase envelope in `[0.0, 1.0]`.
    smooth_open_phase: f32,
    /// Fine-grained Klatt & Klatt (1990) glottal voice-quality controls.
    voice_quality: GlottalVoiceQuality,
    /// Drugman DSM / Stylianou HNM band-wise stochastic excitation & phase-dispersion stage.
    dsm: DsmExcitationStage,
    /// Subtle Strouhal vortex-shedding dipole jet micro-turbulence resonator (`St ≈ 0.20`).
    strouhal: StrouhalVortexJet,
    /// One-pole Klatt spectral-tilt low-pass filter state.
    tilt_lpf: f32,
    /// Persistent biomechanical cricothyroid spring-stiffness trim (`0.32..=2.10`) steering
    /// physical self-oscillation onto `target_f0_hz` (initialized `0.74` near empirical modal).
    q_pitch_trim: f32,
    /// Leaky mean lower vocal-fold cover displacement (cm) for AC opening-crossing tracking.
    servo_x1_mean: f32,
    /// Leaky mean absolute AC lower cover displacement (cm) setting adaptive hysteresis bands.
    servo_x1_amp: f32,
    /// Previous sample's AC lower vocal-fold cover displacement for fractional crossing timing.
    servo_prev_x1_ac: f32,
    /// Hysteresis arming flag set on the closing trough prior to the next upward opening crossing.
    servo_armed: bool,
    /// Whether a prior valid upward opening crossing exists in the current voiced segment.
    servo_has_prev_cross: bool,
    /// Elapsed time (s) since the previous upward opening crossing.
    servo_elapsed_s: f32,
    /// First-stage rise-delay state shaping the physical post-GCI constriction jet envelope.
    post_gci_rise: f32,
    /// Second-stage decay state providing the smooth post-GCI turbulence gate.
    post_gci_env: f32,
    /// Leaky mean of `post_gci_env` normalizing the post-GCI gate to mean `0.50`.
    post_gci_mean: f32,
    /// Most recent pitch-synchronous intra-cycle glottal state.
    last_cycle: GlottalCycleState,
}

/// Instantaneous control inputs to the vocal-fold solver.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlottalControl {
    /// Desired fundamental frequency in Hz from the prosody engine.
    pub target_f0_hz: f32,
    /// Subglottal lung pressure in Pascals (converted internally to dyn/cm²).
    pub lung_pressure_pa: f32,
    /// Adduction / voicing target (`0.0` = abducted/voiceless, `1.0` = modal voicing).
    pub voicing: f32,
    /// Proximity to phrase end (`0.0`..`1.0`), enabling phrase-final vocal fry.
    pub phrase_end_factor: f32,
    /// Backward-traveling supraglottal acoustic pressure (in Pascals) driving two-way nonlinear
    /// source–tract coupling (inertive skewing & register interaction).
    pub supraglottal_pressure_pa: f32,
}

/// Instantaneous output of the glottal source at a single audio sample.
#[derive(Debug, Clone, Copy)]
pub struct GlottalOutput {
    /// Normalized acoustic excitation pressure injected into the pharynx.
    pub excitation: f32,
    /// Estimated glottal volume velocity in cm³/s (drives downstream turbulence).
    pub volume_velocity_cm3_s: f32,
    /// Instantaneous minimum glottal area in cm².
    pub glottal_area_cm2: f32,
}

impl Default for TwoMassGlottis {
    fn default() -> Self {
        Self::new()
    }
}

impl TwoMassGlottis {
    /// Creates a new vocal-fold solver initialized near rest with a tiny symmetric perturbation
    /// to initiate self-oscillation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            left: FoldSide::new(),
            right: FoldSide::new(),
            vent_x: 0.0,
            vent_v: 0.0,
            vent_rasp_lpf: 0.0,
            vent_rasp_hpf: 0.0,
            asp_lpf: 0.0,
            asp_lpf2: 0.0,
            fatigue_level: 0.0,
            jitter_noise: PinkNoise::new(),
            shimmer_noise: PinkNoise::new(),
            fry_phase: 0.0,
            tract_f1_hz: DEFAULT_TRACT_F1_HZ,
            epilarynx_inertance: 1.0,
            subglottal_bwd_pa: 0.0,
            inertive_flow: 0.0,
            register_phase: 0.0,
            cycle_phase_est: 0.0,
            register_chaos_state: 0.43,
            register_bif: 0.0,
            prev_flow_cm3_s: 0.0,
            has_prev_flow: false,
            deriv_aa_lpf: 0.0,
            deriv_dc_state: 0.0,
            smooth_open_phase: 0.0,
            voice_quality: GlottalVoiceQuality {
                oq_override: None,
                sq_override: None,
                tilt_db: 0.0,
                glottalization: 0.0,
            },
            dsm: DsmExcitationStage::new(),
            strouhal: StrouhalVortexJet::new(),
            tilt_lpf: 0.0,
            q_pitch_trim: 0.74,
            servo_x1_mean: 0.002,
            servo_x1_amp: 0.004,
            servo_prev_x1_ac: 0.0,
            servo_armed: true,
            servo_has_prev_cross: false,
            servo_elapsed_s: 0.0,
            post_gci_rise: 0.0,
            post_gci_env: 0.0,
            post_gci_mean: 0.0,
            last_cycle: GlottalCycleState {
                flow_derivative: 0.0,
                open_phase_norm: 0.0,
                glottal_area_norm: 0.0,
                aspiration_mod: 0.0,
                stochastic_glottal: 0.0,
                max_voiced_freq_hz: DEFAULT_MAX_VOICED_FREQ_HZ,
            },
        }
    }

    /// Sets fine-grained Klatt & Klatt (1990) glottal voice-quality controls (`OQ`/`SQ`
    /// overrides, independent spectral tilt in dB at 3 kHz, and creaky-voice glottalization).
    pub fn set_voice_quality(&mut self, quality: GlottalVoiceQuality) {
        self.voice_quality = quality.sanitized();
    }

    /// Returns the currently configured [`GlottalVoiceQuality`] controls.
    #[must_use]
    pub const fn voice_quality(&self) -> GlottalVoiceQuality {
        self.voice_quality
    }

    /// Returns the most recent pitch-synchronous intra-cycle [`GlottalCycleState`].
    #[must_use]
    pub const fn last_cycle_state(&self) -> GlottalCycleState {
        self.last_cycle
    }

    /// Returns the most recent normalized voiced glottal flow derivative `dU_g/dt` (plus
    /// pitch-synchronous voiced aspiration and ventricular rasp), suitable for driving a
    /// Klatt cascade–parallel formant vocal tract with zero DC offset.
    #[must_use]
    pub const fn last_flow_derivative(&self) -> f32 {
        self.last_cycle.flow_derivative
    }

    /// Sets the estimated vocal-tract first formant frequency `F1` in Hz (`180.0..=1400.0`)
    /// driving Titze (2008) nonlinear source–filter reactance and `F0`–`F1` register interaction.
    pub fn set_tract_f1_hz(&mut self, f1_hz: f32) {
        self.tract_f1_hz = if f1_hz.is_finite() {
            f1_hz.clamp(180.0, 1_400.0)
        } else {
            DEFAULT_TRACT_F1_HZ
        };
    }

    /// Returns the currently configured vocal-tract first formant estimate `F1` in Hz.
    #[must_use]
    pub const fn tract_f1_hz(&self) -> f32 {
        self.tract_f1_hz
    }

    /// Sets the epilarynx acoustic inertance multiplier (`0.1..=4.0`, default `1.0`).
    ///
    /// Combined internally with `anatomy.epilarynx_twang` and `anatomy.gas_density_g_cm3`
    /// to govern inertive pulse skewing and aerodynamic energy transfer when `F0 < F1`.
    pub fn set_epilarynx_inertance(&mut self, inertance_scale: f32) {
        self.epilarynx_inertance = if inertance_scale.is_finite() {
            inertance_scale.clamp(0.1, 4.0)
        } else {
            1.0
        };
    }

    /// Returns the currently configured epilarynx acoustic inertance multiplier.
    #[must_use]
    pub const fn epilarynx_inertance(&self) -> f32 {
        self.epilarynx_inertance
    }

    /// Sets the backward-traveling subglottal tracheal acoustic pressure in Pascals
    /// (`-600.0..=600.0`, default `0.0`) for bidirectional subglottal–supraglottal impedance.
    pub fn set_subglottal_bwd_pa(&mut self, pressure_pa: f32) {
        self.subglottal_bwd_pa = if pressure_pa.is_finite() {
            pressure_pa.clamp(-600.0, 600.0)
        } else {
            0.0
        };
    }

    /// Returns the currently configured backward-traveling subglottal acoustic pressure in Pascals.
    #[must_use]
    pub const fn subglottal_bwd_pa(&self) -> f32 {
        self.subglottal_bwd_pa
    }

    /// Returns the accumulated dynamic vocal-fold fatigue level in `[0.0, 1.0]`.
    #[must_use]
    pub const fn fatigue_level(&self) -> f32 {
        self.fatigue_level
    }

    /// Updates the dynamic mucosal fatigue accumulator based on loud phonation stress vs. rest.
    fn update_fatigue(
        &mut self,
        lung_pressure_pa: f32,
        voicing: f32,
        habits: &SpeakingHabits,
        dt: f32,
    ) {
        let fatigue_rate = habits.fatigue_rate.clamp(0.0, 1.0);
        let effort = habits.vocal_effort.clamp(0.0, 1.0);
        let loud_drive = ((lung_pressure_pa - 600.0).max(0.0) / 800.0).clamp(0.0, 2.0)
            * voicing
            * (0.5 + 0.8 * effort);

        if fatigue_rate > 0.0 && loud_drive > 0.05 {
            let growth = 0.10 * fatigue_rate * loud_drive * (1.0 - self.fatigue_level) * dt;
            self.fatigue_level = (self.fatigue_level + growth).clamp(0.0, 1.0);
        } else if loud_drive <= 0.05 {
            self.fatigue_level = (self.fatigue_level - 0.015 * dt).max(0.0);
        }
    }

    /// Advances the coupled ventricular (false-fold) collision resonator by one sub-step.
    #[allow(clippy::too_many_arguments)]
    fn step_ventricular(
        &mut self,
        vent_engage: f32,
        vent_a0: f32,
        vent_m: f32,
        vent_k: f32,
        flow: f32,
        delta_p: f32,
        p_sub: f32,
        rho: f32,
        fold_len: f32,
        sub_dt: f32,
    ) -> f32 {
        let vent_a = vent_a0 + 2.0 * fold_len * self.vent_x;
        if vent_engage <= 1e-4 {
            let relax = (-sub_dt * 120.0).exp();
            self.vent_x *= relax;
            self.vent_v *= relax;
            return vent_a0;
        }

        let p_vent = if vent_a > 0.008 {
            let v_jet = flow / vent_a.max(0.02);
            (0.28 * delta_p - 0.5 * rho * v_jet * v_jet).clamp(-0.5 * p_sub, 0.5 * p_sub)
        } else {
            0.45 * delta_p
        };
        let force_v = p_vent * fold_len * 0.22 * vent_engage;

        let (col_v, damp_v) = if vent_a <= 0.0 {
            let pen = -vent_a / (2.0 * fold_len);
            (2.5 * vent_k * pen, 1.05 * (vent_m * vent_k).sqrt())
        } else {
            (0.0, 0.28 * (vent_m * vent_k).sqrt())
        };

        let acc_v = (force_v - damp_v * self.vent_v - vent_k * self.vent_x + col_v) / vent_m;
        self.vent_v = (self.vent_v + acc_v * sub_dt).clamp(-150.0, 150.0);
        self.vent_x = (self.vent_x + self.vent_v * sub_dt).clamp(-0.20, 0.25);
        vent_a0 + 2.0 * fold_len * self.vent_x
    }

    /// Computes bandpass-shaped ventricular false-fold collision rasp noise.
    fn compute_ventricular_rasp(
        &mut self,
        vent_engage: f32,
        vent_a: f32,
        vent_a0: f32,
        flow_norm: f32,
        rng: &mut Rng,
        dt: f32,
    ) -> f32 {
        if vent_engage <= 1e-4 {
            let decay = (-dt * 180.0).exp();
            self.vent_rasp_lpf *= decay;
            self.vent_rasp_hpf *= decay;
            return 0.0;
        }

        let squeeze = 1.0 - (vent_a / vent_a0.max(1e-3)).clamp(0.0, 1.0);
        let impact = if vent_a <= 0.0 { 0.85 } else { 0.0 };
        let sr_noise_scale = if dt > 1e-7 {
            ((1.0 / dt) / 44_100.0).sqrt().clamp(0.5, 2.5)
        } else {
            1.0
        };
        let raw_rasp = rng.next_bipolar()
            * sr_noise_scale
            * vent_engage
            * (0.30 + 0.70 * squeeze + impact)
            * flow_norm
            * 0.42;

        let lpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 1350.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let hpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 260.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };

        self.vent_rasp_lpf += (raw_rasp - self.vent_rasp_lpf) * lpf_alpha;
        self.vent_rasp_hpf += (self.vent_rasp_lpf - self.vent_rasp_hpf) * hpf_alpha;
        self.vent_rasp_lpf - self.vent_rasp_hpf
    }

    /// Closed-loop biomechanical cricothyroid pitch-servo trim: measures instantaneous self-
    /// oscillation period from hysteresis-guarded upward opening crossings of lower vocal-fold
    /// displacement and gently steers `q_pitch_trim` (`~45 ms` time constant) using `f0 ∝ √(k/m)`.
    fn update_pitch_servo(
        &mut self,
        target_f0_hz: f32,
        voicing: f32,
        freeze_servo: bool,
        dt: f32,
    ) {
        if dt <= 1e-7 {
            return;
        }
        let target_f0 = if target_f0_hz.is_finite() {
            target_f0_hz.clamp(45.0, 750.0)
        } else {
            120.0
        };
        let x1_mean = f32::midpoint(self.left.x1, self.right.x1);
        let track_alpha = (dt / (0.030 + dt)).clamp(0.0, 1.0);
        self.servo_x1_mean += (x1_mean - self.servo_x1_mean) * track_alpha;
        let x1_ac = x1_mean - self.servo_x1_mean;
        self.servo_x1_amp += (x1_ac.abs() - self.servo_x1_amp) * track_alpha;

        if voicing <= 0.25 {
            self.servo_has_prev_cross = false;
            self.servo_elapsed_s = 0.0;
            self.servo_armed = true;
            self.servo_prev_x1_ac = x1_ac;
            return;
        }

        self.servo_elapsed_s += dt;
        let amp_ref = self.servo_x1_amp.max(0.001_5);
        let arm_thresh = -0.15 * amp_ref;
        let trig_thresh = 0.20 * amp_ref;
        let refractory_s = 0.40 / target_f0.max(50.0);
        let max_period_s = 2.40 / target_f0.max(50.0);

        if x1_ac < arm_thresh {
            self.servo_armed = true;
        } else if self.servo_armed
            && self.servo_prev_x1_ac < trig_thresh
            && x1_ac >= trig_thresh
            && (!self.servo_has_prev_cross || self.servo_elapsed_s >= refractory_s)
        {
            let denom = (x1_ac - self.servo_prev_x1_ac).max(1e-7);
            let frac = ((trig_thresh - self.servo_prev_x1_ac) / denom).clamp(0.0, 1.0);
            let cross_offset = (1.0 - frac) * dt;
            let measured_period_s = self.servo_elapsed_s - cross_offset;

            if self.servo_has_prev_cross
                && !freeze_servo
                && (1e-4..=max_period_s).contains(&measured_period_s)
            {
                let measured_f0 = 1.0 / measured_period_s;
                if (0.45 * target_f0..=2.20 * target_f0).contains(&measured_f0) {
                    let ratio = (target_f0 / measured_f0).powi(2).clamp(0.45, 2.20);
                    let desired_trim = (self.q_pitch_trim * ratio).clamp(0.32, 2.10);
                    let servo_alpha =
                        (measured_period_s / (0.045 + measured_period_s)).clamp(0.04, 0.45);
                    self.q_pitch_trim += (desired_trim - self.q_pitch_trim) * servo_alpha;
                }
            }

            self.servo_has_prev_cross = true;
            self.servo_elapsed_s = cross_offset;
            self.servo_armed = false;
        } else if self.servo_elapsed_s > max_period_s {
            self.servo_has_prev_cross = false;
            self.servo_elapsed_s = 0.0;
        }

        self.servo_prev_x1_ac = x1_ac;
    }

    /// Computes a smooth, pitch-rate-adaptive post-GCI return-phase constriction jet envelope
    /// peaking `~0.055 * T0` after glottal closure with normalized mean `0.50` across `[0.0, 1.45]`.
    fn compute_post_gci_closure_gate(
        &mut self,
        det_dc_free: f32,
        target_f0_hz: f32,
        dt: f32,
    ) -> f32 {
        let f0_ref = if target_f0_hz.is_finite() {
            target_f0_hz.clamp(45.0, 750.0)
        } else {
            120.0
        };
        let drive = (-det_dc_free).clamp(0.0, 1.5);
        let tau_rise = (0.045 / f0_ref).clamp(0.000_18, 0.000_90);
        let tau_decay = (0.110 / f0_ref).clamp(0.000_45, 0.002_20);
        let rise_alpha = if dt > 0.0 {
            (dt / (tau_rise + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let decay_alpha = if dt > 0.0 {
            (dt / (tau_decay + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.post_gci_rise += (drive - self.post_gci_rise) * rise_alpha;
        self.post_gci_env += (self.post_gci_rise - self.post_gci_env) * decay_alpha;

        let mean_alpha = if dt > 0.0 {
            (dt / (0.040 + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.post_gci_mean += (self.post_gci_env - self.post_gci_mean) * mean_alpha;
        if self.post_gci_mean > 1e-4 {
            (0.50 * (self.post_gci_env / self.post_gci_mean)).clamp(0.0, 1.45)
        } else {
            0.50
        }
    }

    /// Advances the coupled asymmetric vocal-fold physics by one sample (`dt = 1 / sample_rate`).
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        control: GlottalControl,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        rng: &mut Rng,
        dt: f32,
    ) -> GlottalOutput {
        let dt = dt.max(0.0);
        let GlottalControl {
            target_f0_hz,
            lung_pressure_pa,
            voicing,
            phrase_end_factor,
            supraglottal_pressure_pa,
        } = control;
        let voicing_clamped = voicing.clamp(0.0, 1.0);

        // Biological 1/f micro-jitter (tension) and shimmer (lung pressure).
        let jitter = 1.0 + self.jitter_noise.next_sample(rng) * habits.jitter_amount;
        let shimmer = 1.0 + self.shimmer_noise.next_sample(rng) * habits.shimmer_amount;

        // Phrase-final vocal fry introduces gentle sub-harmonic tension modulation when pressure drops.
        let fry_strength = if self.voice_quality.glottalization > 0.0 {
            (habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0))
                .max(self.voice_quality.glottalization)
        } else {
            habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0)
        };
        self.fry_phase = (self.fry_phase + (target_f0_hz.max(0.0) * 0.5) * dt).fract();
        let fry_mod = if fry_strength > 0.01 {
            1.0 - fry_strength * 0.35 * (self.fry_phase * TAU).sin().max(0.0)
        } else {
            1.0
        };

        // Dynamic vocal-fold fatigue accumulation (loud phonation) & gradual silence recovery.
        self.update_fatigue(lung_pressure_pa, voicing_clamped, habits, dt);

        // Presbyphonic age-related vocal-fold bowing (> 55 years): spindle chink & tissue damping.
        let elder_bow = ((anatomy.age_years - 55.0).max(0.0) / 40.0).clamp(0.0, 1.0);
        let bow_chink = elder_bow * 0.012;
        let fatigue_chink = self.fatigue_level * 0.016;

        let rho = if anatomy.gas_density_g_cm3.is_finite() {
            anatomy
                .gas_density_g_cm3
                .clamp(MIN_GAS_DENSITY, MAX_GAS_DENSITY)
        } else {
            RHO_AIR
        };

        // Titze (2008) nonlinear source–filter coupling: epilaryngeal acoustic inertance
        // `I_e ∝ ρ (1 + 1.8 * twang)`, supraglottal reactance sign flip across `F0 ≈ F1`,
        // register-break bifurcation, and above-F1 compliant head-register thinning.
        let base_f0 = (target_f0_hz * jitter * fry_mod).clamp(45.0, 750.0);
        let twang = anatomy.epilarynx_twang.clamp(0.0, 1.0);
        let rho_rel = (rho / RHO_AIR).clamp(0.15, 5.5);
        let inertance = (self.epilarynx_inertance * rho_rel * (1.0 + 1.8 * twang)).clamp(0.05, 8.0);
        let ratio_f1 = base_f0 / self.tract_f1_hz.max(180.0);
        let reactance = supraglottal_reactance(ratio_f1);
        let reg_break = register_break_intensity(
            base_f0,
            self.tract_f1_hz,
            twang,
            habits.vocal_effort,
        );
        let above_f1 = ((ratio_f1 - 1.05) / 0.25).clamp(0.0, 1.0);

        if reg_break > 1e-4 {
            self.register_phase = (self.register_phase + (base_f0 * 0.5) * dt).fract();
            self.cycle_phase_est += base_f0 * dt;
            if self.cycle_phase_est >= 1.0 {
                self.cycle_phase_est -= self.cycle_phase_est.floor();
                let bif_r = (3.55 + 0.38 * reg_break).clamp(3.55, 3.95);
                self.register_chaos_state =
                    (bif_r * self.register_chaos_state * (1.0 - self.register_chaos_state))
                        .clamp(0.02, 0.98);
                self.register_bif = ((self.register_chaos_state - 0.58) * 2.0).clamp(-1.0, 1.0);
            }
        } else {
            self.register_bif = 0.0;
        }

        let reg_f0_mod = if reg_break > 1e-4 {
            1.0 + reg_break
                * (0.075 * (self.register_phase * TAU).sin() + 0.065 * self.register_bif)
        } else {
            1.0
        };
        let visc_scale = (1.0 + self.fatigue_level * 0.55)
            * (1.0 + elder_bow * 0.18)
            * (1.0 + 0.42 * above_f1);

        // Effective pitch-scaling factor Q relative to a 120 Hz reference body–cover model.
        let effective_f0 = (base_f0 * reg_f0_mod).clamp(45.0, 750.0);
        let fold_stiff = if anatomy.fold_stiffness_scale.is_finite() {
            anatomy.fold_stiffness_scale.clamp(0.35, 3.0)
        } else {
            1.0
        };
        let fold_mass = if anatomy.fold_mass_scale.is_finite() {
            anatomy.fold_mass_scale.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let q = (effective_f0 / 120.0) * fold_stiff;

        // Canonical Ishizaka–Flanagan + Story–Titze (1995) body–cover parameters (CGS: cm, g, s, dyn/cm²).
        // 1 Pa = 10 dyn/cm².
        let p_sub_base = (lung_pressure_pa.max(0.0) * 10.0 * shimmer).max(0.0);
        let p_sub_bwd = self.subglottal_bwd_pa.clamp(-600.0, 600.0) * 10.0;
        let p_sub = if p_sub_base > 1.0 {
            (p_sub_base + 0.55 * p_sub_bwd).max(0.0)
        } else {
            0.0
        };
        let p_supra_pa = if supraglottal_pressure_pa.is_finite() {
            supraglottal_pressure_pa.clamp(-2_000.0, 2_000.0)
        } else {
            0.0
        };
        let p_supra = p_supra_pa * 10.0;
        let delta_p = if p_sub_base > 1.0 {
            (p_sub - p_supra).clamp(0.0, p_sub_base * 2.4 + 5_000.0)
        } else {
            0.0
        };
        let p_supra_eff = p_supra.clamp(-(0.6 * p_sub + 1_000.0), 0.6 * p_sub + 1_000.0);
        let sub_inert_mod =
            (1.0 - 0.14 * (p_sub_bwd / p_sub_base.max(4_000.0)).clamp(-0.6, 0.6)).clamp(0.75, 1.25);

        let fold_len = 1.4_f32; // cm
        let d1 = 0.25_f32; // lower thickness (cm)
        let d2 = 0.05_f32; // upper thickness (cm)

        // Laver (1980) phonation tension continuum (`-1.0` = slack/breathy, `+1.0` = pressed/tense).
        let tension = if habits.phonation_tension.is_finite() {
            habits.phonation_tension.clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let mass_lower = (0.125 * fold_mass) / q.max(0.35);
        let mass_upper = (0.025 * fold_mass) / q.max(0.35);
        // Story & Titze (1995) vocalis muscle body inertia (~2.4x combined mucosal cover mass)
        // backed by a stiff thyroarytenoid body spring (~16x cover stiffness) so series
        // cover+body stiffness matches canonical Ishizaka–Flanagan modal stiffness (`k_eq ≈ k1`)
        // while sustaining a true vertical mucosal traveling wave and Steinecke–Herzel dynamics.
        let mass_body = 2.4 * (mass_lower + mass_upper);
        let stiff_trim = self.q_pitch_trim.clamp(0.32, 2.10);
        let stiff_lower = 80_000.0 * q * stiff_trim;
        let stiff_upper = 8_000.0 * q * stiff_trim;
        let stiff_lower_body = 1.066 * stiff_lower;
        let stiff_upper_body = 1.06 * stiff_upper;
        let stiff_couple = 25_000.0 * q * stiff_trim * (1.0 + 0.14 * tension);
        let stiff_body = 16.0 * stiff_lower * (1.0 + 0.18 * tension);

        // Left/right vocal-fold asymmetry (Steinecke–Herzel): right fold detunes in mass and
        // stiffness by `q_asym = (1 - 1.10 * asym)` so moderate asymmetry produces subtle phase
        // lag and strong asymmetry (`>= 0.35`, `Q <= 0.62`) crosses the physical period-doubling
        // and biphonation bifurcation boundary. When `asymmetry == 0.0` and `reg_break == 0.0`,
        // both folds stay strictly symmetric.
        let asym = anatomy.asymmetry.clamp(0.0, 0.5);
        let q_asym = ((1.0 - asym * 1.10) * (1.0 - 0.14 * reg_break)).clamp(0.42, 1.0);
        let left_params = FoldParams {
            m1: mass_lower,
            m2: mass_upper,
            m_b: mass_body,
            k1b: stiff_lower_body,
            k2b: stiff_upper_body,
            kc: stiff_couple,
            kb: stiff_body,
        };
        let right_params = FoldParams {
            m1: mass_lower / q_asym,
            m2: mass_upper / q_asym,
            m_b: mass_body / q_asym,
            k1b: stiff_lower_body * q_asym,
            k2b: stiff_upper_body * q_asym,
            kc: stiff_couple * q_asym,
            kb: stiff_body * q_asym,
        };

        // Abduction widens the resting glottal opening when voicing approaches 0.
        // Resting glottis is slightly convergent (a01 > a02) to sustain the mucosal wave.
        // Laver (1980) phonation tension models true medial compression: slack phonation widens
        // resting chink (`+0.045 cm²`), while pressed phonation compresses folds tightly into
        // slight prephonatory contact (down to `-0.014 cm²`), lengthening the closed phase.
        let abduction_area = (1.0 - voicing_clamped) * 0.28;
        let tension_chink = if tension < 0.0 {
            (-tension) * 0.045 * voicing_clamped
        } else {
            -tension * 0.024 * voicing_clamped
        };
        let base_a02 =
            (anatomy.glottal_rest_area_cm2 + abduction_area + bow_chink + fatigue_chink + tension_chink)
                .max(-0.014);
        let a02 = if let Some(oq) = self.voice_quality.oq_override {
            (base_a02 + (oq - 0.56) * 0.05 * voicing_clamped).max(-0.014)
        } else {
            base_a02
        };
        let a01 = a02 + (0.018 + 0.006 * tension.max(0.0)) * voicing_clamped;

        // Coupled ventricular (false-fold) engagement when gravel > 0.15 or vocal_effort > 0.70.
        let gravel_eng = ((habits.gravel - 0.15).max(0.0) / 0.85).clamp(0.0, 1.0);
        let effort_eng = ((habits.vocal_effort - 0.70).max(0.0) / 0.30).clamp(0.0, 1.0);
        let vent_engage = gravel_eng.max(effort_eng) * voicing_clamped;
        let vent_a0 = (0.36 - 0.27 * vent_engage).max(0.04);
        let vent_m = (0.32 * fold_mass) / q.max(0.35);
        let vent_k = 0.25 * stiff_lower;

        // Inertive aerodynamic energy-transfer gain below F1 vs. compliant thinning above F1.
        let inert_pos = (inertance * reactance.max(0.0)).clamp(0.0, 6.0);
        let energy_transfer = if reactance > 0.0 {
            (0.95 + 0.065 * inert_pos).clamp(0.92, 1.32)
        } else {
            (1.0 - 0.22 * above_f1).clamp(0.75, 1.0)
        };
        let col_scale = (1.0 - 0.42 * above_f1).clamp(0.55, 1.0);

        // Sub-step twice for rock-solid ODE stability at 44.1 / 48 kHz.
        let sub_dt = dt * 0.5;
        let mut a_min = 0.0_f32;
        let mut flow = 0.0_f32;
        let mut vent_a = vent_a0 + 2.0 * fold_len * self.vent_x;

        for _ in 0..2 {
            // Total glottal area from left + right fold displacements; matches `a0 + 2*L*x` when symmetric.
            let a1 = a01 + fold_len * (self.left.x1 + self.right.x1);
            let a2 = a02 + fold_len * (self.left.x2 + self.right.x2);
            a_min = a1.min(a2).max(0.0);

            // Series orifice impedance combining true glottis with ventricular false-fold gap.
            let a_eff = if vent_engage > 1e-4 {
                let v_open = vent_a.max(0.015);
                let v_ratio = (a_min / v_open) * vent_engage;
                a_min / (1.0 + 0.85 * v_ratio * v_ratio).sqrt()
            } else {
                a_min
            };

            // Bernoulli + viscous resistance flow estimate using transglottal pressure & actual gas density.
            let flow_raw = if a_eff > 1e-5 && delta_p > 1.0 {
                a_eff * (2.0 * delta_p / (1.37 * rho)).sqrt()
            } else {
                0.0
            };

            // Titze (2008) / Rothenberg (1981) nonlinear epilarynx acoustic inertance `τ_L = I_e / R_g`:
            // When `F0 < F1` (inertive reactance), wide-open glottal resistance is low so `τ_L ∝ I_e * a_eff²`
            // delays initial flow rise and sustains flow momentum until rapid pinch-off (`a_eff -> 0`,
            // `τ_L -> 0`), producing authentic rightward skewing and heightened negative `dU/dt`.
            // Above `F1` (compliant reactance), inertive skewing vanishes and smooths toward head-register thinning.
            if inert_pos > 1e-4 && a_eff > 1e-5 && voicing_clamped > 0.05 {
                let open_weight = ((a_eff * a_eff) / (a_eff * a_eff + 0.0012)).clamp(0.0, 1.0);
                let tau_l = if flow_raw >= self.inertive_flow {
                    // Modest opening lag shifts the flow peak rightward without starving peak amplitude.
                    (0.000_22 * inert_pos * open_weight * sub_inert_mod).clamp(0.0, 0.0012)
                } else {
                    // Momentum carryover while open, collapsing abruptly to τ → 0 at glottal closure!
                    (0.000_58 * inert_pos * open_weight * sub_inert_mod).clamp(0.0, 0.0024)
                };
                let alpha = if sub_dt > 0.0 {
                    (sub_dt / (tau_l + sub_dt)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                self.inertive_flow += (flow_raw - self.inertive_flow) * alpha;
                flow = self.inertive_flow;
            } else if above_f1 > 1e-4 && voicing_clamped > 0.05 {
                // Compliant supraglottal load above F1 softens edges (falsetto/head-register thinning).
                let tau_comp = 0.000_32 * above_f1;
                let alpha = if sub_dt > 0.0 {
                    (sub_dt / (tau_comp + sub_dt)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                self.inertive_flow += (flow_raw - self.inertive_flow) * alpha;
                flow = self.inertive_flow;
            } else {
                self.inertive_flow = flow_raw;
                flow = flow_raw;
            }

            // Two-way source–tract aerodynamic driving pressures on lower (m1) and upper (m2) masses:
            // High pressure when convergent (a1 > a2); jet separates toward supraglottal exit pressure
            // when divergent, enabling inertive tract loading to skew flow and sustain oscillation.
            let p1 = if a1 <= 1e-5 {
                p_sub
            } else if a1 > a2 {
                let bernoulli = 0.5 * rho * (flow_raw / a1) * (flow_raw / a1);
                ((p_sub - bernoulli) * energy_transfer).clamp(p_supra_eff.min(0.0), p_sub * 1.35)
            } else {
                (p_supra_eff * 0.35).clamp(-0.4 * p_sub, 0.4 * p_sub)
            };
            // Lateral supraglottal acoustic loading acts on the upper mass while the glottis is open.
            let p2 = if a2 > 1e-5 { p_supra_eff * 0.40 } else { 0.0 };

            let f1 = p1 * fold_len * d1;
            let f2 = p2 * fold_len * d2;

            // Midline collision when `x1_l + x1_r <= -a01 / fold_len` (i.e. `a1 <= 0.0`).
            let closed1 = a1 <= 0.0;
            let pen1 = if closed1 { -a1 / (2.0 * fold_len) } else { 0.0 };
            let closed2 = a2 <= 0.0;
            let pen2 = if closed2 { -a2 / (2.0 * fold_len) } else { 0.0 };

            let left_forces = FoldForces {
                f1,
                f2,
                col1: 3.0 * col_scale * stiff_lower * pen1,
                col2: 3.0 * col_scale * stiff_upper * pen2,
                closed1,
                closed2,
                visc_scale,
            };
            let right_forces = FoldForces {
                f1,
                f2,
                col1: 3.0 * col_scale * (stiff_lower * q_asym) * pen1,
                col2: 3.0 * col_scale * (stiff_upper * q_asym) * pen2,
                closed1,
                closed2,
                visc_scale,
            };
            self.left.step_ode(left_params, left_forces, sub_dt);
            self.right.step_ode(right_params, right_forces, sub_dt);

            vent_a = self.step_ventricular(
                vent_engage,
                vent_a0,
                vent_m,
                vent_k,
                flow,
                delta_p,
                p_sub,
                rho,
                fold_len,
                sub_dt,
            );
        }

        // Update closed-loop cricothyroid pitch-servo trim (holding steady during severe
        // asymmetric bifurcations, F0–F1 register cracks, or deep vocal fry).
        let freeze_servo = asym > 0.20 || reg_break > 0.15 || fry_strength > 0.20;
        self.update_pitch_servo(target_f0_hz, voicing_clamped, freeze_servo, dt);

        // Pitch-synchronous band-limited aspiration noise + ventricular false-fold collision rasp.
        let flow_norm = (flow / 500.0).clamp(0.0, 2.5);
        let slack_air = (-tension).max(0.0) * 0.075;
        let voiced_asp_gain =
            (habits.breathiness + self.fatigue_level * 0.08 + elder_bow * 0.05 + slack_air)
                .clamp(0.0, 0.75);
        let aspiration_gain = voiced_asp_gain + (1.0 - voicing_clamped) * 0.35;
        let sr_noise_scale = if dt > 1e-7 {
            ((1.0 / dt) / 44_100.0).sqrt().clamp(0.5, 2.5)
        } else {
            1.0
        };
        let raw_asp = rng.next_bipolar() * sr_noise_scale * aspiration_gain * flow_norm * 0.45;
        let asp_cutoff_hz = 3_200.0 + (1.0 - voicing_clamped) * 1_000.0;
        let asp_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * asp_cutoff_hz);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.asp_lpf += (raw_asp - self.asp_lpf) * asp_alpha;
        self.asp_lpf2 += (self.asp_lpf - self.asp_lpf2) * asp_alpha;
        let aspiration = self.asp_lpf2;
        let voiced_aspiration = if aspiration_gain > 1e-6 {
            aspiration * (voiced_asp_gain / aspiration_gain) * voicing_clamped
        } else {
            0.0
        };
        let vent_rasp = self.compute_ventricular_rasp(vent_engage, vent_a, vent_a0, flow_norm, rng, dt);

        // Sample-rate-invariant voiced glottal flow derivative `dU_g/dt` calibrated onto the same
        // `~[-1.2, +0.6]` scale as `LfGlottis::last_flow_derivative()`, gently anti-aliased
        // (~5.5 kHz 1-pole LPF) to tame mechanical collision edges, and DC-blocked (25 Hz 1-pole).
        let raw_du = if self.has_prev_flow && dt > 1e-6 {
            (flow - self.prev_flow_cm3_s) / (dt * DERIV_NORM_CM3_S2)
        } else {
            0.0
        };
        self.prev_flow_cm3_s = flow;
        self.has_prev_flow = true;

        let deriv_lpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * DERIV_AA_CUTOFF_HZ);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.deriv_aa_lpf += (raw_du - self.deriv_aa_lpf) * deriv_lpf_alpha;

        let raw_open_phase = (a_min / 0.14).clamp(0.0, 1.0) * voicing_clamped;
        let open_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * OPEN_PHASE_SMOOTH_HZ);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.smooth_open_phase =
            (self.smooth_open_phase + (raw_open_phase - self.smooth_open_phase) * open_alpha)
                .clamp(0.0, 1.0);
        let open_phase_norm = self.smooth_open_phase;
        let glottal_area_norm = (a_min / 0.25).clamp(0.0, 1.0);
        let aspiration_mod = (0.30 + 0.90 * open_phase_norm).clamp(0.25, 1.25);

        let det_raw_3mass = aerodynamic_soft_bound(self.deriv_aa_lpf * voicing_clamped);
        let deriv_dc_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * DERIV_DC_BLOCK_HZ);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.deriv_dc_state += (det_raw_3mass - self.deriv_dc_state) * deriv_dc_alpha;
        let det_dc_free = det_raw_3mass - self.deriv_dc_state;

        let eff_rd = (habits.glottal_rd + self.fatigue_level * 0.45 + elder_bow * 0.04)
            .clamp(0.3, 2.7);
        let closure_gate = self.compute_post_gci_closure_gate(det_dc_free, target_f0_hz, dt);
        let (voiced_dsm, stochastic_glottal, max_voiced_freq_hz) = self.dsm.process(
            det_dc_free,
            DsmParams {
                rd: eff_rd,
                breathiness: voiced_asp_gain,
                vocal_effort: habits.vocal_effort,
                phonation_tension: tension,
                epilarynx_twang: twang,
                age_years: anatomy.age_years,
                mucosal_ripple: anatomy.mucosal_ripple,
                glottal_skew_bias: anatomy.glottal_skew_bias,
                startup_breathy_env: 0.0,
                voicing: voicing_clamped,
                closure_gate,
            },
            rng,
            dt,
        );

        let strouhal_jet =
            self.strouhal
                .step(flow, a_min, rho, 0.020 * voicing_clamped, rng, dt);
        // Calibrate voiced derivative gain to match `LfGlottis`'s consonant-to-vowel loudness
        // balance and apply Fant (1995) `Rd`-coupled mucosal return-phase spectral tilt.
        let natural_tilt_db = (eff_rd * 7.2 - 2.2 * twang - 2.0 * tension).clamp(3.0, 13.5);
        let total_tilt_db = (natural_tilt_db + self.voice_quality.tilt_db).clamp(0.0, 32.0);
        let raw_flow_deriv = aerodynamic_soft_bound(
            voiced_dsm * 0.58 + voiced_aspiration * 0.72 + vent_rasp * 1.15 + strouhal_jet * 0.70,
        );
        let flow_derivative = if total_tilt_db > 0.05 {
            let tilt_a = klatt_tilt_pole(total_tilt_db, dt);
            self.tilt_lpf = (1.0 - tilt_a) * raw_flow_deriv + tilt_a * self.tilt_lpf;
            aerodynamic_soft_bound(self.tilt_lpf)
        } else {
            self.tilt_lpf = raw_flow_deriv;
            raw_flow_deriv
        };

        self.last_cycle = GlottalCycleState {
            flow_derivative,
            open_phase_norm,
            glottal_area_norm,
            aspiration_mod,
            stochastic_glottal,
            max_voiced_freq_hz,
        };

        // Inject normalized glottal volume velocity plus pitch-synchronous aspiration directly;
        // the vocal tract's lip-radiation filter supplies the single +6 dB/octave differentiation.
        let excitation = aerodynamic_soft_bound(
            flow_norm * 1.5 * voicing_clamped + aspiration + vent_rasp + strouhal_jet * 0.45,
        );

        GlottalOutput {
            excitation,
            volume_velocity_cm3_s: flow,
            glottal_area_cm2: a_min,
        }
    }
}

/// Mechanical state of one anterior-to-posterior strip in the 2D continuum vocal-fold ribbon.
#[derive(Debug, Clone, Copy)]
struct RibbonStrip {
    /// Lower mucosal-cover lateral displacement (cm).
    x1: f32,
    /// Upper mucosal-cover lateral displacement (cm).
    x2: f32,
    /// Lower mucosal-cover velocity (cm/s).
    v1: f32,
    /// Upper mucosal-cover velocity (cm/s).
    v2: f32,
}

/// Creates the gently arched resting displacement profile across the 12 continuum strips
/// (`0` = pinned anterior commissure, `11` = posterior arytenoid vocal process) to kickstart
/// convergent mucosal-wave self-oscillation.
#[must_use]
const fn initial_ribbon() -> [RibbonStrip; RIBBON_STRIPS] {
    [
        RibbonStrip { x1: 0.0012, x2: 0.0006, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0017, x2: 0.0008, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0021, x2: 0.0010, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0025, x2: 0.0012, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0028, x2: 0.0014, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0029, x2: 0.0014, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0029, x2: 0.0014, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0027, x2: 0.0013, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0024, x2: 0.0012, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0021, x2: 0.0010, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0018, x2: 0.0009, v1: 0.0, v2: 0.0 },
        RibbonStrip { x1: 0.0015, x2: 0.0007, v1: 0.0, v2: 0.0 },
    ]
}

/// Packed biomechanical & aerodynamic constants for one sub-step of [`ContinuumGlottis`].
#[derive(Debug, Clone, Copy)]
struct RibbonSubstepParams {
    fold_len: f32,
    dz: f32,
    d1: f32,
    d2: f32,
    m1_base: f32,
    m2_base: f32,
    k1_base: f32,
    k2_base: f32,
    kc_base: f32,
    k_long1: f32,
    k_long2: f32,
    c_long1: f32,
    c_long2: f32,
    k_pin_ant1: f32,
    k_pin_ant2: f32,
    k_pin_post1: f32,
    k_pin_post2: f32,
    a01_arr: [f32; RIBBON_STRIPS],
    a02_arr: [f32; RIBBON_STRIPS],
    stiff_w: [f32; RIBBON_STRIPS],
    mass_w: [f32; RIBBON_STRIPS],
    p_sub_eff: f32,
    p_supra_eff: f32,
    delta_p: f32,
    rho: f32,
    energy_transfer: f32,
    col_scale: f32,
    visc_scale: f32,
    inert_pos: f32,
    above_f1: f32,
    sub_inert_mod: f32,
    voicing_clamped: f32,
    vent_engage: f32,
    vent_a0: f32,
    vent_m: f32,
    vent_k: f32,
}

/// Self-oscillating 2D continuum vocal-fold ribbon solver (Titze & Hunter continuum cover model):
/// 12 anterior-to-posterior elastic strips (`i = 0` pinned anterior commissure to `i = 11`
/// posterior arytenoid adduction boundary) × 2 mucosal cover layers coupled longitudinally by
/// elastic shear springs (`k_long`), producing an authentic anterior-to-posterior zipper closure
/// wave, driven by bidirectional subglottal–supraglottal Bernoulli impedance and paired with a
/// physical Strouhal vortex-shedding dipole jet (`St ≈ 0.20`, `400–4800 Hz`) and closed-loop
/// cricothyroid pitch-servo trim (`q_pitch_trim`).
#[derive(Debug, Clone)]
pub struct ContinuumGlottis {
    /// 12-strip anterior-to-posterior × 2-layer vocal-fold mucosal cover ribbon.
    strips: [RibbonStrip; RIBBON_STRIPS],
    /// Normalized per-strip closure profile in `[0.0, 1.0]` (`1.0` = midline contact).
    strip_closure: [f32; RIBBON_STRIPS],
    /// Ventricular (false-fold) secondary resonator displacement (cm).
    vent_x: f32,
    /// Ventricular (false-fold) secondary resonator velocity (cm/s).
    vent_v: f32,
    /// One-pole low-pass state (~1.35 kHz) for ventricular collision rasp.
    vent_rasp_lpf: f32,
    /// One-pole high-pass state (~260 Hz) removing sub-bass rumble from ventricular rasp.
    vent_rasp_hpf: f32,
    /// First-stage aspiration low-pass filter state (`-6 dB/oct`).
    asp_lpf: f32,
    /// Second-stage aspiration low-pass filter state (`-12 dB/oct` combined).
    asp_lpf2: f32,
    /// Dynamic vocal-fold mucosal fatigue level (`0.0` = fresh, `1.0` = fatigued).
    fatigue_level: f32,
    /// Pink noise filter for biological tension jitter.
    jitter_noise: PinkNoise,
    /// Pink noise filter for subglottal pressure shimmer.
    shimmer_noise: PinkNoise,
    /// Low-frequency vocal-fry modulation phase.
    fry_phase: f32,
    /// Estimated vocal-tract first formant `F1` (Hz) for Titze (2008) source–filter coupling.
    tract_f1_hz: f32,
    /// Epilaryngeal acoustic inertance multiplier (`1.0` = neutral baseline).
    epilarynx_inertance: f32,
    /// Backward-traveling subglottal tracheal acoustic pressure in Pascals (`-600..=600`).
    subglottal_bwd_pa: f32,
    /// Inertance-skewed glottal volume velocity state (cm³/s).
    inertive_flow: f32,
    /// Subharmonic `F0/2` phase accumulator active during `F0`–`F1` register crossing.
    register_phase: f32,
    /// Pitch-cycle phase tracker updating register-break bifurcation state once per period.
    cycle_phase_est: f32,
    /// Deterministic logistic-map bifurcation state active near `F0 ≈ F1`.
    register_chaos_state: f32,
    /// Cached per-cycle register-break perturbation in `[-1.0, 1.0]`.
    register_bif: f32,
    /// Previous glottal volume velocity (cm³/s) for sample-rate-invariant flow derivative.
    prev_flow_cm3_s: f32,
    /// Whether `prev_flow_cm3_s` has been seeded (prevents startup click on sample 0).
    has_prev_flow: bool,
    /// Gentle 1-pole anti-aliasing low-pass filter state on `dU_g/dt`.
    deriv_aa_lpf: f32,
    /// Gentle 1-pole (25 Hz) DC-blocker low-pass state on `flow_derivative`.
    deriv_dc_state: f32,
    /// Smooth 1-pole (~1.8 kHz) intra-cycle open-phase envelope in `[0.0, 1.0]`.
    smooth_open_phase: f32,
    /// Fine-grained Klatt & Klatt (1990) glottal voice-quality controls.
    voice_quality: GlottalVoiceQuality,
    /// Drugman DSM / Stylianou HNM band-wise stochastic excitation & phase-dispersion stage.
    dsm: DsmExcitationStage,
    /// Physical Strouhal vortex-shedding dipole jet resonator (`St ≈ 0.20`, `400–4800 Hz`).
    strouhal: StrouhalVortexJet,
    /// Most recent Strouhal vortex-shedding jet acoustic sample.
    last_strouhal_jet: f32,
    /// One-pole Klatt spectral-tilt low-pass filter state.
    tilt_lpf: f32,
    /// Persistent biomechanical cricothyroid spring-stiffness trim (`0.25..=2.50`) steering
    /// 2D ribbon self-oscillation onto `target_f0_hz` across `75–350 Hz`.
    q_pitch_trim: f32,
    /// Leaky mean mid-membranous lower vocal-fold cover displacement (cm).
    servo_x1_mean: f32,
    /// Leaky mean absolute AC mid-membranous cover displacement (cm).
    servo_x1_amp: f32,
    /// Previous sample's AC mid-membranous displacement for fractional crossing timing.
    servo_prev_x1_ac: f32,
    /// Hysteresis arming flag set on the closing trough prior to the next upward crossing.
    servo_armed: bool,
    /// Whether a prior valid upward opening crossing exists in the current voiced segment.
    servo_has_prev_cross: bool,
    /// Elapsed time (s) since the previous upward opening crossing.
    servo_elapsed_s: f32,
    /// First-stage rise-delay state shaping the physical post-GCI constriction jet envelope.
    post_gci_rise: f32,
    /// Second-stage decay state providing the smooth post-GCI turbulence gate.
    post_gci_env: f32,
    /// Leaky mean of `post_gci_env` normalizing the post-GCI gate to mean `0.50`.
    post_gci_mean: f32,
    /// Most recent pitch-synchronous intra-cycle glottal state.
    last_cycle: GlottalCycleState,
}

impl Default for ContinuumGlottis {
    fn default() -> Self {
        Self::new()
    }
}

impl ContinuumGlottis {
    /// Creates a new 12-strip anterior-to-posterior continuum vocal-fold ribbon solver
    /// initialized with a gentle convergent arch to initiate self-sustained zipper oscillation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strips: initial_ribbon(),
            strip_closure: [0.0; RIBBON_STRIPS],
            vent_x: 0.0,
            vent_v: 0.0,
            vent_rasp_lpf: 0.0,
            vent_rasp_hpf: 0.0,
            asp_lpf: 0.0,
            asp_lpf2: 0.0,
            fatigue_level: 0.0,
            jitter_noise: PinkNoise::new(),
            shimmer_noise: PinkNoise::new(),
            fry_phase: 0.0,
            tract_f1_hz: DEFAULT_TRACT_F1_HZ,
            epilarynx_inertance: 1.0,
            subglottal_bwd_pa: 0.0,
            inertive_flow: 0.0,
            register_phase: 0.0,
            cycle_phase_est: 0.0,
            register_chaos_state: 0.43,
            register_bif: 0.0,
            prev_flow_cm3_s: 0.0,
            has_prev_flow: false,
            deriv_aa_lpf: 0.0,
            deriv_dc_state: 0.0,
            smooth_open_phase: 0.0,
            voice_quality: GlottalVoiceQuality {
                oq_override: None,
                sq_override: None,
                tilt_db: 0.0,
                glottalization: 0.0,
            },
            dsm: DsmExcitationStage::new(),
            strouhal: StrouhalVortexJet::new(),
            last_strouhal_jet: 0.0,
            tilt_lpf: 0.0,
            q_pitch_trim: 0.74,
            servo_x1_mean: 0.002_5,
            servo_x1_amp: 0.004,
            servo_prev_x1_ac: 0.0,
            servo_armed: true,
            servo_has_prev_cross: false,
            servo_elapsed_s: 0.0,
            post_gci_rise: 0.0,
            post_gci_env: 0.0,
            post_gci_mean: 0.0,
            last_cycle: GlottalCycleState {
                flow_derivative: 0.0,
                open_phase_norm: 0.0,
                glottal_area_norm: 0.0,
                aspiration_mod: 0.0,
                stochastic_glottal: 0.0,
                max_voiced_freq_hz: DEFAULT_MAX_VOICED_FREQ_HZ,
            },
        }
    }

    /// Sets fine-grained Klatt & Klatt (1990) glottal voice-quality controls (`OQ`/`SQ`
    /// overrides, independent spectral tilt in dB at 3 kHz, and creaky-voice glottalization).
    pub fn set_voice_quality(&mut self, quality: GlottalVoiceQuality) {
        self.voice_quality = quality.sanitized();
    }

    /// Returns the currently configured [`GlottalVoiceQuality`] controls.
    #[must_use]
    pub const fn voice_quality(&self) -> GlottalVoiceQuality {
        self.voice_quality
    }

    /// Returns the most recent pitch-synchronous intra-cycle [`GlottalCycleState`].
    #[must_use]
    pub const fn last_cycle_state(&self) -> GlottalCycleState {
        self.last_cycle
    }

    /// Returns the most recent normalized voiced glottal flow derivative `dU_g/dt` (including
    /// DSM upper stochastic jet, Strouhal vortex shedding, aspiration, and ventricular rasp).
    #[must_use]
    pub const fn last_flow_derivative(&self) -> f32 {
        self.last_cycle.flow_derivative
    }

    /// Sets the estimated vocal-tract first formant frequency `F1` in Hz (`180.0..=1400.0`).
    pub fn set_tract_f1_hz(&mut self, f1_hz: f32) {
        self.tract_f1_hz = if f1_hz.is_finite() {
            f1_hz.clamp(180.0, 1_400.0)
        } else {
            DEFAULT_TRACT_F1_HZ
        };
    }

    /// Returns the currently configured vocal-tract first formant estimate `F1` in Hz.
    #[must_use]
    pub const fn tract_f1_hz(&self) -> f32 {
        self.tract_f1_hz
    }

    /// Sets the epilarynx acoustic inertance multiplier (`0.1..=4.0`, default `1.0`).
    pub fn set_epilarynx_inertance(&mut self, inertance_scale: f32) {
        self.epilarynx_inertance = if inertance_scale.is_finite() {
            inertance_scale.clamp(0.1, 4.0)
        } else {
            1.0
        };
    }

    /// Returns the currently configured epilarynx acoustic inertance multiplier.
    #[must_use]
    pub const fn epilarynx_inertance(&self) -> f32 {
        self.epilarynx_inertance
    }

    /// Sets the backward-traveling subglottal tracheal acoustic pressure in Pascals
    /// (`-600.0..=600.0`, default `0.0`) for bidirectional subglottal–supraglottal impedance.
    pub fn set_subglottal_bwd_pa(&mut self, pressure_pa: f32) {
        self.subglottal_bwd_pa = if pressure_pa.is_finite() {
            pressure_pa.clamp(-600.0, 600.0)
        } else {
            0.0
        };
    }

    /// Returns the currently configured backward-traveling subglottal acoustic pressure in Pascals.
    #[must_use]
    pub const fn subglottal_bwd_pa(&self) -> f32 {
        self.subglottal_bwd_pa
    }

    /// Returns the accumulated dynamic vocal-fold fatigue level in `[0.0, 1.0]`.
    #[must_use]
    pub const fn fatigue_level(&self) -> f32 {
        self.fatigue_level
    }

    /// Returns the instantaneous 12-strip anterior-to-posterior glottal closure profile in
    /// `[0.0, 1.0]` (`0` = anterior commissure, `11` = posterior arytenoid vocal process;
    /// `1.0` = full midline contact, `0.0` = wide open).
    #[must_use]
    pub const fn ribbon_closure_profile(&self) -> [f32; RIBBON_STRIPS] {
        self.strip_closure
    }

    /// Returns the instantaneous Strouhal vortex-shedding dipole center frequency in Hz
    /// (`400.0..=4_800.0`).
    #[must_use]
    pub const fn last_strouhal_hz(&self) -> f32 {
        self.strouhal.last_strouhal_hz()
    }

    /// Returns the most recent Strouhal vortex-shedding dipole jet acoustic sample.
    #[must_use]
    pub const fn last_strouhal_jet(&self) -> f32 {
        self.last_strouhal_jet
    }

    /// Updates dynamic mucosal fatigue accumulation under loud phonation and silence recovery.
    fn update_fatigue(
        &mut self,
        lung_pressure_pa: f32,
        voicing: f32,
        habits: &SpeakingHabits,
        dt: f32,
    ) {
        let fatigue_rate = habits.fatigue_rate.clamp(0.0, 1.0);
        let effort = habits.vocal_effort.clamp(0.0, 1.0);
        let loud_drive = ((lung_pressure_pa - 600.0).max(0.0) / 800.0).clamp(0.0, 2.0)
            * voicing
            * (0.5 + 0.8 * effort);
        if fatigue_rate > 0.0 && loud_drive > 0.05 {
            let growth = 0.10 * fatigue_rate * loud_drive * (1.0 - self.fatigue_level) * dt;
            self.fatigue_level = (self.fatigue_level + growth).clamp(0.0, 1.0);
        } else if loud_drive <= 0.05 {
            self.fatigue_level = (self.fatigue_level - 0.015 * dt).max(0.0);
        }
    }

    /// Advances the 12-strip continuum vocal-fold ribbon and coupled ventricular resonator by
    /// one sub-step `sub_dt`, returning `(total_min_area_cm2, flow_cm3_s, vent_area_cm2)`.
    #[allow(clippy::too_many_lines)]
    fn step_ribbon_substep(
        &mut self,
        params: &RibbonSubstepParams,
        sub_dt: f32,
    ) -> (f32, f32, f32) {
        let prev_strips = self.strips;
        let mut a1_arr = [0.0_f32; RIBBON_STRIPS];
        let mut a2_arr = [0.0_f32; RIBBON_STRIPS];
        let mut a_min_total = 0.0_f32;
        for (idx, strip) in prev_strips.iter().enumerate() {
            let area_lo = params.a01_arr[idx] + 2.0 * params.dz * strip.x1;
            let area_hi = params.a02_arr[idx] + 2.0 * params.dz * strip.x2;
            a1_arr[idx] = area_lo;
            a2_arr[idx] = area_hi;
            a_min_total += area_lo.min(area_hi).max(0.0);
        }

        let vent_a_pre = params.vent_a0 + 2.0 * params.fold_len * self.vent_x;
        let a_eff = if params.vent_engage > 1e-4 {
            let v_open = vent_a_pre.max(0.015);
            let v_ratio = (a_min_total / v_open) * params.vent_engage;
            a_min_total / (1.0 + 0.85 * v_ratio * v_ratio).sqrt()
        } else {
            a_min_total
        };

        let v_bern = if params.delta_p > 1.0 {
            (2.0 * params.delta_p / (1.37 * params.rho)).sqrt()
        } else {
            0.0
        };
        let flow_raw = if a_eff > 1e-5 { a_eff * v_bern } else { 0.0 };

        // Nonlinear Titze (2008) / Rothenberg (1981) open-phase acoustic inertance skewing
        // incorporating bidirectional subglottal impedance (strictly passive when closed).
        let flow = if params.inert_pos > 1e-4 && a_eff > 1e-5 && params.voicing_clamped > 0.05 {
            let open_weight = ((a_eff * a_eff) / (a_eff * a_eff + 0.0012)).clamp(0.0, 1.0);
            let tau_l = if flow_raw >= self.inertive_flow {
                (0.000_22 * params.inert_pos * open_weight * params.sub_inert_mod).clamp(0.0, 0.0012)
            } else {
                (0.000_58 * params.inert_pos * open_weight * params.sub_inert_mod).clamp(0.0, 0.0024)
            };
            let alpha = if sub_dt > 0.0 {
                (sub_dt / (tau_l + sub_dt)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            self.inertive_flow += (flow_raw - self.inertive_flow) * alpha;
            self.inertive_flow
        } else if params.above_f1 > 1e-4 && params.voicing_clamped > 0.05 {
            let tau_comp = 0.000_32 * params.above_f1;
            let alpha = if sub_dt > 0.0 {
                (sub_dt / (tau_comp + sub_dt)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            self.inertive_flow += (flow_raw - self.inertive_flow) * alpha;
            self.inertive_flow
        } else {
            self.inertive_flow = flow_raw;
            flow_raw
        };

        // Update all 12 strips simultaneously from `prev_strips` for exact longitudinal symmetry.
        let damp_lo_ratio = (0.056 * params.visc_scale).min(0.42);
        let damp_hi_ratio = (0.130 * params.visc_scale).min(0.60);
        for (idx, (dst_strip, dst_close)) in self
            .strips
            .iter_mut()
            .zip(&mut self.strip_closure)
            .enumerate()
        {
            let cur = prev_strips[idx];
            let area_lo = a1_arr[idx];
            let area_hi = a2_arr[idx];

            let press_lo = if area_lo <= 1e-6 {
                params.p_sub_eff
            } else if area_lo > area_hi {
                let vel_lo = (area_hi.max(0.0) / area_lo) * v_bern;
                let bernoulli = 0.5 * params.rho * vel_lo * vel_lo;
                ((params.p_sub_eff - bernoulli) * params.energy_transfer)
                    .clamp(params.p_supra_eff.min(0.0), params.p_sub_eff * 1.35)
            } else {
                (params.p_supra_eff * 0.35).clamp(-0.4 * params.p_sub_eff, 0.4 * params.p_sub_eff)
            };
            let press_hi = if area_hi > 1e-6 {
                params.p_supra_eff * 0.40
            } else {
                0.0
            };

            let force_lo = press_lo * params.dz * params.d1;
            let force_hi = press_hi * params.dz * params.d2;

            let mass_lo = params.m1_base * params.mass_w[idx];
            let mass_hi = params.m2_base * params.mass_w[idx];
            let stiff_lo = params.k1_base * params.stiff_w[idx];
            let stiff_hi = params.k2_base * params.stiff_w[idx];
            let stiff_couple = params.kc_base * params.stiff_w[idx];

            // Longitudinal elastic + viscous shear forces with pinned anterior commissure (`0`)
            // and posterior arytenoid vocal process (`RIBBON_STRIPS - 1`) boundaries.
            let (left_lo, left_hi) = if idx == 0 {
                (
                    -params.k_pin_ant1 * cur.x1 - params.c_long1 * cur.v1,
                    -params.k_pin_ant2 * cur.x2 - params.c_long2 * cur.v2,
                )
            } else {
                let prev_nb = prev_strips[idx - 1];
                (
                    params.k_long1 * (prev_nb.x1 - cur.x1) + params.c_long1 * (prev_nb.v1 - cur.v1),
                    params.k_long2 * (prev_nb.x2 - cur.x2) + params.c_long2 * (prev_nb.v2 - cur.v2),
                )
            };
            let (right_lo, right_hi) = if idx + 1 == RIBBON_STRIPS {
                (
                    -params.k_pin_post1 * cur.x1 - params.c_long1 * cur.v1,
                    -params.k_pin_post2 * cur.x2 - params.c_long2 * cur.v2,
                )
            } else {
                let next_nb = prev_strips[idx + 1];
                (
                    params.k_long1 * (next_nb.x1 - cur.x1) + params.c_long1 * (next_nb.v1 - cur.v1),
                    params.k_long2 * (next_nb.x2 - cur.x2) + params.c_long2 * (next_nb.v2 - cur.v2),
                )
            };

            let closed_lo = area_lo <= 0.0;
            let pen_lo = if closed_lo {
                -area_lo / (2.0 * params.dz)
            } else {
                0.0
            };
            let col_lo = 3.0 * params.col_scale * stiff_lo * pen_lo;
            let col_damp_lo = if closed_lo {
                1.05 * (mass_lo * stiff_lo).sqrt()
            } else {
                0.0
            };

            let closed_hi = area_hi <= 0.0;
            let pen_hi = if closed_hi {
                -area_hi / (2.0 * params.dz)
            } else {
                0.0
            };
            let col_hi = 3.0 * params.col_scale * stiff_hi * pen_hi;
            let col_damp_hi = if closed_hi {
                1.00 * (mass_hi * stiff_hi).sqrt()
            } else {
                0.0
            };

            let damp_lo = damp_lo_ratio * (mass_lo * stiff_lo).sqrt();
            let damp_hi = damp_hi_ratio * (mass_hi * stiff_hi).sqrt();
            let vertical_couple = stiff_couple * (cur.x1 - cur.x2);

            let acc_lo = (force_lo - stiff_lo * cur.x1 - (damp_lo + col_damp_lo) * cur.v1
                - vertical_couple
                + left_lo
                + right_lo
                + col_lo)
                / mass_lo;
            let acc_hi = (force_hi - stiff_hi * cur.x2 - (damp_hi + col_damp_hi) * cur.v2
                + vertical_couple
                + left_hi
                + right_hi
                + col_hi)
                / mass_hi;

            let vel_lo_next = (cur.v1 + acc_lo * sub_dt).clamp(-200.0, 200.0);
            let vel_hi_next = (cur.v2 + acc_hi * sub_dt).clamp(-200.0, 200.0);
            let pos_lo_next = (cur.x1 + vel_lo_next * sub_dt).clamp(-0.25, 0.35);
            let pos_hi_next = (cur.x2 + vel_hi_next * sub_dt).clamp(-0.25, 0.35);

            dst_strip.v1 = vel_lo_next;
            dst_strip.v2 = vel_hi_next;
            dst_strip.x1 = pos_lo_next;
            dst_strip.x2 = pos_hi_next;

            let post_a1 = params.a01_arr[idx] + 2.0 * params.dz * pos_lo_next;
            let post_a2 = params.a02_arr[idx] + 2.0 * params.dz * pos_hi_next;
            let post_min = post_a1.min(post_a2).max(0.0);
            *dst_close = (1.0 - (post_min / 0.014).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        }

        // Advance coupled ventricular false-fold resonator.
        let vent_a = if params.vent_engage <= 1e-4 {
            let relax = (-sub_dt * 120.0).exp();
            self.vent_x *= relax;
            self.vent_v *= relax;
            params.vent_a0
        } else {
            let p_vent = if vent_a_pre > 0.008 {
                let v_jet = flow / vent_a_pre.max(0.02);
                (0.28 * params.delta_p - 0.5 * params.rho * v_jet * v_jet)
                    .clamp(-0.5 * params.p_sub_eff, 0.5 * params.p_sub_eff)
            } else {
                0.45 * params.delta_p
            };
            let force_v = p_vent * params.fold_len * 0.22 * params.vent_engage;
            let (col_v, damp_v) = if vent_a_pre <= 0.0 {
                let pen = -vent_a_pre / (2.0 * params.fold_len);
                (
                    2.5 * params.vent_k * pen,
                    1.05 * (params.vent_m * params.vent_k).sqrt(),
                )
            } else {
                (0.0, 0.28 * (params.vent_m * params.vent_k).sqrt())
            };
            let acc_v = (force_v - damp_v * self.vent_v - params.vent_k * self.vent_x + col_v)
                / params.vent_m;
            self.vent_v = (self.vent_v + acc_v * sub_dt).clamp(-150.0, 150.0);
            self.vent_x = (self.vent_x + self.vent_v * sub_dt).clamp(-0.20, 0.25);
            params.vent_a0 + 2.0 * params.fold_len * self.vent_x
        };

        (a_min_total, flow, vent_a)
    }

    /// Computes bandpass-shaped ventricular false-fold collision rasp noise.
    fn compute_ventricular_rasp(
        &mut self,
        vent_engage: f32,
        vent_a: f32,
        vent_a0: f32,
        flow_norm: f32,
        rng: &mut Rng,
        dt: f32,
    ) -> f32 {
        if vent_engage <= 1e-4 {
            let decay = (-dt * 180.0).exp();
            self.vent_rasp_lpf *= decay;
            self.vent_rasp_hpf *= decay;
            return 0.0;
        }
        let squeeze = 1.0 - (vent_a / vent_a0.max(1e-3)).clamp(0.0, 1.0);
        let impact = if vent_a <= 0.0 { 0.85 } else { 0.0 };
        let sr_noise_scale = if dt > 1e-7 {
            ((1.0 / dt) / 44_100.0).sqrt().clamp(0.5, 2.5)
        } else {
            1.0
        };
        let raw_rasp = rng.next_bipolar()
            * sr_noise_scale
            * vent_engage
            * (0.30 + 0.70 * squeeze + impact)
            * flow_norm
            * 0.42;
        let lpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 1_350.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let hpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 260.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.vent_rasp_lpf += (raw_rasp - self.vent_rasp_lpf) * lpf_alpha;
        self.vent_rasp_hpf += (self.vent_rasp_lpf - self.vent_rasp_hpf) * hpf_alpha;
        self.vent_rasp_lpf - self.vent_rasp_hpf
    }

    /// Closed-loop biomechanical cricothyroid pitch-servo trim steering the 2D continuum ribbon
    /// onto `target_f0_hz` across `75–350 Hz` (`±5%`) using mid-membranous upward crossings.
    fn update_pitch_servo(
        &mut self,
        target_f0_hz: f32,
        voicing: f32,
        freeze_servo: bool,
        dt: f32,
    ) {
        if dt <= 1e-7 {
            return;
        }
        let target_f0 = if target_f0_hz.is_finite() {
            target_f0_hz.clamp(45.0, 750.0)
        } else {
            120.0
        };
        let x1_mid = 0.25
            * (self.strips[4].x1 + self.strips[5].x1 + self.strips[6].x1 + self.strips[7].x1);
        let track_alpha = (dt / (0.030 + dt)).clamp(0.0, 1.0);
        self.servo_x1_mean += (x1_mid - self.servo_x1_mean) * track_alpha;
        let x1_ac = x1_mid - self.servo_x1_mean;
        self.servo_x1_amp += (x1_ac.abs() - self.servo_x1_amp) * track_alpha;

        if voicing <= 0.25 {
            self.servo_has_prev_cross = false;
            self.servo_elapsed_s = 0.0;
            self.servo_armed = true;
            self.servo_prev_x1_ac = x1_ac;
            return;
        }

        self.servo_elapsed_s += dt;
        let amp_ref = self.servo_x1_amp.max(0.001_5);
        let arm_thresh = -0.15 * amp_ref;
        let trig_thresh = 0.20 * amp_ref;
        let refractory_s = 0.40 / target_f0.max(50.0);
        let max_period_s = 2.40 / target_f0.max(50.0);

        if x1_ac < arm_thresh {
            self.servo_armed = true;
        } else if self.servo_armed
            && self.servo_prev_x1_ac < trig_thresh
            && x1_ac >= trig_thresh
            && (!self.servo_has_prev_cross || self.servo_elapsed_s >= refractory_s)
        {
            let denom = (x1_ac - self.servo_prev_x1_ac).max(1e-7);
            let frac = ((trig_thresh - self.servo_prev_x1_ac) / denom).clamp(0.0, 1.0);
            let cross_offset = (1.0 - frac) * dt;
            let measured_period_s = self.servo_elapsed_s - cross_offset;

            if self.servo_has_prev_cross
                && !freeze_servo
                && (1e-4..=max_period_s).contains(&measured_period_s)
            {
                let measured_f0 = 1.0 / measured_period_s;
                if (0.45 * target_f0..=2.20 * target_f0).contains(&measured_f0) {
                    let ratio = (target_f0 / measured_f0).powi(2).clamp(0.45, 2.20);
                    let desired_trim = (self.q_pitch_trim * ratio).clamp(0.25, 2.50);
                    let servo_alpha =
                        (measured_period_s / (0.024 + measured_period_s)).clamp(0.08, 0.55);
                    self.q_pitch_trim += (desired_trim - self.q_pitch_trim) * servo_alpha;
                }
            }

            self.servo_has_prev_cross = true;
            self.servo_elapsed_s = cross_offset;
            self.servo_armed = false;
        } else if self.servo_elapsed_s > max_period_s {
            self.servo_has_prev_cross = false;
            self.servo_elapsed_s = 0.0;
        }

        self.servo_prev_x1_ac = x1_ac;
    }

    /// Computes a smooth, pitch-rate-adaptive post-GCI return-phase constriction jet envelope.
    fn compute_post_gci_closure_gate(
        &mut self,
        det_dc_free: f32,
        target_f0_hz: f32,
        dt: f32,
    ) -> f32 {
        let f0_ref = if target_f0_hz.is_finite() {
            target_f0_hz.clamp(45.0, 750.0)
        } else {
            120.0
        };
        let drive = (-det_dc_free).clamp(0.0, 1.5);
        let tau_rise = (0.045 / f0_ref).clamp(0.000_18, 0.000_90);
        let tau_decay = (0.110 / f0_ref).clamp(0.000_45, 0.002_20);
        let rise_alpha = if dt > 0.0 {
            (dt / (tau_rise + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let decay_alpha = if dt > 0.0 {
            (dt / (tau_decay + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.post_gci_rise += (drive - self.post_gci_rise) * rise_alpha;
        self.post_gci_env += (self.post_gci_rise - self.post_gci_env) * decay_alpha;

        let mean_alpha = if dt > 0.0 {
            (dt / (0.040 + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.post_gci_mean += (self.post_gci_env - self.post_gci_mean) * mean_alpha;
        if self.post_gci_mean > 1e-4 {
            (0.50 * (self.post_gci_env / self.post_gci_mean)).clamp(0.0, 1.45)
        } else {
            0.50
        }
    }

    /// Advances the 2D 12-strip continuum vocal-fold ribbon physics by one audio sample.
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        control: GlottalControl,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        rng: &mut Rng,
        dt: f32,
    ) -> GlottalOutput {
        let dt = dt.max(0.0);
        let GlottalControl {
            target_f0_hz,
            lung_pressure_pa,
            voicing,
            phrase_end_factor,
            supraglottal_pressure_pa,
        } = control;
        let voicing_clamped = voicing.clamp(0.0, 1.0);

        let jitter = 1.0 + self.jitter_noise.next_sample(rng) * habits.jitter_amount;
        let shimmer = 1.0 + self.shimmer_noise.next_sample(rng) * habits.shimmer_amount;

        let fry_strength = if self.voice_quality.glottalization > 0.0 {
            (habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0))
                .max(self.voice_quality.glottalization)
        } else {
            habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0)
        };
        self.fry_phase = (self.fry_phase + (target_f0_hz.max(0.0) * 0.5) * dt).fract();
        let fry_mod = if fry_strength > 0.01 {
            1.0 - fry_strength * 0.35 * (self.fry_phase * TAU).sin().max(0.0)
        } else {
            1.0
        };

        self.update_fatigue(lung_pressure_pa, voicing_clamped, habits, dt);

        let elder_bow = ((anatomy.age_years - 55.0).max(0.0) / 40.0).clamp(0.0, 1.0);
        let bow_chink = elder_bow * 0.012;
        let fatigue_chink = self.fatigue_level * 0.016;

        let rho = if anatomy.gas_density_g_cm3.is_finite() {
            anatomy
                .gas_density_g_cm3
                .clamp(MIN_GAS_DENSITY, MAX_GAS_DENSITY)
        } else {
            RHO_AIR
        };

        let base_f0 = (target_f0_hz * jitter * fry_mod).clamp(45.0, 750.0);
        let twang = anatomy.epilarynx_twang.clamp(0.0, 1.0);
        let rho_rel = (rho / RHO_AIR).clamp(0.15, 5.5);
        let inertance = (self.epilarynx_inertance * rho_rel * (1.0 + 1.8 * twang)).clamp(0.05, 8.0);
        let ratio_f1 = base_f0 / self.tract_f1_hz.max(180.0);
        let reactance = supraglottal_reactance(ratio_f1);
        let reg_break = register_break_intensity(
            base_f0,
            self.tract_f1_hz,
            twang,
            habits.vocal_effort,
        );
        let above_f1 = ((ratio_f1 - 1.05) / 0.25).clamp(0.0, 1.0);

        if reg_break > 1e-4 {
            self.register_phase = (self.register_phase + (base_f0 * 0.5) * dt).fract();
            self.cycle_phase_est += base_f0 * dt;
            if self.cycle_phase_est >= 1.0 {
                self.cycle_phase_est -= self.cycle_phase_est.floor();
                let bif_r = (3.55 + 0.38 * reg_break).clamp(3.55, 3.95);
                self.register_chaos_state =
                    (bif_r * self.register_chaos_state * (1.0 - self.register_chaos_state))
                        .clamp(0.02, 0.98);
                self.register_bif = ((self.register_chaos_state - 0.58) * 2.0).clamp(-1.0, 1.0);
            }
        } else {
            self.register_bif = 0.0;
        }

        let reg_f0_mod = if reg_break > 1e-4 {
            1.0 + reg_break
                * (0.075 * (self.register_phase * TAU).sin() + 0.065 * self.register_bif)
        } else {
            1.0
        };
        let visc_scale = (1.0 + self.fatigue_level * 0.55)
            * (1.0 + elder_bow * 0.18)
            * (1.0 + 0.42 * above_f1);

        let effective_f0 = (base_f0 * reg_f0_mod).clamp(45.0, 750.0);
        let fold_stiff = if anatomy.fold_stiffness_scale.is_finite() {
            anatomy.fold_stiffness_scale.clamp(0.35, 3.0)
        } else {
            1.0
        };
        let fold_mass = if anatomy.fold_mass_scale.is_finite() {
            anatomy.fold_mass_scale.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let q_scale = (effective_f0 / 120.0) * fold_stiff;

        // Bidirectional transglottal pressure drop `ΔP_eff = P_lung + 0.55 * P_sub_bwd - 0.45 * P_supra`
        // (strictly passive when subglottal lung pressure is zero or glottis is closed).
        let p_sub_base = (lung_pressure_pa.max(0.0) * 10.0 * shimmer).max(0.0);
        let p_sub_bwd = self.subglottal_bwd_pa.clamp(-600.0, 600.0) * 10.0;
        let p_supra_pa = if supraglottal_pressure_pa.is_finite() {
            supraglottal_pressure_pa.clamp(-2_000.0, 2_000.0)
        } else {
            0.0
        };
        let p_supra = p_supra_pa * 10.0;
        let (p_sub_eff, delta_p) = if p_sub_base > 1.0 {
            (
                (p_sub_base + 0.55 * p_sub_bwd).max(0.0),
                (p_sub_base + 0.55 * p_sub_bwd - 0.45 * p_supra)
                    .clamp(0.0, p_sub_base * 2.4 + 5_000.0),
            )
        } else {
            (0.0, 0.0)
        };
        let p_supra_eff = p_supra.clamp(-(0.6 * p_sub_base + 1_000.0), 0.6 * p_sub_base + 1_000.0);
        let sub_inert_mod =
            (1.0 - 0.14 * (p_sub_bwd / p_sub_base.max(4_000.0)).clamp(-0.6, 0.6)).clamp(0.75, 1.25);

        let tension = if habits.phonation_tension.is_finite() {
            habits.phonation_tension.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let asym = anatomy.asymmetry.clamp(0.0, 0.5);

        let fold_len = 1.4_f32;
        let n_strips_f = RIBBON_STRIPS as f32;
        let dz = fold_len / n_strips_f;
        let stiff_trim = self.q_pitch_trim.clamp(0.25, 2.50);
        let m1_base = ((0.125 * fold_mass) / q_scale.max(0.35)) / n_strips_f;
        let m2_base = ((0.025 * fold_mass) / q_scale.max(0.35)) / n_strips_f;
        let k1_base = (80_000.0 * q_scale * stiff_trim) / n_strips_f;
        let k2_base = (8_000.0 * q_scale * stiff_trim) / n_strips_f;
        let couple_base = (25_000.0 * q_scale * stiff_trim * (1.0 + 0.14 * tension)) / n_strips_f;
        let k_long1 = 1.20 * k1_base;
        let k_long2 = 1.20 * k2_base;
        let c_long1 = 0.22 * (m1_base * k_long1).sqrt();
        let c_long2 = 0.22 * (m2_base * k_long2).sqrt();

        let abduction_area = (1.0 - voicing_clamped) * 0.28;
        let tension_chink = if tension < 0.0 {
            (-tension) * 0.045 * voicing_clamped
        } else {
            -tension * 0.024 * voicing_clamped
        };
        let base_voiced_a02 =
            (anatomy.glottal_rest_area_cm2 + bow_chink + fatigue_chink + tension_chink)
                .max(-0.014);
        let voiced_a02 = if let Some(oq) = self.voice_quality.oq_override {
            (base_voiced_a02 + (oq - 0.56) * 0.05 * voicing_clamped).max(-0.014)
        } else {
            base_voiced_a02
        };
        let conv_delta = (0.018 + 0.006 * tension.max(0.0)) * voicing_clamped;

        // Anterior-to-posterior biomechanical gradients driving a phase-locked zipper closure
        // wave: anterior commissure (`pos = 0`) is narrower, tauter, and thinner; posterior
        // arytenoid (`pos = 1`) carries the cartilaginous abduction hinge and softer/heavier belly.
        let mut a01_arr = [0.0_f32; RIBBON_STRIPS];
        let mut a02_arr = [0.0_f32; RIBBON_STRIPS];
        let mut stiff_w = [1.0_f32; RIBBON_STRIPS];
        let mut mass_w = [1.0_f32; RIBBON_STRIPS];
        let inv_span = 1.0 / ((RIBBON_STRIPS - 1) as f32);
        for (idx, ((a01_slot, a02_slot), (stiff_slot, mass_slot))) in a01_arr
            .iter_mut()
            .zip(&mut a02_arr)
            .zip(stiff_w.iter_mut().zip(&mut mass_w))
            .enumerate()
        {
            let pos = (idx as f32) * inv_span;
            let gap_w = 0.78 + 0.44 * pos;
            let abd_w = 0.25 + 1.50 * pos;
            let a02_loc =
                ((voiced_a02 * gap_w + abduction_area * abd_w) / n_strips_f).max(-0.001_5);
            *a02_slot = a02_loc;
            *a01_slot = a02_loc + (conv_delta * gap_w) / n_strips_f;
            let asym_ripple = if asym > 1e-4 {
                let sign = if idx.is_multiple_of(2) { 1.0 } else { -1.0 };
                sign * 0.16 * asym * (0.4 + 0.6 * pos)
            } else {
                0.0
            };
            *stiff_slot = (0.94 + 0.14 * pos + asym_ripple).clamp(0.70, 1.40);
            *mass_slot = (0.93 + 0.14 * pos).clamp(0.85, 1.15);
        }

        let gravel_eng = ((habits.gravel - 0.15).max(0.0) / 0.85).clamp(0.0, 1.0);
        let effort_eng = ((habits.vocal_effort - 0.70).max(0.0) / 0.30).clamp(0.0, 1.0);
        let vent_engage = gravel_eng.max(effort_eng) * voicing_clamped;
        let vent_a0 = (0.36 - 0.27 * vent_engage).max(0.04);
        let vent_m = (0.32 * fold_mass) / q_scale.max(0.35);
        let vent_k = 0.25 * (80_000.0 * q_scale * stiff_trim);

        let inert_pos = (inertance * reactance.max(0.0)).clamp(0.0, 6.0);
        let energy_transfer = if reactance > 0.0 {
            (0.95 + 0.065 * inert_pos).clamp(0.92, 1.32)
        } else {
            (1.0 - 0.22 * above_f1).clamp(0.75, 1.0)
        };
        let col_scale = (1.0 - 0.42 * above_f1).clamp(0.55, 1.0);

        let substep_params = RibbonSubstepParams {
            fold_len,
            dz,
            d1: 0.25,
            d2: 0.05,
            m1_base,
            m2_base,
            k1_base,
            k2_base,
            kc_base: couple_base,
            k_long1,
            k_long2,
            c_long1,
            c_long2,
            k_pin_ant1: 0.30 * k1_base,
            k_pin_ant2: 0.30 * k2_base,
            k_pin_post1: 0.30 * k1_base,
            k_pin_post2: 0.30 * k2_base,
            a01_arr,
            a02_arr,
            stiff_w,
            mass_w,
            p_sub_eff,
            p_supra_eff,
            delta_p,
            rho,
            energy_transfer,
            col_scale,
            visc_scale,
            inert_pos,
            above_f1,
            sub_inert_mod,
            voicing_clamped,
            vent_engage,
            vent_a0,
            vent_m,
            vent_k,
        };

        let sub_steps: u8 = 4;
        let sub_dt = dt / f32::from(sub_steps);
        let mut a_min = 0.0_f32;
        let mut flow = 0.0_f32;
        let mut vent_a = vent_a0;
        for _ in 0..sub_steps {
            (a_min, flow, vent_a) = self.step_ribbon_substep(&substep_params, sub_dt);
        }

        let freeze_servo = asym > 0.20 || reg_break > 0.15 || fry_strength > 0.20;
        self.update_pitch_servo(target_f0_hz, voicing_clamped, freeze_servo, dt);

        let flow_norm = (flow / 500.0).clamp(0.0, 2.5);
        let slack_air = (-tension).max(0.0) * 0.075;
        let voiced_asp_gain =
            (habits.breathiness + self.fatigue_level * 0.08 + elder_bow * 0.05 + slack_air)
                .clamp(0.0, 0.75);
        let aspiration_gain = voiced_asp_gain + (1.0 - voicing_clamped) * 0.35;
        let sr_noise_scale = if dt > 1e-7 {
            ((1.0 / dt) / 44_100.0).sqrt().clamp(0.5, 2.5)
        } else {
            1.0
        };
        let raw_asp = rng.next_bipolar() * sr_noise_scale * aspiration_gain * flow_norm * 0.45;
        let asp_cutoff_hz = 3_200.0 + (1.0 - voicing_clamped) * 1_000.0;
        let asp_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * asp_cutoff_hz);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.asp_lpf += (raw_asp - self.asp_lpf) * asp_alpha;
        self.asp_lpf2 += (self.asp_lpf - self.asp_lpf2) * asp_alpha;
        let aspiration = self.asp_lpf2;
        let voiced_aspiration = if aspiration_gain > 1e-6 {
            aspiration * (voiced_asp_gain / aspiration_gain) * voicing_clamped
        } else {
            0.0
        };
        let vent_rasp =
            self.compute_ventricular_rasp(vent_engage, vent_a, vent_a0, flow_norm, rng, dt);

        // Strouhal vortex-shedding dipole jet excited by turbulent glottal exit Reynolds velocity.
        let strouhal_jet =
            self.strouhal
                .step(flow, a_min, rho, 0.085 * voicing_clamped, rng, dt);
        self.last_strouhal_jet = strouhal_jet;

        let raw_du = if self.has_prev_flow && dt > 1e-6 {
            (flow - self.prev_flow_cm3_s) / (dt * DERIV_NORM_CM3_S2)
        } else {
            0.0
        };
        self.prev_flow_cm3_s = flow;
        self.has_prev_flow = true;

        let deriv_lpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * DERIV_AA_CUTOFF_HZ);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.deriv_aa_lpf += (raw_du - self.deriv_aa_lpf) * deriv_lpf_alpha;

        let raw_open_phase = (a_min / 0.14).clamp(0.0, 1.0) * voicing_clamped;
        let open_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * OPEN_PHASE_SMOOTH_HZ);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.smooth_open_phase =
            (self.smooth_open_phase + (raw_open_phase - self.smooth_open_phase) * open_alpha)
                .clamp(0.0, 1.0);
        let open_phase_norm = self.smooth_open_phase;
        let glottal_area_norm = (a_min / 0.25).clamp(0.0, 1.0);
        let aspiration_mod = (0.30 + 0.90 * open_phase_norm).clamp(0.25, 1.25);

        let det_raw = aerodynamic_soft_bound(self.deriv_aa_lpf * voicing_clamped);
        let deriv_dc_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * DERIV_DC_BLOCK_HZ);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.deriv_dc_state += (det_raw - self.deriv_dc_state) * deriv_dc_alpha;
        let det_dc_free = det_raw - self.deriv_dc_state;

        let eff_rd = (habits.glottal_rd + self.fatigue_level * 0.45 + elder_bow * 0.04)
            .clamp(0.3, 2.7);
        let closure_gate = self.compute_post_gci_closure_gate(det_dc_free, target_f0_hz, dt);
        let (voiced_dsm, stochastic_glottal, max_voiced_freq_hz) = self.dsm.process(
            det_dc_free,
            DsmParams {
                rd: eff_rd,
                breathiness: voiced_asp_gain,
                vocal_effort: habits.vocal_effort,
                phonation_tension: tension,
                epilarynx_twang: twang,
                age_years: anatomy.age_years,
                mucosal_ripple: anatomy.mucosal_ripple,
                glottal_skew_bias: anatomy.glottal_skew_bias,
                startup_breathy_env: 0.0,
                voicing: voicing_clamped,
                closure_gate,
            },
            rng,
            dt,
        );

        // Calibrate voiced derivative gain to match `LfGlottis`'s consonant-to-vowel loudness
        // balance and apply Fant (1995) `Rd`-coupled mucosal return-phase spectral tilt.
        let natural_tilt_db = (eff_rd * 7.2 - 2.2 * twang - 2.0 * tension).clamp(3.0, 13.5);
        let total_tilt_db = (natural_tilt_db + self.voice_quality.tilt_db).clamp(0.0, 32.0);
        let raw_flow_deriv = aerodynamic_soft_bound(
            voiced_dsm * 0.58 + voiced_aspiration * 0.72 + vent_rasp * 1.15 + strouhal_jet * 0.85,
        );
        let flow_derivative = if total_tilt_db > 0.05 {
            let tilt_a = klatt_tilt_pole(total_tilt_db, dt);
            self.tilt_lpf = (1.0 - tilt_a) * raw_flow_deriv + tilt_a * self.tilt_lpf;
            aerodynamic_soft_bound(self.tilt_lpf)
        } else {
            self.tilt_lpf = raw_flow_deriv;
            raw_flow_deriv
        };

        self.last_cycle = GlottalCycleState {
            flow_derivative,
            open_phase_norm,
            glottal_area_norm,
            aspiration_mod,
            stochastic_glottal,
            max_voiced_freq_hz,
        };

        let excitation = aerodynamic_soft_bound(
            flow_norm * 1.5 * voicing_clamped + aspiration + vent_rasp + strouhal_jet * 0.65,
        );

        GlottalOutput {
            excitation,
            volume_velocity_cm3_s: flow,
            glottal_area_cm2: a_min,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;

    #[test]
    fn two_mass_glottis_self_oscillates_stably() {
        let profile = SpeakerProfile::neutral_male();
        let mut glottis = TwoMassGlottis::new();
        let mut rng = Rng::new(123);
        let dt = 1.0 / 44_100.0;

        let mut max_flow = 0.0_f32;
        let mut min_flow = f32::MAX;
        for _ in 0..4410 {
            let out = glottis.step(
                GlottalControl {
                    target_f0_hz: profile.habits.base_f0_hz,
                    lung_pressure_pa: 900.0,
                    voicing: 1.0,
                    phrase_end_factor: 0.0,
                    supraglottal_pressure_pa: 0.0,
                },
                &profile.anatomy,
                &profile.habits,
                &mut rng,
                dt,
            );
            assert!(out.excitation.is_finite());
            max_flow = max_flow.max(out.volume_velocity_cm3_s);
            min_flow = min_flow.min(out.volume_velocity_cm3_s);
        }
        assert!(max_flow > 50.0, "glottis did not produce airflow: {max_flow}");
        assert!(
            max_flow - min_flow > 20.0,
            "glottis did not oscillate: min={min_flow}, max={max_flow}"
        );
        // Symmetric profile keeps left and right folds strictly identical.
        assert!((glottis.left.x1 - glottis.right.x1).abs() < 1e-6);
    }

    #[test]
    fn two_way_supraglottal_coupling_alters_glottal_flow() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;

        let dt = 1.0 / 44_100.0;
        let mut uncoupled = TwoMassGlottis::new();
        let mut back_pressure = TwoMassGlottis::new();
        let mut rarefaction = TwoMassGlottis::new();
        let mut rng_a = Rng::new(42);
        let mut rng_b = Rng::new(42);
        let mut rng_c = Rng::new(42);

        let mut sum_uncoupled = 0.0_f64;
        let mut sum_back = 0.0_f64;
        let mut sum_rare = 0.0_f64;

        for _ in 0..4_410 {
            let base = GlottalControl {
                target_f0_hz: 120.0,
                lung_pressure_pa: 900.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let out_a = uncoupled.step(base, &profile.anatomy, &profile.habits, &mut rng_a, dt);
            let out_b = back_pressure.step(
                GlottalControl {
                    supraglottal_pressure_pa: 280.0,
                    ..base
                },
                &profile.anatomy,
                &profile.habits,
                &mut rng_b,
                dt,
            );
            let out_c = rarefaction.step(
                GlottalControl {
                    supraglottal_pressure_pa: -220.0,
                    ..base
                },
                &profile.anatomy,
                &profile.habits,
                &mut rng_c,
                dt,
            );
            assert!(out_a.excitation.is_finite());
            assert!(out_b.excitation.is_finite());
            assert!(out_c.excitation.is_finite());
            sum_uncoupled += f64::from(out_a.volume_velocity_cm3_s);
            sum_back += f64::from(out_b.volume_velocity_cm3_s);
            sum_rare += f64::from(out_c.volume_velocity_cm3_s);
        }

        assert!(
            sum_back < sum_uncoupled * 0.94,
            "positive supraglottal back-pressure should impede mean flow: back={sum_back}, base={sum_uncoupled}"
        );
        assert!(
            sum_rare > sum_uncoupled * 1.05,
            "negative supraglottal rarefaction should boost mean flow: rare={sum_rare}, base={sum_uncoupled}"
        );
    }

    #[test]
    fn gas_density_and_ventricular_resonator_affect_aerodynamics() {
        use crate::profile::GasMedium;

        let mut base = SpeakerProfile::neutral_male();
        base.habits.jitter_amount = 0.0;
        base.habits.shimmer_amount = 0.0;
        base.habits.fry_tendency = 0.0;

        let helium = base.with_gas(GasMedium::Helium);
        let sf6 = base.with_gas(GasMedium::Sf6);
        let mut gravelly = base.clone();
        gravelly.habits.gravel = 0.75;
        gravelly.habits.vocal_effort = 0.85;

        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mean_flow = |prof: &SpeakerProfile| -> (f64, f32) {
            let mut g = TwoMassGlottis::new();
            let mut rng = Rng::new(55);
            let mut sum = 0.0_f64;
            let mut max_vent_x = 0.0_f32;
            for _ in 0..4_410 {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                sum += f64::from(out.volume_velocity_cm3_s);
                max_vent_x = max_vent_x.max(g.vent_x.abs());
            }
            (sum / 4_410.0, max_vent_x)
        };

        let (air_flow, air_vent) = mean_flow(&base);
        let (he_flow, _) = mean_flow(&helium);
        let (sf6_flow, _) = mean_flow(&sf6);
        let (grav_flow, grav_vent) = mean_flow(&gravelly);

        assert!(
            he_flow > air_flow * 1.4 && sf6_flow < air_flow * 0.7,
            "Bernoulli flow should scale inversely with sqrt(gas_density): he={he_flow:.1}, air={air_flow:.1}, sf6={sf6_flow:.1}"
        );
        assert!(air_vent < 1e-6, "clean modal profile should not engage ventricular fold");
        assert!(
            grav_vent > 1e-3 && grav_flow < air_flow,
            "high gravel/effort should engage ventricular false-fold resonator and add impedance: vent_x={grav_vent:.4}, grav_flow={grav_flow:.1}, air_flow={air_flow:.1}"
        );
    }

    #[test]
    fn asymmetry_triggers_irregular_oscillation_and_fold_divergence() {
        let mut sym_profile = SpeakerProfile::neutral_male();
        sym_profile.habits.jitter_amount = 0.0;
        sym_profile.habits.shimmer_amount = 0.0;
        sym_profile.habits.fry_tendency = 0.0;
        sym_profile.anatomy.asymmetry = 0.0;

        let mut chaotic_profile = sym_profile.clone();
        chaotic_profile.anatomy.asymmetry = 0.36;

        let mut sub_profile = sym_profile.clone();
        sub_profile.anatomy.asymmetry = 0.45;

        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 1_200.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let run_case = |prof: &SpeakerProfile| -> (Vec<f32>, f32) {
            let mut g = TwoMassGlottis::new();
            let mut rng = Rng::new(77);
            let mut flows = Vec::with_capacity(17_640);
            let mut max_fold_diff = 0.0_f32;
            for i in 0..22_050 {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                if i >= 4_410 {
                    flows.push(out.volume_velocity_cm3_s);
                    max_fold_diff = max_fold_diff.max((g.left.x1 - g.right.x1).abs());
                }
            }
            (flows, max_fold_diff)
        };

        let (sym_flows, sym_diff) = run_case(&sym_profile);
        let (chaotic_flows, chaotic_diff) = run_case(&chaotic_profile);
        let (sub_flows, sub_diff) = run_case(&sub_profile);

        assert!(sym_diff < 1e-6, "symmetric folds must stay identical");
        assert!(
            chaotic_diff > 0.005 && sub_diff > 0.005,
            "asymmetric folds should physically diverge: chaotic={chaotic_diff:.4}, sub={sub_diff:.4}"
        );

        let peak_stats = |flows: &[f32]| -> (usize, f32) {
            let mut peaks = Vec::new();
            for w in flows.windows(3) {
                if w[1] > w[0] && w[1] >= w[2] && w[1] > 40.0 {
                    peaks.push(w[1]);
                }
            }
            if peaks.len() < 4 {
                return (peaks.len(), 0.0);
            }
            let mean = peaks.iter().sum::<f32>() / (peaks.len() as f32);
            let var = peaks
                .iter()
                .map(|&p| (p - mean) * (p - mean))
                .sum::<f32>()
                / (peaks.len() as f32);
            (peaks.len(), var.sqrt() / mean.max(1.0))
        };

        let (sym_peaks, sym_cv) = peak_stats(&sym_flows);
        let (_, chaotic_cv) = peak_stats(&chaotic_flows);
        let (sub_peaks, _) = peak_stats(&sub_flows);
        assert!(
            chaotic_cv > sym_cv + 0.10,
            "moderate-high asymmetry should trigger chaotic irregular oscillation: sym_cv={sym_cv:.4}, chaotic_cv={chaotic_cv:.4}"
        );
        assert!(
            sub_peaks * 3 < sym_peaks * 2,
            "high asymmetry should trigger physical 1:2 subharmonic period-doubling: sym_peaks={sym_peaks}, sub_peaks={sub_peaks}"
        );
    }

    #[test]
    fn fatigue_accumulates_under_sustained_loud_phonation_and_recovers_in_silence() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.fatigue_rate = 0.85;
        profile.habits.vocal_effort = 0.90;

        let mut glottis = TwoMassGlottis::new();
        let mut rng = Rng::new(999);
        let dt = 1.0 / 44_100.0;

        assert!(glottis.fatigue_level() <= 1e-6);

        // 1.5 seconds of loud high-pressure phonation.
        let loud = GlottalControl {
            target_f0_hz: 140.0,
            lung_pressure_pa: 1_350.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        for _ in 0..66_150 {
            let out = glottis.step(loud, &profile.anatomy, &profile.habits, &mut rng, dt);
            assert!(out.excitation.is_finite());
        }
        let fatigued = glottis.fatigue_level();
        assert!(
            fatigued > 0.05,
            "expected vocal fatigue to accumulate under sustained loud phonation, got {fatigued:.4}"
        );

        // 1.0 second of silence should gradually recover fatigue.
        let silent = GlottalControl {
            target_f0_hz: 140.0,
            lung_pressure_pa: 0.0,
            voicing: 0.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        for _ in 0..44_100 {
            let _ = glottis.step(silent, &profile.anatomy, &profile.habits, &mut rng, dt);
        }
        let recovered = glottis.fatigue_level();
        assert!(
            recovered < fatigued,
            "expected silence to partially recover fatigue: before={fatigued:.4}, after={recovered:.4}"
        );
    }

    #[test]
    fn titze_epilarynx_inertance_increases_negative_flow_derivative_and_hf_energy() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.breathiness = 0.0;

        let mut low_profile = profile.clone();
        low_profile.anatomy.epilarynx_twang = 0.0;
        let mut high_profile = profile;
        high_profile.anatomy.epilarynx_twang = 0.9;

        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let measure = |prof: &SpeakerProfile, inert_scale: f32| -> (f32, f32) {
            let mut g = TwoMassGlottis::new();
            g.set_tract_f1_hz(550.0);
            g.set_epilarynx_inertance(inert_scale);
            let mut rng = Rng::new(71);
            let mut prev = 0.0_f32;
            let mut max_neg_du = 0.0_f32;
            let mut du_sq_sum = 0.0_f64;
            let warmup = 4_410;
            let count = 8_820;
            for i in 0..(warmup + count) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                if i > warmup {
                    let du = (out.volume_velocity_cm3_s - prev) / dt;
                    if du < 0.0 {
                        max_neg_du = max_neg_du.max(-du);
                    }
                    du_sq_sum += f64::from(du) * f64::from(du);
                }
                prev = out.volume_velocity_cm3_s;
            }
            let rms_du = (du_sq_sum / f64::from(count as u32)).sqrt() as f32;
            (max_neg_du, rms_du)
        };

        let (low_mfdr, low_hf) = measure(&low_profile, 0.3);
        let (high_mfdr, high_hf) = measure(&high_profile, 2.5);
        assert!(
            high_mfdr > low_mfdr * 1.15,
            "higher epilarynx inertance should sharpen negative flow derivative (MFDR): low={low_mfdr:.1}, high={high_mfdr:.1}"
        );
        assert!(
            high_hf > low_hf * 1.10,
            "higher epilarynx inertance should boost high-frequency excitation energy: low={low_hf:.1}, high={high_hf:.1}"
        );
    }

    #[test]
    fn titze_f0_f1_crossing_triggers_register_shift_while_staying_bounded() {
        let mut profile = SpeakerProfile::neutral_female();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.vocal_effort = 0.85;
        profile.anatomy.epilarynx_twang = 0.1;

        let dt = 1.0 / 44_100.0;
        let f1_hz = 380.0_f32;

        // Sweep F0 across F1 (from below F1 -> crossing F1 -> above F1) and verify boundedness + shift.
        let run_at_f0 = |f0_hz: f32| -> (f32, f32, f32) {
            let mut g = TwoMassGlottis::new();
            g.set_tract_f1_hz(f1_hz);
            let mut rng = Rng::new(88);
            let ctrl = GlottalControl {
                target_f0_hz: f0_hz,
                lung_pressure_pa: 1_050.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let warmup = 4_410;
            let count = 13_230;
            let mut prev = 0.0_f32;
            let mut max_flow = 0.0_f32;
            let mut du_sq_sum = 0.0_f64;
            let mut max_fold_diff = 0.0_f32;
            for i in 0..(warmup + count) {
                let out = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                assert!(out.volume_velocity_cm3_s.is_finite());
                assert!(out.excitation.abs() <= 2.5 + 1e-5);
                if i > warmup {
                    max_flow = max_flow.max(out.volume_velocity_cm3_s);
                    let du = (out.volume_velocity_cm3_s - prev) / dt;
                    du_sq_sum += f64::from(du) * f64::from(du);
                    max_fold_diff = max_fold_diff.max((g.left.x1 - g.right.x1).abs());
                }
                prev = out.volume_velocity_cm3_s;
            }
            let rms_du = (du_sq_sum / f64::from(count as u32)).sqrt() as f32;
            let norm_hf = rms_du / (max_flow.max(1.0) * f0_hz);
            (max_flow, norm_hf, max_fold_diff)
        };

        let (_, hf_below, diff_below) = run_at_f0(210.0);
        let (_, _, diff_cross) = run_at_f0(380.0);
        let (_, hf_above, _) = run_at_f0(480.0);

        assert!(
            diff_below < 1e-6,
            "normal modal speech below F1 must remain completely clean: diff={diff_below}"
        );
        assert!(
            diff_cross > 1e-4,
            "crossing F0 == F1 should induce physical register-break perturbation: diff_cross={diff_cross}"
        );
        assert!(
            hf_above < hf_below * 0.90,
            "above-F1 compliant load should thin high-frequency excitation (head register): below={hf_below:.4}, above={hf_above:.4}"
        );
    }

    #[test]
    fn klatt_tilt_pole_matches_exact_3khz_attenuation() {
        let dt_44k = 1.0 / 44_100.0_f32;
        assert!(klatt_tilt_pole(0.0, dt_44k).abs() < 1e-6);

        let a = f64::from(klatt_tilt_pole(12.0, dt_44k));
        assert!((0.0..0.985).contains(&a), "pole out of stable range: {a}");

        let w = std::f64::consts::TAU * 3_000.0 / 44_100.0;
        let mag2 = (1.0 - a).powi(2) / (1.0 + a * a - 2.0 * a * w.cos());
        let atten_db = -10.0 * mag2.log10();
        assert!(
            (atten_db - 12.0).abs() < 0.05,
            "expected -12.0 dB at 3 kHz, got -{atten_db:.3} dB (a={a:.6})"
        );
    }

    #[test]
    fn two_mass_exposes_cycle_state_and_applies_klatt_tilt() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.breathiness = 0.0;

        let dt = 1.0 / 44_100.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut g_base = TwoMassGlottis::new();
        let mut g_tilt = TwoMassGlottis::new();
        g_tilt.set_voice_quality(GlottalVoiceQuality {
            tilt_db: 12.0,
            ..GlottalVoiceQuality::default()
        });
        let mut rng_a = Rng::new(101);
        let mut rng_b = Rng::new(101);

        let mut max_open = 0.0_f32;
        let mut min_open = 1.0_f32;
        let mut base_derivs = Vec::with_capacity(8_820);
        let mut tilt_derivs = Vec::with_capacity(8_820);

        for i in 0..13_230 {
            let out_a = g_base.step(ctrl, &profile.anatomy, &profile.habits, &mut rng_a, dt);
            let out_b = g_tilt.step(ctrl, &profile.anatomy, &profile.habits, &mut rng_b, dt);
            // Tilt-only voice quality keeps TwoMassGlottis::step GlottalOutput.excitation bit-identical.
            assert!((out_a.excitation - out_b.excitation).abs() < 1e-6);

            let st_a = g_base.last_cycle_state();
            let st_b = g_tilt.last_cycle_state();
            assert!((st_a.flow_derivative - g_base.last_flow_derivative()).abs() < 1e-6);
            assert!((0.0..=1.0).contains(&st_a.open_phase_norm));
            assert!((0.0..=1.0).contains(&st_a.glottal_area_norm));
            assert!((0.25..=1.25).contains(&st_a.aspiration_mod));
            if i >= 4_410 {
                max_open = max_open.max(st_a.open_phase_norm);
                min_open = min_open.min(st_a.open_phase_norm);
                base_derivs.push(st_a.flow_derivative);
                tilt_derivs.push(st_b.flow_derivative);
            }
        }
        assert!(
            max_open > 0.35 && min_open < 0.05,
            "expected open_phase_norm to swing from closed to open: min={min_open:.3}, max={max_open:.3}"
        );

        let band_rms = |xs: &[f32], freqs: &[f32]| -> f64 {
            let n_len = xs.len().max(2) as f64;
            let mut power = 0.0_f64;
            for &freq_hz in freqs {
                let w = std::f64::consts::TAU * f64::from(freq_hz) / 44_100.0;
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for (n, &s) in xs.iter().enumerate() {
                    let hann = 0.5 - 0.5 * (std::f64::consts::TAU * (n as f64) / (n_len - 1.0)).cos();
                    let (sn, cs) = (w * (n as f64)).sin_cos();
                    let val = f64::from(s) * hann;
                    re += val * cs;
                    im -= val * sn;
                }
                power += re * re + im * im;
            }
            power.sqrt()
        };
        let low_band = [100.0_f32, 150.0, 200.0, 250.0, 300.0];
        let hi_band = [2_850.0_f32, 2_925.0, 3_000.0, 3_075.0, 3_150.0];
        let base_ratio = band_rms(&base_derivs, &hi_band) / band_rms(&base_derivs, &low_band).max(1e-9);
        let tilt_ratio = band_rms(&tilt_derivs, &hi_band) / band_rms(&tilt_derivs, &low_band).max(1e-9);
        let delta_db = 20.0 * (base_ratio / tilt_ratio.max(1e-9)).log10();
        assert!(
            (10.0..=14.0).contains(&delta_db),
            "expected 12 dB spectral tilt around 3 kHz vs 200 Hz, got {delta_db:.2} dB"
        );
    }

    #[test]
    fn aerodynamic_soft_bound_is_linear_below_threshold_and_smoothly_bounded() {
        for &v in &[-1.75_f32, -1.2, -0.5, 0.0, 0.75, 1.5, 1.75] {
            assert!((aerodynamic_soft_bound(v) - v).abs() < 1e-6);
        }
        assert!(aerodynamic_soft_bound(f32::NAN).abs() < 1e-6);
        let y_hi = aerodynamic_soft_bound(4.0);
        let y_very_hi = aerodynamic_soft_bound(20.0);
        assert!(y_hi > 1.75 && y_hi < 2.5, "soft bound out of range: {y_hi}");
        assert!(y_very_hi < 2.5001 && y_very_hi > y_hi);
        // Check C1 slope continuity across +1.75.
        let eps = 1e-4_f32;
        let slope_hi = (aerodynamic_soft_bound(1.75 + eps) - aerodynamic_soft_bound(1.75)) / eps;
        assert!(
            (slope_hi - 1.0).abs() < 1e-3,
            "expected C1 unit slope at knee 1.75, got {slope_hi}"
        );
    }

    #[test]
    fn two_mass_phonation_tension_shifts_glottal_adduction_and_closure() {
        let mut base = SpeakerProfile::neutral_male();
        base.habits.jitter_amount = 0.0;
        base.habits.shimmer_amount = 0.0;
        base.habits.fry_tendency = 0.0;
        base.habits.breathiness = 0.02;

        let mut slack = base.clone();
        slack.habits.phonation_tension = -1.0;
        let mut pressed = base;
        pressed.habits.phonation_tension = 1.0;

        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let measure = |prof: &SpeakerProfile| -> (f32, f32) {
            let mut g = TwoMassGlottis::new();
            let mut rng = Rng::new(33);
            let mut area_sum = 0.0_f64;
            let mut closed_count = 0_u32;
            let warmup = 4_410;
            let count = 8_820_u32;
            for i in 0..(warmup + count as usize) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                if i >= warmup {
                    area_sum += f64::from(out.glottal_area_cm2);
                    if out.glottal_area_cm2 <= 0.005 {
                        closed_count += 1;
                    }
                }
            }
            (
                (area_sum / f64::from(count)) as f32,
                (closed_count as f32) / (count as f32),
            )
        };

        let (slack_area, slack_closed) = measure(&slack);
        let (pressed_area, pressed_closed) = measure(&pressed);
        assert!(
            slack_area > pressed_area * 1.08,
            "slack phonation should sustain wider mean glottal aperture than pressed: slack={slack_area:.5}, pressed={pressed_area:.5}"
        );
        assert!(
            pressed_closed > slack_closed,
            "pressed phonation should achieve a longer glottal closed phase than slack: pressed={pressed_closed:.3}, slack={slack_closed:.3}"
        );
    }

    /// Finds the lag (in samples) maximizing unbiased normalized cross-correlation
    /// `E[(lead[i] - m1) * (lag_sig[i + lag] - m2)]`. Positive lag means `lead` leads `lag_sig`.
    fn cross_corr_lag_samples(lead: &[f32], lag_sig: &[f32], max_lag: u16) -> (i32, f64) {
        let n_f64 = lead.len().max(1) as f64;
        let mean_lead = (lead.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f64) as f32;
        let mean_lag = (lag_sig.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f64) as f32;
        let var_lead: f64 = lead
            .iter()
            .map(|&v| f64::from(v - mean_lead).powi(2))
            .sum::<f64>()
            / n_f64;
        let var_lag: f64 = lag_sig
            .iter()
            .map(|&v| f64::from(v - mean_lag).powi(2))
            .sum::<f64>()
            / n_f64;
        let denom = (var_lead * var_lag).sqrt().max(1e-12);

        let eval_corr = |a: &[f32], b: &[f32]| -> f64 {
            let span = a.len().min(b.len()).max(1) as f64;
            let dot: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&va, &vb)| f64::from(va - mean_lead) * f64::from(vb - mean_lag))
                .sum();
            (dot / span) / denom
        };

        let mut best_lag: i32 = 0;
        let mut best_corr = f64::NEG_INFINITY;
        for lag in 0_u16..=max_lag {
            let offset = usize::from(lag);
            let corr = eval_corr(&lead[..lead.len() - offset], &lag_sig[offset..]);
            if corr > best_corr {
                best_corr = corr;
                best_lag = i32::from(lag);
            }
        }
        for lag in 1_u16..=max_lag {
            let offset = usize::from(lag);
            let corr = eval_corr(&lead[offset..], &lag_sig[..lag_sig.len() - offset]);
            if corr > best_corr {
                best_corr = corr;
                best_lag = -i32::from(lag);
            }
        }
        (best_lag, best_corr)
    }

    #[test]
    fn story_titze_three_mass_body_cover_oscillates_with_mucosal_phase_lag_and_clean_derivative() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.breathiness = 0.02;

        let dt = 1.0 / 44_100.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut glottis = TwoMassGlottis::new();
        let mut rng = Rng::new(2025);
        let warmup = 4_410_usize;
        let count = 8_820_usize;

        let mut lower_cover = Vec::with_capacity(count);
        let mut upper_cover = Vec::with_capacity(count);
        let mut vocalis_body = Vec::with_capacity(count);
        let mut deriv_sum = 0.0_f64;
        let mut deriv_sq_sum = 0.0_f64;
        let mut deriv_min = f32::MAX;
        let mut deriv_max = f32::MIN;

        for idx in 0..(warmup + count) {
            let out = glottis.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
            let deriv = glottis.last_flow_derivative();
            assert!(out.excitation.is_finite());
            assert!(deriv.is_finite() && deriv.abs() <= 2.5 + 1e-5);
            assert!((glottis.left.x_b - glottis.right.x_b).abs() < 1e-6);

            if idx >= warmup {
                lower_cover.push(glottis.left.x1);
                upper_cover.push(glottis.left.x2);
                vocalis_body.push(glottis.left.x_b);
                deriv_sum += f64::from(deriv);
                deriv_sq_sum += f64::from(deriv) * f64::from(deriv);
                deriv_min = deriv_min.min(deriv);
                deriv_max = deriv_max.max(deriv);
            }
        }

        let peak_to_peak = |xs: &[f32]| -> f32 {
            let (lo, hi) = xs
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            hi - lo
        };
        let lower_ptp = peak_to_peak(&lower_cover);
        let upper_ptp = peak_to_peak(&upper_cover);
        let body_ptp = peak_to_peak(&vocalis_body);
        assert!(
            lower_ptp > 0.01 && upper_ptp > 0.01,
            "mucosal cover should oscillate strongly: lower_ptp={lower_ptp:.5}, upper_ptp={upper_ptp:.5}"
        );
        assert!(
            body_ptp > 0.002 && body_ptp < lower_ptp,
            "vocalis body mass should genuinely oscillate behind cover: body_ptp={body_ptp:.5}, lower_ptp={lower_ptp:.5}"
        );

        let (best_lag, best_corr) = cross_corr_lag_samples(&lower_cover, &upper_cover, 140);
        assert!(
            best_lag > 2 && best_corr > 0.35,
            "expected positive vertical mucosal phase lag (lower cover leads upper): best_lag={best_lag}, corr={best_corr:.3}"
        );

        let n_f64 = count as f64;
        let deriv_mean = (deriv_sum / n_f64) as f32;
        let deriv_rms = (deriv_sq_sum / n_f64).sqrt() as f32;
        assert!(
            deriv_mean.abs() < 0.05,
            "flow_derivative must be zero-DC, got mean={deriv_mean:.5}"
        );
        assert!(
            deriv_rms > 0.08,
            "flow_derivative must be strong enough to drive FormantTract: rms={deriv_rms:.4}, min={deriv_min:.3}, max={deriv_max:.3}"
        );
        assert!(
            deriv_min < -0.25 && deriv_max > 0.08,
            "expected asymmetric glottal flow derivative pulse: min={deriv_min:.3}, max={deriv_max:.3}"
        );
    }

    /// Runs a 2nd-order constant-peak-gain bandpass biquad over `signal` and returns the
    /// steady-state slice after skipping the first 40 ms filter ring-in.
    fn bandpass_filter_steady(
        signal: &[f32],
        center_hz: f64,
        quality: f64,
        sample_rate_hz: f64,
    ) -> Vec<f64> {
        let omega = std::f64::consts::TAU * (center_hz / sample_rate_hz);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * quality);
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = alpha * inv_a0;
        let b2 = -b0;
        let a1 = -2.0 * cos_w * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        let skip = ((sample_rate_hz * 0.04) as usize).min(signal.len() / 4);
        let mut out = Vec::with_capacity(signal.len().saturating_sub(skip));
        for (idx, &sample) in signal.iter().enumerate() {
            let x = f64::from(sample);
            let y = b0 * x + z1;
            z1 = -a1 * y + z2;
            z2 = b2 * x - a2 * y;
            if idx >= skip {
                out.push(y);
            }
        }
        out
    }

    /// Runs two cascaded 2nd-order constant-peak-gain bandpass biquads (`-12 dB/oct` skirts)
    /// over `signal` so steep lower-band glottal harmonics do not leak into upper-band probes.
    fn bandpass_filter_steady_4pole(
        signal: &[f32],
        center_hz: f64,
        quality: f64,
        sample_rate_hz: f64,
    ) -> Vec<f64> {
        let omega = std::f64::consts::TAU * (center_hz / sample_rate_hz);
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * quality);
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = alpha * inv_a0;
        let b2 = -b0;
        let a1 = -2.0 * cos_w * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        let (mut z1a, mut z2a) = (0.0_f64, 0.0_f64);
        let (mut z1b, mut z2b) = (0.0_f64, 0.0_f64);
        let skip = ((sample_rate_hz * 0.04) as usize).min(signal.len() / 4);
        let mut out = Vec::with_capacity(signal.len().saturating_sub(skip));
        for (idx, &sample) in signal.iter().enumerate() {
            let x = f64::from(sample);
            let y1 = b0 * x + z1a;
            z1a = -a1 * y1 + z2a;
            z2a = b2 * x - a2 * y1;
            let y2 = b0 * y1 + z1b;
            z1b = -a1 * y2 + z2b;
            z2b = b2 * y1 - a2 * y2;
            if idx >= skip {
                out.push(y2);
            }
        }
        out
    }

    /// Computes normalized autocorrelation at integer `lag` on a zero-mean bandpassed buffer.
    fn normalized_lag_corr(buf: &[f64], lag: usize) -> f64 {
        if lag >= buf.len() {
            return 0.0;
        }
        let mut num = 0.0_f64;
        let mut energy_cur = 0.0_f64;
        let mut energy_lag = 0.0_f64;
        for (&cur, &shifted) in buf.iter().zip(&buf[lag..]) {
            num += cur * shifted;
            energy_cur += cur * cur;
            energy_lag += shifted * shifted;
        }
        num / (energy_cur * energy_lag).sqrt().max(1e-12)
    }

    #[test]
    fn two_mass_dsm_populates_cycle_state_and_lowers_high_band_periodicity() {
        let profile = SpeakerProfile::neutral_male();
        let sample_rate = 48_000.0_f64;
        let dt = (1.0 / sample_rate) as f32;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut glottis = TwoMassGlottis::new();
        let mut rng = Rng::new(404);
        let warmup = 7_200_usize;
        let count = 24_000_usize;
        let mut derivs = Vec::with_capacity(count);
        let mut deriv_sum = 0.0_f64;
        let mut stoch_sq_sum = 0.0_f64;
        let mut modal_fm = 0.0_f32;

        for idx in 0..(warmup + count) {
            let out = glottis.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
            let st = glottis.last_cycle_state();
            assert!(out.excitation.is_finite());
            assert!(st.flow_derivative.is_finite() && st.flow_derivative.abs() <= 2.5 + 1e-5);
            assert!(st.stochastic_glottal.is_finite());
            assert!(
                (MIN_MAX_VOICED_FREQ_HZ..=MAX_MAX_VOICED_FREQ_HZ).contains(&st.max_voiced_freq_hz),
                "max_voiced_freq_hz out of range: {}",
                st.max_voiced_freq_hz
            );
            if idx >= warmup {
                derivs.push(st.flow_derivative);
                deriv_sum += f64::from(st.flow_derivative);
                stoch_sq_sum += f64::from(st.stochastic_glottal).powi(2);
                modal_fm = st.max_voiced_freq_hz;
            }
        }

        let mean = (deriv_sum / (count as f64)).abs();
        let stoch_rms = (stoch_sq_sum / (count as f64)).sqrt();
        assert!(mean < 0.04, "DSM 3-mass derivative must be zero-DC: mean={mean:.5}");
        assert!(
            stoch_rms > 0.002,
            "DSM must populate non-trivial stochastic_glottal: rms={stoch_rms:.5}"
        );
        assert!(
            (2_600.0..=4_100.0).contains(&modal_fm),
            "modal 3-mass F_m should sit near ~3.4 kHz, got {modal_fm:.1} Hz"
        );

        let low_band = bandpass_filter_steady(&derivs, 500.0, 2.0, sample_rate);
        let high_band = bandpass_filter_steady(&derivs, 5_500.0, 3.0, sample_rate);

        // Detect actual self-oscillating period of the physical 3-mass ODE (80..=200 Hz).
        let mut best_lag = 400_usize;
        let mut low_corr = f64::NEG_INFINITY;
        for lag in 240_usize..=600_usize {
            let corr = normalized_lag_corr(&low_band, lag);
            if corr > low_corr {
                low_corr = corr;
                best_lag = lag;
            }
        }
        let high_corr = ((best_lag - 1)..=(best_lag + 1))
            .map(|lag| normalized_lag_corr(&high_band, lag))
            .fold(f64::NEG_INFINITY, f64::max);

        assert!(
            low_corr > 0.75,
            "500 Hz band must preserve strong voicing periodicity: low_corr={low_corr:.3} (lag={best_lag})"
        );
        assert!(
            high_corr < 0.35 && high_corr < low_corr - 0.40,
            "5.5 kHz band must drop periodicity sharply vs 500 Hz: low={low_corr:.3}, high={high_corr:.3}"
        );

        // Verify silence safety cleanly fades stochastic_glottal to exact zero.
        let silent = GlottalControl {
            voicing: 0.0,
            lung_pressure_pa: 0.0,
            ..ctrl
        };
        for _ in 0..480 {
            let _ = glottis.step(silent, &profile.anatomy, &profile.habits, &mut rng, dt);
        }
        assert!(
            glottis.last_cycle_state().stochastic_glottal.abs() < 1e-6,
            "silence must mute stochastic_glottal cleanly"
        );
    }

    #[test]
    fn dsm_max_voiced_freq_adapts_from_calm_conversational_to_projected_climax() {
        let base = DsmParams {
            rd: 0.85,
            breathiness: 0.05,
            vocal_effort: 0.50,
            phonation_tension: 0.0,
            epilarynx_twang: 0.24,
            age_years: 32.0,
            mucosal_ripple: 0.18,
            glottal_skew_bias: 0.0,
            startup_breathy_env: 0.0,
            voicing: 1.0,
            closure_gate: 0.5,
        };

        let modal_fm = compute_max_voiced_freq_hz(base);
        assert!(
            (modal_fm - DEFAULT_MAX_VOICED_FREQ_HZ).abs() < 1e-3,
            "neutral modal F_m should stay anchored at {DEFAULT_MAX_VOICED_FREQ_HZ} Hz, got {modal_fm:.1}"
        );

        let calm_fm = compute_max_voiced_freq_hz(DsmParams {
            rd: 1.15,
            breathiness: 0.08,
            vocal_effort: 0.34,
            phonation_tension: -0.10,
            epilarynx_twang: 0.20,
            ..base
        });
        assert!(
            (2_350.0..=2_950.0).contains(&calm_fm) && calm_fm < modal_fm - 350.0,
            "calm conversational voice should relax F_m into 2350..2950 Hz: calm={calm_fm:.1}, modal={modal_fm:.1}"
        );

        let climax_fm = compute_max_voiced_freq_hz(DsmParams {
            rd: 0.60,
            breathiness: 0.01,
            vocal_effort: 0.82,
            phonation_tension: 0.35,
            epilarynx_twang: 0.60,
            ..base
        });
        assert!(
            (3_600.0..=4_300.0).contains(&climax_fm) && climax_fm > modal_fm + 450.0,
            "projected emphatic climax should lift F_m into 3600..4300 Hz: climax={climax_fm:.1}, modal={modal_fm:.1}"
        );

        // Verify warmed DSM_JET_TILT_HZ maintains clean RMS power-matching and exact silence muting.
        let mut stage = DsmExcitationStage::new();
        let mut rng = Rng::new(707);
        let dt = 1.0 / 48_000.0_f32;
        let mut stoch_sq = 0.0_f64;
        for idx in 0..4_800_u32 {
            let phase = (f32::from(u16::try_from(idx % 400).unwrap_or(0)) / 400.0) * TAU;
            let pulse = (phase.sin() - 0.55 * (2.0 * phase).sin() + 0.25 * (32.0 * phase).sin())
                .clamp(-1.2, 1.2);
            let (voiced, stoch, fm) = stage.process(pulse, base, &mut rng, dt);
            assert!(voiced.is_finite() && stoch.is_finite());
            assert!((MIN_MAX_VOICED_FREQ_HZ..=MAX_MAX_VOICED_FREQ_HZ).contains(&fm));
            if idx >= 1_200 {
                stoch_sq += f64::from(stoch) * f64::from(stoch);
            }
        }
        assert!(
            (stoch_sq / 3_600.0).sqrt() > 0.005,
            "voiced DSM excitation must sustain stochastic upper-band energy"
        );

        let silent = DsmParams {
            voicing: 0.0,
            ..base
        };
        let (_, stoch_silent, _) = stage.process(0.0, silent, &mut rng, dt);
        assert!(
            stoch_silent.abs() < 1e-6,
            "silence must mute stochastic glottal jet to exact zero, got {stoch_silent}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn d4c_four_band_aperiodicity_lowers_midband_periodicity_while_preserving_low_band_and_silence()
    {
        let sr_hz = 48_000.0_f64;
        let dt = (1.0 / sr_hz) as f32;

        // 1. Verify exact flat unity-magnitude reconstruction across all 3 LR4 crossover corners.
        let mut split = Lr4BandSplit::new();
        let (fc1, fc2, fc3) = (966.0_f64, 2_139.0_f64, 3_450.0_f64);
        split.set_cutoffs(fc1, fc2, fc3, sr_hz);
        for &probe_hz in &[250.0_f64, fc1, 1_400.0, fc2, 2_500.0, fc3, 6_000.0] {
            let mut probe_split = split;
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            for n in 0..4_000_usize {
                let x = (std::f64::consts::TAU * probe_hz * (n as f64) / sr_hz).sin();
                let [b0, b1, b2, b3] = probe_split.process_all(x);
                let y = b0 + b1 + b2 + b3;
                if n >= 1_200 {
                    in_sq += x * x;
                    out_sq += y * y;
                }
            }
            let gain = (out_sq / in_sq.max(1e-12)).sqrt();
            assert!(
                (gain - 1.0).abs() < 0.01,
                "4-band LR4 sum must reconstruct flat magnitude at {probe_hz:.1} Hz, got gain={gain:.4}"
            );
        }

        // 2. Compare conversational vs pressed/projected voice regimes on a rich 120 Hz pulse train.
        let period_len = 400_usize; // Exact 48_000 / 120 samples per cycle.
        let mut period_table = [0.0_f32; 400];
        for (idx, slot) in period_table.iter_mut().enumerate() {
            let phase = ((idx as f64) / (period_len as f64)) * std::f64::consts::TAU;
            let mut sum = 0.0_f64;
            for harmonic in 1_u32..=65_u32 {
                let k = f64::from(harmonic);
                let sign = if harmonic.is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                sum += sign * (k * phase).sin() / k.sqrt();
            }
            *slot = (sum * 0.14) as f32;
        }

        let conv_params = DsmParams {
            rd: 1.05,
            breathiness: 0.07,
            vocal_effort: 0.48,
            phonation_tension: 0.0,
            epilarynx_twang: 0.24,
            age_years: 32.0,
            mucosal_ripple: 0.18,
            glottal_skew_bias: 0.0,
            startup_breathy_env: 0.0,
            voicing: 1.0,
            closure_gate: 0.5,
        };
        let pressed_params = DsmParams {
            rd: 0.60,
            breathiness: 0.01,
            vocal_effort: 0.85,
            phonation_tension: 0.45,
            epilarynx_twang: 0.65,
            ..conv_params
        };

        let breathy_params = DsmParams {
            rd: 1.55,
            breathiness: 0.22,
            vocal_effort: 0.24,
            phonation_tension: -0.40,
            epilarynx_twang: 0.14,
            ..conv_params
        };

        let a_conv = compute_band_aperiodicity(conv_params);
        let a_pressed = compute_band_aperiodicity(pressed_params);
        let a_breathy = compute_band_aperiodicity(breathy_params);
        assert!(
            a_conv[0] <= 0.12 && a_conv[1] <= 0.34,
            "modal/conversational D4C aperiodicity must stay clean in Bands 1-2: conv={a_conv:?}"
        );
        assert!(
            a_conv[0] > a_pressed[0] + 0.05 && a_conv[1] > a_pressed[1] + 0.14,
            "conversational D4C aperiodicity must exceed pressed in Bands 1-2: conv={a_conv:?}, pressed={a_pressed:?}"
        );
        assert!(
            a_breathy[0] > a_conv[0] + 0.12 && a_breathy[1] > a_conv[1] + 0.20,
            "breathy D4C aperiodicity must rise smoothly above conversational in Bands 1-2: breathy={a_breathy:?}, conv={a_conv:?}"
        );
        let conv_band3_ap = a_conv[2];
        assert!(
            conv_band3_ap >= 0.99,
            "modal/conversational Band 3 aperiodicity must stay purely stochastic (1.0), got {conv_band3_ap:.3}"
        );

        let run_regime = |params: DsmParams| -> [f64; 4] {
            let mut stage = DsmExcitationStage::new();
            let mut rng = Rng::new(9_001);
            let warmup = 4_800_usize;
            let count = 24_000_usize;
            let mut out = Vec::with_capacity(count);
            for idx in 0..(warmup + count) {
                let cyc = idx % period_len;
                let gate = 0.5 + 0.5 * (TAU * (cyc as f32) / (period_len as f32)).cos();
                let step_params = DsmParams {
                    closure_gate: gate,
                    ..params
                };
                let (voiced, stoch, _) = stage.process(period_table[cyc], step_params, &mut rng, dt);
                assert!(voiced.is_finite() && stoch.is_finite());
                if idx >= warmup {
                    out.push(voiced);
                }
            }
            let low_band = normalized_lag_corr(
                &bandpass_filter_steady(&out, 500.0, 2.0, sr_hz),
                period_len,
            );
            let mid_lo_band = normalized_lag_corr(
                &bandpass_filter_steady(&out, 1_200.0, 2.5, sr_hz),
                period_len,
            );
            let mid_hi_band = normalized_lag_corr(
                &bandpass_filter_steady(&out, 2_000.0, 2.5, sr_hz),
                period_len,
            );
            let high_band = normalized_lag_corr(
                &bandpass_filter_steady(&out, 5_500.0, 3.0, sr_hz),
                period_len,
            );
            [low_band, mid_lo_band, mid_hi_band, high_band]
        };

        let conv_corr = run_regime(conv_params);
        let pressed_corr = run_regime(pressed_params);
        let breathy_corr = run_regime(breathy_params);

        assert!(
            conv_corr[0] > 0.85 && pressed_corr[0] > 0.85 && breathy_corr[0] > 0.85,
            "500 Hz periodicity must stay > 0.85 across regimes: conv={:.3}, pressed={:.3}, breathy={:.3}",
            conv_corr[0],
            pressed_corr[0],
            breathy_corr[0]
        );
        assert!(
            conv_corr[1] > 0.85 && conv_corr[2] > 0.72,
            "modal/conversational 1.2-2.0 kHz vowels must retain crisp harmonic clarity: 1.2k={:.3}, 2.0k={:.3}",
            conv_corr[1],
            conv_corr[2]
        );
        assert!(
            breathy_corr[1] < pressed_corr[1] - 0.08 && breathy_corr[2] < pressed_corr[2] - 0.15,
            "breathy voice must lower 1.2-2.0 kHz periodicity vs pressed: breathy=({:.3}, {:.3}), pressed=({:.3}, {:.3})",
            breathy_corr[1],
            breathy_corr[2],
            pressed_corr[1],
            pressed_corr[2]
        );
        assert!(
            conv_corr[3] < 0.24,
            "5.5 kHz periodicity must remain strictly < 0.24: conv={:.3}",
            conv_corr[3]
        );

        // 3. Verify exact 0.0 stochastic output in silence.
        let mut stage = DsmExcitationStage::new();
        let mut rng = Rng::new(7);
        let silent = DsmParams {
            voicing: 0.0,
            ..conv_params
        };
        for _ in 0..480 {
            let (voiced, stoch, _) = stage.process(0.0, silent, &mut rng, dt);
            assert!(voiced.abs() < 1e-6 && stoch.abs() < 1e-6);
        }
    }

    #[test]
    fn stochastic_allpass_phase_scatter_decorrelates_upper_cycles_preserving_rms_and_zero_dc() {
        let sr_hz = 48_000.0_f64;
        let dt64 = 1.0 / sr_hz;
        let period_len = 400_usize; // Exact 120 Hz at 48 kHz.

        let mut upper_period = [0.0_f64; 400];
        let mut low_period = [0.0_f64; 400];
        for (idx, (upper_slot, low_slot)) in
            upper_period.iter_mut().zip(&mut low_period).enumerate()
        {
            let phase = ((idx as f64) / (period_len as f64)) * std::f64::consts::TAU;
            // Upper-band harmonic cluster sitting inside `phase_ap[1..4]` (1.68..3.36 kHz).
            *upper_slot = 0.28 * (14.0 * phase).sin()
                + 0.25 * (18.0 * phase).sin()
                + 0.24 * (20.0 * phase).sin()
                + 0.22 * (24.0 * phase).sin()
                + 0.20 * (28.0 * phase).sin();
            // Clean 480 Hz fundamental-region probe protected by static `phase_ap[0]`.
            *low_slot = 0.6 * (4.0 * phase).sin();
        }

        let warmup = 4_800_usize;
        let count = 28_800_usize;

        let run_scatter = |table: &[f64; 400]| -> (f64, f64, f64, f64, f64) {
            let mut stage = DsmExcitationStage::new();
            stage.smoothed_a = [0.48, 0.75, 0.94];
            stage.update_filters(sr_hz, 0.18, 0.0);
            let mut rng = Rng::new(3_141);

            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            let mut out_sum = 0.0_f64;
            let mut steady = Vec::with_capacity(count);
            for idx in 0..(warmup + count) {
                let x = table[idx % period_len];
                let y = stage.process_phase_dispersion(x, sr_hz, dt64, &mut rng);
                assert!(y.is_finite());
                if idx >= warmup {
                    in_sq += x * x;
                    out_sq += y * y;
                    out_sum += y;
                    steady.push(y);
                }
            }
            let rms_ratio = (out_sq / in_sq.max(1e-12)).sqrt();
            let dc_mean = (out_sum / (count as f64)).abs();
            let single_lag_corr = normalized_lag_corr(&steady, period_len);
            let double_lag_corr = normalized_lag_corr(&steady, period_len * 2);
            (
                rms_ratio,
                dc_mean,
                single_lag_corr,
                double_lag_corr,
                stage.cached_ap_hz[0],
            )
        };

        let (upper_rms_ratio, upper_dc, upper_lag_one, upper_lag_two, ap0_hz) =
            run_scatter(&upper_period);
        let (low_rms_ratio, low_dc, low_lag_one, _, _) = run_scatter(&low_period);

        assert!(
            (ap0_hz - DSM_ALLPASS_BASE_HZ[0]).abs() < 1e-6,
            "phase_ap[0] at 850 Hz must remain rock-steady, got {ap0_hz:.2} Hz"
        );
        assert!(
            (upper_rms_ratio - 1.0).abs() < 0.03 && (low_rms_ratio - 1.0).abs() < 0.02,
            "unity-magnitude stochastic allpass must preserve RMS energy: upper={upper_rms_ratio:.4}, low={low_rms_ratio:.4}"
        );
        assert!(
            upper_dc < 1e-3 && low_dc < 1e-3,
            "stochastic allpass phase scatter must add zero DC: upper={upper_dc:.6}, low={low_dc:.6}"
        );
        assert!(
            upper_lag_one < 0.994 && upper_lag_two < 0.988 && upper_lag_two < upper_lag_one,
            "upper-band stochastic phase scatter must gently decorrelate consecutive cycles: t0={upper_lag_one:.4}, 2t0={upper_lag_two:.4}"
        );
        assert!(
            low_lag_one > 0.98,
            "low-band 480 Hz periodicity must stay rock-steady under upper phase scatter: low_t0={low_lag_one:.4}"
        );
    }

    #[test]
    fn modal_vowel_preserves_high_midband_clarity_and_stochastic_high_band() {
        let sr_hz = 48_000.0_f64;
        let dt = (1.0 / sr_hz) as f32;
        let period_len = 240_usize; // Exact 200 Hz female vowel pitch at 48 kHz.

        // Realistic -9 dB/oct glottal-like harmonic slope (`1 / k^1.5`) so Band 3 doesn't
        // artificially swamp a 2nd-order 2.4 kHz probe with flat ultrasonic noise.
        let mut period_table = [0.0_f32; 240];
        for (idx, slot) in period_table.iter_mut().enumerate() {
            let phase = ((idx as f64) / (period_len as f64)) * std::f64::consts::TAU;
            let mut sum = 0.0_f64;
            for harmonic in 1_u32..=40_u32 {
                let k = f64::from(harmonic);
                let sign = if harmonic.is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                sum += sign * (k * phase).sin() / (k * k.sqrt());
            }
            *slot = (sum * 0.45) as f32;
        }

        // Elena-like modal female vowel parameters (`Rd = 1.03, breath = 0.082, effort = 0.53`).
        let elena_params = DsmParams {
            rd: 1.03,
            breathiness: 0.082,
            vocal_effort: 0.53,
            phonation_tension: 0.02,
            epilarynx_twang: 0.21,
            age_years: 30.0,
            mucosal_ripple: 0.18,
            glottal_skew_bias: 0.06,
            startup_breathy_env: 0.0,
            voicing: 1.0,
            closure_gate: 0.5,
        };
        let a_elena = compute_band_aperiodicity(elena_params);
        assert!(
            a_elena[0] <= 0.12 && a_elena[1] <= 0.34 && (a_elena[2] - 1.0).abs() < 1e-6,
            "modal female vowel D4C weights must keep Bands 1-2 clean and Band 3 stochastic: {a_elena:?}"
        );

        let mut stage = DsmExcitationStage::new();
        let mut rng = Rng::new(4_242);
        let warmup = 4_800_usize;
        let count = 24_000_usize;
        let mut out = Vec::with_capacity(count);
        for idx in 0..(warmup + count) {
            let cyc = idx % period_len;
            let gate = 0.5 + 0.5 * (TAU * (cyc as f32) / (period_len as f32)).cos();
            let step_params = DsmParams {
                closure_gate: gate,
                ..elena_params
            };
            let (voiced, _, _) = stage.process(period_table[cyc], step_params, &mut rng, dt);
            if idx >= warmup {
                out.push(voiced);
            }
        }

        let band1_corr = normalized_lag_corr(
            &bandpass_filter_steady(&out, 1_400.0, 2.5, sr_hz),
            period_len,
        );
        let band2_corr = normalized_lag_corr(
            &bandpass_filter_steady(&out, 2_400.0, 2.5, sr_hz),
            period_len,
        );
        let high_corr = normalized_lag_corr(
            &bandpass_filter_steady_4pole(&out, 5_500.0, 3.0, sr_hz),
            period_len,
        );
        assert!(
            band1_corr > 0.88 && band2_corr > 0.78,
            "modal female 1.4-2.4 kHz harmonics must stay crystal clear: b1={band1_corr:.3}, b2={band2_corr:.3}"
        );
        assert!(
            high_corr < 0.25,
            "5.5 kHz band must stay genuinely stochastic: corr={high_corr:.3}"
        );
    }

    #[test]
    fn two_mass_pitch_servo_tracks_male_and_female_f0_and_post_gci_gate() {
        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;

        let measure_tracked_f0 = |mut prof: SpeakerProfile, target_f0_hz: f32| -> (f32, f32) {
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.fry_tendency = 0.0;
            prof.habits.breathiness = 0.04;

            let mut g = TwoMassGlottis::new();
            let mut rng = Rng::new(2_027);
            let ctrl = GlottalControl {
                target_f0_hz,
                lung_pressure_pa: 920.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };

            let warmup = 9_702_usize; // ~220 ms for cricothyroid servo convergence
            let len = 15_435_usize; // ~350 ms steady measurement window
            let mut flows = Vec::with_capacity(len);
            for idx in 0..(warmup + len) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite() && out.volume_velocity_cm3_s.is_finite());
                if idx >= warmup {
                    flows.push(out.volume_velocity_cm3_s);
                }
            }

            let min_f = flows.iter().copied().fold(f32::INFINITY, f32::min);
            let max_f = flows.iter().copied().fold(0.0_f32, f32::max);
            assert!(max_f - min_f > 30.0, "expected strong self-oscillation");
            let thresh = f32::midpoint(min_f, max_f);
            let min_gap = (sample_rate * 0.45 / target_f0_hz).round() as usize;
            let mut crossings = Vec::new();
            let mut last_idx = 0_usize;
            for i in 1..flows.len() {
                if flows[i - 1] < thresh
                    && flows[i] >= thresh
                    && (crossings.is_empty() || i - last_idx >= min_gap)
                {
                    let frac = (thresh - flows[i - 1]) / (flows[i] - flows[i - 1]).max(1e-6);
                    crossings.push((i as f32) - 1.0 + frac);
                    last_idx = i;
                }
            }
            assert!(crossings.len() >= 12, "too few cycles detected at {target_f0_hz} Hz");
            let avg_period =
                (crossings[crossings.len() - 1] - crossings[0]) / ((crossings.len() - 1) as f32);
            (sample_rate / avg_period, g.q_pitch_trim)
        };

        let (male_f0, male_trim) = measure_tracked_f0(SpeakerProfile::neutral_male(), 105.0);
        let (female_f0, female_trim) = measure_tracked_f0(SpeakerProfile::neutral_female(), 205.0);

        let male_err = (male_f0 - 105.0).abs() / 105.0;
        let female_err = (female_f0 - 205.0).abs() / 205.0;
        assert!(
            male_err <= 0.06,
            "male 105 Hz pitch servo must track within ±6%: got {male_f0:.2} Hz (err={:.2}%, trim={male_trim:.3})",
            male_err * 100.0
        );
        assert!(
            female_err <= 0.06,
            "female 205 Hz pitch servo must track within ±6%: got {female_f0:.2} Hz (err={:.2}%, trim={female_trim:.3})",
            female_err * 100.0
        );
        assert!(
            (0.32..=2.10).contains(&male_trim) && (0.32..=2.10).contains(&female_trim),
            "pitch servo trim must remain within physical bounds: male={male_trim:.3}, female={female_trim:.3}"
        );
    }

    #[test]
    fn continuum_glottis_self_oscillates_with_anterior_to_posterior_zipper_lag() {
        let mut prof = SpeakerProfile::neutral_male();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.fry_tendency = 0.0;
        prof.habits.breathiness = 0.03;

        let dt = 1.0 / 44_100.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 920.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut glottis = ContinuumGlottis::new();
        let mut rng = Rng::new(2_030);
        let warmup = 6_615_usize;
        let count = 11_025_usize;

        let mut max_flow = 0.0_f32;
        let mut min_flow = f32::MAX;
        let mut deriv_sum = 0.0_f64;
        let mut ant_x1 = Vec::with_capacity(count);
        let mut post_x1 = Vec::with_capacity(count);
        let mut ant_close = Vec::with_capacity(count);
        let mut post_close = Vec::with_capacity(count);

        for idx in 0..(warmup + count) {
            let out = glottis.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            let deriv = glottis.last_flow_derivative();
            let closure = glottis.ribbon_closure_profile();
            assert!(out.excitation.is_finite() && out.volume_velocity_cm3_s.is_finite());
            assert!(deriv.is_finite() && deriv.abs() <= 2.5 + 1e-5);
            for &c_val in &closure {
                assert!((0.0..=1.0).contains(&c_val), "closure out of [0,1]: {c_val}");
            }
            if idx >= warmup {
                max_flow = max_flow.max(out.volume_velocity_cm3_s);
                min_flow = min_flow.min(out.volume_velocity_cm3_s);
                deriv_sum += f64::from(deriv);
                ant_x1.push(glottis.strips[2].x1);
                post_x1.push(glottis.strips[9].x1);
                ant_close.push(closure[2]);
                post_close.push(closure[9]);
            }
        }

        assert!(
            max_flow > 50.0 && max_flow - min_flow > 25.0,
            "ContinuumGlottis must self-oscillate strongly: min={min_flow:.1}, max={max_flow:.1}"
        );
        let dc_mean = (deriv_sum / (count as f64)).abs();
        assert!(
            dc_mean < 0.05,
            "ContinuumGlottis flow_derivative must stay zero-DC: mean={dc_mean:.5}"
        );

        let (disp_lag, disp_corr) = cross_corr_lag_samples(&ant_x1, &post_x1, 120);
        let (close_lag, close_corr) = cross_corr_lag_samples(&ant_close, &post_close, 120);
        assert!(
            disp_lag > 0 && disp_corr > 0.55,
            "anterior strip must lead posterior strip in displacement (zipper wave): lag={disp_lag}, corr={disp_corr:.3}"
        );
        assert!(
            close_lag > 0 && close_corr > 0.45,
            "anterior strip must close before posterior strip (zipper closure): lag={close_lag}, corr={close_corr:.3}"
        );
    }

    #[test]
    fn continuum_glottis_pitch_servo_tracks_75_to_350hz_and_strouhal_jet_is_physical() {
        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;

        let measure = |mut prof: SpeakerProfile, target_f0_hz: f32| -> (f32, f32, f32) {
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.fry_tendency = 0.0;
            prof.habits.breathiness = 0.03;

            let mut glottis = ContinuumGlottis::new();
            let mut rng = Rng::new(3_031);
            let ctrl = GlottalControl {
                target_f0_hz,
                lung_pressure_pa: 940.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };

            let warmup = 13_230_usize; // ~300 ms servo convergence
            let len = 15_435_usize; // ~350 ms measurement window
            let mut flows = Vec::with_capacity(len);
            let mut jet_sq_sum = 0.0_f64;
            let mut st_hz_min = f32::INFINITY;
            let mut st_hz_max = 0.0_f32;
            for idx in 0..(warmup + len) {
                let out = glottis.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite() && out.volume_velocity_cm3_s.is_finite());
                let st_hz = glottis.last_strouhal_hz();
                assert!(
                    (400.0..=4_800.0).contains(&st_hz),
                    "Strouhal frequency out of band 400..=4800 Hz: {st_hz}"
                );
                if idx >= warmup {
                    flows.push(out.volume_velocity_cm3_s);
                    let jet = f64::from(glottis.last_strouhal_jet());
                    jet_sq_sum += jet * jet;
                    st_hz_min = st_hz_min.min(st_hz);
                    st_hz_max = st_hz_max.max(st_hz);
                }
            }

            let min_f = flows.iter().copied().fold(f32::INFINITY, f32::min);
            let max_f = flows.iter().copied().fold(0.0_f32, f32::max);
            assert!(max_f - min_f > 20.0, "expected oscillation at {target_f0_hz} Hz");
            let thresh = f32::midpoint(min_f, max_f);
            let min_gap = (sample_rate * 0.45 / target_f0_hz).round() as usize;
            let mut crossings = Vec::new();
            let mut last_idx = 0_usize;
            for i in 1..flows.len() {
                if flows[i - 1] < thresh
                    && flows[i] >= thresh
                    && (crossings.is_empty() || i - last_idx >= min_gap)
                {
                    let frac = (thresh - flows[i - 1]) / (flows[i] - flows[i - 1]).max(1e-6);
                    crossings.push((i as f32) - 1.0 + frac);
                    last_idx = i;
                }
            }
            assert!(crossings.len() >= 10, "too few cycles at {target_f0_hz} Hz");
            let avg_period =
                (crossings[crossings.len() - 1] - crossings[0]) / ((crossings.len() - 1) as f32);
            let jet_rms = (jet_sq_sum / (len as f64)).sqrt() as f32;
            (sample_rate / avg_period, jet_rms, st_hz_max - st_hz_min)
        };

        for (prof, target) in [
            (SpeakerProfile::neutral_male(), 80.0_f32),
            (SpeakerProfile::neutral_male(), 120.0_f32),
            (SpeakerProfile::neutral_female(), 210.0_f32),
            (SpeakerProfile::neutral_female(), 330.0_f32),
        ] {
            let (measured_f0, jet_rms, st_span) = measure(prof, target);
            let rel_err = (measured_f0 - target).abs() / target;
            assert!(
                rel_err <= 0.05,
                "ContinuumGlottis pitch servo must track {target} Hz within ±5%: got {measured_f0:.2} Hz (err={:.2}%)",
                rel_err * 100.0
            );
            assert!(
                jet_rms > 0.000_5 && st_span >= 20.0,
                "Strouhal vortex-shedding jet must sweep and excite energy at {target} Hz: rms={jet_rms:.6}, span={st_span:.1} Hz"
            );
        }

        // Verify Strouhal jet decays to silence when lungs are silent / glottis unvoiced.
        let prof = SpeakerProfile::neutral_male();
        let mut g_silent = ContinuumGlottis::new();
        let mut rng = Rng::new(7);
        let silent = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 0.0,
            voicing: 0.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        for _ in 0..1_000 {
            let _ = g_silent.step(silent, &prof.anatomy, &prof.habits, &mut rng, dt);
        }
        assert!(
            g_silent.last_strouhal_jet().abs() < 1e-6,
            "Strouhal jet must remain silent when lung pressure is zero"
        );
    }

    #[test]
    fn two_mass_and_continuum_bidirectional_subglottal_coupling_is_physical_and_passive_in_silence()
    {
        let mut prof = SpeakerProfile::neutral_male();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.fry_tendency = 0.0;

        let dt = 1.0 / 44_100.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 900.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mean_two_mass = |sub_bwd_pa: f32| -> f64 {
            let mut g = TwoMassGlottis::new();
            g.set_subglottal_bwd_pa(sub_bwd_pa);
            let mut rng = Rng::new(64);
            let mut sum = 0.0_f64;
            for _ in 0..4_410 {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                sum += f64::from(out.volume_velocity_cm3_s);
            }
            sum / 4_410.0
        };
        let tm_neg = mean_two_mass(-350.0);
        let tm_zero = mean_two_mass(0.0);
        let tm_pos = mean_two_mass(350.0);
        assert!(
            tm_pos > tm_zero * 1.04 && tm_neg < tm_zero * 0.96,
            "TwoMassGlottis subglottal_bwd_pa must bidirectionally modulate flow: neg={tm_neg:.1}, zero={tm_zero:.1}, pos={tm_pos:.1}"
        );

        let mean_continuum = |sub_bwd_pa: f32| -> f64 {
            let mut g = ContinuumGlottis::new();
            g.set_subglottal_bwd_pa(sub_bwd_pa);
            let mut rng = Rng::new(64);
            let mut sum = 0.0_f64;
            for _ in 0..4_410 {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                sum += f64::from(out.volume_velocity_cm3_s);
            }
            sum / 4_410.0
        };
        let cm_neg = mean_continuum(-350.0);
        let cm_zero = mean_continuum(0.0);
        let cm_pos = mean_continuum(350.0);
        assert!(
            cm_pos > cm_zero * 1.04 && cm_neg < cm_zero * 0.96,
            "ContinuumGlottis subglottal_bwd_pa must bidirectionally modulate flow: neg={cm_neg:.1}, zero={cm_zero:.1}, pos={cm_pos:.1}"
        );

        // Strictly passive when lungs are silent (`lung_pressure_pa == 0.0`).
        let mut g_passive = ContinuumGlottis::new();
        g_passive.set_subglottal_bwd_pa(600.0);
        let mut rng = Rng::new(11);
        let silent = GlottalControl {
            lung_pressure_pa: 0.0,
            voicing: 0.0,
            ..ctrl
        };
        for _ in 0..200 {
            let out = g_passive.step(silent, &prof.anatomy, &prof.habits, &mut rng, dt);
            assert!(out.volume_velocity_cm3_s.abs() < 1e-6);
        }
    }

    #[test]
    fn dsm_strengthened_allpass_dispersion_lowers_impulsive_crest_factor_with_unity_rms() {
        let sr_hz = 48_000.0_f64;
        let dt64 = 1.0 / sr_hz;
        let period_len = 400_usize; // Exact 120 Hz at 48 kHz.

        // Coherently phase-aligned 35-harmonic pulse train (mimicking raw impulsive glottal closure).
        let mut pulse = [0.0_f64; 400];
        let mut in_sq = 0.0_f64;
        let mut in_peak = 0.0_f64;
        for (idx, slot) in pulse.iter_mut().enumerate() {
            let phase = ((idx as f64) / (period_len as f64)) * std::f64::consts::TAU;
            let mut sum = 0.0_f64;
            for h in 1_u32..=35_u32 {
                let k = f64::from(h);
                let env = 1.0 / ((1.0 + (k / 1.85).powi(2)) * (1.0 + (k * 120.0 / 900.0).powi(2))).sqrt();
                sum += env * (k * phase).cos();
            }
            *slot = sum;
            in_sq += sum * sum;
            in_peak = in_peak.max(sum.abs());
        }
        let in_rms = (in_sq / (period_len as f64)).sqrt();
        let in_crest = in_peak / in_rms;

        let mut stage = DsmExcitationStage::new();
        stage.update_filters(sr_hz, 0.18, 0.0);
        let mut rng = Rng::new(777);
        let warmup = 4_800_usize;
        let count = 16_000_usize;
        let mut out_sq = 0.0_f64;
        let mut out_sum = 0.0_f64;
        let mut out_peak = 0.0_f64;
        for idx in 0..(warmup + count) {
            let y = stage.process_phase_dispersion(pulse[idx % period_len], sr_hz, dt64, &mut rng);
            assert!(y.is_finite());
            if idx >= warmup {
                out_sq += y * y;
                out_sum += y;
                out_peak = out_peak.max(y.abs());
            }
        }
        let out_rms = (out_sq / (count as f64)).sqrt();
        let out_crest = out_peak / out_rms.max(1e-12);
        let out_dc = (out_sum / (count as f64)).abs();
        let rms_ratio = out_rms / in_rms.max(1e-12);

        assert!(
            (rms_ratio - 1.0).abs() < 0.03,
            "allpass dispersion must preserve unity RMS: ratio={rms_ratio:.4}"
        );
        assert!(out_dc < 1e-3, "allpass dispersion must remain zero-DC: dc={out_dc:.6}");
        assert!(
            out_crest < in_crest * 0.88,
            "strengthened phase dispersion must break coherent peak alignment: in_crest={in_crest:.3}, out_crest={out_crest:.3}"
        );
    }
}
