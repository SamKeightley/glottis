//! Fant's (1995/1997) `Rd`-parameterized Liljencrants–Fant (LF) glottal source model
//! with Rothenberg (1981) / Alku `NAQ` glottal skewing, Titze (1988) `C¹`-continuous vertical
//! mucosal-wave ripple, bidirectional subglottal–supraglottal impedance, living multi-cycle QCP
//! glottal residual manifold, arytenoid adduction with wet mucosal peel-off & glottal-stop `[ʔ]`
//! constriction, multi-effort wavetable crossfading, left/right asymmetry bifurcations, emotional
//! tremor, singing vibrato, vocal fatigue, gas-density aerodynamics, tri-source avian syrinx
//! chords, and Tuvan Kargyraa period-2 ventricular subharmonics.

use std::f32::consts::{PI, TAU};

use crate::glottis::{
    Biquad64, DEFAULT_MAX_VOICED_FREQ_HZ, DsmParams, GlottalControl, GlottalCycleState,
    GlottalOutput, GlottalVoiceQuality, aerodynamic_soft_bound, compute_max_voiced_freq_hz,
    klatt_tilt_pole,
};
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits, WallMaterial};
use crate::rng::{PinkNoise, Rng};

/// Reference warm humid air density (g/cm³) for gas-density aerodynamic flow scaling.
const RHO_AIR: f32 = 0.001_14;
/// Default estimated vocal-tract first formant frequency `F1` in Hz for Titze (2008) coupling.
const DEFAULT_TRACT_F1_HZ: f32 = 550.0;
/// Fixed normalized glottal closure instant (GCI) anchor (`φ = 0.60`, bin `77` of `128`)
/// used for `te`-warped direct glottal derivative wavetable lookup.
const GCI_PHASE: f32 = 0.60;
/// Exact discrete bin phase (`77 / 128 ≈ 0.6015625`) anchoring the QCP GCI trough at bin `77`.
const GCI_BIN_PHASE: f64 = 77.0 / 128.0;
/// Maximum number of distinct glottal residual cycles stored in a [`GlottalManifold`].
const MAX_MANIFOLD_CYCLES: usize = 32;
/// Number of organically distinct cycles synthesized by [`GlottalManifold::for_profile`].
const PROFILE_MANIFOLD_CYCLES: usize = 16;
/// Maximum number of glottal harmonics synthesized by [`HnmHarmonicNoiseSource`].
const HNM_MAX_HARMONICS: usize = 64;
/// Harmonic spectral-envelope & 4-band aspiration refresh interval in seconds (`0.5 ms`).
const HNM_UPDATE_HOP_S: f32 = 0.000_5;
/// Calibrated RMS gain matching `LfGlottis`'s canonical `~0.18–0.24` modal flow-derivative scale
/// for exact consonant-to-vowel loudness balance in `FormantTract::step_hires`.
const HNM_CALIB_GAIN: f32 = 0.228;
/// Center frequencies (Hz) of the 4 pitch-synchronous stochastic glottal aspiration bands
/// spanning `[0–1k, 1–2.5k, 2.5–4.5k, 4.5–10k]`.
const HNM_NOISE_BAND_HZ: [f64; 4] = [550.0, 1_650.0, 3_300.0, 6_200.0];
/// Quality factors (`Q`) of the 4 cascaded 4-pole stochastic glottal aspiration bandpass filters.
const HNM_NOISE_BAND_Q: [f64; 4] = [0.80, 0.95, 1.05, 0.90];
/// Expected RMS of the pitch-synchronous open-phase modulation `0.62 + 0.58 * open_phase_norm`
/// over a modal glottal cycle for exact per-band harmonic + noise power conservation.
const HNM_PS_MOD_RMS: f32 = 0.842;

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
/// Strictly `0.0` for normal modal speech (`F0 <= 240 Hz` against `F1 >= 300 Hz`), activating as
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

/// Complete modulation parameters for recomputing exact analytical [`LfCycleCoeffs`].
#[derive(Debug, Clone, Copy)]
struct LfCycleMod {
    rd: f32,
    skew_mod: f32,
    oq_override: Option<f32>,
    sq_override: Option<f32>,
    oq_offset: f32,
    sq_offset: f32,
    ra_scale: f32,
    glottal_skew_bias: f32,
    mucosal_ripple: f32,
}

/// Precomputed exact analytical Fant LF glottal-cycle coefficients cached per pitch period.
///
/// Guarantees `C¹` continuity of glottal volume velocity `U_g(phase)` across the glottal
/// closure instant `t_e` and cycle boundaries (`0`, `1`), eliminating artificial sawtooth
/// corners and producing the true physical `-12 dB/oct` return-phase spectral roll-off above
/// `f_a = F0 / (2π R_a)`.
#[derive(Debug, Clone, Copy)]
struct LfCycleCoeffs {
    /// Peak volume-velocity time `t_p` in `(0, t_e)`.
    tp: f32,
    /// Glottal closure instant `t_e` in `(t_p, 1)`.
    te: f32,
    /// Opening/closing angular frequency `ω_g = π / t_p`.
    omega_g: f32,
    /// Exponential growth rate `α` solving exact LF area balance `U_g(t_e⁻) = U_g(t_e⁺)`.
    alpha: f32,
    /// Return-phase exponential decay rate `ε` solving `1 - exp(-ε (1 - t_e)) = ε t_a`.
    epsilon: f32,
    /// Cached `-sin(ω_g t_e)` (> 0) denominator for the opening/closing integral.
    neg_sin_te: f32,
    /// Cached `1 / (1 - exp(-ε (1 - t_e)))` for the return-phase integral.
    inv_one_minus_exp_tb: f32,
    /// Cached `exp(-ε (1 - t_e))` for the return-phase integral.
    exp_neg_eps_tb: f32,
    /// Normalization reciprocal `1 / U_g(t_p)` so peak flow equals `1.0`.
    inv_peak: f32,
    /// Titze (1988) open-phase vertical mucosal-wave ripple amplitude (`0.06 * mucosal_ripple`).
    ripple_amp: f32,
    /// Cached `Rd` parameter used to build these coefficients.
    cached_rd: f32,
    /// Cached per-cycle `Rk` skew offset used to build these coefficients.
    cached_skew: f32,
    /// Cached optional explicit open-quotient override (`OQ = t_e`).
    cached_oq: Option<f32>,
    /// Cached optional explicit speed-quotient override (`SQ = t_p / (t_e - t_p)`).
    cached_sq: Option<f32>,
    /// Cached additive open-quotient offset from phonation tension & neuromuscular drift.
    cached_oq_offset: f32,
    /// Cached additive speed-quotient offset from Laver phonation tension.
    cached_sq_offset: f32,
    /// Cached per-cycle return-phase `Ra`/`Ta` micro-perturbation multiplier.
    cached_ra_scale: f32,
    /// Cached speaker-level Rothenberg/Alku `NAQ` glottal skew bias (`-0.25..=0.25`).
    cached_skew_bias: f32,
    /// Cached speaker-level Titze mucosal-wave ripple strength (`0.0..=1.0`).
    cached_mucosal_ripple: f32,
}

impl LfCycleCoeffs {
    /// Creates default modal-voice (`Rd = 1.0`) LF cycle coefficients.
    const fn uninitialized() -> Self {
        Self {
            tp: 0.42,
            te: 0.56,
            omega_g: PI / 0.42,
            alpha: 3.0,
            epsilon: 26.0,
            neg_sin_te: 0.88,
            inv_one_minus_exp_tb: 1.0,
            exp_neg_eps_tb: 0.0,
            inv_peak: 4.5,
            ripple_amp: 0.0,
            cached_rd: -1.0,
            cached_skew: 0.0,
            cached_oq: None,
            cached_sq: None,
            cached_oq_offset: 0.0,
            cached_sq_offset: 0.0,
            cached_ra_scale: 1.0,
            cached_skew_bias: 0.0,
            cached_mucosal_ripple: 0.0,
        }
    }

    /// Recomputes exact analytical LF parameters whenever `rd`, `skew_mod`, `oq_override`, or
    /// `sq_override` changes, guaranteeing `C¹` continuity and zero-DC derivative for every
    /// `(OQ, SQ, Rd)` combination.
    #[cfg(test)]
    fn update(
        &mut self,
        rd: f32,
        skew_mod: f32,
        oq_override: Option<f32>,
        sq_override: Option<f32>,
    ) {
        self.update_modulated(LfCycleMod {
            rd,
            skew_mod,
            oq_override,
            sq_override,
            oq_offset: 0.0,
            sq_offset: 0.0,
            ra_scale: 1.0,
            glottal_skew_bias: 0.0,
            mucosal_ripple: 0.0,
        });
    }

    /// Recomputes exact analytical LF parameters incorporating phonation-tension / neuromuscular
    /// `OQ`/`SQ` offsets, Rothenberg `glottal_skew_bias`, Titze `mucosal_ripple`, and per-cycle
    /// return-phase `Ta`/`Ra` micro-perturbation.
    #[allow(clippy::too_many_lines)]
    fn update_modulated(&mut self, m: LfCycleMod) {
        let rd_clamped = m.rd.clamp(0.3, 2.7);
        let skew_clamped = m.skew_mod.clamp(-0.14, 0.14);
        let oq_clamped = m
            .oq_override
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.25, 0.88));
        let sq_clamped = m
            .sq_override
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(1.0, 5.0));
        let oq_off = if m.oq_offset.is_finite() {
            m.oq_offset.clamp(-0.14, 0.18)
        } else {
            0.0
        };
        let sq_off = if m.sq_offset.is_finite() {
            m.sq_offset.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let ra_sc = if m.ra_scale.is_finite() {
            m.ra_scale.clamp(0.48, 1.35)
        } else {
            1.0
        };
        let skew_bias = if m.glottal_skew_bias.is_finite() {
            m.glottal_skew_bias.clamp(-0.25, 0.25)
        } else {
            0.0
        };
        let mucosal_rip = if m.mucosal_ripple.is_finite() {
            m.mucosal_ripple.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let opt_eq = |a: Option<f32>, b: Option<f32>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => (x - y).abs() < 1e-4,
            _ => false,
        };
        if (self.cached_rd - rd_clamped).abs() < 1e-4
            && (self.cached_skew - skew_clamped).abs() < 1e-4
            && opt_eq(self.cached_oq, oq_clamped)
            && opt_eq(self.cached_sq, sq_clamped)
            && (self.cached_oq_offset - oq_off).abs() < 1e-4
            && (self.cached_sq_offset - sq_off).abs() < 1e-4
            && (self.cached_ra_scale - ra_sc).abs() < 1e-4
            && (self.cached_skew_bias - skew_bias).abs() < 1e-4
            && (self.cached_mucosal_ripple - mucosal_rip).abs() < 1e-4
        {
            return;
        }

        let (mut tp, mut te, raw_ra) = lf_timing_params(rd_clamped, skew_clamped);
        // Strictly uphold `Ra <= 0.115` and `ta < 0.5 * (1 - te)` so closure stays warm & crisp.
        let ra = (raw_ra * ra_sc).clamp(0.004, 0.115);
        let base_rk = ((te - tp) / tp.max(1e-4)).clamp(0.18, 0.85);
        let mut reshaped = false;
        if let Some(oq) = oq_clamped {
            te = oq;
            reshaped = true;
        } else if oq_off.abs() > 1e-5 {
            te = (te + oq_off).clamp(0.28, 0.86);
            reshaped = true;
        }
        if let Some(sq) = sq_clamped {
            let rk = (1.0 / sq).clamp(0.18, 0.85);
            tp = (te / (1.0 + rk)).clamp(0.10, te - 0.04);
            reshaped = true;
        } else if sq_off.abs() > 1e-5 || skew_bias.abs() > 1e-5 {
            let target_sq = (1.0 / base_rk + sq_off).clamp(1.0, 5.0);
            let mut rk = (1.0 / target_sq).clamp(0.18, 0.85);
            if skew_bias.abs() > 1e-5 {
                // Rothenberg (1981) / Alku NAQ speaker signature: positive bias sharpens closing
                // skew (smaller `Rk`, higher `tp/te`), negative bias softens toward symmetric.
                rk = (rk - skew_bias).clamp(0.22, 0.78);
            }
            tp = (te / (1.0 + rk)).clamp(0.10, te - 0.04);
            reshaped = true;
        } else if reshaped {
            tp = (te / (1.0 + base_rk)).clamp(0.10, te - 0.04);
        }

        let tb = (1.0 - te).max(0.06);
        let ta = ra.min(tb * 0.46).max(0.004);
        let (epsilon, exp_neg_eps_tb, one_minus_exp_tb, u_ret) = solve_lf_epsilon(ta, tb);

        // Solve exact LF area balance `G(alpha) = u_ret` for `alpha`.
        let (omega_g, neg_sin_te, alpha) = solve_lf_alpha(tp, te, u_ret, reshaped);

        // Compute exact peak flow `U_g(t_p)` including the closed-form antiderivative of the
        // Titze (1988) open-phase mucosal ripple so peak flow normalizes cleanly to `1.0`.
        let peak_t = f64::from(tp);
        let close_t = f64::from(te);
        let base_peak_u =
            (omega_g * ((alpha * (peak_t - close_t)).exp() + (-alpha * close_t).exp()))
                / (neg_sin_te * (alpha * alpha + omega_g * omega_g));
        let ripple_amp = 0.06 * mucosal_rip;
        let rip_peak_u = if ripple_amp > 1e-6 {
            let sin_tp = (std::f64::consts::PI * peak_t / close_t).sin();
            let sin_tp2 = sin_tp * sin_tp;
            f64::from(ripple_amp) * (close_t / std::f64::consts::TAU) * (sin_tp2 * sin_tp2)
        } else {
            0.0
        };
        let peak_u = base_peak_u + rip_peak_u;
        let inv_peak = (1.0 / peak_u.max(1e-6)) as f32;

        self.tp = tp;
        self.te = te;
        self.omega_g = omega_g as f32;
        self.alpha = alpha as f32;
        self.epsilon = epsilon as f32;
        self.neg_sin_te = neg_sin_te as f32;
        self.inv_one_minus_exp_tb = (1.0 / one_minus_exp_tb) as f32;
        self.exp_neg_eps_tb = exp_neg_eps_tb as f32;
        self.inv_peak = inv_peak;
        self.ripple_amp = ripple_amp;
        self.cached_rd = rd_clamped;
        self.cached_skew = skew_clamped;
        self.cached_oq = oq_clamped;
        self.cached_sq = sq_clamped;
        self.cached_oq_offset = oq_off;
        self.cached_sq_offset = sq_off;
        self.cached_ra_scale = ra_sc;
        self.cached_skew_bias = skew_bias;
        self.cached_mucosal_ripple = mucosal_rip;
    }

    /// Evaluates the normalized `C¹`-continuous LF volume-velocity pulse `U_g(phase)` in `[0, 1]`.
    #[inline]
    fn eval(&self, phase: f32) -> f32 {
        let u = if phase < self.te {
            let w = self.omega_g;
            let a = self.alpha;
            let (s, c) = (w * phase).sin_cos();
            let e_shift = (a * (phase - self.te)).exp();
            let e_zero = (-a * self.te).exp();
            let num = e_shift * (a * s - w * c) + w * e_zero;
            let mut u_open = num / (self.neg_sin_te * (a * a + w * w));
            if self.ripple_amp > 1e-6 {
                let s_rip = (PI * (phase / self.te)).sin();
                let s2 = s_rip * s_rip;
                u_open += self.ripple_amp * (self.te / TAU) * (s2 * s2);
            }
            u_open
        } else {
            let dt = phase - self.te;
            let e_cur = (-self.epsilon * dt).exp();
            let term = (e_cur - self.exp_neg_eps_tb) / self.epsilon
                - (1.0 - phase) * self.exp_neg_eps_tb;
            term * self.inv_one_minus_exp_tb
        };
        (u * self.inv_peak).clamp(0.0, 1.0)
    }

    /// Evaluates the exact analytical Fant LF glottal flow derivative `E(phase) = dU_g/dphi`
    /// normalized so peak negative excitation at closure (`phase == te`) equals `-1.0`, with
    /// exact zero DC mean over `[0, 1)` (preserving exact `C¹` continuity & zero DC under
    /// Titze open-phase `mucosal_ripple` modulation).
    #[cfg(test)]
    #[inline]
    fn eval_derivative(&self, phase: f32) -> f32 {
        let e = if phase < self.te {
            let e_shift = (self.alpha * (phase - self.te)).exp();
            let mut d_open = (e_shift * (self.omega_g * phase).sin()) / self.neg_sin_te;
            if self.ripple_amp > 1e-6 {
                let x = phase / self.te;
                let s_rip = (PI * x).sin();
                d_open += self.ripple_amp * (s_rip * s_rip) * (TAU * x).sin();
            }
            d_open
        } else {
            let dt = phase - self.te;
            let e_cur = (-self.epsilon * dt).exp();
            -((e_cur - self.exp_neg_eps_tb) * self.inv_one_minus_exp_tb)
        };
        e.clamp(-6.0, 12.0)
    }
}

/// Solves the convex return-phase equation `rho * x + exp(-x) - 1 = 0` (`x = epsilon * tb`)
/// via Newton iteration, returning `(epsilon, exp(-x), 1 - exp(-x), u_ret)`.
fn solve_lf_epsilon(ta: f32, tb: f32) -> (f64, f64, f64, f64) {
    let rho = f64::from(ta / tb);
    let mut x = (1.0 / rho).max(1.5);
    for _ in 0..8 {
        let ex = (-x).exp();
        let f = rho * x + ex - 1.0;
        let df = rho - ex;
        if df.abs() < 1e-12 {
            break;
        }
        let next_x = (x - f / df).max(1e-4);
        if (next_x - x).abs() < 1e-9 {
            x = next_x;
            break;
        }
        x = next_x;
    }
    let epsilon = (x / f64::from(tb)).clamp(1.0, 400.0);
    let exp_neg_eps_tb = (-x).exp();
    let one_minus_exp_tb = (1.0 - exp_neg_eps_tb).max(1e-9);
    let u_ret = (1.0 / epsilon) - (f64::from(tb) * exp_neg_eps_tb) / one_minus_exp_tb;
    (epsilon, exp_neg_eps_tb, one_minus_exp_tb, u_ret)
}

/// Solves exact LF area balance `G(alpha) = u_ret` for `alpha` (supporting both positive and
/// Fant 1985 negative `alpha` under explicit `OQ`/`SQ` overrides), returning `(omega_g, neg_sin_te, alpha)`.
fn solve_lf_alpha(tp: f32, te: f32, u_ret: f64, has_override: bool) -> (f64, f64, f64) {
    let peak_t = f64::from(tp);
    let close_t = f64::from(te);
    let omega_g = std::f64::consts::PI / peak_t;
    let (sin_te, cos_te) = (omega_g * close_t).sin_cos();
    let neg_sin_te = (-sin_te).max(1e-4);

    let eval_g = |a: f64| -> f64 {
        let denom = a * a + omega_g * omega_g;
        let num = a * sin_te - omega_g * cos_te + omega_g * (-a * close_t).exp();
        num / (neg_sin_te * denom)
    };

    let g0 = eval_g(0.0);
    let alpha = if u_ret <= g0 * 0.96 || !has_override {
        let target_ret = u_ret.clamp(1e-5, g0 * 0.96);
        let mut lo = 0.0_f64;
        let mut hi = 4.0_f64;
        while hi < 200.0 && eval_g(hi) > target_ret {
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..24 {
            let mid = f64::midpoint(lo, hi);
            if eval_g(mid) > target_ret {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f64::midpoint(lo, hi)
    } else if u_ret <= g0 {
        let mut lo = 0.0_f64;
        let mut hi = 2.0_f64;
        while hi < 200.0 && eval_g(hi) > u_ret {
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..28 {
            let mid = f64::midpoint(lo, hi);
            if eval_g(mid) > u_ret {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f64::midpoint(lo, hi)
    } else {
        let max_neg = -(30.0 / close_t).min(200.0);
        let mut lo = -2.0_f64;
        let mut hi = 0.0_f64;
        while lo > max_neg && eval_g(lo) < u_ret {
            hi = lo;
            lo = (lo * 2.0).max(max_neg);
        }
        for _ in 0..28 {
            let mid = f64::midpoint(lo, hi);
            if eval_g(mid) > u_ret {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f64::midpoint(lo, hi)
    };

    (omega_g, neg_sin_te, alpha)
}

/// Per-cycle modulation inputs passed on glottal phase wrap.
#[derive(Debug, Clone, Copy)]
struct CycleModParams {
    eff_gravel: f32,
    vent_engage: f32,
    reg_break: f32,
    eff_glot: f32,
}

/// Per-cycle glottalization / glottal-stop `[ʔ]` modulation offsets.
#[derive(Debug, Clone, Copy)]
struct GlotCycleDelta {
    amp: f32,
    f0: f32,
    rd: f32,
    skew: f32,
    ra_mult: f32,
}

/// Per-cycle mucosal perturbation parameters for synthesizing distinct [`GlottalManifold`] cycles.
#[derive(Debug, Clone, Copy)]
struct QcpManifoldPerturb {
    open_exp_delta: f64,
    phi_zero_delta: f64,
    phi_start_delta: f64,
    knee_center_delta: f64,
    knee_amp_scale: f64,
    tau_ret_scale: f64,
    rebound_center_delta: f64,
    rebound_amp_scale: f64,
    stoch_amp_delta: f64,
    stoch_peak_delta: f64,
}

impl QcpManifoldPerturb {
    /// Zero perturbation yielding the canonical baseline QCP cycle.
    const ZERO: Self = Self {
        open_exp_delta: 0.0,
        phi_zero_delta: 0.0,
        phi_start_delta: 0.0,
        knee_center_delta: 0.0,
        knee_amp_scale: 1.0,
        tau_ret_scale: 1.0,
        rebound_center_delta: 0.0,
        rebound_amp_scale: 1.0,
        stoch_amp_delta: 0.0,
        stoch_peak_delta: 0.0,
    };
}

/// Living multi-cycle QCP glottal residual manifold storing up to 32 organically distinct,
/// zero-DC, peak-normalized (`min == -1.0`), GCI-at-`φ = 0.60` glottal flow-derivative
/// templates and matched unit-mean post-GCI stochastic turbulence envelopes.
///
/// Stepped cycle-by-cycle on [`LfGlottis`] via a smooth local Markov-chain neighbor walk
/// (`-2..=+2` modulo `cycles.len()`) with a click-free `0..0.12` cosine crossfade across
/// glottal phase wrap.
#[derive(Debug, Clone, PartialEq)]
pub struct GlottalManifold {
    /// Distinct zero-DC, `min == -1.0`, GCI-at-`φ = 0.60` flow-derivative templates (up to 32).
    pub cycles: Vec<[f32; 128]>,
    /// Matched unit-mean intra-cycle stochastic turbulence envelopes (same length as `cycles`).
    pub stochastic_envs: Vec<[f32; 128]>,
    /// Crossfade blend factor (`0.0` = pure parametric LF, `1.0` = pure manifold).
    pub blend: f32,
}

impl GlottalManifold {
    /// Validates and constructs a [`GlottalManifold`] from raw flow-derivative cycles and
    /// optional matched stochastic envelopes, sanitizing every cycle to exact zero DC and
    /// `min == -1.0`, normalizing stochastic envelopes to unit mean, and capping at 32 cycles.
    ///
    /// Returns `None` if `cycles` is empty, all cycles are degenerate/flat, or `blend <= 0.0`
    /// (or non-finite).
    #[must_use]
    pub fn from_cycles(
        cycles: &[[f32; 128]],
        stochastic_envs: &[[f32; 128]],
        blend: f32,
    ) -> Option<Self> {
        if cycles.is_empty() || !blend.is_finite() || blend <= 0.0 {
            return None;
        }
        let count = cycles.len().min(MAX_MANIFOLD_CYCLES);
        let mut clean_cycles = Vec::with_capacity(count);
        let mut clean_envs = Vec::with_capacity(count);

        for (idx, raw_cycle) in cycles.iter().take(count).enumerate() {
            let mut buf = [0.0_f64; 128];
            let mut sum = 0.0_f64;
            for (dst, &val) in buf.iter_mut().zip(raw_cycle.iter()) {
                let safe = if val.is_finite() { f64::from(val) } else { 0.0 };
                *dst = safe;
                sum += safe;
            }
            let mean = sum / 128.0;
            let mut min_val = 0.0_f64;
            for val in &mut buf {
                *val -= mean;
                min_val = min_val.min(*val);
            }
            if min_val >= -1e-6 {
                continue;
            }
            let scale = 1.0 / (-min_val);
            let sanitized_cycle: [f32; 128] = std::array::from_fn(|bin| (buf[bin] * scale) as f32);

            let sanitized_env: [f32; 128] = if let Some(raw_env) = stochastic_envs.get(idx) {
                let mut ebuf = [0.0_f64; 128];
                let mut esum = 0.0_f64;
                for (dst, &val) in ebuf.iter_mut().zip(raw_env.iter()) {
                    let safe = if val.is_finite() {
                        f64::from(val).clamp(0.05, 4.0)
                    } else {
                        1.0
                    };
                    *dst = safe;
                    esum += safe;
                }
                let emean = (esum / 128.0).max(1e-6);
                std::array::from_fn(|bin| (ebuf[bin] / emean) as f32)
            } else {
                [1.0; 128]
            };

            clean_cycles.push(sanitized_cycle);
            clean_envs.push(sanitized_env);
        }

        if clean_cycles.is_empty() {
            return None;
        }
        Some(Self {
            cycles: clean_cycles,
            stochastic_envs: clean_envs,
            blend: blend.clamp(0.0, 1.0),
        })
    }

    /// Synthesizes a 16-cycle living QCP glottal residual manifold around `profile`'s modal
    /// human glottal shape using smooth deterministic mucosal perturbations (opening dome skew,
    /// pre-closure `F1`/mucosal knee phase, return-phase width `±8%`, and post-GCI rebound).
    ///
    /// Returns `None` for non-`LivingMucosa` wall materials, avian syrinx voices
    /// (`syrinx_ratio > 0.05`), or ultra-pressed presets (`glottal_rd < 0.45`).
    #[must_use]
    pub fn for_profile(profile: &SpeakerProfile) -> Option<Self> {
        let shape = extract_qcp_speaker_shape(profile)?;
        let mut cycles = Vec::with_capacity(PROFILE_MANIFOLD_CYCLES);
        let mut stochastic_envs = Vec::with_capacity(PROFILE_MANIFOLD_CYCLES);

        for idx in 0..PROFILE_MANIFOLD_CYCLES {
            let theta = std::f64::consts::TAU * (idx as f64) / (PROFILE_MANIFOLD_CYCLES as f64);
            let pert = QcpManifoldPerturb {
                open_exp_delta: 0.10 * theta.sin() + 0.04 * (2.0 * theta + 0.6).cos(),
                phi_zero_delta: 0.005 * (theta + 0.9).cos()
                    + 0.002 * (3.0 * theta + 0.4).sin(),
                phi_start_delta: 0.007 * (theta + 2.1).sin()
                    - 0.003 * (2.0 * theta + 1.1).cos(),
                knee_center_delta: 0.016 * (theta + 1.4).sin()
                    + 0.006 * (3.0 * theta + 0.8).cos(),
                knee_amp_scale: (1.0
                    + 0.18 * (theta + 0.5).cos()
                    + 0.08 * (2.0 * theta + 2.0).sin())
                .clamp(0.75, 1.28),
                tau_ret_scale: (1.0
                    + 0.060 * (theta + 2.6).cos()
                    + 0.020 * (3.0 * theta + 1.7).sin())
                .clamp(0.92, 1.08),
                rebound_center_delta: 0.010 * (theta + 3.1).sin()
                    + 0.004 * (2.0 * theta + 0.3).cos(),
                rebound_amp_scale: (1.0
                    + 0.16 * (theta + 1.8).cos()
                    + 0.07 * (3.0 * theta + 2.4).sin())
                .clamp(0.78, 1.25),
                stoch_amp_delta: 0.055 * (theta + 0.8).sin()
                    + 0.025 * (2.0 * theta + 1.9).cos(),
                stoch_peak_delta: 0.008 * (theta + 2.3).cos(),
            };
            let (smooth, env) = synthesize_qcp_cycle_with_perturb(shape, 0.0, pert);
            cycles.push(std::array::from_fn(|bin| smooth[bin] as f32));
            stochastic_envs.push(env);
        }

        Some(Self {
            cycles,
            stochastic_envs,
            blend: 0.40,
        })
    }
}

/// Optional single-cycle inverse-filtered glottal flow wavetable blended with the LF pulse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlottalWavetable {
    /// Normalized single-cycle glottal pulse samples in `[0.0, 1.0]`.
    pub samples: [f32; 128],
    /// Direct zero-DC, peak-normalized (`min == -1.0`) single-cycle glottal flow derivative
    /// `dU_g/dφ` aligned with the glottal closure instant (GCI) at `φ = 0.60` (bin 77).
    pub derivative: [f32; 128],
    /// Intra-cycle stochastic turbulence modulation envelope `S_g(φ)` (mean `1.0`), capturing
    /// the physiological post-GCI return-phase constriction jet burst (`φ ∈ [0.60, 0.78]`).
    pub stochastic_env: [f32; 128],
    /// When `true`, `derivative` and `stochastic_env` are populated and used directly via cubic
    /// Catmull-Rom `te`-warped sampling instead of finite-differencing `samples`.
    pub has_derivative: bool,
    /// Crossfade blend factor (`0.0` = pure parametric LF, `1.0` = pure wavetable).
    pub blend: f32,
}

impl Default for GlottalWavetable {
    fn default() -> Self {
        Self {
            samples: [0.0; 128],
            derivative: [0.0; 128],
            stochastic_env: [1.0; 128],
            has_derivative: false,
            blend: 0.0,
        }
    }
}

/// Multi-effort bank of inverse-filtered single-cycle glottal wavetables (`soft`, `modal`,
/// `pressed`) crossfaded smoothly by dynamic vocal effort and lung pressure.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GlottalWavetableBank {
    /// Soft / breathy phonation glottal pulse (`effort ≈ 0.0`).
    pub soft: GlottalWavetable,
    /// Conversational modal glottal pulse (`effort ≈ 0.5`).
    pub modal: GlottalWavetable,
    /// Pressed / shouted glottal pulse (`effort ≈ 1.0`).
    pub pressed: GlottalWavetable,
}

/// Speaker-level physiological shape parameters steering QCP glottal wavetable synthesis.
#[derive(Debug, Clone, Copy)]
struct QcpSpeakerShape {
    /// Smooth anatomical voice-size axis (`0.0` = deep male, `1.0` = bright female).
    fem: f64,
    /// Baseline Fant `Rd` parameter (`0.45..=2.7`).
    rd: f64,
    /// Rothenberg / Alku `NAQ` glottal opening-vs-closing skew bias (`-0.25..=0.25`).
    skew_bias: f64,
    /// Superior–inferior mucosal-wave / `F1` interaction ripple (`0.0..=1.0`).
    ripple: f64,
}

impl GlottalWavetableBank {
    /// Synthesizes a QCP-derived 3-effort (`soft`, `modal`, `pressed`) human glottal derivative
    /// and post-GCI stochastic envelope bank tailored to `profile`.
    ///
    /// Returns `None` for non-human / non-`LivingMucosa` wall materials, dual-source avian syrinx
    /// voices (`syrinx_ratio > 0.05`), or extreme synthetic pressed presets (`glottal_rd < 0.45`)
    /// so those voices remain purely parametric.
    #[must_use]
    pub fn for_profile(profile: &SpeakerProfile) -> Option<Self> {
        let shape = extract_qcp_speaker_shape(profile)?;
        Some(Self {
            soft: synthesize_qcp_wavetable(shape, -1.0, 0.34),
            modal: synthesize_qcp_wavetable(shape, 0.0, 0.40),
            pressed: synthesize_qcp_wavetable(shape, 1.0, 0.36),
        })
    }

    /// Smoothly crossfades `soft`, `modal`, and `pressed` glottal pulses for `effort` in
    /// `[0.0, 1.0]` at normalized glottal `phase` in `[0.0, 1.0)`.
    ///
    /// Returns `Some((pulse_sample, effective_blend))` when at least one active table contributes
    /// positive blend weight, or `None` if all contributing tables have zero blend.
    #[must_use]
    pub fn blend_for_effort(&self, effort: f32, phase: f32) -> Option<(f32, f32)> {
        let e = if effort.is_finite() {
            effort.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let (low_tab, high_tab, frac) = if e <= 0.5 {
            (&self.soft, &self.modal, e * 2.0)
        } else {
            (&self.modal, &self.pressed, (e - 0.5) * 2.0)
        };

        let low_blend = if low_tab.blend.is_finite() {
            low_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_blend = if high_tab.blend.is_finite() {
            high_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let w_low = (1.0 - frac) * low_blend;
        let w_high = frac * high_blend;
        let total_blend = (w_low + w_high).clamp(0.0, 1.0);
        if total_blend <= 1e-6 {
            return None;
        }

        let s_low = sample_wavetable(&low_tab.samples, phase);
        let s_high = sample_wavetable(&high_tab.samples, phase);
        let blended = ((s_low * w_low + s_high * w_high) / total_blend).clamp(0.0, 1.0);
        Some((blended, total_blend))
    }

    /// Smoothly crossfades direct glottal flow derivative `dU_g/dφ` and post-GCI stochastic
    /// turbulence envelope `S_g(φ)` across `soft`, `modal`, and `pressed` tables using
    /// piecewise-monotonic `te`-warped cyclic Catmull-Rom cubic interpolation.
    ///
    /// Returns `Some((derivative_sample, stochastic_env_sample, effective_blend))` when at least
    /// one contributing table has `has_derivative && blend > 0.0`, or `None` otherwise.
    #[must_use]
    pub fn blend_derivative_for_effort(
        &self,
        effort: f32,
        phase: f32,
        te: f32,
    ) -> Option<(f32, f32, f32)> {
        let e = if effort.is_finite() {
            effort.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let (low_tab, high_tab, frac) = if e <= 0.5 {
            (&self.soft, &self.modal, e * 2.0)
        } else {
            (&self.modal, &self.pressed, (e - 0.5) * 2.0)
        };

        let low_blend = if low_tab.has_derivative && low_tab.blend.is_finite() {
            low_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_blend = if high_tab.has_derivative && high_tab.blend.is_finite() {
            high_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let w_low = (1.0 - frac) * low_blend;
        let w_high = frac * high_blend;
        let total_blend = (w_low + w_high).clamp(0.0, 1.0);
        if total_blend <= 1e-6 {
            return None;
        }

        let phi_tpl = warp_phase_to_gci(phase, te);
        let deriv_lo = if w_low > 0.0 {
            sample_wavetable_cubic(&low_tab.derivative, phi_tpl)
        } else {
            0.0
        };
        let deriv_hi = if w_high > 0.0 {
            sample_wavetable_cubic(&high_tab.derivative, phi_tpl)
        } else {
            0.0
        };
        let stoch_lo = if w_low > 0.0 {
            sample_wavetable_cubic(&low_tab.stochastic_env, phi_tpl)
        } else {
            1.0
        };
        let stoch_hi = if w_high > 0.0 {
            sample_wavetable_cubic(&high_tab.stochastic_env, phi_tpl)
        } else {
            1.0
        };

        let derivative = ((deriv_lo * w_low + deriv_hi * w_high) / total_blend).clamp(-1.35, 1.35);
        let stochastic_env =
            ((stoch_lo * w_low + stoch_hi * w_high) / total_blend).clamp(0.35, 2.20);
        Some((derivative, stochastic_env, total_blend))
    }

    /// Blends flow pulses using `te`-warped cubic sampling for direct-derivative tables and
    /// direct linear lookup for legacy flow-only tables.
    fn blend_pulse_warped(&self, effort: f32, phase: f32, te: f32) -> Option<(f32, f32)> {
        let e = if effort.is_finite() {
            effort.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let (low_tab, high_tab, frac) = if e <= 0.5 {
            (&self.soft, &self.modal, e * 2.0)
        } else {
            (&self.modal, &self.pressed, (e - 0.5) * 2.0)
        };

        let low_blend = if low_tab.blend.is_finite() {
            low_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_blend = if high_tab.blend.is_finite() {
            high_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let w_low = (1.0 - frac) * low_blend;
        let w_high = frac * high_blend;
        let total_blend = (w_low + w_high).clamp(0.0, 1.0);
        if total_blend <= 1e-6 {
            return None;
        }

        let phi_tpl = warp_phase_to_gci(phase, te);
        let pulse_lo = if low_tab.has_derivative {
            sample_wavetable_cubic(&low_tab.samples, phi_tpl).clamp(0.0, 1.0)
        } else {
            sample_wavetable(&low_tab.samples, phase)
        };
        let pulse_hi = if high_tab.has_derivative {
            sample_wavetable_cubic(&high_tab.samples, phi_tpl).clamp(0.0, 1.0)
        } else {
            sample_wavetable(&high_tab.samples, phase)
        };
        let blended = ((pulse_lo * w_low + pulse_hi * w_high) / total_blend).clamp(0.0, 1.0);
        Some((blended, total_blend))
    }

    /// Sanitizes blend weights in-place, returning `true` if any table has positive blend.
    fn sanitize(&mut self) -> bool {
        for tab in [&mut self.soft, &mut self.modal, &mut self.pressed] {
            tab.blend = if tab.blend.is_finite() {
                tab.blend.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        self.soft.blend > 0.0 || self.modal.blend > 0.0 || self.pressed.blend > 0.0
    }
}

/// Extracts a unit-RMS (`sqrt(0.5 * sum mag^2) == 1.0`) 64-harmonic magnitude profile from a
/// 128-bin single-cycle glottal derivative table so cloned `GlottalManifold` / `GlottalWavetable`
/// signatures imprint onto [`HnmHarmonicNoiseSource`] without reintroducing impulsive buzz.
fn extract_harmonic_spectrum(deriv_128: &[f32; 128]) -> [f32; HNM_MAX_HARMONICS] {
    let mut mags = [0.0_f32; HNM_MAX_HARMONICS];
    let mut sum_sq = 0.0_f64;
    for (idx, slot) in mags.iter_mut().enumerate() {
        let h = (idx + 1) as f64;
        let step = std::f64::consts::TAU * h / 128.0;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (bin, &val) in deriv_128.iter().enumerate() {
            let safe = if val.is_finite() { f64::from(val) } else { 0.0 };
            let (sn, cs) = (step * (bin as f64)).sin_cos();
            re += safe * cs;
            im -= safe * sn;
        }
        let mag = (re * re + im * im).sqrt() / 64.0;
        *slot = mag as f32;
        sum_sq += mag * mag;
    }
    let rms = (0.5 * sum_sq).sqrt();
    if rms <= 1e-6 {
        return [0.0; HNM_MAX_HARMONICS];
    }
    let inv_rms = (1.0 / rms) as f32;
    for mag in &mut mags {
        *mag *= inv_rms;
    }
    mags
}

/// Extracts a unit-RMS 64-harmonic magnitude spectrum from a [`GlottalWavetable`], using its
/// direct derivative table when `has_derivative == true` or centered cyclic finite differences
/// of `samples` otherwise.
fn extract_wavetable_spectrum(table: &GlottalWavetable) -> [f32; HNM_MAX_HARMONICS] {
    if table.has_derivative {
        extract_harmonic_spectrum(&table.derivative)
    } else {
        let diff: [f32; 128] = std::array::from_fn(|i| {
            let prev = table.samples[(i + 127) & 127];
            let next = table.samples[(i + 1) & 127];
            0.5 * (next - prev)
        });
        extract_harmonic_spectrum(&diff)
    }
}

/// Instantaneous physical control parameters driving [`HnmHarmonicNoiseSource`].
#[derive(Debug, Clone, Copy)]
struct HnmParams {
    phase_now: f32,
    f0_hz: f32,
    eff_rd: f32,
    te: f32,
    tp: f32,
    ra_scale: f32,
    epilarynx_twang: f32,
    epilarynx_inertance: f32,
    phonation_tension: f32,
    glottal_skew_bias: f32,
    lung_pressure_pa: f32,
    breathiness: f32,
    gravel: f32,
    asymmetry: f32,
    age_years: f32,
    chink_cm2: f32,
    voicing: f32,
    vocal_effort: f32,
    phrase_end_factor: f32,
    startup_breathy_env: f32,
    aspiration_softness: f32,
    above_f1: f32,
    open_phase_norm: f32,
    supra_f1_mod: f32,
    amp_scale: f32,
    mucosal_ripple: f32,
    syrinx_phase: f32,
    syrinx_f0: f32,
    syrinx_active: bool,
    third_phase: f32,
    third_f0: f32,
    third_active: bool,
    kargyraa_depth: f32,
    sub2_phase: f32,
}

/// Evaluates the squared-magnitude response `|H(f)|^4` of a cascaded 4-pole constant-peak-gain
/// bandpass resonator centered at `fc` with quality factor `q`, used for exact Parseval
/// passband energy matching between Fant LF harmonics and stochastic glottal aspiration bands.
#[inline]
fn bp4_power_resp(fh: f32, fc: f32, q: f32) -> f32 {
    let ratio = fh / fc.max(1.0);
    let detune = q * (ratio - 1.0 / ratio.max(1e-4));
    let denom = 1.0 + detune * detune;
    1.0 / (denom * denom)
}

/// Computes continuous real-human 4-band glottal aperiodicity `ap[4]` across
/// `[0–1k, 1–2.5k, 2.5–4.5k, 4.5–10k]` from speaker physiology and dynamic syllable arcs.
#[must_use]
fn compute_hnm_aperiodicity(p: &HnmParams) -> [f32; 4] {
    let f0 = p.f0_hz.clamp(45.0, 880.0);
    let male_low_f0 = ((195.0 - f0) / 85.0).clamp(0.0, 1.0);
    let rd_soft = ((p.eff_rd - 0.85) / 1.15).clamp(-0.45, 1.0);
    let breath_drive = (p.breathiness - 0.04).clamp(-0.04, 0.50);
    let gravel_drive = p.gravel.clamp(0.0, 1.0);
    let asym_drive = (p.asymmetry * 2.0).clamp(0.0, 1.0);
    let elder_bow = ((p.age_years - 55.0).max(0.0) / 40.0).clamp(0.0, 1.0);
    let tension = p.phonation_tension.clamp(-1.0, 1.0);
    let twang_ring = ((p.epilarynx_twang - 0.24) / 0.76).clamp(0.0, 1.0);

    let mut ap = [
        (0.145
            + 0.105 * male_low_f0
            + 0.06 * rd_soft
            + 0.22 * breath_drive
            + 0.06 * gravel_drive
            + 0.05 * asym_drive
            + 0.05 * elder_bow
            - 0.05 * tension)
            .clamp(0.10, 0.42),
        (0.300
            + 0.180 * male_low_f0
            + 0.10 * rd_soft
            + 0.32 * breath_drive
            + 0.10 * gravel_drive
            + 0.07 * asym_drive
            + 0.07 * elder_bow
            - 0.10 * tension
            - 0.05 * twang_ring)
            .clamp(0.20, 0.68),
        (0.480
            + 0.165 * male_low_f0
            + 0.12 * rd_soft
            + 0.34 * breath_drive
            + 0.12 * gravel_drive
            + 0.08 * asym_drive
            + 0.08 * elder_bow
            - 0.12 * tension
            - 0.07 * twang_ring)
            .clamp(0.32, 0.84),
        (0.660
            + 0.135 * male_low_f0
            + 0.10 * rd_soft
            + 0.28 * breath_drive
            + 0.10 * gravel_drive
            + 0.07 * asym_drive
            + 0.07 * elder_bow
            - 0.10 * tension
            - 0.06 * twang_ring)
            .clamp(0.48, 0.92),
    ];

    // Dynamic breathy onset / low-pressure / phrase-end rise smoothly pulls `ap` toward `0.92`
    // so syllables breathe softly in and sigh cleanly out into natural air.
    let onset_rise = ((0.58 - p.voicing) / 0.58).clamp(0.0, 1.0);
    let low_p_rise = ((650.0 - p.lung_pressure_pa) / 500.0).clamp(0.0, 1.0);
    let end_rise = p.phrase_end_factor.clamp(0.0, 1.0);
    let startup_rise = p.startup_breathy_env.clamp(0.0, 1.0);
    let dyn_air = (onset_rise * 0.85)
        .max(low_p_rise * 0.65)
        .max(end_rise * 0.55)
        .max(startup_rise * 0.45)
        .clamp(0.0, 0.92);
    if dyn_air > 1e-4 {
        let band_w = [0.65_f32, 0.85, 0.95, 1.00];
        for (a, &w) in ap.iter_mut().zip(&band_w) {
            *a = (*a + (0.92 - *a) * (dyn_air * w)).clamp(0.0, 0.96);
        }
    }
    ap
}

/// Continuously interpolates 4-band aperiodicity `ap[4]` to harmonic frequency `fh` (Hz),
/// rolling smoothly into turbulent glottal jet dominance above `4.5 kHz` / `F_m`.
#[inline]
fn interpolate_hnm_ap(fh: f32, ap: [f32; 4], fm_hz: f32) -> f32 {
    let val = if fh <= 550.0 {
        ap[0]
    } else if fh <= 1_650.0 {
        let t = (fh - 550.0) / 1_100.0;
        ap[0] + (ap[1] - ap[0]) * t
    } else if fh <= 3_300.0 {
        let t = (fh - 1_650.0) / 1_650.0;
        ap[1] + (ap[2] - ap[1]) * t
    } else if fh <= 4_500.0 {
        let t = (fh - 3_300.0) / 1_200.0;
        ap[2] + (ap[3] - ap[2]) * t
    } else {
        let t = ((fh - 4_500.0) / 1_100.0).clamp(0.0, 1.0);
        let fm_factor = ((4_200.0 - fm_hz) / 1_600.0).clamp(0.0, 1.0);
        let target_hi = (0.91 + 0.05 * fm_factor).max(ap[3]);
        ap[3] + (target_hi - ap[3]) * t
    };
    val.clamp(0.0, 0.98)
}

/// Zero-allocation, zero-aliasing First-Principles Multi-Band Phase-Dispersed Harmonic +
/// Stochastic Glottal Source (Stylianou 2001 HNM / Morise 2016 WORLD-D4C physics).
///
/// Replaces coherent time-domain impulsive closure spikes with an exact Fant (1995) spectral
/// envelope synthesized via fast single-`sin_cos` angle-addition recurrence, Golden-Angle
/// harmonic phase dispersion with ultra-gentle `dt`-scaled micro-wander on `h >= 5`, and
/// exact Parseval passband-matched 4-band pitch-synchronous stochastic glottal aspiration.
#[derive(Debug, Clone)]
struct HnmHarmonicNoiseSource {
    /// Whether initial golden-angle dispersion phasors & `wander_rng` have been initialized.
    initialized: bool,
    /// Number of active primary harmonics (`1..=HNM_MAX_HARMONICS`, strictly `< 0.41 * sr`).
    n_harm: usize,
    /// Cached per-harmonic amplitudes `env[h] * sqrt(1 - ap_h^2)` refreshed every `~0.5 ms`.
    h_amps: [f32; HNM_MAX_HARMONICS],
    /// Unit-circle cosine of each harmonic's dispersed phase offset (slowly micro-wandering for `h >= 5`).
    disp_cos: [f32; HNM_MAX_HARMONICS],
    /// Unit-circle sine of each harmonic's dispersed phase offset (slowly micro-wandering for `h >= 5`).
    disp_sin: [f32; HNM_MAX_HARMONICS],
    /// Precomputed `sqrt(h)` table (`h = 1..=64`) avoiding per-sample `sqrt` in the inner loop.
    sqrt_h: [f32; HNM_MAX_HARMONICS],
    /// Dedicated deterministic PRNG seeded lazily from caller `rng` for `h >= 5` micro-wander.
    wander_rng: Rng,
    /// Stage-1 2nd-order bandpass filters for the 4 stochastic glottal aspiration bands.
    noise_bp_a: [Biquad64; 4],
    /// Stage-2 cascaded 2nd-order bandpass filters (`-12 dB/oct` skirts matching Fant LF rolloff).
    noise_bp_b: [Biquad64; 4],
    /// Exact analytical inverse-RMS normalization factors for unit-RMS 4-pole bandpass noise.
    noise_inv_rms: [f32; 4],
    /// Target per-band stochastic aspiration gains matching Fant LF passband energy.
    noise_gains: [f32; 4],
    /// Exponentially smoothed 4-band aperiodicity `ap[4]` (`~5 ms` time constant).
    smoothed_ap: [f32; 4],
    /// Exponentially smoothed dynamic maximum voiced frequency `F_m` in Hz (`~15 ms`).
    smoothed_fm_hz: f32,
    /// Cached return-phase corner frequency `fa_eff` (Hz) shared with optional syrinx voices.
    cached_fa_eff: f32,
    /// Cached `H1` warmth multiplier shared with optional syrinx voices.
    cached_h1_mult: f32,
    /// Cached `H2` balance multiplier shared with optional syrinx voices.
    cached_h2_mult: f32,
    /// Cached sample rate (Hz) programmed into `noise_bp_a/b` and `noise_inv_rms`.
    cached_sr_hz: f64,
    /// Cached `f0_hz` at last envelope refresh.
    cached_f0: f32,
    /// Cached `eff_rd` at last envelope refresh.
    cached_rd: f32,
    /// Cached `voicing` at last envelope refresh.
    cached_voicing: f32,
    /// Elapsed time (s) since last `~0.5 ms` harmonic-envelope refresh.
    update_accum_s: f32,
}

impl HnmHarmonicNoiseSource {
    /// Creates a new zero-allocation HNM glottal source ready for lazy initialization on step 0.
    #[must_use]
    const fn new() -> Self {
        Self {
            initialized: false,
            n_harm: 1,
            h_amps: [0.0; HNM_MAX_HARMONICS],
            disp_cos: [1.0; HNM_MAX_HARMONICS],
            disp_sin: [0.0; HNM_MAX_HARMONICS],
            sqrt_h: [1.0; HNM_MAX_HARMONICS],
            wander_rng: Rng::new(0x517C_C1B7_2722_0A95),
            noise_bp_a: [Biquad64::identity(); 4],
            noise_bp_b: [Biquad64::identity(); 4],
            noise_inv_rms: [1.0; 4],
            noise_gains: [0.0; 4],
            smoothed_ap: [0.22, 0.44, 0.60, 0.76],
            smoothed_fm_hz: DEFAULT_MAX_VOICED_FREQ_HZ,
            cached_fa_eff: 800.0,
            cached_h1_mult: 1.18,
            cached_h2_mult: 1.02,
            cached_sr_hz: 0.0,
            cached_f0: 0.0,
            cached_rd: 0.0,
            cached_voicing: -1.0,
            update_accum_s: HNM_UPDATE_HOP_S,
        }
    }

    /// Initializes Zero-Chorus Golden-Angle phase dispersion phasors, `sqrt(h)` table, and
    /// deterministic `wander_rng` once on the first voiced/active sample.
    fn init_phases(&mut self, rng: &mut Rng) {
        self.wander_rng = Rng::new(rng.next_u64() ^ 0xA5A5_5A5A_1357_2468);
        for idx in 0..HNM_MAX_HARMONICS {
            let h = idx + 1;
            let hf = h as f32;
            let theta = if h <= 3 {
                // Near-coherent `h = 1..=3` preserves warm natural chest pulse asymmetry.
                ((h - 1) as f32) * 0.14
            } else if h <= 6 {
                // Fixed golden-ratio spread on `h = 4..=6`.
                let phi_golden = f32::midpoint(1.0, 5.0_f32.sqrt());
                ((hf * phi_golden).fract() - 0.5) * 2.2
            } else {
                // Fixed golden-angle (`137.508°`) equidistributed spread on `h >= 7`.
                (hf * 2.399_963_2).rem_euclid(TAU)
            };
            let (sn, cs) = theta.sin_cos();
            self.disp_sin[idx] = sn;
            self.disp_cos[idx] = cs;
            self.sqrt_h[idx] = hf.sqrt();
        }
        self.initialized = true;
    }

    /// Reconfigures the 4 cascaded 4-pole stochastic bandpass filters and exact analytical
    /// unit-RMS normalizers whenever the sample rate changes.
    fn update_noise_filters(&mut self, sr_hz: f64) {
        if (sr_hz - self.cached_sr_hz).abs() <= 1.0 {
            return;
        }
        for b in 0..4 {
            let fc = HNM_NOISE_BAND_HZ[b].min(sr_hz * 0.42);
            let q = HNM_NOISE_BAND_Q[b];
            self.noise_bp_a[b].set_bandpass(fc, q, sr_hz);
            self.noise_bp_b[b].set_bandpass(fc, q, sr_hz);
            // Exact analytical RMS of a cascaded 4-pole constant-peak-gain bandpass driven by
            // uniform `[-1, 1]` white noise (`Var = 1/3`, `ENBW_4p = (pi/4) * fc / Q`):
            // `rms = sqrt(pi * fc / (6 * Q * sr_hz))`.
            let unit_rms = (std::f64::consts::PI * fc / (6.0 * q * sr_hz))
                .max(1e-9)
                .sqrt();
            self.noise_inv_rms[b] = (1.0 / unit_rms) as f32;
        }
        self.cached_sr_hz = sr_hz;
    }

    /// Recomputes Fant (1995) harmonic magnitudes, optional cloned wavetable/manifold spectral
    /// blend, continuous 4-band aperiodicity scaling, exact Parseval passband-matched 4-band
    /// stochastic aspiration gains, and unit-circle phasor renormalization (~every 0.5 ms).
    #[allow(clippy::too_many_lines)]
    fn refresh_envelope(
        &mut self,
        p: &HnmParams,
        sr_hz: f64,
        wt_spec: Option<(&[f32; HNM_MAX_HARMONICS], f32)>,
    ) {
        // Keep slowly-wandering dispersion phasors locked to exact unit circle `r == 1.0`.
        for idx in 4..HNM_MAX_HARMONICS {
            let c = self.disp_cos[idx];
            let s = self.disp_sin[idx];
            let inv_r = 1.5 - f32::midpoint(c * c, s * s);
            self.disp_cos[idx] = c * inv_r;
            self.disp_sin[idx] = s * inv_r;
        }

        let sr = sr_hz.clamp(8_000.0, 192_000.0) as f32;
        let f0 = p.f0_hz.clamp(32.0, 880.0);
        let nyq_cap = (0.41 * sr).min(18_000.0);
        let nyq_fade_lo = nyq_cap * 0.86;
        let nyq_fade_span = (nyq_cap - nyq_fade_lo).max(1.0);
        let n_harm = ((nyq_cap / f0).floor() as usize).clamp(1, HNM_MAX_HARMONICS);
        self.n_harm = n_harm;

        // Exact Fant (1995) / Hanson (1997) LF glottal spectral envelope:
        // higher-F0 female vocal folds exhibit a longer relative return phase `T_a / T_0`, so the
        // spectral corners `f_corner` and `fa_base` scale sublinearly (`f0^0.45`) above `120 Hz`
        // (bit-exact below `120 Hz` for warm baritone voices, preventing +6 dB thin/bright glare
        // on female voices).
        let f0_sublin = if f0 > 120.0 {
            120.0 * (f0 / 120.0).powf(0.45)
        } else {
            f0
        };
        let f_corner = 1.85 * f0_sublin;
        let ra_fant = ((-1.0 + 4.8 * p.eff_rd) / 100.0).clamp(0.008, 0.12);
        let ra_eff = (ra_fant * p.ra_scale).clamp(0.006, 0.14);
        let fa_base = (f0_sublin / (TAU * ra_eff)).clamp(220.0, 2_600.0);

        let twang_mult =
            1.0 + 0.38 * p.epilarynx_twang + 0.14 * (p.epilarynx_inertance - 1.0).clamp(-0.6, 1.5);
        let tension_mult = 1.0 + 0.25 * p.phonation_tension;
        let pressure_mult =
            (0.72 + 0.30 * (p.lung_pressure_pa / 900.0).clamp(0.15, 2.2)).clamp(0.75, 1.38);
        let oq_mult = (1.0 - 0.45 * (p.te - 0.56)).clamp(0.72, 1.32);
        let sq_val = (p.tp / (p.te - p.tp).max(0.04)).clamp(1.0, 5.0);
        let sq_mult = (1.0 + 0.10 * (sq_val - 2.4) + 0.35 * p.glottal_skew_bias).clamp(0.75, 1.35);
        let above_f1_mult = 1.0 - 0.48 * p.above_f1;
        let fa_eff = (fa_base
            * twang_mult
            * tension_mult
            * pressure_mult
            * oq_mult
            * sq_mult
            * above_f1_mult)
            .clamp(200.0, 3_600.0);

        // Physically coupled H1 / H2 balance: H1 warmed by Rd, breathiness, and Hanson (1997)
        // posterior cartilaginous chink; H2 balanced and subtly stronger on chest/pressed males.
        let rd_warm = ((p.eff_rd - 0.65) / 1.15).clamp(0.0, 1.0);
        let breath_warm = (p.breathiness / 0.30).clamp(0.0, 1.0);
        let chink_excess = ((p.chink_cm2 - 0.014).max(0.0) / 0.018).clamp(0.0, 1.0);
        let chest_press = ((1.05 - p.eff_rd) / 0.65).clamp(0.0, 1.0);
        let male_chest = ((195.0 - f0) / 85.0).clamp(0.0, 1.0);
        let h1_mult =
            (1.10 + 0.14 * rd_warm + 0.10 * breath_warm + 0.34 * chink_excess).clamp(1.10, 1.54);
        let h2_mult =
            (0.98 + 0.10 * chest_press + 0.06 * male_chest * chest_press).clamp(0.98, 1.14);

        self.cached_fa_eff = fa_eff;
        self.cached_h1_mult = h1_mult;
        self.cached_h2_mult = h2_mult;

        let inv_corner_hz = 1.0 / f_corner.max(20.0);
        let inv_return_hz = 1.0 / fa_eff.max(100.0);

        let mut env = [0.0_f32; HNM_MAX_HARMONICS];
        let mut fant_sum_sq = 0.0_f32;
        for (idx, slot) in env.iter_mut().take(n_harm).enumerate() {
            let h = idx + 1;
            let fh = (h as f32) * f0;
            let r_c = fh * inv_corner_hz;
            let r_a = fh * inv_return_hz;
            let mut mag = 1.0 / ((1.0 + r_c * r_c) * (1.0 + r_a * r_a)).sqrt();
            if h == 1 {
                mag *= h1_mult;
            } else if h == 2 {
                mag *= h2_mult;
            }
            if fh > nyq_fade_lo {
                mag *= ((nyq_cap - fh) / nyq_fade_span).clamp(0.0, 1.0);
            }
            *slot = mag;
            fant_sum_sq += mag * mag;
        }

        // Smoothly imprint cloned `GlottalManifold` / `GlottalWavetable` harmonic magnitude
        // profile onto the Fant LF envelope while keeping exact RMS calibration & Golden-Angle
        // phase dispersion (zero impulsive phase-locked buzz!).
        if let Some((spec, blend)) = wt_spec
            && blend > 1e-4
        {
            let fant_rms = (0.5 * fant_sum_sq).sqrt();
            let wt_energy: f32 = spec.iter().take(n_harm).map(|&v| v * v).sum();
            if wt_energy > 1e-6 && fant_rms > 1e-6 {
                let b = blend.clamp(0.0, 1.0);
                for (idx, slot) in env.iter_mut().take(n_harm).enumerate() {
                    let fh = ((idx + 1) as f32) * f0;
                    let nyq_w = if fh > nyq_fade_lo {
                        ((nyq_cap - fh) / nyq_fade_span).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let mut wt_mag = spec[idx] * fant_rms * nyq_w;
                    if idx == 0 {
                        wt_mag *= 1.0 + 0.16 * chink_excess;
                    }
                    *slot = *slot * (1.0 - b) + wt_mag * b;
                }
            }
        }

        // Accumulate exact 4-pole passband-matched harmonic energy across the 4 aspiration bands
        // and apply continuous per-harmonic aperiodicity attenuation `sqrt(1 - ap(fh)^2)`.
        let ap = self.smoothed_ap;
        let fm_hz = self.smoothed_fm_hz;
        let mut band_energy = [0.0_f32; 4];
        let fc_f32 = [
            HNM_NOISE_BAND_HZ[0].min(sr_hz * 0.42) as f32,
            HNM_NOISE_BAND_HZ[1].min(sr_hz * 0.42) as f32,
            HNM_NOISE_BAND_HZ[2].min(sr_hz * 0.42) as f32,
            HNM_NOISE_BAND_HZ[3].min(sr_hz * 0.42) as f32,
        ];
        let q_f32 = [
            HNM_NOISE_BAND_Q[0] as f32,
            HNM_NOISE_BAND_Q[1] as f32,
            HNM_NOISE_BAND_Q[2] as f32,
            HNM_NOISE_BAND_Q[3] as f32,
        ];

        for idx in 0..n_harm {
            let fh = ((idx + 1) as f32) * f0;
            let mag = env[idx];
            let p_h = 0.5 * mag * mag;
            for b in 0..4 {
                band_energy[b] += p_h * bp4_power_resp(fh, fc_f32[b], q_f32[b]);
            }
            let ap_h = interpolate_hnm_ap(fh, ap, fm_hz);
            self.h_amps[idx] = mag * (1.0 - ap_h * ap_h).max(0.0).sqrt();
        }
        for slot in self.h_amps.iter_mut().skip(n_harm) {
            *slot = 0.0;
        }

        // For low-F0 voices where `64 * f0 < 10 kHz`, integrate the analytical Fant LF tail up to
        // `min(10.5 kHz, 0.42 * sr)` into Bands 2 & 3 so high-band glottal air never starves.
        let tail_cap = (0.42 * sr).min(10_500.0);
        let mut h_tail = n_harm + 1;
        while (h_tail as f32) * f0 <= tail_cap && h_tail <= 192 {
            let fh = (h_tail as f32) * f0;
            let r_c = fh * inv_corner_hz;
            let r_a = fh * inv_return_hz;
            let p_h = 0.5 / ((1.0 + r_c * r_c) * (1.0 + r_a * r_a));
            band_energy[2] += p_h * bp4_power_resp(fh, fc_f32[2], q_f32[2]);
            band_energy[3] += p_h * bp4_power_resp(fh, fc_f32[3], q_f32[3]);
            h_tail += 1;
        }

        // Exact energy-matched 4-band stochastic aspiration gains (Band 3 carries a gentle 1.35x
        // turbulent-jet presence factor scaled smoothly by `aspiration_softness`).
        let asp_hi_tilt = 1.12 - 0.24 * p.aspiration_softness.clamp(0.0, 1.0);
        for b in 0..4 {
            let band_rms = band_energy[b].max(0.0).sqrt();
            let jet_presence = if b == 3 { 1.35 * asp_hi_tilt } else { 1.0 };
            self.noise_gains[b] = (ap[b] * band_rms * jet_presence) / HNM_PS_MOD_RMS;
        }

        self.cached_f0 = f0;
        self.cached_rd = p.eff_rd;
        self.cached_voicing = p.voicing;
        self.update_accum_s = 0.0;
    }

    /// Synthesizes an auxiliary avian syrinx chord voice via the same single-`sin_cos`
    /// zero-aliasing angle-addition recurrence and Golden-Angle dispersion phasors.
    fn eval_aux_syrinx(&self, phase: f32, aux_f0: f32, sr: f32) -> f32 {
        let f0 = aux_f0.clamp(35.0, 1_600.0);
        let nyq_cap = (0.41 * sr).min(18_000.0);
        let n_aux = ((nyq_cap / f0).floor() as usize).clamp(1, HNM_MAX_HARMONICS);
        let inv_corner_hz = 1.0 / (1.85 * f0).max(20.0);
        let inv_return_hz = 1.0 / self.cached_fa_eff.max(100.0);
        let ap = self.smoothed_ap;
        let fm_hz = self.smoothed_fm_hz;

        let (s1, c1) = (phase * TAU).sin_cos();
        let mut ch = c1;
        let mut sh = s1;
        let mut sum = 0.0_f32;
        for idx in 0..n_aux {
            let h = idx + 1;
            let fh = (h as f32) * f0;
            let r_c = fh * inv_corner_hz;
            let r_a = fh * inv_return_hz;
            let mut mag = 1.0 / ((1.0 + r_c * r_c) * (1.0 + r_a * r_a)).sqrt();
            if h == 1 {
                mag *= self.cached_h1_mult;
            } else if h == 2 {
                mag *= self.cached_h2_mult;
            }
            let ap_h = interpolate_hnm_ap(fh, ap, fm_hz);
            let amp = mag * (1.0 - ap_h * ap_h).max(0.0).sqrt();
            let wave = sh * self.disp_cos[idx] + ch * self.disp_sin[idx];
            sum += amp * wave;

            let next_c = ch * c1 - sh * s1;
            let next_s = sh * c1 + ch * s1;
            ch = next_c;
            sh = next_s;
        }
        sum
    }

    /// Synthesizes zero-half-cycle-DC Tuvan Kargyraa period-2 (`0.5*F0`, `1.5*F0`, `2.5*F0`)
    /// ventricular false-fold subharmonics using cosine odd multiples (`∫_0^{0.5} cos(2π k u) du = 0`).
    #[inline]
    fn eval_kargyraa_subharmonic(depth: f32, sub2_phase: f32) -> f32 {
        let (sin_base, cos_base) = (sub2_phase * TAU).sin_cos();
        let triple_sin = 3.0 * sin_base - 4.0 * sin_base * sin_base * sin_base;
        let triple_cos = 4.0 * cos_base * cos_base * cos_base - 3.0 * cos_base;
        let double_sin = 2.0 * sin_base * cos_base;
        let double_cos = cos_base * cos_base - sin_base * sin_base;
        let fifth_cos = triple_cos * double_cos - triple_sin * double_sin;
        depth * (0.95 * cos_base + 0.45 * triple_cos + 0.18 * fifth_cos)
    }

    /// Advances the 4 energy-matched 4-pole stochastic glottal aspiration bands by one sample.
    #[inline]
    fn step_stochastic_bands(&mut self, rng: &mut Rng) -> f32 {
        let mut stoch_raw = 0.0_f32;
        for b in 0..4 {
            let white = f64::from(rng.next_bipolar());
            let bp1 = self.noise_bp_a[b].process(white);
            let bp2 = self.noise_bp_b[b].process(bp1);
            let unit_n = (bp2 as f32) * self.noise_inv_rms[b];
            stoch_raw += unit_n * self.noise_gains[b];
        }
        stoch_raw
    }

    /// Smooths dynamic `F_m` (`~15 ms`) and 4-band `ap[4]` (`~5 ms`), snapping immediately on
    /// first sample or sample-rate changes.
    fn update_smoothed_controls(&mut self, p: &HnmParams, snap: bool, dt: f32) {
        let target_fm = compute_max_voiced_freq_hz(DsmParams {
            rd: p.eff_rd,
            breathiness: p.breathiness,
            vocal_effort: p.vocal_effort,
            phonation_tension: p.phonation_tension,
            epilarynx_twang: p.epilarynx_twang,
            age_years: p.age_years,
            mucosal_ripple: p.mucosal_ripple,
            glottal_skew_bias: p.glottal_skew_bias,
            startup_breathy_env: p.startup_breathy_env,
            voicing: p.voicing,
            closure_gate: 0.5,
        });
        let target_ap = compute_hnm_aperiodicity(p);
        if snap {
            self.smoothed_fm_hz = target_fm;
            self.smoothed_ap = target_ap;
        } else {
            let fm_alpha = (dt / (0.015 + dt)).clamp(0.0, 1.0);
            self.smoothed_fm_hz =
                (self.smoothed_fm_hz + (target_fm - self.smoothed_fm_hz) * fm_alpha)
                    .clamp(2_000.0, 4_800.0);
            let ap_alpha = (dt / (0.005 + dt)).clamp(0.0, 1.0);
            for (cur, &tgt) in self.smoothed_ap.iter_mut().zip(&target_ap) {
                *cur = (*cur + (tgt - *cur) * ap_alpha).clamp(0.0, 0.96);
            }
        }
    }

    /// Advances the HNM harmonic + 4-band stochastic glottal source by one sample, returning
    /// `(voiced_hnm_deriv, stochastic_glottal, max_voiced_freq_hz)`.
    fn step(
        &mut self,
        p: &HnmParams,
        wt_spec: Option<(&[f32; HNM_MAX_HARMONICS], f32)>,
        rng: &mut Rng,
        dt: f32,
    ) -> (f32, f32, f32) {
        if !dt.is_finite() || dt <= 1e-7 {
            return (0.0, 0.0, self.smoothed_fm_hz);
        }
        let dt64 = f64::from(dt);
        let sr_hz = (1.0 / dt64).clamp(8_000.0, 192_000.0);

        let first_step = !self.initialized;
        if first_step {
            self.init_phases(rng);
        }
        let sr_changed = (sr_hz - self.cached_sr_hz).abs() > 1.0;
        self.update_noise_filters(sr_hz);
        self.update_smoothed_controls(p, first_step || sr_changed, dt);

        self.update_accum_s += dt;
        let need_refresh = first_step
            || sr_changed
            || self.update_accum_s >= HNM_UPDATE_HOP_S
            || (p.f0_hz - self.cached_f0).abs() > 2.0
            || (p.eff_rd - self.cached_rd).abs() > 0.05
            || (p.voicing - self.cached_voicing).abs() > 0.05;
        if need_refresh {
            self.refresh_envelope(p, sr_hz, wt_spec);
        }

        // Fast single-sin_cos angle-addition harmonic recurrence (`h = 1..=n_harm`) with
        // ultra-gentle `dt`-scaled micro-wander on `h >= 5`.
        let (s1, c1) = (p.phase_now * TAU).sin_cos();
        let mut ch = c1;
        let mut sh = s1;
        let wander_scale = 0.000_18 * (dt * 48_000.0).max(0.0).sqrt();
        let mut primary_harm = 0.0_f32;
        for idx in 0..self.n_harm {
            if idx >= 4 {
                let dtheta = self.wander_rng.next_bipolar() * wander_scale * self.sqrt_h[idx];
                let c_d = 1.0 - 0.5 * dtheta * dtheta;
                let dc = self.disp_cos[idx];
                let ds = self.disp_sin[idx];
                self.disp_cos[idx] = dc * c_d - ds * dtheta;
                self.disp_sin[idx] = ds * c_d + dc * dtheta;
            }
            primary_harm += self.h_amps[idx] * (sh * self.disp_cos[idx] + ch * self.disp_sin[idx]);
            let next_c = ch * c1 - sh * s1;
            let next_s = sh * c1 + ch * s1;
            ch = next_c;
            sh = next_s;
        }
        primary_harm *= p.supra_f1_mod;

        let sr_f32 = sr_hz as f32;
        let chord_harm = match (p.syrinx_active, p.third_active) {
            (true, true) => {
                let s1_h = self.eval_aux_syrinx(p.syrinx_phase, p.syrinx_f0, sr_f32);
                let s2_h = self.eval_aux_syrinx(p.third_phase, p.third_f0, sr_f32);
                0.48 * primary_harm + 0.28 * s1_h + 0.24 * s2_h
            }
            (true, false) => {
                0.62 * primary_harm
                    + 0.38 * self.eval_aux_syrinx(p.syrinx_phase, p.syrinx_f0, sr_f32)
            }
            (false, true) => {
                0.62 * primary_harm + 0.38 * self.eval_aux_syrinx(p.third_phase, p.third_f0, sr_f32)
            }
            (false, false) => primary_harm,
        };

        let karg = p.kargyraa_depth.clamp(0.0, 1.0);
        let harm_total = if karg > 1e-6 {
            (chord_harm + Self::eval_kargyraa_subharmonic(karg, p.sub2_phase)) / (1.0 + 0.24 * karg)
        } else {
            chord_harm
        };

        let v_clamped = p.voicing.clamp(0.0, 1.0);
        let voice_fade = ((v_clamped - 0.005).max(0.0) / 0.025).clamp(0.0, 1.0)
            * (p.lung_pressure_pa.max(0.0) / 40.0).clamp(0.0, 1.0);
        let asp_open =
            (p.open_phase_norm.clamp(0.0, 1.0) + (1.0 - v_clamped) * 0.50).clamp(0.0, 1.0);
        let ps_mod = 0.62 + 0.58 * asp_open;
        let stoch_raw = self.step_stochastic_bands(rng);
        let shout_headroom =
            1.0 + 0.14 * ((p.lung_pressure_pa - 1_200.0).max(0.0) / 1_000.0).clamp(0.0, 1.0);
        let scale = HNM_CALIB_GAIN * p.amp_scale * shout_headroom;
        let harm_out = harm_total * scale;
        let stoch_out = stoch_raw * ps_mod * scale * voice_fade;

        (harm_out + stoch_out, stoch_out, self.smoothed_fm_hz)
    }
}

/// Parametric LF glottal pulse generator with exact phase accumulation, biological modulation,
/// and first-principles Multi-Band Phase-Dispersed HNM + Stochastic glottal excitation.
#[derive(Debug, Clone)]
pub struct LfGlottis {
    /// Instantaneous glottal cycle phase in `[0.0, 1.0)`.
    phase: f32,
    /// Secondary avian syrinx phase accumulator in `[0.0, 1.0)`.
    syrinx_phase: f32,
    /// Optional third harmonic vocal-source frequency ratio (`0.0` = disabled; `> 0.05` = tri-source chord).
    syrinx_ratio_2: f32,
    /// Third avian syrinx phase accumulator in `[0.0, 1.0)`.
    syrinx_phase_2: f32,
    /// Tuvan Kargyraa ventricular false-fold period-2 (`F0/2`) subharmonic depth (`0.0..=1.0`).
    kargyraa_depth: f32,
    /// Alternating doublet parity for biological irregular pulse-train vocal fry.
    creak_odd: bool,
    /// Per-cycle amplitude multiplier for biological pulse-train vocal fry (`0.18..=1.12`).
    creak_amp_scale: f32,
    /// Per-cycle `F0` period-stretch multiplier for biological pulse-train vocal fry (`0.52..=1.05`).
    creak_f0_scale: f32,
    /// Per-cycle return-phase `Ra` tightening multiplier for localized creak clicks (`0.72..=1.0`).
    creak_ra_scale: f32,
    /// Per-cycle `Rd` offset sharpening main creak clicks and softening secondary pulses.
    creak_rd_offset: f32,
    /// Live held-vowel neuromuscular pitch micro-drift oscillator phase (`4.75 Hz`).
    micro_drift_phase: f32,
    /// Slow organic amplitude breath oscillator phase (`1.30 Hz`) paired with held-vowel drift.
    micro_breath_phase: f32,
    /// Emotional laryngeal micro-tremor phase (`4–8 Hz`).
    tremor_phase: f32,
    /// Singing cricothyroid vibrato phase (`5.5 Hz`).
    vibrato_phase: f32,
    /// Linville (2001) `4.8 Hz` senescent neuromuscular shimmer phase (active only for `age > 55 y`).
    senescent_phase: f32,
    /// Smoothed voicing gain (`0.0` = abducted/unvoiced, `1.0` = modal voicing).
    smooth_voicing: f32,
    /// Physiological arytenoid cartilage adduction state (`~14 ms` adduction / `~22 ms` abduction).
    arytenoid_adduction: f32,
    /// Remaining wet mucosal peel-off onset cycles (`2 -> 1 -> 0`) triggered when crossing from
    /// abducted (`< 0.12`) to voiced (`> 0.45`).
    peel_cycles_remaining: u8,
    /// Hysteresis arming flag re-armed when arytenoids abduct below `0.12`.
    arytenoid_peel_armed: bool,
    /// Dynamic vocal-fold fatigue accumulator (`0.0` = fresh, `1.0` = fatigued).
    fatigue_level: f32,
    /// Pink ($1/f$) noise filter for biological fundamental-frequency jitter.
    jitter_noise: PinkNoise,
    /// Pink ($1/f$) noise filter for biological amplitude shimmer.
    shimmer_noise: PinkNoise,
    /// Pink ($1/f$) noise filter for low-frequency cycle-level gravel perturbation.
    gravel_noise: PinkNoise,
    /// Pink ($1/f$) noise filter gently drifting emotional tremor rate across `4–8 Hz`.
    tremor_noise: PinkNoise,
    /// First-stage low-pass filter smoothing glottal aspiration (`-6 dB/oct`).
    asp_lpf: f32,
    /// Second-stage low-pass filter smoothing glottal aspiration (`-12 dB/oct` combined,
    /// `3.2 kHz` voiced / `4.2 kHz` unvoiced — warm human air with zero ultrasonic hiss).
    asp_lpf2: f32,
    /// One-pole high-pass filter (~900 Hz) placing voiced aspiration shimmer in the F3/F4 band
    /// (Klatt & Klatt 1990) rather than low-frequency F1 mud.
    asp_hpf: f32,
    /// Slow (`~1.37 Hz`) neuromuscular motor-unit drift oscillator phase.
    drift_phase_a: f32,
    /// Slow (`~2.69 Hz`) incommensurate neuromuscular motor-unit drift oscillator phase.
    drift_phase_b: f32,
    /// Heavily low-passed (`~1.4 Hz`) pink-noise state A for organic neuromuscular wander.
    drift_lpf_a: f32,
    /// Heavily low-passed (`~2.7 Hz`) pink-noise state B for organic neuromuscular wander.
    drift_lpf_b: f32,
    /// Pink noise generator feeding slow `1–3 Hz` neuromuscular motor-unit drift.
    drift_noise: PinkNoise,
    /// Per-cycle return-phase `Ta`/`Ra` micro-perturbation multiplier (`~0.94..1.06`).
    cycle_ra_scale: f32,
    /// Correlated per-cycle random-walk state driving `cycle_ra_scale`.
    cycle_ra_walk: f32,
    /// Organic per-cycle glottal-closure `Te` micro-randomization offset (`±0.6–1.4%`).
    cycle_te_micro: f32,
    /// Hysteresis arming flag set when voicing drops below `0.15` to trigger the breathy
    /// voicing-startup transient on the next transition above `0.50`.
    voicing_onset_armed: bool,
    /// Finite-duration decay phase in `[0.0, 1.0]` for the breathy voicing-startup transient
    /// (first 2–3 glottal cycles, `18–32 ms` scaled by `voicing_onset_softness`).
    startup_breathy_phase: f32,
    /// One-pole low-pass filter (~1.4 kHz) for false-fold ventricular rasp noise.
    rumble_lpf: f32,
    /// One-pole high-pass state (~320 Hz) removing sub-bass mud from false-fold rasp noise.
    rumble_hpf: f32,
    /// Cached exact analytical LF cycle coefficients (recomputed on `Rd`/skew change).
    lf_coeffs: LfCycleCoeffs,
    /// Completed glottal cycle counter driving sub-harmonic diplophonia.
    cycle_index: u64,
    /// Per-cycle amplitude multiplier from diplophonia, asymmetry, and chaotic gravel.
    cycle_amp_mod: f32,
    /// Per-cycle additive `Rd` offset from diplophonia, asymmetry, and chaotic gravel.
    cycle_rd_mod: f32,
    /// Per-cycle `F0` multiplier from diplophonia, asymmetry, and chaotic gravel.
    cycle_f0_mod: f32,
    /// Per-cycle closing-skew offset modulating glottal closure sharpness.
    cycle_skew_mod: f32,
    /// Deterministic logistic-map chaos state (`r = 3.82`) updated once per glottal cycle.
    chaos_state: f32,
    /// Dedicated bifurcation chaos state driven by left/right vocal-fold `anatomy.asymmetry`.
    asym_chaos_state: f32,
    /// Estimated vocal-tract first formant `F1` in Hz for Titze (2008) source–filter coupling.
    tract_f1_hz: f32,
    /// Epilaryngeal acoustic inertance multiplier (`1.0` = neutral baseline).
    epilarynx_inertance: f32,
    /// Backward-traveling subglottal tracheal acoustic pressure in Pascals (`-600.0..=600.0`).
    subglottal_bwd_pa: f32,
    /// Deterministic logistic-map bifurcation state active during `F0`–`F1` register crossing.
    register_chaos_state: f32,
    /// Optional single inverse-filtered glottal pulse wavetable blended with the LF pulse.
    /// Boxed to keep `LfGlottis` compact when no wavetable is attached.
    wavetable: Option<Box<GlottalWavetable>>,
    /// Precomputed 64-harmonic unit-RMS spectral magnitude profile for `wavetable`.
    wavetable_spec: Option<Box<[f32; HNM_MAX_HARMONICS]>>,
    /// Optional multi-effort wavetable bank (`soft`/`modal`/`pressed`) crossfaded by vocal effort.
    wavetable_bank: Option<Box<GlottalWavetableBank>>,
    /// Precomputed 64-harmonic unit-RMS spectral magnitude profiles `[soft, modal, pressed]`.
    wavetable_bank_specs: Option<Box<[[f32; HNM_MAX_HARMONICS]; 3]>>,
    /// Optional living multi-cycle QCP glottal residual manifold traversed via Markov neighbor walk.
    manifold: Option<Box<GlottalManifold>>,
    /// Pre-integrated normalized `[0.0, 1.0]` volume-velocity pulses matching `manifold.cycles`.
    manifold_pulses: Vec<[f32; 128]>,
    /// Precomputed 64-harmonic unit-RMS spectral magnitude profiles matching `manifold.cycles`.
    manifold_specs: Vec<[f32; HNM_MAX_HARMONICS]>,
    /// Active cycle index in `manifold`.
    manifold_idx: usize,
    /// Previous cycle index in `manifold` crossfaded across `phase ∈ [0.0, 0.12]` for zero click.
    prev_manifold_idx: usize,
    /// Chaotic drift state driving the local Markov-chain neighbor walk on `manifold`.
    manifold_walk_state: f32,
    /// Fine-grained Klatt & Klatt (1990) glottal voice-quality controls.
    voice_quality: GlottalVoiceQuality,
    /// Multi-band Golden-Angle phase-dispersed HNM + 4-band stochastic glottal flow-derivative
    /// source driving `FormantTract::step_hires` with natural non-buzzy human timbre.
    hnm: HnmHarmonicNoiseSource,
    /// One-pole Klatt spectral-tilt low-pass filter state.
    tilt_lpf: f32,
    /// Deterministic logistic-map chaos state driving irregular creaky/glottalized double-pulsing.
    glot_chaos_state: f32,
    /// Most recent pitch-synchronous intra-cycle glottal state (including HNM radiated
    /// glottal flow derivative `dU_g/dt`, open-phase envelope, aperture, and aspiration mod).
    last_cycle: GlottalCycleState,
    /// One-pole low-pass filter (`~140 Hz`) isolating slow supraglottal back-pressure for
    /// `inertive_beta` while separating instantaneous `F1` standing-wave AC pressure.
    supra_slow_lpf: f32,
    /// One-pole low-pass filter (`~140 Hz`) isolating slow subglottal backward pressure while
    /// separating instantaneous tracheal standing-wave AC pressure.
    sub_slow_lpf: f32,
}

impl Default for LfGlottis {
    fn default() -> Self {
        Self::new()
    }
}

impl LfGlottis {
    /// Creates a new LF glottal source initialized at phase zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: 0.0,
            syrinx_phase: 0.0,
            syrinx_ratio_2: 0.0,
            syrinx_phase_2: 0.0,
            kargyraa_depth: 0.0,
            creak_odd: false,
            creak_amp_scale: 1.0,
            creak_f0_scale: 1.0,
            creak_ra_scale: 1.0,
            creak_rd_offset: 0.0,
            micro_drift_phase: 0.0,
            micro_breath_phase: 0.0,
            tremor_phase: 0.0,
            vibrato_phase: 0.0,
            senescent_phase: 0.0,
            smooth_voicing: 0.0,
            arytenoid_adduction: 0.0,
            peel_cycles_remaining: 0,
            arytenoid_peel_armed: true,
            fatigue_level: 0.0,
            jitter_noise: PinkNoise::new(),
            shimmer_noise: PinkNoise::new(),
            gravel_noise: PinkNoise::new(),
            tremor_noise: PinkNoise::new(),
            asp_lpf: 0.0,
            asp_lpf2: 0.0,
            asp_hpf: 0.0,
            drift_phase_a: 0.0,
            drift_phase_b: 0.0,
            drift_lpf_a: 0.0,
            drift_lpf_b: 0.0,
            drift_noise: PinkNoise::new(),
            cycle_ra_scale: 1.0,
            cycle_ra_walk: 0.0,
            cycle_te_micro: 0.0,
            voicing_onset_armed: true,
            startup_breathy_phase: 0.0,
            rumble_lpf: 0.0,
            rumble_hpf: 0.0,
            lf_coeffs: LfCycleCoeffs::uninitialized(),
            cycle_index: 0,
            cycle_amp_mod: 1.0,
            cycle_rd_mod: 0.0,
            cycle_f0_mod: 1.0,
            cycle_skew_mod: 0.0,
            chaos_state: 0.37,
            asym_chaos_state: 0.41,
            tract_f1_hz: DEFAULT_TRACT_F1_HZ,
            epilarynx_inertance: 1.0,
            subglottal_bwd_pa: 0.0,
            register_chaos_state: 0.43,
            wavetable: None,
            wavetable_spec: None,
            wavetable_bank: None,
            wavetable_bank_specs: None,
            manifold: None,
            manifold_pulses: Vec::new(),
            manifold_specs: Vec::new(),
            manifold_idx: 0,
            prev_manifold_idx: 0,
            manifold_walk_state: 0.61,
            voice_quality: GlottalVoiceQuality {
                oq_override: None,
                sq_override: None,
                tilt_db: 0.0,
                glottalization: 0.0,
            },
            hnm: HnmHarmonicNoiseSource::new(),
            tilt_lpf: 0.0,
            glot_chaos_state: 0.53,
            last_cycle: GlottalCycleState {
                flow_derivative: 0.0,
                open_phase_norm: 0.0,
                glottal_area_norm: 0.0,
                aspiration_mod: 0.0,
                stochastic_glottal: 0.0,
                max_voiced_freq_hz: DEFAULT_MAX_VOICED_FREQ_HZ,
            },
            supra_slow_lpf: 0.0,
            sub_slow_lpf: 0.0,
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

    /// Returns the most recent normalized analytical glottal flow derivative `E(t) = dU_g/dt`
    /// (plus voiced/unvoiced aspiration and false-fold rasp), suitable for driving a
    /// Klatt–Fant cascade–parallel formant vocal tract with exact zero DC offset.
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
    /// to strengthen rightward glottal flow skewing and upper-harmonic excitation when `F0 < F1`.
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

    /// Sets a third independent harmonic vocal-source frequency ratio (`0.0` = disabled;
    /// `> 0.05` runs a 3rd syrinx voice in 3-part polyphonic chord harmony `0.48 / 0.28 / 0.24`).
    pub fn set_syrinx_second_ratio(&mut self, ratio: f32) {
        if !ratio.is_finite() || ratio <= 0.05 {
            self.syrinx_ratio_2 = 0.0;
            self.syrinx_phase_2 = 0.0;
        } else {
            self.syrinx_ratio_2 = ratio.clamp(0.05, 4.0);
        }
    }

    /// Returns the currently configured third syrinx frequency ratio (`0.0` when disabled).
    #[must_use]
    pub const fn syrinx_second_ratio(&self) -> f32 {
        self.syrinx_ratio_2
    }

    /// Sets Tuvan Kargyraa ventricular false-fold period-2 (`F0/2`) subharmonic depth
    /// (`0.0..=1.0`, default `0.0`), locking false folds into crisp bass throat-singing
    /// subharmonics with sharp alternating closure harmonics.
    pub fn set_kargyraa_depth(&mut self, depth: f32) {
        self.kargyraa_depth = if depth.is_finite() {
            depth.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Returns the currently configured Tuvan Kargyraa ventricular subharmonic depth in `[0.0, 1.0]`.
    #[must_use]
    pub const fn kargyraa_depth(&self) -> f32 {
        self.kargyraa_depth
    }

    /// Returns the instantaneous physiological arytenoid cartilage adduction state in `[0.0, 1.0]`.
    #[must_use]
    pub const fn arytenoid_adduction(&self) -> f32 {
        self.arytenoid_adduction
    }

    /// Returns the number of wet mucosal peel-off onset cycles remaining (`0..=2`).
    #[must_use]
    pub const fn peel_cycles_remaining(&self) -> u8 {
        self.peel_cycles_remaining
    }

    /// Returns the active cycle index in the attached [`GlottalManifold`] (`0` when unset).
    #[must_use]
    pub const fn manifold_index(&self) -> usize {
        self.manifold_idx
    }

    /// Returns the current accumulated vocal-fold fatigue level in `[0.0, 1.0]`.
    #[must_use]
    pub const fn fatigue_level(&self) -> f32 {
        self.fatigue_level
    }

    /// Sets the optional inverse-filtered glottal pulse wavetable (clamping `blend` to `[0.0, 1.0]`).
    pub fn set_wavetable(&mut self, mut table: GlottalWavetable) {
        self.wavetable_bank = None;
        self.wavetable_bank_specs = None;
        self.manifold = None;
        self.manifold_pulses.clear();
        self.manifold_specs.clear();
        if table.blend <= 0.0 || !table.blend.is_finite() {
            self.wavetable = None;
            self.wavetable_spec = None;
            return;
        }
        table.blend = table.blend.clamp(0.0, 1.0);
        let spec = extract_wavetable_spectrum(&table);
        self.wavetable_spec = Some(Box::new(spec));
        self.wavetable = Some(Box::new(table));
    }

    /// Sets a multi-effort [`GlottalWavetableBank`] crossfaded dynamically by vocal effort and
    /// subglottal pressure.
    pub fn set_wavetable_bank(&mut self, mut bank: GlottalWavetableBank) {
        self.manifold = None;
        self.manifold_pulses.clear();
        self.manifold_specs.clear();
        if !bank.sanitize() {
            self.wavetable_bank = None;
            self.wavetable_bank_specs = None;
            return;
        }
        self.wavetable = None;
        self.wavetable_spec = None;
        let specs = [
            extract_wavetable_spectrum(&bank.soft),
            extract_wavetable_spectrum(&bank.modal),
            extract_wavetable_spectrum(&bank.pressed),
        ];
        self.wavetable_bank_specs = Some(Box::new(specs));
        self.wavetable_bank = Some(Box::new(bank));
    }

    /// Attaches a living multi-cycle [`GlottalManifold`], stepped on every glottal phase wrap
    /// via a smooth local Markov-chain neighbor walk (`-2..=+2` modulo `len`) with a click-free
    /// `0..0.12` cosine crossfade and harmonic spectral blending into [`HnmHarmonicNoiseSource`].
    pub fn set_wavetable_manifold(&mut self, manifold: &GlottalManifold) {
        self.wavetable = None;
        self.wavetable_spec = None;
        self.wavetable_bank = None;
        self.wavetable_bank_specs = None;
        let Some(sanitized) =
            GlottalManifold::from_cycles(&manifold.cycles, &manifold.stochastic_envs, manifold.blend)
        else {
            self.manifold = None;
            self.manifold_pulses.clear();
            self.manifold_specs.clear();
            self.manifold_idx = 0;
            self.prev_manifold_idx = 0;
            return;
        };
        let mut pulses = Vec::with_capacity(sanitized.cycles.len());
        let mut specs = Vec::with_capacity(sanitized.cycles.len());
        for cyc in &sanitized.cycles {
            let deriv64: [f64; 128] = std::array::from_fn(|bin| f64::from(cyc[bin]));
            pulses.push(integrate_normalized_flow(&deriv64));
            specs.push(extract_harmonic_spectrum(cyc));
        }
        self.manifold_pulses = pulses;
        self.manifold_specs = specs;
        self.manifold = Some(Box::new(sanitized));
        self.manifold_idx = 0;
        self.prev_manifold_idx = 0;
    }

    /// Updates dynamic mucosal fatigue under sustained loud phonation and recovers during silence.
    fn update_fatigue(&mut self, lung_pressure_pa: f32, habits: &SpeakingHabits, dt: f32) {
        let fatigue_rate = habits.fatigue_rate.clamp(0.0, 1.0);
        let effort = habits.vocal_effort.clamp(0.0, 1.0);
        let loud_drive = ((lung_pressure_pa - 600.0).max(0.0) / 800.0).clamp(0.0, 2.0)
            * self.smooth_voicing
            * (0.5 + 0.8 * effort);

        if fatigue_rate > 0.0 && loud_drive > 0.05 {
            let growth = 0.10 * fatigue_rate * loud_drive * (1.0 - self.fatigue_level) * dt;
            self.fatigue_level = (self.fatigue_level + growth).clamp(0.0, 1.0);
        } else if loud_drive <= 0.05 {
            self.fatigue_level = (self.fatigue_level - 0.015 * dt).max(0.0);
        }
    }

    /// Computes Titze (2008) Fig. 6 `F0`–`F1` register-crossing cycle offsets `(amp, f0, rd, skew)`.
    fn update_register_break(&mut self, reg: f32, sub2: f32) -> (f32, f32, f32, f32) {
        if reg <= 1e-6 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let bif_r = (3.55 + 0.38 * reg).clamp(3.55, 3.95);
        self.register_chaos_state =
            (bif_r * self.register_chaos_state * (1.0 - self.register_chaos_state))
                .clamp(0.02, 0.98);
        let reg_bif = ((self.register_chaos_state - 0.58) * 2.0).clamp(-1.0, 1.0);
        (
            reg * (0.14 * sub2 + 0.12 * reg_bif),
            reg * (0.045 * sub2 + 0.055 * reg_bif),
            reg * (0.28 + 0.20 * reg_bif),
            -reg * 0.07,
        )
    }

    /// Computes left/right vocal-fold asymmetry Feigenbaum period-doubling & voice-crack cycle
    /// offsets `(amp, f0, rd, skew)`.
    fn update_asymmetry_bifurcation(&mut self, asym: f32, sub2: f32) -> (f32, f32, f32, f32) {
        if asym <= 1e-6 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let asym_norm = asym * 2.0; // 0..1
        let bif_r = (3.48 + 0.49 * asym_norm).clamp(3.48, 3.97);
        self.asym_chaos_state =
            (bif_r * self.asym_chaos_state * (1.0 - self.asym_chaos_state)).clamp(0.02, 0.98);
        let bif = ((self.asym_chaos_state - 0.58) * 2.0).clamp(-1.0, 1.0);
        // Brief voice-crack bifurcation spikes at higher asymmetry (> 0.20).
        let crack = if asym > 0.20 && self.asym_chaos_state > 0.87 {
            ((asym - 0.20) / 0.30).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Mild anatomical asymmetry (< 0.12) stays largely pitch-stable so gravelly actors retain
        // high word clarity, while strong fold asymmetry (> 0.18) triggers full Feigenbaum chaos.
        let te_drive = asym_norm * asym_norm.sqrt();
        (
            asym_norm * (0.11 * sub2 + 0.09 * bif) - crack * 0.12,
            te_drive * (0.008 * sub2 + 0.010 * bif) + crack * 0.032,
            te_drive * (0.11 * bif - 0.05 * sub2) + crack * 0.20,
            te_drive * 0.04 * bif,
        )
    }

    /// Updates biological irregular pulse-train vocal fry doublet state on glottal cycle wrap.
    ///
    /// Real human vocal fry alternates crisp localized creak clicks with strongly attenuated,
    /// period-stretched secondary pulses (`38–62 Hz` creak rate) and slightly tightened return
    /// phase so each click rings the vocal tract and decays before the next creak impulse.
    fn update_creak_cycle(&mut self, fry_strength: f32, rng: &mut Rng) {
        if fry_strength <= 0.06 {
            self.creak_odd = false;
            self.creak_amp_scale = 1.0;
            self.creak_f0_scale = 1.0;
            self.creak_ra_scale = 1.0;
            self.creak_rd_offset = 0.0;
            return;
        }
        self.creak_odd = !self.creak_odd;
        let irreg = rng.next_bipolar();
        let fry_ramp = ((fry_strength - 0.06) / 0.14).clamp(0.0, 1.0);
        let fry_eff = fry_strength * fry_ramp;
        if self.creak_odd {
            // Attenuated, period-stretched odd creak pulse with tightened return phase.
            let base_amp = 1.0 + (0.28 - 1.0) * fry_eff;
            let base_f0 = 1.0 + (0.66 - 1.0) * fry_eff;
            let base_ra = 1.0 + (0.78 - 1.0) * fry_eff;
            self.creak_amp_scale = (base_amp + 0.07 * fry_eff * irreg).clamp(0.18, 1.0);
            self.creak_f0_scale = (base_f0 + 0.05 * fry_eff * irreg).clamp(0.52, 1.0);
            self.creak_ra_scale = base_ra.clamp(0.72, 1.0);
            self.creak_rd_offset = (0.06 * fry_eff).clamp(0.0, 0.10);
        } else {
            // Strong localized main creak click with slightly crisper closure.
            self.creak_amp_scale = (1.0 + 0.06 * fry_eff + 0.03 * fry_eff * irreg).clamp(0.92, 1.12);
            self.creak_f0_scale = (1.0 + 0.02 * fry_eff * irreg).clamp(0.95, 1.05);
            self.creak_ra_scale = (1.0 - 0.14 * fry_eff).clamp(0.78, 1.0);
            self.creak_rd_offset = (-0.10 * fry_eff).clamp(-0.14, 0.0);
        }
    }

    /// Computes irregular glottal-fry / creaky-voice double-pulsing cycle offsets when
    /// `glot > 0.05`, engaging authentic glottal-stop `[ʔ]` irregular double-pulse constriction
    /// (tightened closure spike + suppressed alternating sub-pulse) when `glot > 0.65`.
    fn update_glottalization(&mut self, glot: f32) -> GlotCycleDelta {
        if glot <= 0.05 {
            return GlotCycleDelta {
                amp: 0.0,
                f0: 0.0,
                rd: 0.0,
                skew: 0.0,
                ra_mult: 1.0,
            };
        }
        self.glot_chaos_state =
            (3.79 * self.glot_chaos_state * (1.0 - self.glot_chaos_state)).clamp(0.02, 0.98);
        let ramp = ((glot - 0.05) / 0.20).clamp(0.0, 1.0);
        let depth = ((glot - 0.05) / 0.95).clamp(0.0, 1.0);
        let stop_drive = ((glot - 0.65).max(0.0) / 0.35).clamp(0.0, 1.0);
        let irreg = 0.85 + 0.30 * self.glot_chaos_state;
        if self.cycle_index.is_multiple_of(2) {
            // Strong glottalized impulse / glottal-stop `[ʔ]` tightened closure spike.
            GlotCycleDelta {
                amp: ramp * (0.02 + 0.04 * depth) + 0.08 * stop_drive,
                f0: ramp * 0.01 * depth * (irreg - 0.95),
                rd: -ramp * (0.08 + 0.14 * depth) - 0.12 * stop_drive,
                skew: -ramp * (0.015 + 0.025 * depth) - 0.03 * stop_drive,
                ra_mult: (1.0 - 0.24 * stop_drive).clamp(0.72, 1.0),
            }
        } else {
            // Alternate weak stretched pulse / glottal-stop `[ʔ]` suppressed alternating sub-pulse.
            let f0_curve = depth * depth.sqrt();
            GlotCycleDelta {
                amp: -ramp * (0.08 + 0.20 * depth) * irreg - 0.28 * stop_drive * irreg,
                f0: -ramp * (0.015 + 0.165 * f0_curve) * irreg - 0.09 * stop_drive * irreg,
                rd: ramp * (0.06 + 0.14 * depth) + 0.16 * stop_drive,
                skew: 0.0,
                ra_mult: (1.0 + 0.18 * stop_drive).clamp(1.0, 1.25),
            }
        }
    }

    /// Steps the local Markov-chain neighbor walk (`-2..=+2` modulo `len`) across the attached
    /// [`GlottalManifold`] on glottal phase wrap so consecutive cycles stay physically correlated.
    fn step_manifold_walk(&mut self, rng: &mut Rng) {
        let Some(manifold) = self.manifold.as_deref() else {
            return;
        };
        let len = manifold.cycles.len();
        if len <= 1 {
            self.prev_manifold_idx = 0;
            self.manifold_idx = 0;
            return;
        }
        self.prev_manifold_idx = self.manifold_idx % len;
        self.manifold_walk_state =
            (3.86 * self.manifold_walk_state * (1.0 - self.manifold_walk_state)).clamp(0.02, 0.98);
        let u_val = f32::midpoint(self.manifold_walk_state, 0.5 + 0.5 * rng.next_bipolar());
        let step_offset: usize = if u_val < 0.14 {
            len - (2 % len)
        } else if u_val < 0.42 {
            len - 1
        } else if u_val < 0.58 {
            0
        } else if u_val < 0.86 {
            1
        } else {
            2 % len
        };
        self.manifold_idx = (self.prev_manifold_idx + step_offset) % len;
    }

    /// Advances slow `1–3 Hz` neuromuscular motor-unit drift oscillators & low-passed pink-noise
    /// states, returning `(f0_mult, rd_offset, oq_offset)` (`±0.18 st`, `±0.035`, `±0.015` at
    /// `drift = 1.0`, exact identity `(1.0, 0.0, 0.0)` when `drift == 0.0`).
    fn step_neuromuscular_drift(
        &mut self,
        drift_raw: f32,
        rng: &mut Rng,
        dt: f32,
    ) -> (f32, f32, f32) {
        let drift = if drift_raw.is_finite() {
            drift_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if drift <= 1e-4 || dt <= 0.0 {
            return (1.0, 0.0, 0.0);
        }
        self.drift_phase_a = (self.drift_phase_a + 1.37 * dt).fract();
        self.drift_phase_b = (self.drift_phase_b + 2.69 * dt).fract();
        let pink = self.drift_noise.next_sample(rng).clamp(-1.0, 1.0);
        let alpha_a = (dt / (1.0 / (TAU * 1.40) + dt)).clamp(0.0, 1.0);
        let alpha_b = (dt / (1.0 / (TAU * 2.70) + dt)).clamp(0.0, 1.0);
        self.drift_lpf_a = (self.drift_lpf_a + (pink * 4.5 - self.drift_lpf_a) * alpha_a)
            .clamp(-1.0, 1.0);
        self.drift_lpf_b = (self.drift_lpf_b
            + ((pink - self.drift_lpf_a * 0.25) * 4.5 - self.drift_lpf_b) * alpha_b)
            .clamp(-1.0, 1.0);

        let a_rad = self.drift_phase_a * TAU;
        let b_rad = self.drift_phase_b * TAU;
        let drift_f0 = (0.55 * (a_rad + 0.7).sin()
            + 0.25 * (b_rad + 2.1).sin()
            + 0.20 * self.drift_lpf_a)
            .clamp(-1.0, 1.0);
        let drift_rd = (0.35 * (a_rad + 1.9).cos()
            + 0.45 * (b_rad + 2.1).sin()
            + 0.20 * self.drift_lpf_b)
            .clamp(-1.0, 1.0);
        let drift_oq = (0.45 * (b_rad + 0.4).cos()
            - 0.35 * (a_rad + 0.7).sin()
            + 0.20 * self.drift_lpf_a)
            .clamp(-1.0, 1.0);

        let f0_mult = 2.0_f32.powf((drift * 0.18 * drift_f0) / 12.0);
        let rd_offset = drift * 0.035 * drift_rd;
        let oq_offset = drift * 0.015 * drift_oq;
        (f0_mult, rd_offset, oq_offset)
    }

    /// Updates per-cycle return-phase `Ta` AR(1) walk and stochastic `Te`/`Ta`
    /// micro-randomization (`±0.6–1.4%`, scaled by `neuromuscular_drift + 0.5 * mucosal_ripple`),
    /// strictly gated off when both `jitter_amount == 0.0` and `neuromuscular_drift == 0.0`.
    fn update_micro_cycle_perturbation(
        &mut self,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        rng: &mut Rng,
    ) {
        let drift_amt = if habits.neuromuscular_drift.is_finite() {
            habits.neuromuscular_drift.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if drift_amt > 1e-4 {
            // Correlated AR(1) biological return-phase Ta micro-perturbation (±3..6%).
            self.cycle_ra_walk =
                (0.62 * self.cycle_ra_walk + 0.78 * rng.next_bipolar()).clamp(-1.0, 1.0);
            self.cycle_ra_scale = (1.0 + drift_amt * 0.055 * self.cycle_ra_walk).clamp(0.90, 1.10);
        } else {
            self.cycle_ra_walk = 0.0;
            self.cycle_ra_scale = 1.0;
        }

        let jitter_amt = if habits.jitter_amount.is_finite() {
            habits.jitter_amount.max(0.0)
        } else {
            0.0
        };
        let ripple_amt = if anatomy.mucosal_ripple.is_finite() {
            anatomy.mucosal_ripple.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if jitter_amt > 1e-6 || drift_amt > 1e-4 {
            let micro_scale = (drift_amt + 0.5 * ripple_amt).clamp(0.0, 1.0);
            let close_micro_amp = 0.0075 * micro_scale;
            let return_micro_amp = 0.014 * micro_scale;
            self.cycle_te_micro = (close_micro_amp * rng.next_bipolar()).clamp(-0.009, 0.009);
            let return_jitter = return_micro_amp * rng.next_bipolar();
            self.cycle_ra_scale = (self.cycle_ra_scale + return_jitter).clamp(0.88, 1.12);
        } else {
            self.cycle_te_micro = 0.0;
        }
    }

    /// Updates cycle-level diplophonia (`F0/2`, `F0/3`), left/right vocal-fold asymmetry
    /// bifurcations, `F0`–`F1` register-crossing bifurcations, ventricular collision occlusion,
    /// Tuvan Kargyraa period-2 subharmonics, irregular creaky-voice / glottal-stop `[ʔ]`
    /// double-pulsing, return-phase `Ta` micro-perturbation, and chaotic gravel modulation.
    #[allow(clippy::too_many_lines)]
    fn update_cycle_modulation(
        &mut self,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        params: CycleModParams,
        rng: &mut Rng,
    ) {
        self.cycle_index = self.cycle_index.wrapping_add(1);
        self.update_micro_cycle_perturbation(anatomy, habits, rng);

        let gravel = params.eff_gravel.clamp(0.0, 1.0);
        let sub = habits.subharmonic.clamp(0.0, 1.0);
        let asym = anatomy.asymmetry.clamp(0.0, 0.5);
        let vent_engage = params.vent_engage;
        let reg = params.reg_break.clamp(0.0, 1.0);
        let glot = params.eff_glot.clamp(0.0, 1.0);
        let karg = self.kargyraa_depth.clamp(0.0, 1.0);

        if gravel <= 1e-6
            && sub <= 1e-6
            && asym <= 1e-6
            && vent_engage <= 1e-6
            && reg <= 1e-6
            && glot <= 0.05
            && karg <= 1e-6
        {
            self.cycle_amp_mod = 1.0;
            self.cycle_rd_mod = 0.0;
            self.cycle_f0_mod = 1.0;
            self.cycle_skew_mod = 0.0;
            return;
        }

        // Sub-harmonic diplophonia: exact zero-mean F0/2 alternation and gentle F0/3 beating.
        let sub2 = if self.cycle_index.is_multiple_of(2) {
            1.0_f32
        } else {
            -1.0_f32
        };
        let sub3 = if self.cycle_index.is_multiple_of(3) {
            1.0_f32
        } else {
            -0.5_f32
        };
        let sub_signal = sub2 * 0.74 + sub3 * 0.26;

        // Deterministic logistic-map chaos (r = 3.82) blended with 1/f pink noise for organic gravel.
        self.chaos_state = (3.82 * self.chaos_state * (1.0 - self.chaos_state)).clamp(0.01, 0.99);
        let chaos = ((self.chaos_state - 0.62) * 2.0).clamp(-1.0, 1.0);
        let pink = self.gravel_noise.next_sample(rng).clamp(-1.0, 1.0);
        let rough = 0.55 * chaos + 0.45 * pink;

        // Left/right vocal-fold asymmetry drives Feigenbaum period-doubling & voice-crack chaos.
        let (asym_amp, asym_f0, asym_rd, asym_skew) = self.update_asymmetry_bifurcation(asym, sub2);

        // Coupled ventricular false-fold partial occlusion reinforces period-2 subharmonic grit.
        let vent_occlude = if vent_engage > 1e-4 {
            let alt = if self.cycle_index.is_multiple_of(2) {
                -0.11
            } else {
                0.05
            };
            vent_engage * alt
        } else {
            0.0
        };

        // Tuvan Kargyraa period-2 (`F0/2`) ventricular subharmonic lock: deep alternating
        // glottal+ventricular reinforcement on even cycles with crisp closure harmonics and
        // ventricular occlusion on odd cycles, keeping F0 strictly phase-locked.
        let (karg_amp, karg_rd, karg_skew, karg_ra_mult) = if karg > 1e-6 {
            if self.cycle_index.is_multiple_of(2) {
                (0.08 * karg, -0.18 * karg, -0.03 * karg, 1.0 - 0.22 * karg)
            } else {
                (-0.48 * karg, 0.16 * karg, 0.02 * karg, 1.0 + 0.14 * karg)
            }
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };

        // Titze (2008) Fig. 6 F0–F1 register-crossing perturbation (voice crack / yodel transition).
        let (reg_amp, reg_f0, reg_rd, reg_skew) = self.update_register_break(reg, sub2);

        // Irregular glottal-fry / creaky-voice / glottal-stop `[ʔ]` double-pulsing.
        let glot_d = self.update_glottalization(glot);

        let amp_min = if karg > 1e-6 || glot > 0.65 {
            0.30
        } else if glot > 0.05 {
            0.56
        } else {
            0.68
        };
        let amp_max = if karg > 1e-6 { 1.32 } else { 1.24 };
        let f0_min = if glot > 0.65 {
            0.66
        } else if glot > 0.05 {
            0.76
        } else {
            0.93
        };
        let rd_min = if karg > 1e-6 || glot > 0.65 {
            -0.42
        } else {
            -0.35
        };

        // Phase-stable gravelly roughness: route most of `gravel`, `subharmonic`, and ventricular
        // false-fold grit into return-phase `Ra` spectral modulation (`cycle_ra_scale`) and cycle
        // amplitude (`cycle_amp_mod`) rather than shifting glottal closure instant `te` by ±1 ms,
        // preserving realistic actor clarity (HNR 8–14 dB) while keeping authentic cinema rasp!
        let ra_rough_offset =
            sub * 0.14 * (-sub_signal) + gravel * 0.22 * rough + vent_engage * 0.10 * (-sub2);
        self.cycle_ra_scale = ((self.cycle_ra_scale + ra_rough_offset)
            * glot_d.ra_mult
            * karg_ra_mult)
            .clamp(0.56, 1.45);

        self.cycle_amp_mod = (1.0
            + sub * 0.10 * sub_signal
            + gravel * 0.085 * rough
            + asym_amp
            + vent_occlude
            + karg_amp
            + reg_amp
            + glot_d.amp)
            .clamp(amp_min, amp_max);
        self.cycle_f0_mod = (1.0
            + sub * 0.003 * sub_signal
            + gravel * 0.003 * rough
            + asym_f0
            + reg_f0
            + glot_d.f0)
            .clamp(f0_min, 1.07);
        self.cycle_rd_mod = (sub * 0.025 * (-sub_signal)
            + gravel * 0.035 * rough
            + asym_rd
            + karg_rd
            + reg_rd
            + glot_d.rd)
            .clamp(rd_min, 0.75);
        self.cycle_skew_mod = (sub * 0.012 * sub_signal
            + gravel * 0.015 * rough
            + asym_skew
            + karg_skew
            + reg_skew
            + glot_d.skew)
            .clamp(-0.14, 0.14);
    }

    /// Evaluates the primary glottal pulse (exact LF blended with manifold, wavetable bank, or
    /// single table) at the inertively skewed phase `phase_eff`.
    fn eval_primary_pulse(&self, phase_now: f32, phase_eff: f32, dynamic_effort: f32) -> f32 {
        let lf_pulse = self.lf_coeffs.eval(phase_eff);
        if let Some(manifold) = self.manifold.as_deref()
            && !self.manifold_pulses.is_empty()
            && manifold.blend > 0.0
        {
            let len = self.manifold_pulses.len();
            let cur_idx = self.manifold_idx % len;
            let prev_idx = self.prev_manifold_idx % len;
            let phi_tpl = warp_phase_to_gci(phase_eff, self.lf_coeffs.te);
            let cur_p = sample_wavetable_cubic(&self.manifold_pulses[cur_idx], phi_tpl)
                .clamp(0.0, 1.0);
            let wt = if phase_now < 0.12 && prev_idx != cur_idx {
                let prev_p = sample_wavetable_cubic(&self.manifold_pulses[prev_idx], phi_tpl)
                    .clamp(0.0, 1.0);
                let xfade = 0.5 - 0.5 * (PI * (phase_now / 0.12)).cos();
                (prev_p * (1.0 - xfade) + cur_p * xfade).clamp(0.0, 1.0)
            } else {
                cur_p
            };
            let blend = manifold.blend.clamp(0.0, 1.0);
            return (lf_pulse * (1.0 - blend) + wt * blend).clamp(0.0, 1.0);
        }
        if let Some(bank) = self.wavetable_bank.as_deref()
            && let Some((wt, blend)) =
                bank.blend_pulse_warped(dynamic_effort, phase_eff, self.lf_coeffs.te)
        {
            return (lf_pulse * (1.0 - blend) + wt * blend).clamp(0.0, 1.0);
        }
        match self.wavetable.as_deref() {
            Some(table) if table.blend > 0.0 => {
                let blend = table.blend.clamp(0.0, 1.0);
                let wt = if table.has_derivative {
                    let phi_tpl = warp_phase_to_gci(phase_eff, self.lf_coeffs.te);
                    sample_wavetable_cubic(&table.samples, phi_tpl).clamp(0.0, 1.0)
                } else {
                    sample_wavetable(&table.samples, phase_eff)
                };
                (lf_pulse * (1.0 - blend) + wt * blend).clamp(0.0, 1.0)
            }
            _ => lf_pulse,
        }
    }

    /// Evaluates the active cloned [`GlottalManifold`], [`GlottalWavetableBank`], or single
    /// [`GlottalWavetable`] unit-RMS 64-harmonic spectral profile into `out`, returning the
    /// effective crossfade blend weight in `[0.0, 1.0]` (`0.0` when no table/manifold is active).
    fn eval_active_wt_spectrum(
        &self,
        phase_now: f32,
        dynamic_effort: f32,
        out: &mut [f32; HNM_MAX_HARMONICS],
    ) -> f32 {
        if let Some(manifold) = self.manifold.as_deref()
            && !self.manifold_specs.is_empty()
            && manifold.blend > 0.0
        {
            let len = self.manifold_specs.len();
            let cur_idx = self.manifold_idx % len;
            let prev_idx = self.prev_manifold_idx % len;
            if phase_now < 0.12 && prev_idx != cur_idx {
                let xfade = 0.5 - 0.5 * (PI * (phase_now / 0.12)).cos();
                let prev_s = &self.manifold_specs[prev_idx];
                let cur_s = &self.manifold_specs[cur_idx];
                for (dst, (&p_val, &c_val)) in
                    out.iter_mut().zip(prev_s.iter().zip(cur_s.iter()))
                {
                    *dst = p_val * (1.0 - xfade) + c_val * xfade;
                }
            } else {
                out.copy_from_slice(&self.manifold_specs[cur_idx]);
            }
            return manifold.blend.clamp(0.0, 1.0);
        }
        if let Some(bank) = self.wavetable_bank.as_deref()
            && let Some(specs) = self.wavetable_bank_specs.as_deref()
        {
            let e = if dynamic_effort.is_finite() {
                dynamic_effort.clamp(0.0, 1.0)
            } else {
                0.5
            };
            let (lo_tab, hi_tab, lo_spec, hi_spec, frac) = if e <= 0.5 {
                (&bank.soft, &bank.modal, &specs[0], &specs[1], e * 2.0)
            } else {
                (
                    &bank.modal,
                    &bank.pressed,
                    &specs[1],
                    &specs[2],
                    (e - 0.5) * 2.0,
                )
            };
            let lo_b = lo_tab.blend.clamp(0.0, 1.0);
            let hi_b = hi_tab.blend.clamp(0.0, 1.0);
            let w_lo = (1.0 - frac) * lo_b;
            let w_hi = frac * hi_b;
            let total_b = (w_lo + w_hi).clamp(0.0, 1.0);
            if total_b <= 1e-6 {
                return 0.0;
            }
            let inv_b = 1.0 / total_b;
            for (dst, (&ls, &hs)) in out.iter_mut().zip(lo_spec.iter().zip(hi_spec.iter())) {
                *dst = (ls * w_lo + hs * w_hi) * inv_b;
            }
            return total_b;
        }
        if let Some(table) = self.wavetable.as_deref()
            && let Some(spec) = self.wavetable_spec.as_deref()
            && table.blend > 0.0
        {
            out.copy_from_slice(spec);
            return table.blend.clamp(0.0, 1.0);
        }
        0.0
    }

    /// Advances the LF glottal source by one sample (`dt = 1 / sample_rate`).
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

        // Smooth voicing adduction/abduction envelope: onset time constant scales with
        // `habits.voicing_onset_softness` (`~6 ms` crisp glottal attack at `0.0` to `~28 ms`
        // soft breathy onset at `1.0`), while voicing offset stays crisp (`2–4 ms`) for clean stops.
        let onset_soft = if habits.voicing_onset_softness.is_finite() {
            habits.voicing_onset_softness.clamp(0.0, 1.0)
        } else {
            0.35
        };
        let target_voicing = voicing.clamp(0.0, 1.0);
        let voice_tau_s = if target_voicing > self.smooth_voicing {
            0.006 + 0.022 * onset_soft
        } else {
            0.002 + 0.002 * onset_soft
        };
        let voice_alpha = if dt > 0.0 {
            (dt / (voice_tau_s + dt)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.smooth_voicing += (target_voicing - self.smooth_voicing) * voice_alpha;

        // Physiological arytenoid cartilage adduction (`~14 ms` adduction / `~22 ms` abduction)
        // and wet mucosal peel-off onset cycles (`2 -> 1 -> 0`) when crossing from abducted
        // (`< 0.12`) into voiced phonation (`> 0.45`).
        let was_abducted = self.arytenoid_adduction < 0.12;
        let ary_tau_s = if target_voicing > self.arytenoid_adduction {
            0.014
        } else {
            0.022
        };
        let ary_alpha = if dt > 0.0 {
            (dt / (ary_tau_s + dt)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.arytenoid_adduction = (self.arytenoid_adduction
            + (target_voicing - self.arytenoid_adduction) * ary_alpha)
            .clamp(0.0, 1.0);
        if self.arytenoid_adduction < 0.12 && target_voicing < 0.12 {
            self.arytenoid_peel_armed = true;
            self.peel_cycles_remaining = 0;
        }
        if self.arytenoid_peel_armed && was_abducted && target_voicing > 0.45 {
            self.peel_cycles_remaining = 2;
            self.arytenoid_peel_armed = false;
        }
        let (peel_rd_offset, peel_skew_offset) = match self.peel_cycles_remaining {
            0 => (0.0, 0.0),
            1 => (0.05 * onset_soft, 0.018 * onset_soft),
            _ => (0.12 * onset_soft, 0.045 * onset_soft),
        };

        // Breathy voicing-startup transient (first 2–3 glottal cycles): arm whenever voicing
        // falls below `0.15` and decay smoothly over `18–32 ms` (scaled by
        // `voicing_onset_softness`) upon rising above `0.50`, transiently widening `OQ` by
        // `+0.07 * env` and lowering `F_m` by `-650 Hz * env`.
        if target_voicing < 0.15 {
            self.voicing_onset_armed = true;
        }
        if self.voicing_onset_armed && target_voicing > 0.50 {
            self.startup_breathy_phase = 1.0;
            self.voicing_onset_armed = false;
        }
        let startup_breathy_env = if self.startup_breathy_phase > 0.0 {
            let phase_rem = self.startup_breathy_phase;
            let env = phase_rem * phase_rem * (3.0 - 2.0 * phase_rem);
            let startup_dur_s = 0.018 + 0.014 * onset_soft;
            if dt > 0.0 {
                self.startup_breathy_phase =
                    (self.startup_breathy_phase - dt / startup_dur_s).max(0.0);
            }
            env
        } else {
            0.0
        };
        let startup_oq_offset = 0.07 * startup_breathy_env;

        // Dynamic vocal-fold fatigue accumulator.
        self.update_fatigue(lung_pressure_pa, habits, dt);

        // Biological 1/f micro-jitter (F0) and shimmer (amplitude).
        let jitter =
            (1.0 + self.jitter_noise.next_sample(rng) * habits.jitter_amount).clamp(0.85, 1.15);
        let shimmer =
            (1.0 + self.shimmer_noise.next_sample(rng) * habits.shimmer_amount).clamp(0.75, 1.25);

        // Phrase-final sub-harmonic vocal fry & `Rd` relaxation governed by the speaker's
        // `habits.phrase_final_creak_onset` activation knee (`0.55..=0.95`, default `0.78`).
        let creak_onset = if habits.phrase_final_creak_onset.is_finite() {
            habits.phrase_final_creak_onset.clamp(0.55, 0.95)
        } else {
            0.78
        };
        let p_end = phrase_end_factor.clamp(0.0, 1.0);
        let eff_phrase_end = if creak_onset >= 0.78 {
            let knee = ((creak_onset - 0.78) / 0.22).clamp(0.0, 0.85);
            ((p_end - knee) / (1.0 - knee).max(1e-3)).clamp(0.0, 1.0)
        } else if p_end > 1e-5 {
            let early = ((0.78 - creak_onset) / 0.23).clamp(0.0, 1.0);
            p_end.powf(1.0 - 0.55 * early).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Conversational low-register & low-subglottal-pressure creak drive: activates only on
        // speakers with genuine creak habit (`fry_tendency > 0.14`) during deep unstressed pitch
        // dips (`< 0.79 * base_f0_hz`) and/or genuinely relaxed subglottal airflow troughs
        // (`< 470 Pa`), preventing false `F0/2` frog-buzz creak on normal conversational vowels.
        let fry_tendency = if habits.fry_tendency.is_finite() {
            habits.fry_tendency.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let conv_creak = if fry_tendency > 0.14 && target_voicing > 0.05 {
            let base_f0_ref = if habits.base_f0_hz.is_finite() {
                habits.base_f0_hz.max(55.0)
            } else {
                120.0
            };
            let safe_f0 = if target_f0_hz.is_finite() {
                target_f0_hz.max(0.0)
            } else {
                base_f0_ref
            };
            let safe_p = if lung_pressure_pa.is_finite() {
                lung_pressure_pa.max(0.0)
            } else {
                800.0
            };
            let low_f0_drive = ((0.79 - safe_f0 / base_f0_ref) / 0.16).clamp(0.0, 1.0);
            let low_p_drive = ((470.0 - safe_p) / 200.0).clamp(0.0, 1.0);
            (fry_tendency * (0.55 * low_f0_drive + 0.45 * low_p_drive)).clamp(0.0, 0.36)
        } else {
            0.0
        };
        let fry_strength = (fry_tendency * eff_phrase_end)
            .max(conv_creak)
            .clamp(0.0, 1.0);
        let phrase_end_rd_relax = eff_phrase_end * (0.04 + 0.14 * fry_tendency);
        if fry_strength <= 0.06 {
            self.creak_odd = false;
            self.creak_amp_scale = 1.0;
            self.creak_f0_scale = 1.0;
            self.creak_ra_scale = 1.0;
            self.creak_rd_offset = 0.0;
        }

        // 4–8 Hz emotional laryngeal micro-tremor (frequency gently drifts with 1/f noise).
        let tremor = habits.tremor_amount.clamp(0.0, 1.0);
        let (tremor_f0_mod, tremor_amp_mod) = if tremor > 1e-4 {
            let drift = self.tremor_noise.next_sample(rng).clamp(-1.0, 1.0);
            let tremor_hz = (5.8 + 1.8 * drift).clamp(4.0, 8.0);
            self.tremor_phase = (self.tremor_phase + tremor_hz * dt).fract();
            let wave = (self.tremor_phase * TAU).sin();
            let f0_mod = 2.0_f32.powf((tremor * 0.65 * wave) / 12.0);
            let amp_mod = (1.0 + tremor * 0.18 * wave).clamp(0.75, 1.25);
            (f0_mod, amp_mod)
        } else {
            (1.0, 1.0)
        };

        // 5.5 Hz singing cricothyroid vibrato (`habits.vibrato_depth` in semitones).
        let vib_depth = habits.vibrato_depth.clamp(0.0, 2.5);
        let (vib_f0_mod, vib_amp_mod) = if vib_depth > 1e-4 {
            self.vibrato_phase = (self.vibrato_phase + 5.5 * dt).fract();
            let wave = (self.vibrato_phase * TAU).sin();
            let f0_mod = 2.0_f32.powf((vib_depth * wave) / 12.0);
            let amp_mod = (1.0 + (vib_depth * 0.06).min(0.12) * wave).clamp(0.85, 1.15);
            (f0_mod, amp_mod)
        } else {
            (1.0, 1.0)
        };

        // Slow 1–3 Hz organic neuromuscular motor-unit drift across syllables.
        let (drift_f0_mod, drift_rd_offset, drift_oq_offset) =
            self.step_neuromuscular_drift(habits.neuromuscular_drift, rng, dt);

        // Subtle live organic micro-drift on held vowels (`4.75 Hz` pitch micro-variation,
        // `±0.12 st`, paired with a slow `1.30 Hz` amplitude breath), strictly gated off when
        // `habits.neuromuscular_drift <= 1e-4` so deterministic calibration stays exact.
        let neuro_drift = if habits.neuromuscular_drift.is_finite() {
            habits.neuromuscular_drift.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (micro_drift_f0_mod, micro_drift_amp_mod) = if neuro_drift > 1e-4 && dt > 0.0 {
            self.micro_drift_phase = (self.micro_drift_phase + 4.75 * dt).fract();
            self.micro_breath_phase = (self.micro_breath_phase + 1.30 * dt).fract();
            let scale = neuro_drift.sqrt();
            let (breath_sin, breath_cos) = (self.micro_breath_phase * TAU).sin_cos();
            let pitch_env = 0.78 + 0.22 * breath_cos;
            let micro_st = 0.12 * scale * pitch_env * (self.micro_drift_phase * TAU).sin();
            let f0_mod = 2.0_f32.powf(micro_st / 12.0);
            let amp_mod = (1.0 + 0.022 * scale * breath_sin).clamp(0.95, 1.05);
            (f0_mod, amp_mod)
        } else {
            (1.0, 1.0)
        };

        // Linville (2001) physiological laryngeal aging (presbyphonic bowing strictly for
        // `age_years > 55`): subtle posterior chink, return-phase `Rd` softness (`+0.04 * elder_bow`),
        // and `4.8 Hz` senescent neuromuscular shimmer (`±3.5% * elder_bow`); exact identity `<= 55 y`.
        let elder_bow = if anatomy.age_years.is_finite() {
            ((anatomy.age_years - 55.0).max(0.0) / 40.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let senescent_amp_mod = if elder_bow > 1e-4 {
            self.senescent_phase = (self.senescent_phase + 4.8 * dt).fract();
            1.0 + elder_bow * 0.035 * (self.senescent_phase * TAU).sin()
        } else {
            1.0
        };

        // Laver (1980) phonation tension continuum (`-1.0` = slack/breathy, `+1.0` = pressed/tense).
        let tension = if habits.phonation_tension.is_finite() {
            habits.phonation_tension.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let tension_rd_offset = if tension < 0.0 {
            (-tension) * 0.55
        } else {
            -tension * 0.22
        };
        let tension_oq_offset = if tension < 0.0 {
            (-tension) * 0.09
        } else {
            -tension * 0.08
        };
        let tension_sq_offset = tension * 0.55;
        let tension_skew_offset = -0.025 * tension.max(0.0);
        let tension_beta_offset = 0.035 * tension.max(0.0);
        let tension_chink_air = (-tension).max(0.0) * 0.065;

        let base_f0 = (target_f0_hz
            * jitter
            * tremor_f0_mod
            * vib_f0_mod
            * drift_f0_mod
            * micro_drift_f0_mod)
            .clamp(45.0, 880.0);
        let f0_floor = if fry_strength > 0.06 { 32.0 } else { 45.0 };
        let effective_f0 = (base_f0 * self.cycle_f0_mod * self.creak_f0_scale).clamp(f0_floor, 880.0);

        // Gas-density aerodynamic flow scaling (`1.0` for warm air; higher in helium, lower in SF₆).
        let rho = if anatomy.gas_density_g_cm3.is_finite() {
            anatomy.gas_density_g_cm3.clamp(0.000_05, 0.02)
        } else {
            RHO_AIR
        };
        let gas_flow_scale = (RHO_AIR / rho).sqrt().clamp(0.45, 2.2);
        let aero_flow_factor = 0.75 + 0.25 * gas_flow_scale;
        let aero_asp_factor = 0.70 + 0.30 * gas_flow_scale;

        // Titze (2008) nonlinear source–filter coupling: epilaryngeal acoustic inertance
        // `I_e ∝ ρ (1 + 1.8 * twang)`, supraglottal reactance sign flip across `F0 ≈ F1`,
        // register-break destabilization, and above-F1 falsetto sinusoidal thinning.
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

        let (epi_rd_offset, epi_skew_mod, epi_beta, inert_energy_scale) = if reactance > 0.0 {
            let inert_x = inertance * reactance;
            let inert_delta = inert_x - 1.35;
            (
                -(0.11 * inert_delta).clamp(-0.18, 0.34),
                -(0.032 * inert_delta).clamp(-0.07, 0.09),
                (0.028 * (inert_x - 1.0).max(0.0)).clamp(0.0, 0.15),
                (1.0 + 0.035 * inert_delta).clamp(0.92, 1.18),
            )
        } else {
            (
                0.55 * above_f1,
                0.08 * above_f1,
                (0.06 * reactance).clamp(-0.12, 0.0),
                (1.0 - 0.12 * above_f1).clamp(0.84, 1.0),
            )
        };

        // Effective fatigue-augmented Rd, breathiness, gravel, and ventricular false-fold engagement.
        let eff_gravel = (habits.gravel + self.fatigue_level * 0.25).clamp(0.0, 1.0);
        let effort = habits.vocal_effort.clamp(0.0, 1.0);
        let vent_engage = (((eff_gravel - 0.15).max(0.0) / 0.85)
            .max((effort - 0.70).max(0.0) / 0.30))
        .clamp(0.0, 1.0);
        // Effort-coupled dynamic Fant (1995) `Rd` relaxation: calm/intimate/conversational
        // speech (`effort < 0.48`) relaxes `Rd` warmly up to `+0.24`, while projected/climax
        // speech (`effort > 0.58`) firms `Rd` down to `-0.24`; exact neutral `0.0` pass-through
        // across modal `0.48..=0.58` or whenever explicit `OQ`/`SQ` overrides are active.
        let effort_rd_offset = if self.voice_quality.oq_override.is_some()
            || self.voice_quality.sq_override.is_some()
        {
            0.0
        } else if effort < 0.48 {
            0.24 * ((0.48 - effort) / 0.48).clamp(0.0, 1.0)
        } else if effort > 0.58 {
            -0.24 * ((effort - 0.58) / 0.42).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rd = (habits.glottal_rd
            + effort_rd_offset
            + self.cycle_rd_mod
            + self.creak_rd_offset
            + self.fatigue_level * 0.45
            + epi_rd_offset
            + tension_rd_offset
            + drift_rd_offset
            + elder_bow * 0.04
            + phrase_end_rd_relax
            + peel_rd_offset)
            .clamp(0.3, 2.7);
        let total_skew =
            (self.cycle_skew_mod + epi_skew_mod + tension_skew_offset + peel_skew_offset)
                .clamp(-0.14, 0.14);
        // Stevens (1998) / Fant (1995) physiological mucosal return-time compensation:
        // absolute vocal-fold closure return time `T_a` (~0.08-0.15 ms) does not double linearly
        // with pitch period `T_0` as male `F0` drops below `165 Hz`, preventing `f_a = F0/(2*pi*Ra)`
        // from collapsing into a muffled `2-4.5 kHz` dead zone while leaving higher pitches (`>= 165 Hz`)
        // strictly unbrightened (`1.0`).
        let f0_ra_comp = if effective_f0 < 165.0 {
            (effective_f0 / 165.0).powf(0.48).clamp(0.56, 1.0)
        } else {
            1.0
        };
        self.lf_coeffs.update_modulated(LfCycleMod {
            rd,
            skew_mod: total_skew,
            oq_override: self.voice_quality.oq_override,
            sq_override: self.voice_quality.sq_override,
            oq_offset: tension_oq_offset
                + drift_oq_offset
                + self.cycle_te_micro
                + startup_oq_offset,
            sq_offset: tension_sq_offset,
            ra_scale: (self.cycle_ra_scale * self.creak_ra_scale * f0_ra_comp).clamp(0.48, 1.35),
            glottal_skew_bias: anatomy.glottal_skew_bias,
            mucosal_ripple: anatomy.mucosal_ripple,
        });

        // Bidirectional 2-port subglottal–supraglottal source–tract coupling:
        // Low-pass both `p_supra` and `p_sub_bwd` at ~140 Hz for slow inertive skewing
        // (`inertive_beta`), preventing 600 Hz AC standing waves from inducing phase-FM wobble,
        // while isolating instantaneous `F1` / tracheal AC components for passive open-phase
        // flow coupling (exact unity `1.0` when closed).
        let pressure_pos = lung_pressure_pa.max(0.0);
        let p_supra = if supraglottal_pressure_pa.is_finite() {
            supraglottal_pressure_pa.clamp(-1_200.0, 1_200.0)
        } else {
            0.0
        };
        let p_sub_bwd = self.subglottal_bwd_pa.clamp(-600.0, 600.0);
        let supra_lpf_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 140.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.supra_slow_lpf += (p_supra - self.supra_slow_lpf) * supra_lpf_alpha;
        self.sub_slow_lpf += (p_sub_bwd - self.sub_slow_lpf) * supra_lpf_alpha;
        let p_supra_ac = (p_supra - self.supra_slow_lpf).clamp(-600.0, 600.0);
        let p_sub_bwd_ac = (p_sub_bwd - self.sub_slow_lpf).clamp(-600.0, 600.0);
        let supra_ratio = (self.supra_slow_lpf / pressure_pos.max(400.0)).clamp(-0.65, 0.65);
        let sub_slow_ratio = (self.sub_slow_lpf / pressure_pos.max(400.0)).clamp(-0.65, 0.65);
        let inertive_beta =
            (supra_ratio * 0.35 - sub_slow_ratio * 0.22 + epi_beta + tension_beta_offset)
                .clamp(-0.45, 0.62);

        let phase_now = self.phase;
        let cycle_index_now = self.cycle_index;
        let phase_eff = (phase_now - inertive_beta * phase_now * (1.0 - phase_now)).clamp(0.0, 1.0);

        // Dynamic effort combining habitual effort and instantaneous lung pressure for wavetable bank.
        let pressure_effort = ((pressure_pos - 350.0) / 1_100.0).clamp(0.0, 1.0);
        let dynamic_effort = (0.65 * effort + 0.35 * pressure_effort).clamp(0.0, 1.0);
        let raw_pulse = self.eval_primary_pulse(phase_now, phase_eff, dynamic_effort);
        let pulse = if above_f1 > 1e-4 {
            // Compliant supraglottal reactance above F1 thins the pulse toward head/falsetto sinusoid.
            let sinus = 0.5 - 0.5 * (phase_eff * TAU).cos();
            let thin = 0.36 * above_f1;
            (raw_pulse * (1.0 - thin) + sinus * thin).clamp(0.0, 1.0)
        } else {
            raw_pulse
        };
        // Passive open-phase bidirectional standing-wave glottal flow coupling (Rothenberg 1981 /
        // Titze 2008): active strictly during the open phase (`open_env > 0`) and exact unity
        // (`1.0`) when closed (`open_env == 0`).
        let open_env = pulse.clamp(0.0, 1.0);
        let supra_ac_ratio = (p_supra_ac / pressure_pos.max(450.0)).clamp(-0.55, 0.55);
        let sub_ac_ratio = (p_sub_bwd_ac / pressure_pos.max(450.0)).clamp(-0.55, 0.55);
        let supra_f1_mod =
            (1.0 - 0.14 * supra_ac_ratio * open_env + 0.14 * sub_ac_ratio * open_env)
                .clamp(0.80, 1.20);

        // Dual- and tri-source avian syrinx polyphonic harmonic voices.
        let syrinx_active = anatomy.syrinx_ratio.is_finite() && anatomy.syrinx_ratio > 0.05;
        let syrinx_phase_now = if syrinx_active {
            self.syrinx_phase
        } else {
            0.0
        };
        let syrinx_phase_eff = if syrinx_active {
            (syrinx_phase_now - inertive_beta * syrinx_phase_now * (1.0 - syrinx_phase_now))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let syrinx_pulse = if syrinx_active {
            self.lf_coeffs.eval(syrinx_phase_eff)
        } else {
            0.0
        };
        let third_active = self.syrinx_ratio_2 > 0.05;
        let third_phase_now = if third_active {
            self.syrinx_phase_2
        } else {
            0.0
        };
        let third_phase_eff = if third_active {
            (third_phase_now - inertive_beta * third_phase_now * (1.0 - third_phase_now))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let third_pulse = if third_active {
            self.lf_coeffs.eval(third_phase_eff)
        } else {
            0.0
        };

        // Advance exact phase accumulators after evaluating at current phase.
        let eff_glot = if fry_strength > 0.06 {
            (self.voice_quality.glottalization - fry_strength)
                .max(0.0)
                .clamp(0.0, 1.0)
        } else {
            self.voice_quality.glottalization.clamp(0.0, 1.0)
        };
        self.phase += effective_f0 * dt;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
            self.step_manifold_walk(rng);
            self.peel_cycles_remaining = self.peel_cycles_remaining.saturating_sub(1);
            self.update_creak_cycle(fry_strength, rng);
            self.update_cycle_modulation(
                anatomy,
                habits,
                CycleModParams {
                    eff_gravel,
                    vent_engage,
                    reg_break,
                    eff_glot,
                },
                rng,
            );
        }
        if syrinx_active {
            let syrinx_f0 = (effective_f0 * anatomy.syrinx_ratio.clamp(0.05, 4.0)).clamp(35.0, 1_600.0);
            self.syrinx_phase = (self.syrinx_phase + syrinx_f0 * dt).fract();
        } else {
            self.syrinx_phase = 0.0;
        }
        if third_active {
            let third_f0 =
                (effective_f0 * self.syrinx_ratio_2.clamp(0.05, 4.0)).clamp(35.0, 1_600.0);
            self.syrinx_phase_2 = (self.syrinx_phase_2 + third_f0 * dt).fract();
        } else {
            self.syrinx_phase_2 = 0.0;
        }

        // Bidirectional transglottal pressure drop `ΔP_eff = P_lung + 0.55 * P_sub_bwd - 0.45 * P_supra`
        // (strictly zero when lung pressure is zero).
        let effective_delta_p = (pressure_pos + 0.55 * p_sub_bwd - 0.45 * p_supra)
            .clamp(pressure_pos * 0.25, pressure_pos * 1.55);
        let pressure_norm = (effective_delta_p / 1_000.0).sqrt();
        let peak_flow = (420.0
            * pressure_norm
            * aero_flow_factor
            * inert_energy_scale
            * shimmer
            * self.cycle_amp_mod
            * self.creak_amp_scale
            * tremor_amp_mod
            * vib_amp_mod
            * micro_drift_amp_mod
            * senescent_amp_mod)
            .clamp(0.0, 550.0);

        let primary_voiced_flow =
            pulse * peak_flow * self.smooth_voicing * (0.5 + 0.5 * supra_f1_mod);
        let voiced_flow = match (syrinx_active, third_active) {
            (true, true) => {
                let s1_flow = syrinx_pulse * peak_flow * self.smooth_voicing;
                let s2_flow = third_pulse * peak_flow * self.smooth_voicing;
                0.48 * primary_voiced_flow + 0.28 * s1_flow + 0.24 * s2_flow
            }
            (true, false) => {
                let s1_flow = syrinx_pulse * peak_flow * self.smooth_voicing;
                0.62 * primary_voiced_flow + 0.38 * s1_flow
            }
            (false, true) => {
                let s2_flow = third_pulse * peak_flow * self.smooth_voicing;
                0.62 * primary_voiced_flow + 0.38 * s2_flow
            }
            (false, false) => primary_voiced_flow,
        };
        let unvoiced_flow =
            (1.0 - self.smooth_voicing) * 320.0 * pressure_norm * aero_flow_factor;
        let volume_velocity_cm3_s = (voiced_flow + unvoiced_flow).clamp(0.0, 550.0);

        // Pitch-synchronous aspiration during voicing + open-glottis aspiration when abducted.
        let sr_noise_scale = if dt > 1e-7 {
            ((1.0 / dt) / 44_100.0).sqrt().clamp(0.5, 2.5)
        } else {
            1.0
        };
        let rd_breath_boost = ((rd - 1.0).max(0.0) / 1.7) * 0.14;
        let chink_boost = ((anatomy.glottal_rest_area_cm2 + elder_bow * 0.008) / 0.05)
            .clamp(0.0, 1.0)
            * 0.04;
        let eff_breathiness = habits.breathiness + self.fatigue_level * 0.12 + tension_chink_air;
        let voiced_asp_gain = (eff_breathiness + rd_breath_boost + chink_boost)
            * (0.68 + 0.32 * pulse)
            * pressure_norm
            * aero_asp_factor
            * self.smooth_voicing
            * 0.20;
        let unvoiced_asp_gain =
            0.12 * pressure_norm * aero_asp_factor * (1.0 - self.smooth_voicing);
        let raw_asp = rng.next_bipolar() * sr_noise_scale * (voiced_asp_gain + unvoiced_asp_gain);
        // Klatt & Klatt (1990): 2nd-order (-12 dB/oct) glottal aspiration tuned smoothly by
        // `habits.aspiration_softness` (~2200 Hz velvety dark at 1.0 -> ~3200 Hz baseline at
        // 0.50 -> ~4200 Hz crisp airy at 0.0); unvoiced whisper/VOT opens gently by +600 Hz.
        let asp_soft = if habits.aspiration_softness.is_finite() {
            habits.aspiration_softness.clamp(0.0, 1.0)
        } else {
            0.50
        };
        let voiced_asp_fc = 4_200.0 - 2_000.0 * asp_soft;
        let asp_cutoff_hz =
            (voiced_asp_fc + (1.0 - self.smooth_voicing) * 600.0).clamp(1_800.0, 5_000.0);
        let asp_hp_fc = 1_100.0 + 450.0 * (1.0 - asp_soft);
        let asp_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * asp_cutoff_hz);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let asp_hp_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * asp_hp_fc);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.asp_lpf += (raw_asp - self.asp_lpf) * asp_alpha;
        self.asp_lpf2 += (self.asp_lpf - self.asp_lpf2) * asp_alpha;
        self.asp_hpf += (self.asp_lpf2 - self.asp_hpf) * asp_hp_alpha;
        let hp_asp = self.asp_lpf2 - self.asp_hpf;
        let aspiration =
            hp_asp * self.smooth_voicing + self.asp_lpf2 * (1.0 - self.smooth_voicing);

        // Band-shaped (360–2000 Hz) epilaryngeal / false-fold friction noise smoothly modulated
        // across the glottal cycle (no discontinuous hard step gating) for warm organic gravel.
        let karg = self.kargyraa_depth.clamp(0.0, 1.0);
        let rasp_drive = (eff_gravel + vent_engage * 0.40 + 0.15 * karg).clamp(0.0, 1.40);
        let raw_rumble = rng.next_bipolar()
            * sr_noise_scale
            * rasp_drive
            * (0.52 + 0.48 * pulse)
            * self.smooth_voicing
            * pressure_norm
            * aero_asp_factor
            * 0.115;
        let lowpass_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 2_000.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let highpass_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 360.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.rumble_lpf += (raw_rumble - self.rumble_lpf) * lowpass_alpha;
        self.rumble_hpf += (self.rumble_lpf - self.rumble_hpf) * highpass_alpha;
        let throat_rasp = self.rumble_lpf - self.rumble_hpf;

        let voiced_flow_norm = (voiced_flow / 500.0).clamp(0.0, 2.5);
        let excitation = aerodynamic_soft_bound(voiced_flow_norm * 1.5 + aspiration + throat_rasp);

        let abduction_area = (1.0 - self.smooth_voicing) * 0.28;
        let ary_chink = (1.0 - self.arytenoid_adduction) * 0.015 * self.smooth_voicing;
        let glottal_area_cm2 = anatomy.glottal_rest_area_cm2
            + elder_bow * 0.008
            + self.fatigue_level * 0.012
            + abduction_area
            + ary_chink
            + pulse * self.smooth_voicing * 0.18;

        let open_phase_norm = (pulse * self.smooth_voicing).clamp(0.0, 1.0);
        let glottal_area_norm = (glottal_area_cm2 / 0.25).clamp(0.0, 1.0);
        let aspiration_mod = (0.30 + 0.90 * open_phase_norm).clamp(0.25, 1.25);

        // First-principles Multi-Band Phase-Dispersed Harmonic + 4-Band Stochastic Glottal Source
        // (Stylianou 2001 HNM / Morise 2016 WORLD-D4C physics) generating natural, non-buzzy
        // voiced `flow_derivative` for `FormantTract::step_hires` while honoring every physical
        // parameter (Fant Rd, OQ/SQ, Hanson posterior chink, Titze epilarynx inertance & above-F1
        // thinning, open-phase F1/subglottal AC coupling, syrinx chords, Kargyraa F0/2, fry/creak
        // doublets, ventricular gravel, and cloned `GlottalManifold`/`GlottalWavetable` spectra).
        let eff_chink_cm2 = if anatomy.glottal_rest_area_cm2.is_finite() {
            (anatomy.glottal_rest_area_cm2 + elder_bow * 0.008).clamp(0.0, 0.08)
        } else {
            0.015
        };
        let sub2_phase = if karg > 1e-6 {
            let half_offset = if cycle_index_now.is_multiple_of(2) {
                0.0_f32
            } else {
                1.0_f32
            };
            f32::midpoint(phase_now, half_offset)
        } else {
            0.0
        };
        let syrinx_f0_now = if syrinx_active {
            (effective_f0 * anatomy.syrinx_ratio.clamp(0.05, 4.0)).clamp(35.0, 1_600.0)
        } else {
            0.0
        };
        let third_f0_now = if third_active {
            (effective_f0 * self.syrinx_ratio_2.clamp(0.05, 4.0)).clamp(35.0, 1_600.0)
        } else {
            0.0
        };
        let amp_scale = (peak_flow / 420.0).clamp(0.0, 1.6) * self.smooth_voicing;
        let hnm_params = HnmParams {
            phase_now,
            f0_hz: effective_f0,
            eff_rd: rd,
            te: self.lf_coeffs.te,
            tp: self.lf_coeffs.tp,
            ra_scale: self.lf_coeffs.cached_ra_scale,
            epilarynx_twang: twang,
            epilarynx_inertance: self.epilarynx_inertance,
            phonation_tension: tension,
            glottal_skew_bias: anatomy.glottal_skew_bias,
            lung_pressure_pa: pressure_pos,
            breathiness: eff_breathiness,
            gravel: eff_gravel,
            asymmetry: anatomy.asymmetry.clamp(0.0, 0.5),
            age_years: anatomy.age_years,
            chink_cm2: eff_chink_cm2,
            voicing: self.smooth_voicing,
            vocal_effort: effort,
            phrase_end_factor: eff_phrase_end,
            startup_breathy_env,
            aspiration_softness: asp_soft,
            above_f1,
            open_phase_norm,
            supra_f1_mod,
            amp_scale,
            mucosal_ripple: anatomy.mucosal_ripple,
            syrinx_phase: syrinx_phase_now,
            syrinx_f0: syrinx_f0_now,
            syrinx_active,
            third_phase: third_phase_now,
            third_f0: third_f0_now,
            third_active,
            kargyraa_depth: karg,
            sub2_phase,
        };
        let mut wt_spec_buf = [0.0_f32; HNM_MAX_HARMONICS];
        let wt_spec_opt = if self.manifold.is_some()
            || self.wavetable_bank.is_some()
            || self.wavetable.is_some()
        {
            let wt_blend = self.eval_active_wt_spectrum(phase_now, dynamic_effort, &mut wt_spec_buf);
            if wt_blend > 1e-4 {
                Some((&wt_spec_buf, wt_blend))
            } else {
                None
            }
        } else {
            None
        };
        let (voiced_hnm, stochastic_glottal, max_voiced_freq_hz) =
            self.hnm.step(&hnm_params, wt_spec_opt, rng, dt);
        let raw_flow_deriv = aerodynamic_soft_bound(voiced_hnm + throat_rasp * 0.90);
        let flow_derivative = if self.voice_quality.tilt_db > 0.05 {
            let tilt_a = klatt_tilt_pole(self.voice_quality.tilt_db, dt);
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

        GlottalOutput {
            excitation,
            volume_velocity_cm3_s,
            glottal_area_cm2,
        }
    }
}

/// Computes normalized LF cycle timings `(tp, te, ra)` from Fant's `Rd` parameter and skew offset.
///
/// Follows a smooth human return-phase trajectory (`Rd = 0.65..1.05 -> Ra ≈ 0.011..0.020`,
/// conversational spectral corner `f_a ≈ 1.3–2.1 kHz`) so vocal-fold closure stays lush,
/// warm, and present without either underwater muffling or razor-sharp sawtooth buzz.
#[inline]
fn lf_timing_params(rd: f32, skew_mod: f32) -> (f32, f32, f32) {
    let rd_excess = (rd - 0.5).max(0.0);
    let return_param = (0.009 + 0.0135 * rd_excess + 0.012 * rd_excess * rd_excess)
        .clamp(0.008, 0.115);
    let skew_param = ((22.4 + 11.8 * rd) * 0.01 + skew_mod).clamp(0.18, 0.62);

    let freq_denom = (0.11 * rd - return_param * (0.5 + 1.2 * skew_param)).max(0.015);
    let freq_param =
        ((skew_param / 4.0) * (0.5 + 1.2 * skew_param) / freq_denom).clamp(0.65, 1.65);

    let close_time = ((1.0 + skew_param) / (2.0 * freq_param)).clamp(0.32, 0.86);
    let peak_time = (close_time / (1.0 + skew_param)).clamp(0.10, close_time - 0.05);

    (peak_time, close_time, return_param)
}

/// Linearly interpolates a 128-sample cyclic glottal wavetable at normalized `phase` in `[0, 1)`.
#[inline]
fn sample_wavetable(samples: &[f32; 128], phase: f32) -> f32 {
    let wrapped = phase.rem_euclid(1.0);
    let pos = wrapped * 128.0;
    let idx0 = (pos as usize) & 127;
    let idx1 = (idx0 + 1) & 127;
    let frac = pos - (idx0 as f32);
    samples[idx0] + (samples[idx1] - samples[idx0]) * frac
}

/// Cyclic Catmull-Rom cubic interpolation of a 128-sample glottal wavetable at normalized `phase`
/// in `[0, 1)`, preserving `C¹` continuity and full harmonic bandwidth without step aliasing.
#[inline]
fn sample_wavetable_cubic(samples: &[f32; 128], phase: f32) -> f32 {
    let wrapped = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let pos = wrapped * 128.0;
    let floor_pos = pos.floor();
    let i1 = (floor_pos as usize) & 127;
    let i0 = (i1 + 127) & 127;
    let i2 = (i1 + 1) & 127;
    let i3 = (i1 + 2) & 127;
    let t = pos - floor_pos;
    let t2 = t * t;
    let t3 = t2 * t;

    let p0 = samples[i0];
    let p1 = samples[i1];
    let p2 = samples[i2];
    let p3 = samples[i3];

    let c0 = 2.0 * p1;
    let c1 = -p0 + p2;
    let c2 = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3;
    let c3 = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
    0.5 * (c0 + c1 * t + c2 * t2 + c3 * t3)
}

/// Piecewise-monotonic `te`-warping from the live glottal cycle's closure instant `te`
/// (`0.25..=0.88`) onto the template wavetable's fixed GCI anchor [`GCI_PHASE`] (`0.60`).
#[inline]
fn warp_phase_to_gci(phase: f32, te: f32) -> f32 {
    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let te_c = if te.is_finite() {
        te.clamp(0.25, 0.88)
    } else {
        GCI_PHASE
    };
    if p <= te_c {
        (p / te_c.max(0.05)) * GCI_PHASE
    } else {
        GCI_PHASE + ((p - te_c) / (1.0 - te_c).max(0.05)) * (1.0 - GCI_PHASE)
    }
}

/// Integrates a zero-DC glottal flow derivative into a cyclic `[0.0, 1.0]` volume-velocity pulse.
fn integrate_normalized_flow(deriv: &[f64; 128]) -> [f32; 128] {
    let mut flow = [0.0_f64; 128];
    let inv_n = 1.0 / 128.0;
    let mut acc = 0.0_f64;
    for (slot, pair) in flow[1..].iter_mut().zip(deriv.windows(2)) {
        acc += f64::midpoint(pair[0], pair[1]) * inv_n;
        *slot = acc;
    }
    let min_u = flow.iter().copied().fold(f64::INFINITY, f64::min);
    let max_u = flow.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (max_u - min_u).max(1e-9);
    std::array::from_fn(|idx| ((flow[idx] - min_u) / span).clamp(0.0, 1.0) as f32)
}

/// Extracts sanitized physiological QCP glottal shape parameters from `profile`, returning
/// `None` for non-`LivingMucosa` wall materials, avian syrinx voices (`syrinx_ratio > 0.05`),
/// or ultra-pressed presets (`glottal_rd < 0.45`).
fn extract_qcp_speaker_shape(profile: &SpeakerProfile) -> Option<QcpSpeakerShape> {
    if profile.anatomy.wall_material != WallMaterial::LivingMucosa {
        return None;
    }
    if !profile.anatomy.syrinx_ratio.is_finite() || profile.anatomy.syrinx_ratio > 0.05 {
        return None;
    }
    let rd = if profile.habits.glottal_rd.is_finite() {
        profile.habits.glottal_rd
    } else {
        1.0
    };
    if rd < 0.45 {
        return None;
    }

    let tract_len = if profile.anatomy.tract_length_cm.is_finite() {
        f64::from(profile.anatomy.tract_length_cm.clamp(11.0, 26.0))
    } else {
        16.5
    };
    let base_f0 = if profile.habits.base_f0_hz.is_finite() {
        f64::from(profile.habits.base_f0_hz.clamp(60.0, 450.0))
    } else {
        130.0
    };
    let skew_bias = if profile.anatomy.glottal_skew_bias.is_finite() {
        f64::from(profile.anatomy.glottal_skew_bias.clamp(-0.25, 0.25))
    } else {
        0.0
    };
    let ripple = if profile.anatomy.mucosal_ripple.is_finite() {
        f64::from(profile.anatomy.mucosal_ripple.clamp(0.0, 1.0))
    } else {
        0.18
    };

    let f0_fem = ((base_f0 - 115.0) / 95.0).clamp(0.0, 1.0);
    let vtl_fem = ((17.4 - tract_len) / 3.0).clamp(0.0, 1.0);
    let fem = (0.55 * f0_fem + 0.45 * vtl_fem).clamp(0.0, 1.0);
    Some(QcpSpeakerShape {
        fem,
        rd: f64::from(rd.clamp(0.45, 2.7)),
        skew_bias,
        ripple,
    })
}

/// Synthesizes the physiological post-GCI return-phase constriction jet envelope `S_g(φ)`
/// peaking near `φ ≈ 0.655 + peak_delta` with exact unit mean `1.0`.
fn synthesize_qcp_stochastic_env_perturbed(
    fem: f64,
    effort_step: f64,
    amp_delta: f64,
    peak_delta: f64,
) -> [f32; 128] {
    let jet_amp = (0.72 + 0.04 * fem + 0.10 * effort_step + amp_delta).clamp(0.50, 0.96);
    let peak_phi = (0.655 + peak_delta).clamp(0.635, 0.675);
    let start_phi = (peak_phi - 0.075).clamp(0.56, 0.60);
    let end_phi = (peak_phi + 0.165).clamp(0.80, 0.85);
    let rise_span = (peak_phi - start_phi).max(0.04);
    let fall_span = (end_phi - peak_phi).max(0.08);
    let mut raw = [0.0_f64; 128];
    for (idx, slot) in raw.iter_mut().enumerate() {
        let phi = (idx as f64) / 128.0;
        let bump = if (start_phi..peak_phi).contains(&phi) {
            let u = (phi - start_phi) / rise_span;
            0.5 - 0.5 * (std::f64::consts::PI * u).cos()
        } else if (peak_phi..=end_phi).contains(&phi) {
            let u = (phi - peak_phi) / fall_span;
            0.5 + 0.5 * (std::f64::consts::PI * u).cos()
        } else {
            0.0
        };
        let jet_bump = bump * (2.0 - bump);
        let open_relax = if (0.12..=0.56).contains(&phi) {
            let u = (phi - 0.12) / 0.44;
            0.5 - 0.5 * (std::f64::consts::TAU * u).cos()
        } else {
            0.0
        };
        *slot = 0.92 - 0.17 * open_relax + jet_amp * jet_bump;
    }
    let mean = raw.iter().sum::<f64>() / 128.0;
    let inv_mean = 1.0 / mean.max(1e-9);
    std::array::from_fn(|idx| (raw[idx] * inv_mean) as f32)
}

/// Balances positive opening lobe area against negative closing/return area, applies a gentle
/// 1-pass cyclic smoothing kernel `[0.09, 0.82, 0.09]`, and enforces exact zero DC and exact
/// negative peak `min == -1.0`.
fn normalize_qcp_derivative(open_lobe: &[f64; 128], neg_and_detail: &[f64; 128]) -> [f64; 128] {
    let open_sum: f64 = open_lobe.iter().sum();
    let neg_sum: f64 = neg_and_detail.iter().sum();
    let pos_gain = (-neg_sum / open_sum.max(1e-6)).clamp(0.20, 0.72);
    let raw: [f64; 128] =
        std::array::from_fn(|idx| pos_gain * open_lobe[idx] + neg_and_detail[idx]);

    let mut smooth: [f64; 128] = std::array::from_fn(|idx| {
        let prev = raw[(idx + 127) & 127];
        let curr = raw[idx];
        let next = raw[(idx + 1) & 127];
        0.09 * prev + 0.82 * curr + 0.09 * next
    });

    let mean = smooth.iter().sum::<f64>() / 128.0;
    for val in &mut smooth {
        *val -= mean;
    }
    let min_val = smooth.iter().copied().fold(0.0_f64, f64::min);
    let norm_scale = if min_val < -1e-6 {
        1.0 / (-min_val)
    } else {
        1.0
    };
    for val in &mut smooth {
        *val *= norm_scale;
    }
    smooth
}

/// Synthesizes one zero-DC, peak-normalized (`min == -1.0`), GCI-at-`φ = 0.60` QCP glottal
/// flow-derivative cycle and unit-mean post-GCI stochastic envelope with optional mucosal
/// perturbations `pert`.
#[allow(clippy::too_many_lines)]
fn synthesize_qcp_cycle_with_perturb(
    shape: QcpSpeakerShape,
    effort_step: f64,
    pert: QcpManifoldPerturb,
) -> ([f64; 128], [f32; 128]) {
    let rd_eff = (shape.rd - 0.16 * effort_step).clamp(0.45, 2.5);
    let rd_norm = ((rd_eff - 0.95) / 0.85).clamp(-0.6, 1.2);

    let phi_start = (0.245 - 0.165 * shape.fem + 0.015 * effort_step - 0.018 * rd_norm
        + pert.phi_start_delta)
        .clamp(0.02, 0.28);
    let phi_zero = (0.488 - 0.024 * shape.fem + 0.030 * shape.skew_bias + 0.008 * effort_step
        - 0.010 * rd_norm
        + pert.phi_zero_delta)
        .clamp(0.42, 0.53);
    let open_exp = (2.00 - 0.60 * shape.fem + 0.40 * shape.skew_bias + 0.14 * effort_step
        - 0.16 * rd_norm
        + pert.open_exp_delta)
        .clamp(1.15, 2.55);
    let u_pk = open_exp / (open_exp + 1.0);
    let open_peak_norm = u_pk.powf(open_exp) * (1.0 - u_pk);

    let close_lin = (0.28 - 0.14 * shape.fem + 0.03 * effort_step).clamp(0.10, 0.38);
    let close_pow = (2.05 + 0.55 * shape.fem - 0.12 * effort_step + 0.16 * rd_norm).clamp(1.6, 3.1);

    let effort_ret_scale = 1.0 - 0.16 * effort_step;
    let base_ra = 0.012 + 0.0135 * (rd_eff - 0.5).max(0.0);
    let tau_ret = (base_ra * (1.10 + 0.22 * shape.fem) * effort_ret_scale * pert.tau_ret_scale)
        .clamp(0.015, 0.056);
    let ret_span = 1.0 - GCI_BIN_PHASE;
    let exp_end = (-ret_span / tau_ret).exp();
    let inv_ret_span_norm = 1.0 / (1.0 - exp_end).max(1e-9);

    let rebound_center = (0.085 + 0.020 * shape.fem + pert.rebound_center_delta).clamp(0.055, 0.14);
    let rebound_half_w = 0.072;
    let rebound_amp = ((0.032
        + 0.028 * (1.0 - shape.fem)
        + 0.024 * shape.ripple
        + 0.010 * effort_step.max(0.0))
        * pert.rebound_amp_scale)
        .clamp(0.012, 0.105);
    let knee_center = (0.425 - 0.015 * shape.fem + pert.knee_center_delta).clamp(0.36, 0.48);
    let knee_half_w = 0.075;
    let knee_amp =
        (0.024 + 0.048 * (1.0 - shape.fem)) * (0.30 + 0.70 * shape.ripple) * pert.knee_amp_scale;

    let mut open_lobe = [0.0_f64; 128];
    let mut neg_and_detail = [0.0_f64; 128];
    let open_span = (phi_zero - phi_start).max(0.12);
    let close_span = (GCI_BIN_PHASE - phi_zero).max(0.08);

    for (idx, (open_slot, detail_slot)) in open_lobe
        .iter_mut()
        .zip(&mut neg_and_detail)
        .enumerate()
    {
        let phi = (idx as f64) / 128.0;
        if phi > phi_start && phi < phi_zero {
            let u = (phi - phi_start) / open_span;
            *open_slot = (u.powf(open_exp) * (1.0 - u)) / open_peak_norm;
        } else if (phi_zero..=GCI_BIN_PHASE).contains(&phi) {
            let s = (phi - phi_zero) / close_span;
            *detail_slot = -(close_lin * s + (1.0 - close_lin) * s.powf(close_pow));
        } else if phi > GCI_BIN_PHASE {
            let t = phi - GCI_BIN_PHASE;
            let exp_val = (-t / tau_ret).exp();
            let mut ret = -((exp_val - exp_end) * inv_ret_span_norm);
            if t > 0.22 {
                let w = ((t - 0.22) / (ret_span - 0.22).max(0.05)).clamp(0.0, 1.0);
                ret *= 0.5 + 0.5 * (std::f64::consts::PI * w).cos();
            }
            let d_reb = t - rebound_center;
            if d_reb.abs() < rebound_half_w {
                let bump = 0.5 + 0.5 * (std::f64::consts::PI * d_reb / rebound_half_w).cos();
                ret += rebound_amp * bump;
            }
            *detail_slot = ret;
        }

        let d_knee = phi - knee_center;
        if d_knee.abs() < knee_half_w && phi > phi_start + 0.02 && phi < GCI_BIN_PHASE - 0.06 {
            let u = (d_knee + knee_half_w) / (2.0 * knee_half_w);
            let window = 0.5 - 0.5 * (std::f64::consts::TAU * u).cos();
            *detail_slot += knee_amp * window * (std::f64::consts::TAU * u).sin();
        }
    }

    let smooth = normalize_qcp_derivative(&open_lobe, &neg_and_detail);
    let stochastic_env = synthesize_qcp_stochastic_env_perturbed(
        shape.fem,
        effort_step,
        pert.stoch_amp_delta,
        pert.stoch_peak_delta,
    );
    (smooth, stochastic_env)
}

/// Synthesizes a single zero-DC, peak-normalized (`min == -1.0`) QCP-derived human glottal
/// wavetable at a given `effort_step` (`-1.0` = soft, `0.0` = modal, `+1.0` = pressed).
fn synthesize_qcp_wavetable(
    shape: QcpSpeakerShape,
    effort_step: f64,
    blend: f32,
) -> GlottalWavetable {
    let (smooth, stochastic_env) =
        synthesize_qcp_cycle_with_perturb(shape, effort_step, QcpManifoldPerturb::ZERO);
    let samples = integrate_normalized_flow(&smooth);
    let derivative: [f32; 128] = std::array::from_fn(|idx| smooth[idx] as f32);

    GlottalWavetable {
        samples,
        derivative,
        stochastic_env,
        has_derivative: true,
        blend: blend.clamp(0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measure_f0_and_closed_fraction(target_f0_hz: f32, rd: f32) -> (f32, f32) {
        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.glottal_rd = rd;
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;

        let mut glottis = LfGlottis::new();
        let mut rng = Rng::new(99);

        let warmup = 2_205; // 50 ms
        let measure_len = 22_050; // 500 ms
        let mut flows = Vec::with_capacity(measure_len);

        for i in 0..(warmup + measure_len) {
            let out = glottis.step(
                GlottalControl {
                    target_f0_hz,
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
            assert!(out.volume_velocity_cm3_s.is_finite());
            assert!((0.0..=550.0).contains(&out.volume_velocity_cm3_s));
            if i >= warmup {
                flows.push(out.volume_velocity_cm3_s);
            }
        }

        let peak = flows.iter().copied().fold(0.0_f32, f32::max);
        assert!(peak > 100.0, "expected realistic glottal airflow, got {peak}");

        let thresh = peak * 0.5;
        let mut crossings = Vec::new();
        for i in 1..flows.len() {
            if flows[i - 1] < thresh && flows[i] >= thresh {
                let frac = (thresh - flows[i - 1]) / (flows[i] - flows[i - 1]).max(1e-6);
                crossings.push((i as f32) - 1.0 + frac);
            }
        }
        assert!(crossings.len() >= 10, "too few pitch cycles detected");

        let avg_period_samples =
            (crossings[crossings.len() - 1] - crossings[0]) / ((crossings.len() - 1) as f32);
        let measured_f0 = sample_rate / avg_period_samples;

        let near_zero = flows.iter().filter(|&&v| v <= peak * 0.01).count();
        let closed_frac = (near_zero as f32) / (flows.len() as f32);

        (measured_f0, closed_frac)
    }

    fn dft_magnitude(signal: &[f32], freq_hz: f32, sample_rate_hz: f32) -> f32 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let omega = f64::from(TAU) * f64::from(freq_hz) / f64::from(sample_rate_hz);
        for (n, &s) in signal.iter().enumerate() {
            let angle = omega * (n as f64);
            let (sin_a, cos_a) = angle.sin_cos();
            re += f64::from(s) * cos_a;
            im -= f64::from(s) * sin_a;
        }
        ((re * re + im * im).sqrt() / (signal.len().max(1) as f64)) as f32
    }

    #[test]
    fn lf_glottis_tracks_f0_and_has_closed_phase() {
        let (f0_120, closed_120) = measure_f0_and_closed_fraction(120.0, 1.0);
        assert!(
            (f0_120 - 120.0).abs() <= 3.0,
            "expected ~120 Hz, got {f0_120:.2} Hz"
        );
        assert!(
            closed_120 >= 0.10,
            "expected >= 10% closed phase at Rd=1.0, got {:.1}%",
            closed_120 * 100.0
        );

        let (f0_220, closed_220) = measure_f0_and_closed_fraction(220.0, 1.0);
        assert!(
            (f0_220 - 220.0).abs() <= 3.0,
            "expected ~220 Hz, got {f0_220:.2} Hz"
        );
        assert!(
            closed_220 >= 0.10,
            "expected >= 10% closed phase at 220 Hz Rd=1.0, got {:.1}%",
            closed_220 * 100.0
        );
    }

    #[test]
    fn lf_glottis_unvoiced_retains_aspiration_without_pulse() {
        let profile = SpeakerProfile::neutral_female();
        let mut glottis = LfGlottis::new();
        let mut rng = Rng::new(7);
        let dt = 1.0 / 44_100.0;

        let mut max_exc = 0.0_f32;
        for _ in 0..4_410 {
            let out = glottis.step(
                GlottalControl {
                    target_f0_hz: 200.0,
                    lung_pressure_pa: 800.0,
                    voicing: 0.0,
                    phrase_end_factor: 0.0,
                    supraglottal_pressure_pa: 0.0,
                },
                &profile.anatomy,
                &profile.habits,
                &mut rng,
                dt,
            );
            assert!(out.volume_velocity_cm3_s > 50.0);
            max_exc = max_exc.max(out.excitation.abs());
        }
        assert!(max_exc > 0.05, "expected unvoiced aspiration noise");
    }

    #[test]
    fn lf_glottis_gravel_and_subharmonic_modulate_cycles() {
        let mut profile = SpeakerProfile::gravelly_veteran();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.fry_tendency = 0.0;

        let mut glottis = LfGlottis::new();
        let mut rng = Rng::new(123);
        let dt = 1.0 / 44_100.0;
        let mut amp_mods = Vec::new();
        let mut last_cycle = 0;

        for _ in 0..22_050 {
            let out = glottis.step(
                GlottalControl {
                    target_f0_hz: 90.0,
                    lung_pressure_pa: 950.0,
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
            if glottis.cycle_index != last_cycle {
                last_cycle = glottis.cycle_index;
                amp_mods.push(glottis.cycle_amp_mod);
            }
        }
        assert!(amp_mods.len() > 20);
        let min_a = amp_mods.iter().copied().fold(f32::INFINITY, f32::min);
        let max_a = amp_mods.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            max_a - min_a > 0.015,
            "expected subtle organic cycle-to-cycle modulation, got range [{min_a:.3}, {max_a:.3}]"
        );
    }

    #[test]
    fn lf_glottis_wavetable_crossfade_changes_pulse() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.breathiness = 0.0;

        let mut base = LfGlottis::new();
        let mut blended = LfGlottis::new();
        blended.set_wavetable(GlottalWavetable {
            samples: [0.5; 128],
            blend: 1.0,
            ..GlottalWavetable::default()
        });

        let mut rng_a = Rng::new(1);
        let mut rng_b = Rng::new(1);
        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 1_000.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let mut max_diff = 0.0_f32;
        for _ in 0..2_000 {
            let a = base.step(ctrl, &profile.anatomy, &profile.habits, &mut rng_a, dt);
            let b = blended.step(ctrl, &profile.anatomy, &profile.habits, &mut rng_b, dt);
            max_diff = max_diff.max((a.volume_velocity_cm3_s - b.volume_velocity_cm3_s).abs());
        }
        assert!(max_diff > 50.0, "expected wavetable blend to alter flow");
    }

    #[test]
    fn lf_cycle_is_c1_continuous_across_closure_and_boundaries() {
        let mut coeffs = LfCycleCoeffs::uninitialized();
        let eps = 1e-4_f32;
        for &rd in &[0.4_f32, 0.78, 1.15, 1.8, 2.4] {
            coeffs.update(rd, 0.0, None, None);
            assert!(coeffs.eval(0.0).abs() < 1e-4, "Rd={rd}: U_g(0) != 0");
            assert!(
                (coeffs.eval(coeffs.tp) - 1.0).abs() < 1e-3,
                "Rd={rd}: peak != 1.0 (got {})",
                coeffs.eval(coeffs.tp)
            );
            assert!(
                coeffs.eval(1.0 - 1e-6).abs() < 1e-3,
                "Rd={rd}: U_g(1) != 0"
            );

            // Verify C0 and C1 (slope) continuity across glottal closure instant `te`.
            let u_left = coeffs.eval(coeffs.te - eps);
            let u_at = coeffs.eval(coeffs.te);
            let u_right = coeffs.eval(coeffs.te + eps);
            assert!(
                (u_left - u_at).abs() < 0.05 && (u_right - u_at).abs() < 0.05,
                "Rd={rd}: C0 discontinuity at te"
            );
            let slope_left = (u_at - u_left) / eps;
            let slope_right = (u_right - u_at) / eps;
            let rel_slope_err = (slope_left - slope_right).abs() / slope_left.abs().max(1.0);
            assert!(
                rel_slope_err < 0.08,
                "Rd={rd}: C1 slope mismatch across te: left={slope_left:.2}, right={slope_right:.2}"
            );
        }
    }

    #[test]
    fn wavetable_bank_crossfades_smoothly_across_effort() {
        let bank = GlottalWavetableBank {
            soft: GlottalWavetable {
                samples: [0.2; 128],
                blend: 1.0,
                ..GlottalWavetable::default()
            },
            modal: GlottalWavetable {
                samples: [0.5; 128],
                blend: 1.0,
                ..GlottalWavetable::default()
            },
            pressed: GlottalWavetable {
                samples: [0.9; 128],
                blend: 1.0,
                ..GlottalWavetable::default()
            },
        };

        let (v_soft, b_soft) = bank.blend_for_effort(0.0, 0.25).expect("soft blend");
        let (v_mid, b_mid) = bank.blend_for_effort(0.5, 0.25).expect("modal blend");
        let (v_hi, b_hi) = bank.blend_for_effort(1.0, 0.25).expect("pressed blend");
        let (v_qtr, _) = bank.blend_for_effort(0.25, 0.25).expect("quarter blend");

        assert!((v_soft - 0.2).abs() < 1e-4 && (b_soft - 1.0).abs() < 1e-4);
        assert!((v_mid - 0.5).abs() < 1e-4 && (b_mid - 1.0).abs() < 1e-4);
        assert!((v_hi - 0.9).abs() < 1e-4 && (b_hi - 1.0).abs() < 1e-4);
        assert!((v_qtr - 0.35).abs() < 1e-4);
        assert!(GlottalWavetableBank::default().blend_for_effort(0.5, 0.25).is_none());

        // Verify `set_wavetable_bank` alters synthesized flow as vocal effort increases.
        let mut soft_profile = SpeakerProfile::neutral_male();
        soft_profile.habits.jitter_amount = 0.0;
        soft_profile.habits.shimmer_amount = 0.0;
        soft_profile.habits.gravel = 0.0;
        soft_profile.habits.subharmonic = 0.0;
        soft_profile.habits.breathiness = 0.0;
        soft_profile.habits.vocal_effort = 0.0;

        let mut pressed_profile = soft_profile.clone();
        pressed_profile.habits.vocal_effort = 1.0;

        let mut g_soft = LfGlottis::new();
        let mut g_pressed = LfGlottis::new();
        g_soft.set_wavetable_bank(bank);
        g_pressed.set_wavetable_bank(bank);
        let mut rng_s = Rng::new(5);
        let mut rng_p = Rng::new(5);
        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 900.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let mut mean_soft = 0.0_f64;
        let mut mean_pressed = 0.0_f64;
        for _ in 0..2_000 {
            let os = g_soft.step(ctrl, &soft_profile.anatomy, &soft_profile.habits, &mut rng_s, dt);
            let op = g_pressed.step(
                ctrl,
                &pressed_profile.anatomy,
                &pressed_profile.habits,
                &mut rng_p,
                dt,
            );
            mean_soft += f64::from(os.volume_velocity_cm3_s);
            mean_pressed += f64::from(op.volume_velocity_cm3_s);
        }
        assert!(
            mean_pressed > mean_soft * 1.6,
            "pressed effort should crossfade toward pressed wavetable: soft={mean_soft}, pressed={mean_pressed}"
        );
    }

    #[test]
    fn lf_glottis_two_way_inertive_coupling_skews_pulse() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.breathiness = 0.0;

        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;
        let f0 = 120.0_f32;
        let period_samples = (sample_rate / f0).round() as usize;

        let mut g_base = LfGlottis::new();
        let mut g_back = LfGlottis::new();
        let mut rng_a = Rng::new(11);
        let mut rng_b = Rng::new(11);

        let base_ctrl = GlottalControl {
            target_f0_hz: f0,
            lung_pressure_pa: 900.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let back_ctrl = GlottalControl {
            supraglottal_pressure_pa: 360.0,
            ..base_ctrl
        };

        // Warm up voicing smoother, then capture one full glottal cycle.
        for _ in 0..(period_samples * 4) {
            let _ = g_base.step(base_ctrl, &profile.anatomy, &profile.habits, &mut rng_a, dt);
            let _ = g_back.step(back_ctrl, &profile.anatomy, &profile.habits, &mut rng_b, dt);
        }

        let mut cyc_base = Vec::with_capacity(period_samples);
        let mut cyc_back = Vec::with_capacity(period_samples);
        for _ in 0..period_samples {
            let a = g_base.step(base_ctrl, &profile.anatomy, &profile.habits, &mut rng_a, dt);
            let b = g_back.step(back_ctrl, &profile.anatomy, &profile.habits, &mut rng_b, dt);
            assert!(b.excitation.is_finite());
            cyc_base.push(a.volume_velocity_cm3_s);
            cyc_back.push(b.volume_velocity_cm3_s);
        }

        let peak_idx = |xs: &[f32]| -> (usize, f32) {
            xs.iter()
                .enumerate()
                .fold((0usize, 0.0_f32), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                })
        };
        let (idx_base, max_base) = peak_idx(&cyc_base);
        let (idx_back, max_back) = peak_idx(&cyc_back);

        assert!(
            max_back < max_base * 0.96,
            "positive supraglottal back-pressure should lower peak flow: base={max_base:.1}, back={max_back:.1}"
        );
        assert!(
            idx_back > idx_base,
            "positive supraglottal back-pressure should delay/skew flow peak rightward: base_idx={idx_base}, back_idx={idx_back}"
        );
    }

    #[test]
    fn lf_glottis_syrinx_produces_harmonic_dual_pitch_chord() {
        let mut profile = SpeakerProfile::syrinx_chorus();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.vibrato_depth = 0.0;
        profile.habits.tremor_amount = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.anatomy.syrinx_ratio = 1.5; // Exact musical fifth

        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;
        let f0 = 160.0_f32;
        let mut glottis = LfGlottis::new();
        let mut rng = Rng::new(23);

        let warmup = 2_205;
        let len = 22_050;
        let mut flows = Vec::with_capacity(len);
        for i in 0..(warmup + len) {
            let out = glottis.step(
                GlottalControl {
                    target_f0_hz: f0,
                    lung_pressure_pa: 950.0,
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
            if i >= warmup {
                flows.push(out.volume_velocity_cm3_s);
            }
        }

        let mag_primary = dft_magnitude(&flows, f0, sample_rate);
        let mag_fifth = dft_magnitude(&flows, f0 * 1.5, sample_rate);
        let mag_off = dft_magnitude(&flows, f0 * 1.23, sample_rate);

        assert!(
            mag_primary > mag_off * 10.0,
            "expected strong primary F0 spectral peak: f0={mag_primary:.2}, off={mag_off:.2}"
        );
        assert!(
            mag_fifth > mag_off * 8.0 && mag_fifth > mag_primary * 0.25,
            "expected strong syrinx dual-pitch peak at 1.5*F0: fifth={mag_fifth:.2}, f0={mag_primary:.2}, off={mag_off:.2}"
        );
    }

    #[test]
    fn lf_glottis_tremor_and_vibrato_modulate_pitch_and_amplitude() {
        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;

        let measure_period_spread = |tremor: f32, vibrato: f32| -> (f32, f32) {
            let mut profile = SpeakerProfile::neutral_female();
            profile.habits.jitter_amount = 0.0;
            profile.habits.shimmer_amount = 0.0;
            profile.habits.gravel = 0.0;
            profile.habits.subharmonic = 0.0;
            profile.habits.fry_tendency = 0.0;
            profile.habits.tremor_amount = tremor;
            profile.habits.vibrato_depth = vibrato;

            let mut glottis = LfGlottis::new();
            let mut rng = Rng::new(31);
            let warmup = 2_205;
            let len = 26_460; // 600 ms (~3.3 cycles at 5.5 Hz)
            let mut flows = Vec::with_capacity(len);

            for i in 0..(warmup + len) {
                let out = glottis.step(
                    GlottalControl {
                        target_f0_hz: 200.0,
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
                if i >= warmup {
                    flows.push(out.volume_velocity_cm3_s);
                }
            }

            let mut periods = Vec::new();
            let mut peaks = Vec::new();
            let thresh = 140.0_f32;
            let mut last_cross = None;
            let mut cycle_peak = 0.0_f32;
            for i in 1..flows.len() {
                cycle_peak = cycle_peak.max(flows[i]);
                if flows[i - 1] < thresh && flows[i] >= thresh {
                    let frac = (thresh - flows[i - 1]) / (flows[i] - flows[i - 1]).max(1e-6);
                    let pos = (i as f32) - 1.0 + frac;
                    if let Some(prev) = last_cross {
                        periods.push(pos - prev);
                        peaks.push(cycle_peak);
                    }
                    last_cross = Some(pos);
                    cycle_peak = 0.0;
                }
            }
            let min_p = periods.iter().copied().fold(f32::INFINITY, f32::min);
            let max_p = periods.iter().copied().fold(0.0_f32, f32::max);
            let min_a = peaks.iter().copied().fold(f32::INFINITY, f32::min);
            let max_a = peaks.iter().copied().fold(0.0_f32, f32::max);
            (max_p - min_p, max_a - min_a)
        };

        let (plain_p, plain_a) = measure_period_spread(0.0, 0.0);
        let (vib_p, vib_a) = measure_period_spread(0.0, 0.8);
        let (trem_p, trem_a) = measure_period_spread(0.7, 0.0);

        assert!(
            vib_p > plain_p + 12.0,
            "5.5 Hz vibrato should clearly modulate F0 period: plain={plain_p:.2}, vib={vib_p:.2}"
        );
        assert!(
            vib_a > plain_a + 10.0,
            "vibrato should gently modulate amplitude: plain={plain_a:.2}, vib={vib_a:.2}"
        );
        assert!(
            trem_p > plain_p + 6.0 && trem_a > plain_a + 25.0,
            "4-8 Hz emotional tremor should modulate F0 & amplitude: trem_p={trem_p:.2}, trem_a={trem_a:.2}"
        );
    }

    #[test]
    fn lf_glottis_asymmetry_and_fatigue_behave_physically() {
        let mut clean = SpeakerProfile::neutral_male();
        clean.habits.jitter_amount = 0.0;
        clean.habits.shimmer_amount = 0.0;
        clean.habits.gravel = 0.0;
        clean.habits.subharmonic = 0.0;
        clean.anatomy.asymmetry = 0.0;

        let mut asym = clean.clone();
        asym.anatomy.asymmetry = 0.35;
        asym.habits.fatigue_rate = 0.9;
        asym.habits.vocal_effort = 0.9;

        let mut g_clean = LfGlottis::new();
        let mut g_asym = LfGlottis::new();
        let mut rng_a = Rng::new(19);
        let mut rng_b = Rng::new(19);
        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 110.0,
            lung_pressure_pa: 1_300.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut clean_mods = Vec::new();
        let mut asym_mods = Vec::new();
        let mut last_c = 0;
        let mut last_a = 0;

        for _ in 0..44_100 {
            let _ = g_clean.step(ctrl, &clean.anatomy, &clean.habits, &mut rng_a, dt);
            let _ = g_asym.step(ctrl, &asym.anatomy, &asym.habits, &mut rng_b, dt);
            if g_clean.cycle_index != last_c {
                last_c = g_clean.cycle_index;
                clean_mods.push(g_clean.cycle_amp_mod);
            }
            if g_asym.cycle_index != last_a {
                last_a = g_asym.cycle_index;
                asym_mods.push(g_asym.cycle_amp_mod);
            }
        }

        let range = |xs: &[f32]| -> f32 {
            let lo = xs.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = xs.iter().copied().fold(0.0_f32, f32::max);
            hi - lo
        };
        assert!(range(&clean_mods) < 1e-4, "symmetric clean modal speech should stay steady");
        assert!(
            range(&asym_mods) > 0.12,
            "asymmetry should drive bifurcation perturbations: range={:.3}",
            range(&asym_mods)
        );
        assert!(
            g_asym.fatigue_level() > 0.04,
            "sustained loud phonation should build fatigue: {:.4}",
            g_asym.fatigue_level()
        );
    }

    #[test]
    fn titze_epilarynx_inertance_increases_negative_flow_derivative_and_hf_energy() {
        let mut base = SpeakerProfile::neutral_male();
        base.habits.jitter_amount = 0.0;
        base.habits.shimmer_amount = 0.0;
        base.habits.gravel = 0.0;
        base.habits.subharmonic = 0.0;
        base.habits.breathiness = 0.0;
        base.habits.fry_tendency = 0.0;

        let mut low_prof = base.clone();
        low_prof.anatomy.epilarynx_twang = 0.0;
        let mut high_prof = base;
        high_prof.anatomy.epilarynx_twang = 0.9;

        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let measure = |prof: &SpeakerProfile, inert_scale: f32| -> (f32, f32) {
            let mut g = LfGlottis::new();
            g.set_tract_f1_hz(550.0);
            g.set_epilarynx_inertance(inert_scale);
            let mut rng = Rng::new(73);
            let mut prev = 0.0_f32;
            let mut max_neg_du = 0.0_f32;
            let mut du_sq_sum = 0.0_f64;
            let warmup = 2_205;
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

        let (low_mfdr, low_hf) = measure(&low_prof, 0.3);
        let (high_mfdr, high_hf) = measure(&high_prof, 2.5);
        assert!(
            high_mfdr > low_mfdr * 1.20,
            "higher epilarynx inertance should sharpen negative flow derivative (MFDR): low={low_mfdr:.1}, high={high_mfdr:.1}"
        );
        assert!(
            high_hf > low_hf * 1.15,
            "higher epilarynx inertance should boost high-frequency excitation energy: low={low_hf:.1}, high={high_hf:.1}"
        );
    }

    #[test]
    fn titze_f0_f1_crossing_triggers_register_break_and_above_f1_thinning() {
        let mut profile = SpeakerProfile::neutral_female();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.vocal_effort = 0.65;
        profile.anatomy.epilarynx_twang = 0.10;

        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;
        let f1_hz = 380.0_f32;

        let run_at_f0 = |f0_hz: f32| -> (f32, f32) {
            let mut g = LfGlottis::new();
            g.set_tract_f1_hz(f1_hz);
            let mut rng = Rng::new(91);
            let ctrl = GlottalControl {
                target_f0_hz: f0_hz,
                lung_pressure_pa: 950.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let warmup = 2_205;
            let len = 13_230;
            let mut flows = Vec::with_capacity(len);
            let mut amp_mods = Vec::new();
            let mut last_c = 0;
            for i in 0..(warmup + len) {
                let out = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                assert!(out.volume_velocity_cm3_s.is_finite());
                assert!(out.excitation.abs() <= 2.5 + 1e-5);
                if i >= warmup {
                    flows.push(out.volume_velocity_cm3_s);
                    if g.cycle_index != last_c {
                        last_c = g.cycle_index;
                        amp_mods.push(g.cycle_amp_mod);
                    }
                }
            }
            let lo = amp_mods.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = amp_mods.iter().copied().fold(0.0_f32, f32::max);
            let h1 = dft_magnitude(&flows, f0_hz, sample_rate).max(1e-4);
            let h3 = dft_magnitude(&flows, f0_hz * 3.0, sample_rate);
            (hi - lo, h3 / h1)
        };

        let (spread_below, h3_h1_below) = run_at_f0(210.0);
        let (spread_cross, _) = run_at_f0(380.0);
        let (_, h3_h1_above) = run_at_f0(490.0);

        assert!(
            spread_below < 1e-4,
            "normal modal speech below F1 must remain completely clean: spread={spread_below}"
        );
        assert!(
            spread_cross > 0.08,
            "crossing F0 == F1 should induce measurable register-break bifurcation: spread={spread_cross:.4}"
        );
        assert!(
            h3_h1_above < h3_h1_below * 0.70,
            "above-F1 compliant load should sinusoidally thin upper harmonics (H3/H1): below={h3_h1_below:.4}, above={h3_h1_above:.4}"
        );
    }

    #[test]
    fn oq_and_sq_overrides_preserve_c1_continuity_and_zero_dc_derivative() {
        let mut coeffs = LfCycleCoeffs::uninitialized();
        let eps = 1e-4_f32;
        let cases: &[(f32, Option<f32>, Option<f32>)] = &[
            (1.0, Some(0.32), None),
            (1.0, Some(0.78), None),
            (1.0, None, Some(1.3)),
            (1.0, None, Some(4.2)),
            (0.7, Some(0.40), Some(3.8)),
            (1.8, Some(0.72), Some(1.15)),
            (2.2, Some(0.84), Some(1.0)),
            (0.5, Some(0.26), Some(4.8)),
        ];

        for &(rd, oq, sq) in cases {
            coeffs.update(rd, 0.0, oq, sq);

            if let Some(expected_oq) = oq {
                assert!(
                    (coeffs.te - expected_oq).abs() < 1e-4,
                    "Rd={rd}, OQ={oq:?}, SQ={sq:?}: te={} != {expected_oq}",
                    coeffs.te
                );
            }
            if let Some(expected_sq) = sq {
                let expected_rk = (1.0 / expected_sq.clamp(1.0, 5.0)).clamp(0.18, 0.85);
                let expected_tp = (coeffs.te / (1.0 + expected_rk)).clamp(0.10, coeffs.te - 0.04);
                assert!(
                    (coeffs.tp - expected_tp).abs() < 1e-4,
                    "Rd={rd}, OQ={oq:?}, SQ={sq:?}: tp={} != {expected_tp}",
                    coeffs.tp
                );
            }

            // Boundary and peak checks.
            assert!(coeffs.eval(0.0).abs() < 1e-4);
            assert!(
                (coeffs.eval(coeffs.tp) - 1.0).abs() < 1e-3,
                "Rd={rd}, OQ={oq:?}, SQ={sq:?}: peak != 1.0 (got {})",
                coeffs.eval(coeffs.tp)
            );
            assert!(coeffs.eval(1.0 - 1e-6).abs() < 1e-3);

            // C0 and C1 continuity across `te`.
            let u_left = coeffs.eval(coeffs.te - eps);
            let u_at = coeffs.eval(coeffs.te);
            let u_right = coeffs.eval(coeffs.te + eps);
            assert!(
                (u_left - u_at).abs() < 0.05 && (u_right - u_at).abs() < 0.05,
                "Rd={rd}, OQ={oq:?}, SQ={sq:?}: C0 discontinuity at te"
            );
            let slope_left = (u_at - u_left) / eps;
            let slope_right = (u_right - u_at) / eps;
            let rel_slope_err = (slope_left - slope_right).abs() / slope_left.abs().max(1.0);
            assert!(
                rel_slope_err < 0.08,
                "Rd={rd}, OQ={oq:?}, SQ={sq:?}: C1 slope mismatch at te: left={slope_left:.2}, right={slope_right:.2}"
            );

            // Zero-DC mean of exact analytical derivative over one full glottal period.
            let n_steps = 4_096usize;
            let mut sum = 0.0_f64;
            for i in 0..n_steps {
                let phi = ((i as f64) + 0.5) / (n_steps as f64);
                sum += f64::from(coeffs.eval_derivative(phi as f32));
            }
            let dc_mean = (sum / (n_steps as f64)).abs();
            assert!(
                dc_mean < 5e-3,
                "Rd={rd}, OQ={oq:?}, SQ={sq:?}: derivative DC mean too large ({dc_mean:.5})"
            );
        }
    }

    #[test]
    fn klatt_spectral_tilt_attenuates_3khz_relative_to_200hz() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.glottal_rd = 0.65;

        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;
        let ctrl = GlottalControl {
            target_f0_hz: 100.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let capture = |tilt_db: f32| -> Vec<f32> {
            let mut g = LfGlottis::new();
            g.set_voice_quality(GlottalVoiceQuality {
                tilt_db,
                ..GlottalVoiceQuality::default()
            });
            let mut rng = Rng::new(77);
            let warmup = 4_410;
            let len = 17_640;
            let mut derivs = Vec::with_capacity(len);
            for i in 0..(warmup + len) {
                let _ = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
                if i >= warmup {
                    derivs.push(g.last_flow_derivative());
                }
            }
            derivs
        };

        let base = capture(0.0);
        let tilted = capture(12.0);

        let base_ratio =
            dft_magnitude(&base, 3_000.0, sample_rate) / dft_magnitude(&base, 200.0, sample_rate).max(1e-6);
        let tilt_ratio = dft_magnitude(&tilted, 3_000.0, sample_rate)
            / dft_magnitude(&tilted, 200.0, sample_rate).max(1e-6);
        let atten_db = 20.0 * (base_ratio / tilt_ratio.max(1e-6)).log10();
        assert!(
            (10.0..=14.0).contains(&atten_db),
            "expected tilt_db=12.0 to attenuate 3 kHz vs 200 Hz by ~10..14 dB, got {atten_db:.2} dB"
        );
    }

    #[test]
    fn open_phase_norm_peaks_during_open_phase_and_drops_during_closed_phase() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.glottal_rd = 0.85;

        let sample_rate = 44_100.0_f32;
        let dt = 1.0 / sample_rate;
        let f0 = 120.0_f32;
        let period_samples = (sample_rate / f0).round() as usize;
        let ctrl = GlottalControl {
            target_f0_hz: f0,
            lung_pressure_pa: 900.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut g = LfGlottis::new();
        let mut rng = Rng::new(42);
        for _ in 0..(period_samples * 6) {
            let _ = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
        }

        let mut open_peak = 0.0_f32;
        let mut closed_min = 1.0_f32;
        let mut closed_tail_max = 0.0_f32;
        let mut asp_peak = 0.0_f32;
        let mut asp_min = 2.0_f32;

        for _ in 0..period_samples {
            let phi = g.phase;
            let _ = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
            let st = g.last_cycle_state();
            assert!((st.flow_derivative - g.last_flow_derivative()).abs() < 1e-6);
            assert!((0.0..=1.0).contains(&st.open_phase_norm));
            assert!((0.0..=1.0).contains(&st.glottal_area_norm));
            assert!((0.25..=1.25).contains(&st.aspiration_mod));

            if phi < g.lf_coeffs.te {
                open_peak = open_peak.max(st.open_phase_norm);
                asp_peak = asp_peak.max(st.aspiration_mod);
            } else {
                closed_min = closed_min.min(st.open_phase_norm);
                asp_min = asp_min.min(st.aspiration_mod);
                if phi > (g.lf_coeffs.te + 0.12).min(0.95) {
                    closed_tail_max = closed_tail_max.max(st.open_phase_norm);
                }
            }
        }

        assert!(
            open_peak > 0.95,
            "open_phase_norm should peak near 1.0 during 0..te, got {open_peak:.4}"
        );
        assert!(
            closed_min < 0.02 && closed_tail_max < 0.05,
            "open_phase_norm should drop near 0 during closed phase te..1, got min={closed_min:.4}, tail_max={closed_tail_max:.4}"
        );
        assert!(
            asp_peak > 1.10 && asp_min < 0.40,
            "aspiration_mod should modulate pitch-synchronously: min={asp_min:.3}, peak={asp_peak:.3}"
        );
    }

    #[test]
    fn glottalization_induces_alternating_double_pulse_modulation() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.fry_tendency = 0.0;

        let dt = 1.0 / 44_100.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 110.0,
            lung_pressure_pa: 900.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut g = LfGlottis::new();
        g.set_voice_quality(GlottalVoiceQuality {
            glottalization: 0.75,
            ..GlottalVoiceQuality::default()
        });
        let mut rng = Rng::new(13);

        let mut even_amps = Vec::new();
        let mut odd_amps = Vec::new();
        let mut even_f0s = Vec::new();
        let mut odd_f0s = Vec::new();
        let mut even_rds = Vec::new();
        let mut odd_rds = Vec::new();
        let mut last_idx = 0u64;

        for _ in 0..22_050 {
            let out = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
            assert!(out.excitation.is_finite());
            if g.cycle_index != last_idx {
                last_idx = g.cycle_index;
                if last_idx.is_multiple_of(2) {
                    even_amps.push(g.cycle_amp_mod);
                    even_f0s.push(g.cycle_f0_mod);
                    even_rds.push(g.cycle_rd_mod);
                } else {
                    odd_amps.push(g.cycle_amp_mod);
                    odd_f0s.push(g.cycle_f0_mod);
                    odd_rds.push(g.cycle_rd_mod);
                }
            }
        }

        assert!(even_amps.len() >= 15 && odd_amps.len() >= 15);
        let mean = |xs: &[f32]| xs.iter().sum::<f32>() / (xs.len() as f32);
        let even_amp_mean = mean(&even_amps);
        let odd_amp_mean = mean(&odd_amps);
        let even_f0_mean = mean(&even_f0s);
        let odd_f0_mean = mean(&odd_f0s);
        let even_rd_mean = mean(&even_rds);
        let odd_rd_mean = mean(&odd_rds);

        assert!(
            even_amp_mean - odd_amp_mean > 0.18,
            "expected alternating amplitude drop on double-pulsing: even={even_amp_mean:.3}, odd={odd_amp_mean:.3}"
        );
        assert!(
            even_f0_mean - odd_f0_mean > 0.10,
            "expected alternate cycle F0 downward stretch: even={even_f0_mean:.3}, odd={odd_f0_mean:.3}"
        );
        assert!(
            even_rd_mean < -0.10 && odd_rd_mean > 0.05,
            "expected sharpened Rd on strong pulse vs relaxed weak pulse: even_rd={even_rd_mean:.3}, odd_rd={odd_rd_mean:.3}"
        );

        // Verify organic irregularity (odd cycles are not identical mechanical clones).
        let odd_min = odd_amps.iter().copied().fold(f32::INFINITY, f32::min);
        let odd_max = odd_amps.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            odd_max - odd_min > 0.02,
            "expected irregular creaky variation across odd pulses: range=[{odd_min:.3}, {odd_max:.3}]"
        );
    }

    #[test]
    fn lf_glottis_soft_bounding_avoids_brick_wall_clip_under_extreme_effort() {
        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.glottal_rd = 0.32;
        profile.habits.vocal_effort = 1.0;
        profile.habits.phonation_tension = 1.0;
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.anatomy.epilarynx_twang = 1.0;

        let mut g = LfGlottis::new();
        let mut rng = Rng::new(77);
        let dt = 1.0 / 88_200.0;
        let ctrl = GlottalControl {
            target_f0_hz: 130.0,
            lung_pressure_pa: 2_200.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let mut max_abs_deriv = 0.0_f32;
        let mut flat_top_runs = 0_usize;
        let mut prev = 0.0_f32;
        for _ in 0..8_820 {
            let out = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
            let d = g.last_flow_derivative();
            assert!(out.excitation.is_finite() && d.is_finite());
            assert!(out.excitation.abs() < 2.5 && d.abs() < 2.5);
            if d.abs() > 2.499 && (d - prev).abs() < 1e-6 {
                flat_top_runs += 1;
            }
            max_abs_deriv = max_abs_deriv.max(d.abs());
            prev = d;
        }
        assert!(
            max_abs_deriv > 0.75,
            "expected strong glottal excitation, got max_abs_deriv={max_abs_deriv:.4}"
        );
        assert_eq!(
            flat_top_runs, 0,
            "smooth aerodynamic soft-bounding must never brick-wall clip flat at ±2.5"
        );
    }

    #[test]
    fn lf_glottis_phonation_tension_continuum_modulates_oq_sq_and_spectral_tilt() {
        let mut base = SpeakerProfile::neutral_male();
        base.habits.jitter_amount = 0.0;
        base.habits.shimmer_amount = 0.0;
        base.habits.gravel = 0.0;
        base.habits.subharmonic = 0.0;
        base.habits.fry_tendency = 0.0;
        base.habits.neuromuscular_drift = 0.0;
        base.habits.breathiness = 0.04;
        base.habits.glottal_rd = 0.85;

        let mut slack = base.clone();
        slack.habits.phonation_tension = -1.0;
        let mut modal = base.clone();
        modal.habits.phonation_tension = 0.0;
        let mut pressed = base;
        pressed.habits.phonation_tension = 1.0;

        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let run = |prof: &SpeakerProfile| -> (f32, f32, f32) {
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(41);
            let warmup = 2_205;
            let len = 13_230;
            let mut derivs = Vec::with_capacity(len);
            for i in 0..(warmup + len) {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                if i >= warmup {
                    derivs.push(g.last_flow_derivative());
                }
            }
            let h1 = dft_magnitude(&derivs, 120.0, sr).max(1e-6);
            let h12 = dft_magnitude(&derivs, 1_440.0, sr);
            let te = g.lf_coeffs.te;
            let sq = g.lf_coeffs.tp / (g.lf_coeffs.te - g.lf_coeffs.tp).max(1e-4);
            (te, sq, h12 / h1)
        };

        let (oq_slack, sq_slack, hf_slack) = run(&slack);
        let (oq_modal, sq_modal, hf_modal) = run(&modal);
        let (oq_pressed, sq_pressed, hf_pressed) = run(&pressed);

        assert!(
            oq_slack > oq_modal + 0.05 && oq_modal > oq_pressed + 0.04,
            "OQ must decrease from slack to modal to pressed: slack={oq_slack:.3}, modal={oq_modal:.3}, pressed={oq_pressed:.3}"
        );
        assert!(
            sq_pressed > sq_modal + 0.35 && sq_modal > sq_slack + 0.35,
            "SQ must sharpen monotonically with phonation_tension: slack={sq_slack:.2}, modal={sq_modal:.2}, pressed={sq_pressed:.2}"
        );
        assert!(
            hf_pressed > hf_modal * 1.10 && hf_modal > hf_slack * 1.15,
            "pressed phonation must brighten upper harmonics vs slack: slack={hf_slack:.3}, modal={hf_modal:.3}, pressed={hf_pressed:.3}"
        );
    }

    #[test]
    fn lf_glottis_neuromuscular_drift_varies_f0_and_return_phase_organically() {
        let mut clean = SpeakerProfile::neutral_male();
        clean.habits.jitter_amount = 0.0;
        clean.habits.shimmer_amount = 0.0;
        clean.habits.gravel = 0.0;
        clean.habits.subharmonic = 0.0;
        clean.habits.fry_tendency = 0.0;
        clean.habits.breathiness = 0.0;
        clean.habits.neuromuscular_drift = 0.0;

        let mut drifting = clean.clone();
        drifting.habits.neuromuscular_drift = 0.9;

        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let measure = |prof: &SpeakerProfile| -> (f32, f32) {
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(88);
            let mut ra_min = f32::INFINITY;
            let mut ra_max = 0.0_f32;
            let mut te_min = f32::INFINITY;
            let mut te_max = 0.0_f32;
            for i in 0..44_100 {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                if i >= 2_205 {
                    ra_min = ra_min.min(g.cycle_ra_scale);
                    ra_max = ra_max.max(g.cycle_ra_scale);
                    te_min = te_min.min(g.lf_coeffs.te);
                    te_max = te_max.max(g.lf_coeffs.te);
                }
            }
            (ra_max - ra_min, te_max - te_min)
        };

        let (clean_ra_span, clean_te_span) = measure(&clean);
        let (drift_ra_span, drift_te_span) = measure(&drifting);

        assert!(
            clean_ra_span < 1e-6 && clean_te_span < 1e-6,
            "zero neuromuscular_drift should stay completely stationary: ra={clean_ra_span}, te={clean_te_span}"
        );
        assert!(
            drift_ra_span > 0.04,
            "neuromuscular_drift should induce cycle-to-cycle return-phase Ra micro-perturbation: span={drift_ra_span:.4}"
        );
        assert!(
            drift_te_span > 0.01,
            "neuromuscular_drift should smoothly wander OQ/te over 1 s: span={drift_te_span:.4}"
        );
    }

    #[test]
    fn gravelly_veteran_keeps_phase_stable_closure_while_delivering_spectral_rasp() {
        let profile = SpeakerProfile::gravelly_veteran();
        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;
        let ctrl = GlottalControl {
            target_f0_hz: profile.habits.base_f0_hz,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let mut g = LfGlottis::new();
        let mut rng = Rng::new(77);
        let mut last_idx = 0_u64;
        let mut f0_mods = Vec::new();
        let mut ra_scales = Vec::new();
        let mut te_vals = Vec::new();
        for i in 0..44_100 {
            let _ = g.step(ctrl, &profile.anatomy, &profile.habits, &mut rng, dt);
            if i >= 4_410 && g.cycle_index != last_idx {
                last_idx = g.cycle_index;
                f0_mods.push(g.cycle_f0_mod);
                ra_scales.push(g.cycle_ra_scale);
                te_vals.push(g.lf_coeffs.te);
            }
        }
        let span = |xs: &[f32]| -> f32 {
            let lo = xs.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = xs.iter().copied().fold(0.0_f32, f32::max);
            hi - lo
        };
        assert!(
            span(&f0_mods) < 0.03,
            "phase-stable veteran gravel must not induce chaotic period jitter: f0_span={:.4}",
            span(&f0_mods)
        );
        assert!(
            span(&te_vals) < 0.055,
            "phase-stable veteran gravel must keep closure instant te steady: te_span={:.4}",
            span(&te_vals)
        );
        assert!(
            span(&ra_scales) > 0.08,
            "veteran gravel should carry audible spectral roughness via return-phase Ra modulation: ra_span={:.4}",
            span(&ra_scales)
        );
    }

    #[test]
    fn hanson_posterior_chink_boosts_h1_warmth_with_zero_dc_and_preserves_tilt() {
        let mut base = SpeakerProfile::neutral_male();
        base.anatomy.epilarynx_twang = 0.0;
        base.habits.phonation_tension = 0.0;
        base.habits.jitter_amount = 0.0;
        base.habits.shimmer_amount = 0.0;
        base.habits.gravel = 0.0;
        base.habits.subharmonic = 0.0;
        base.habits.breathiness = 0.0;
        base.habits.fry_tendency = 0.0;
        base.habits.neuromuscular_drift = 0.0;
        base.habits.glottal_rd = 0.90;

        let mut tight = base.clone();
        tight.anatomy.glottal_rest_area_cm2 = 0.010;
        let mut chinky = base;
        chinky.anatomy.glottal_rest_area_cm2 = 0.032;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let f0 = 100.0_f32; // Exact 480 samples/cycle at 48 kHz
        let ctrl = GlottalControl {
            target_f0_hz: f0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let capture = |prof: &SpeakerProfile, tilt_db: f32| -> Vec<f32> {
            let mut g = LfGlottis::new();
            g.set_voice_quality(GlottalVoiceQuality {
                tilt_db,
                ..GlottalVoiceQuality::default()
            });
            let mut rng = Rng::new(55);
            let warmup = 4_800; // 10 cycles
            let len = 19_200; // 40 exact cycles
            let mut derivs = Vec::with_capacity(len);
            for i in 0..(warmup + len) {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                if i >= warmup {
                    derivs.push(g.last_flow_derivative());
                }
            }
            derivs
        };

        let d_tight = capture(&tight, 0.0);
        let d_chink = capture(&chinky, 0.0);
        let d_chink_tilted = capture(&chinky, 12.0);

        let h1_tight = dft_magnitude(&d_tight, f0, sr).max(1e-6);
        let h2_tight = dft_magnitude(&d_tight, f0 * 2.0, sr).max(1e-6);
        let h1_chink = dft_magnitude(&d_chink, f0, sr).max(1e-6);
        let h2_chink = dft_magnitude(&d_chink, f0 * 2.0, sr).max(1e-6);

        let h1_boost_db = 20.0 * (h1_chink / h1_tight).log10();
        assert!(
            (1.5..=5.0).contains(&h1_boost_db),
            "Hanson posterior chink should warm H1 by +1.5..+5.0 dB, got {h1_boost_db:+.2} dB"
        );
        assert!(
            (h1_chink / h2_chink) > (h1_tight / h2_tight) * 1.15,
            "posterior chink should raise H1/H2 spectral warmth ratio cleanly"
        );

        let dc_mean = (d_chink.iter().map(|&v| f64::from(v)).sum::<f64>()
            / (d_chink.len() as f64))
            .abs();
        assert!(
            dc_mean < 5e-3,
            "Hanson H1 fundamental wave must preserve exact zero DC mean, got {dc_mean:.5}"
        );

        // Verify klatt_tilt_pole still delivers exact 10..14 dB attenuation at 3 kHz vs 200 Hz.
        let ratio_flat = dft_magnitude(&d_chink, 3_000.0, sr)
            / dft_magnitude(&d_chink, 200.0, sr).max(1e-6);
        let ratio_tilt = dft_magnitude(&d_chink_tilted, 3_000.0, sr)
            / dft_magnitude(&d_chink_tilted, 200.0, sr).max(1e-6);
        let tilt_atten_db = 20.0 * (ratio_flat / ratio_tilt.max(1e-6)).log10();
        assert!(
            (10.0..=14.0).contains(&tilt_atten_db),
            "klatt_tilt_pole must remain intact with posterior chink: got {tilt_atten_db:.2} dB"
        );
    }

    #[test]
    fn linville_senescent_aging_activates_strictly_above_55() {
        let mut base = SpeakerProfile::neutral_male();
        base.habits.jitter_amount = 0.0;
        base.habits.shimmer_amount = 0.0;
        base.habits.gravel = 0.0;
        base.habits.subharmonic = 0.0;
        base.habits.breathiness = 0.0;
        base.habits.fry_tendency = 0.0;
        base.habits.neuromuscular_drift = 0.0;
        base.habits.tremor_amount = 0.0;
        base.habits.vibrato_depth = 0.0;

        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let run_age = |age_years: f32| -> (Vec<f32>, f32, f32, f32) {
            let mut prof = base.clone();
            prof.anatomy.age_years = age_years;
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(101);
            let warmup = 4_410;
            let total = 26_460; // 500 ms post-warmup (> 2 cycles of 4.8 Hz shimmer)
            let mut trace = Vec::with_capacity(total - warmup);
            let mut area_min = f32::INFINITY;
            let mut peaks = Vec::new();
            let mut cyc_peak = 0.0_f32;
            let mut last_cyc = 0_u64;
            let mut started = false;
            for i in 0..total {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                if i < warmup {
                    last_cyc = g.cycle_index;
                    continue;
                }
                trace.push(out.volume_velocity_cm3_s);
                area_min = area_min.min(out.glottal_area_cm2);
                cyc_peak = cyc_peak.max(out.volume_velocity_cm3_s);
                if g.cycle_index != last_cyc {
                    last_cyc = g.cycle_index;
                    if started {
                        peaks.push(cyc_peak);
                    }
                    started = true;
                    cyc_peak = 0.0;
                }
            }
            let lo = peaks.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = peaks.iter().copied().fold(0.0_f32, f32::max);
            (trace, area_min, g.lf_coeffs.cached_rd, hi - lo)
        };

        let (trace_32, _, rd_32, _) = run_age(32.0);
        let (trace_55, area_55, rd_55, sp_55) = run_age(55.0);
        let (_, area_80, rd_80, sp_80) = run_age(80.0);

        let max_32_55_diff = trace_32
            .iter()
            .zip(&trace_55)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_32_55_diff < 1e-6 && (rd_32 - rd_55).abs() < 1e-6,
            "age <= 55 must remain 100% invariant: max_diff={max_32_55_diff}, rd_32={rd_32}, rd_55={rd_55}"
        );
        assert!(
            area_80 > area_55 + 0.004,
            "presbyphonic bowing at 80y must widen resting glottal area: 55y={area_55:.4}, 80y={area_80:.4}"
        );
        assert!(
            rd_80 > rd_55 + 0.02,
            "senescent aging at 80y should soften Rd (+0.04 * elder_bow): 55y={rd_55:.4}, 80y={rd_80:.4}"
        );
        assert!(
            sp_80 > sp_55 + 5.0,
            "4.8 Hz senescent neuromuscular shimmer at 80y should modulate cycle peaks: 55y={sp_55:.2}, 80y={sp_80:.2}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn mucosal_ripple_and_glottal_skew_bias_preserve_c1_zero_dc_and_shape_pulse() {
        let mut coeffs = LfCycleCoeffs::uninitialized();
        let eps = 1e-4_f32;
        for &rd in &[0.55_f32, 1.0, 1.8] {
            for &rip in &[0.0_f32, 0.25, 0.90] {
                for &bias in &[-0.20_f32, 0.0, 0.20] {
                    coeffs.update_modulated(LfCycleMod {
                        rd,
                        skew_mod: 0.0,
                        oq_override: None,
                        sq_override: None,
                        oq_offset: 0.0,
                        sq_offset: 0.0,
                        ra_scale: 1.0,
                        glottal_skew_bias: bias,
                        mucosal_ripple: rip,
                    });

                    assert!(
                        coeffs.eval(0.0).abs() < 1e-4,
                        "Rd={rd}, rip={rip}, bias={bias}: U_g(0) != 0"
                    );
                    assert!(
                        (coeffs.eval(coeffs.tp) - 1.0).abs() < 2e-3,
                        "Rd={rd}, rip={rip}, bias={bias}: U_g(tp) != 1.0 (got {})",
                        coeffs.eval(coeffs.tp)
                    );
                    assert!(
                        coeffs.eval(1.0 - 1e-6).abs() < 1e-3,
                        "Rd={rd}, rip={rip}, bias={bias}: U_g(1) != 0"
                    );

                    let u_left = coeffs.eval(coeffs.te - eps);
                    let u_at = coeffs.eval(coeffs.te);
                    let u_right = coeffs.eval(coeffs.te + eps);
                    assert!(
                        (u_left - u_at).abs() < 0.05 && (u_right - u_at).abs() < 0.05,
                        "Rd={rd}, rip={rip}, bias={bias}: C0 discontinuity at te"
                    );
                    let slope_left = (u_at - u_left) / eps;
                    let slope_right = (u_right - u_at) / eps;
                    let rel_slope_err =
                        (slope_left - slope_right).abs() / slope_left.abs().max(1.0);
                    assert!(
                        rel_slope_err < 0.08,
                        "Rd={rd}, rip={rip}, bias={bias}: C1 mismatch across te: left={slope_left:.2}, right={slope_right:.2}"
                    );

                    let n_steps = 4_096_usize;
                    let mut sum = 0.0_f64;
                    for i in 0..n_steps {
                        let phi = ((i as f64) + 0.5) / (n_steps as f64);
                        sum += f64::from(coeffs.eval_derivative(phi as f32));
                    }
                    let dc_mean = (sum / (n_steps as f64)).abs();
                    assert!(
                        dc_mean < 5e-3,
                        "Rd={rd}, rip={rip}, bias={bias}: derivative DC mean too large ({dc_mean:.5})"
                    );
                }
            }
        }

        // Verify mucosal_ripple measurably modulates the open-phase derivative waveform.
        let mut plain = LfCycleCoeffs::uninitialized();
        plain.update(1.0, 0.0, None, None);
        let mut rippled = LfCycleCoeffs::uninitialized();
        rippled.update_modulated(LfCycleMod {
            rd: 1.0,
            skew_mod: 0.0,
            oq_override: None,
            sq_override: None,
            oq_offset: 0.0,
            sq_offset: 0.0,
            ra_scale: 1.0,
            glottal_skew_bias: 0.0,
            mucosal_ripple: 0.90,
        });
        let mut max_rip_diff = 0.0_f32;
        for i in 0..1024 {
            let phi = ((i as f32) + 0.5) / 1024.0;
            max_rip_diff =
                max_rip_diff.max((rippled.eval_derivative(phi) - plain.eval_derivative(phi)).abs());
        }
        assert!(
            max_rip_diff > 0.025,
            "mucosal_ripple=0.90 must measurably texture open-phase derivative: max_diff={max_rip_diff:.4}"
        );

        // Verify glottal_skew_bias shifts tp/te monotonically while 0.0 is strictly invariant.
        let mut skewed_pos = LfCycleCoeffs::uninitialized();
        skewed_pos.update_modulated(LfCycleMod {
            rd: 1.0,
            skew_mod: 0.0,
            oq_override: None,
            sq_override: None,
            oq_offset: 0.0,
            sq_offset: 0.0,
            ra_scale: 1.0,
            glottal_skew_bias: 0.20,
            mucosal_ripple: 0.0,
        });
        let mut skewed_neg = LfCycleCoeffs::uninitialized();
        skewed_neg.update_modulated(LfCycleMod {
            rd: 1.0,
            skew_mod: 0.0,
            oq_override: None,
            sq_override: None,
            oq_offset: 0.0,
            sq_offset: 0.0,
            ra_scale: 1.0,
            glottal_skew_bias: -0.20,
            mucosal_ripple: 0.0,
        });
        let ratio_pos = skewed_pos.tp / skewed_pos.te;
        let ratio_zero = plain.tp / plain.te;
        let ratio_neg = skewed_neg.tp / skewed_neg.te;
        assert!(
            ratio_pos > ratio_zero + 0.04 && ratio_zero > ratio_neg + 0.04,
            "glottal_skew_bias must shift tp/te monotonically: neg={ratio_neg:.3}, zero={ratio_zero:.3}, pos={ratio_pos:.3}"
        );
    }

    #[test]
    fn voicing_onset_softness_and_aspiration_softness_shape_envelope_and_spectrum() {
        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;

        // 1. voicing_onset_softness: 0.05 (crisp attack) rises faster than 0.90 (soft breathy).
        let run_onset = |softness: f32| -> (f32, f32) {
            let mut prof = SpeakerProfile::neutral_male();
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.gravel = 0.0;
            prof.habits.subharmonic = 0.0;
            prof.habits.breathiness = 0.0;
            prof.habits.neuromuscular_drift = 0.0;
            prof.habits.voicing_onset_softness = softness;

            let mut g = LfGlottis::new();
            let mut rng = Rng::new(19);
            let ctrl = GlottalControl {
                target_f0_hz: 120.0,
                lung_pressure_pa: 950.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let n_12ms = 529_usize; // ~12 ms at 44.1 kHz
            let mut sq_deriv = 0.0_f64;
            for _ in 0..n_12ms {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                let d = f64::from(g.last_flow_derivative());
                sq_deriv += d * d;
            }
            (g.smooth_voicing, (sq_deriv / (n_12ms as f64)).sqrt() as f32)
        };
        let (crisp_voice, crisp_rms) = run_onset(0.05);
        let (soft_voice, soft_rms) = run_onset(0.90);
        assert!(
            crisp_voice > soft_voice * 1.6 && crisp_rms > soft_rms * 1.35,
            "voicing_onset_softness=0.90 must ramp gentler than 0.05: crisp=({crisp_voice:.3}, rms={crisp_rms:.1}), soft=({soft_voice:.3}, rms={soft_rms:.1})"
        );

        // 2. aspiration_softness: 0.95 (velvety dark) attenuates HF aspiration vs 0.05 (crisp).
        let measure_asp_hf_ratio = |asp_softness: f32| -> f32 {
            let mut prof = SpeakerProfile::neutral_female();
            prof.habits.aspiration_softness = asp_softness;
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(61);
            let ctrl = GlottalControl {
                target_f0_hz: 200.0,
                lung_pressure_pa: 900.0,
                voicing: 0.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let warmup = 2_205_usize;
            let len = 16_384_usize;
            let mut exc = Vec::with_capacity(len);
            for i in 0..(warmup + len) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                if i >= warmup {
                    exc.push(out.excitation);
                }
            }
            let mid: f32 = [1_200.0_f32, 1_600.0, 2_000.0, 2_400.0]
                .iter()
                .map(|&f| dft_magnitude(&exc, f, sr))
                .sum();
            let high: f32 = [4_500.0_f32, 5_500.0, 6_500.0, 7_500.0]
                .iter()
                .map(|&f| dft_magnitude(&exc, f, sr))
                .sum();
            high / mid.max(1e-6)
        };
        let crisp_hf_ratio = measure_asp_hf_ratio(0.05);
        let soft_hf_ratio = measure_asp_hf_ratio(0.95);
        assert!(
            soft_hf_ratio < crisp_hf_ratio * 0.78,
            "aspiration_softness=0.95 must soften HF aspiration spectrum vs 0.05: soft={soft_hf_ratio:.3}, crisp={crisp_hf_ratio:.3}"
        );
    }

    #[test]
    fn phrase_final_creak_onset_steers_fry_and_rd_relaxation_knee() {
        let dt = 1.0 / 44_100.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 118.0,
            lung_pressure_pa: 850.0,
            voicing: 1.0,
            phrase_end_factor: 0.45,
            supraglottal_pressure_pa: 0.0,
        };

        let measure_rd = |creak_onset: f32| -> f32 {
            let mut prof = SpeakerProfile::neutral_male();
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.gravel = 0.0;
            prof.habits.subharmonic = 0.0;
            prof.habits.neuromuscular_drift = 0.0;
            prof.habits.fry_tendency = 0.35;
            prof.habits.phrase_final_creak_onset = creak_onset;
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(33);
            for _ in 0..300 {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            }
            g.lf_coeffs.cached_rd
        };

        let rd_early = measure_rd(0.60);
        let rd_default = measure_rd(0.78);
        let rd_late = measure_rd(0.92);
        assert!(
            rd_early > rd_default + 0.01 && rd_default > rd_late + 0.025,
            "earlier phrase_final_creak_onset must engage stronger phrase-end Rd relaxation: early={rd_early:.4}, default={rd_default:.4}, late={rd_late:.4}"
        );
    }

    /// Runs a 2nd-order constant-peak-gain bandpass biquad over `signal` and returns
    /// `(normalized_lag_corr, band_rms)` after skipping the first 40 ms filter ring-in.
    fn bandpass_lag_autocorr(
        signal: &[f32],
        center_hz: f64,
        quality: f64,
        sample_rate_hz: f64,
        lag: usize,
    ) -> (f64, f64) {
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
        let mut steady = Vec::with_capacity(signal.len().saturating_sub(skip));
        for (idx, &sample) in signal.iter().enumerate() {
            let x = f64::from(sample);
            let y = b0 * x + z1;
            z1 = -a1 * y + z2;
            z2 = b2 * x - a2 * y;
            if idx >= skip {
                steady.push(y);
            }
        }

        if lag >= steady.len() {
            return (0.0, 0.0);
        }
        let count = steady.len() - lag;
        let mut num = 0.0_f64;
        let mut energy_cur = 0.0_f64;
        let mut energy_lag = 0.0_f64;
        for (&cur, &shifted) in steady.iter().zip(&steady[lag..]) {
            num += cur * shifted;
            energy_cur += cur * cur;
            energy_lag += shifted * shifted;
        }
        let corr = num / (energy_cur * energy_lag).sqrt().max(1e-12);
        let band_rms = (energy_cur / (count as f64)).sqrt();
        (corr, band_rms)
    }

    /// Runs two cascaded 2nd-order constant-peak-gain bandpass biquads (`-12 dB/oct` skirts)
    /// to reject steep `-12 dB/oct` lower-band glottal harmonics when probing upper bands.
    fn bandpass_lag_autocorr_4pole(
        signal: &[f32],
        center_hz: f64,
        quality: f64,
        sample_rate_hz: f64,
        lag: usize,
    ) -> (f64, f64) {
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
        let mut steady = Vec::with_capacity(signal.len().saturating_sub(skip));
        for (idx, &sample) in signal.iter().enumerate() {
            let x = f64::from(sample);
            let y1 = b0 * x + z1a;
            z1a = -a1 * y1 + z2a;
            z2a = b2 * x - a2 * y1;
            let y2 = b0 * y1 + z1b;
            z1b = -a1 * y2 + z2b;
            z2b = b2 * y1 - a2 * y2;
            if idx >= skip {
                steady.push(y2);
            }
        }
        if lag >= steady.len() {
            return (0.0, 0.0);
        }
        let count = steady.len() - lag;
        let mut num = 0.0_f64;
        let mut energy_cur = 0.0_f64;
        let mut energy_lag = 0.0_f64;
        for (&cur, &shifted) in steady.iter().zip(&steady[lag..]) {
            num += cur * shifted;
            energy_cur += cur * cur;
            energy_lag += shifted * shifted;
        }
        let corr = num / (energy_cur * energy_lag).sqrt().max(1e-12);
        let band_rms = (energy_cur / (count as f64)).sqrt();
        (corr, band_rms)
    }

    #[test]
    fn dsm_excitation_drops_high_band_periodicity_while_preserving_low_band_and_ltas() {
        let profile = SpeakerProfile::neutral_male();
        let sample_rate = 48_000.0_f64;
        let dt = (1.0 / sample_rate) as f32;
        let f0_hz = 120.0_f32;
        let lag_t0 = 400_usize; // Exact 48_000 / 120 samples per pitch period.
        let ctrl = GlottalControl {
            target_f0_hz: f0_hz,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut glottis = LfGlottis::new();
        let mut rng = Rng::new(2026);
        let warmup = 4_800_usize;
        let count = 24_000_usize; // 0.5 s at 48 kHz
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
                (2_000.0..=4_800.0).contains(&st.max_voiced_freq_hz),
                "max_voiced_freq_hz out of bounds: {}",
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
        assert!(mean < 0.03, "DSM LF flow_derivative must be zero-DC: mean={mean:.5}");
        assert!(
            stoch_rms > 0.003,
            "DSM must emit power-matched stochastic glottal jet energy: rms={stoch_rms:.5}"
        );
        assert!(
            (2_900.0..=3_900.0).contains(&modal_fm),
            "modal male F_m should sit near ~3.4 kHz, got {modal_fm:.1} Hz"
        );

        let (low_band_corr, _) = bandpass_lag_autocorr(&derivs, 500.0, 2.0, sample_rate, lag_t0);
        let (high_band_corr, high_band_rms) =
            bandpass_lag_autocorr(&derivs, 5_500.0, 3.0, sample_rate, lag_t0);
        // Cascade a second 5.5 kHz bandpass pass to reject 2.0-3.5 kHz glottal harmonics
        // (which sit +12..+18 dB above 5.5 kHz due to the -12 dB/oct LF slope) from leaking
        // through a single biquad's shallow -6 dB/oct lower skirt.
        let (high_band_corr_4p, _) =
            bandpass_lag_autocorr_4pole(&derivs, 5_500.0, 3.0, sample_rate, lag_t0);

        assert!(
            low_band_corr > 0.85,
            "500 Hz band must preserve strong voicing periodicity: corr={low_band_corr:.3}"
        );
        assert!(
            high_band_corr_4p < 0.25,
            "5.5 kHz band periodicity must stay genuinely stochastic (< 0.25): 4p={high_band_corr_4p:.3}, 2p={high_band_corr:.3}"
        );
        assert!(
            high_band_rms > 0.002,
            "5.5 kHz LTAS power must remain intact via power-matched stochastic jet: rms={high_band_rms:.5}"
        );

        // Verify silence safety mutes stochastic_glottal cleanly when voicing drops to 0.
        let silent = GlottalControl {
            voicing: 0.0,
            lung_pressure_pa: 0.0,
            ..ctrl
        };
        for _ in 0..960 {
            let _ = glottis.step(silent, &profile.anatomy, &profile.habits, &mut rng, dt);
        }
        assert!(
            glottis.last_cycle_state().stochastic_glottal.abs() < 1e-6,
            "silence must mute stochastic_glottal cleanly"
        );
    }

    #[test]
    fn dsm_dynamic_fm_and_breathy_voicing_startup_transient() {
        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let measure_steady_fm = |prof: &SpeakerProfile| -> f32 {
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(51);
            for _ in 0..4_800 {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            }
            g.last_cycle_state().max_voiced_freq_hz
        };

        let modal = SpeakerProfile::neutral_male();
        let mut breathy = modal.clone();
        breathy.habits.glottal_rd = 1.60;
        breathy.habits.breathiness = 0.25;
        breathy.habits.vocal_effort = 0.20;
        breathy.habits.phonation_tension = -0.60;
        breathy.anatomy.age_years = 78.0;

        let mut projected = modal.clone();
        projected.habits.glottal_rd = 0.48;
        projected.habits.breathiness = 0.02;
        projected.habits.vocal_effort = 0.90;
        projected.habits.phonation_tension = 0.70;
        projected.anatomy.epilarynx_twang = 0.80;

        let modal_fm = measure_steady_fm(&modal);
        let breathy_fm = measure_steady_fm(&breathy);
        let projected_fm = measure_steady_fm(&projected);
        assert!(
            breathy_fm < 2_600.0 && (3_000.0..=3_750.0).contains(&modal_fm) && projected_fm > 3_850.0,
            "F_m must scale physically with voice quality: breathy={breathy_fm:.1}, modal={modal_fm:.1}, projected={projected_fm:.1}"
        );

        // Verify breathy voicing-startup transient widens OQ and lowers F_m on post-stop onset.
        let mut onset_prof = modal;
        onset_prof.habits.jitter_amount = 0.0;
        onset_prof.habits.shimmer_amount = 0.0;
        onset_prof.habits.neuromuscular_drift = 0.0;
        onset_prof.habits.gravel = 0.0;
        onset_prof.habits.subharmonic = 0.0;
        onset_prof.habits.voicing_onset_softness = 0.80;

        let mut g = LfGlottis::new();
        let mut rng = Rng::new(77);
        let silent = GlottalControl {
            voicing: 0.0,
            ..ctrl
        };
        for _ in 0..240 {
            let _ = g.step(silent, &onset_prof.anatomy, &onset_prof.habits, &mut rng, dt);
        }

        let mut max_onset_te = 0.0_f32;
        let mut min_onset_fm = f32::INFINITY;
        for idx in 0..4_800 {
            let _ = g.step(ctrl, &onset_prof.anatomy, &onset_prof.habits, &mut rng, dt);
            if idx < 960 {
                max_onset_te = max_onset_te.max(g.lf_coeffs.te);
                min_onset_fm = min_onset_fm.min(g.last_cycle_state().max_voiced_freq_hz);
            }
        }
        let steady_te = g.lf_coeffs.te;
        let steady_fm = g.last_cycle_state().max_voiced_freq_hz;
        assert!(
            max_onset_te > steady_te + 0.04,
            "voicing startup transient must widen OQ during first cycles: onset={max_onset_te:.4}, steady={steady_te:.4}"
        );
        assert!(
            min_onset_fm < steady_fm - 150.0,
            "voicing startup transient must lower F_m on onset: onset={min_onset_fm:.1}, steady={steady_fm:.1}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn biological_pulse_train_fry_produces_alternating_creak_doublets_and_zero_dc() {
        let mut prof = SpeakerProfile::neutral_male();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.gravel = 0.0;
        prof.habits.subharmonic = 0.0;
        prof.habits.breathiness = 0.0;
        prof.habits.neuromuscular_drift = 0.0;
        prof.habits.fry_tendency = 0.85;
        prof.habits.phrase_final_creak_onset = 0.78;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let base_f0 = 110.0_f32;
        let warmup = 4_800_usize; // 100 ms
        let measure_len = 28_800_usize; // 600 ms

        let run = |phrase_end_factor: f32| -> (Vec<f32>, Vec<f32>, usize, f64) {
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(404);
            let ctrl = GlottalControl {
                target_f0_hz: base_f0,
                lung_pressure_pa: 900.0,
                voicing: 1.0,
                phrase_end_factor,
                supraglottal_pressure_pa: 0.0,
            };
            let mut even_peaks = Vec::new();
            let mut odd_peaks = Vec::new();
            let mut cur_peak = 0.0_f32;
            let mut last_idx = 0_u64;
            let mut cur_odd = false;
            let mut started = false;
            let mut dc_acc = 0.0_f64;
            let mut dc_count = 0_usize;
            let mut cur_cyc_dc = 0.0_f64;
            let mut cur_cyc_len = 0_usize;
            let mut completed_cycles = 0_usize;

            for i in 0..(warmup + measure_len) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                let st = g.last_cycle_state();
                assert!(out.excitation.is_finite() && out.volume_velocity_cm3_s.is_finite());
                assert!(st.flow_derivative.is_finite() && st.flow_derivative.abs() <= 2.5 + 1e-5);
                if i < warmup {
                    last_idx = g.cycle_index;
                    cur_odd = g.creak_odd;
                    continue;
                }
                cur_peak = cur_peak.max(out.volume_velocity_cm3_s);
                cur_cyc_dc += f64::from(st.flow_derivative);
                cur_cyc_len += 1;
                if g.cycle_index != last_idx {
                    last_idx = g.cycle_index;
                    if started {
                        completed_cycles += 1;
                        if cur_odd {
                            odd_peaks.push(cur_peak);
                        } else {
                            even_peaks.push(cur_peak);
                        }
                        dc_acc += cur_cyc_dc;
                        dc_count += cur_cyc_len;
                    }
                    started = true;
                    cur_odd = g.creak_odd;
                    cur_peak = 0.0;
                    cur_cyc_dc = 0.0;
                    cur_cyc_len = 0;
                }
            }
            let dc_mean = (dc_acc / (dc_count.max(1) as f64)).abs();
            (even_peaks, odd_peaks, completed_cycles, dc_mean)
        };

        let (_, _, modal_cycles, _) = run(0.0);
        let (even_peaks, odd_peaks, fry_cycles, fry_dc_mean) = run(1.0);
        assert!(even_peaks.len() >= 15 && odd_peaks.len() >= 15);

        let mean = |xs: &[f32]| xs.iter().sum::<f32>() / (xs.len() as f32);
        let strong_mean = mean(&even_peaks).max(mean(&odd_peaks));
        let weak_mean = mean(&even_peaks).min(mean(&odd_peaks));
        let peak_ratio = strong_mean / weak_mean.max(1e-3);
        assert!(
            peak_ratio > 1.5,
            "biological pulse-train fry must produce >1.5x alternating cycle peak contrast: strong={strong_mean:.1}, weak={weak_mean:.1}, ratio={peak_ratio:.2}"
        );
        assert!(
            (fry_cycles as f32) < (modal_cycles as f32) * 0.90,
            "biological pulse-train fry must lengthen periods and lower effective pulse rate: fry={fry_cycles}, modal={modal_cycles}"
        );
        let creak_rate_hz = (even_peaks.len().min(odd_peaks.len()) as f32) / 0.60;
        assert!(
            (32.0..=66.0).contains(&creak_rate_hz),
            "main creak doublet pulse rate should sit in 32..=66 Hz, got {creak_rate_hz:.1} Hz"
        );
        assert!(
            fry_dc_mean < 0.02,
            "pulse-train vocal fry must preserve zero-DC flow derivative: dc_mean={fry_dc_mean:.5}"
        );
    }

    #[test]
    fn held_vowel_micro_drift_modulates_pitch_gently_and_stays_zero_when_disabled() {
        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;

        let measure_vowel_spread = |drift: f32| -> (f32, f32) {
            let mut prof = SpeakerProfile::neutral_male();
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.gravel = 0.0;
            prof.habits.subharmonic = 0.0;
            prof.habits.breathiness = 0.0;
            prof.habits.fry_tendency = 0.0;
            prof.habits.tremor_amount = 0.0;
            prof.habits.vibrato_depth = 0.0;
            prof.habits.neuromuscular_drift = drift;

            let mut g = LfGlottis::new();
            let mut rng = Rng::new(2026);
            let ctrl = GlottalControl {
                target_f0_hz: 160.0,
                lung_pressure_pa: 900.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let warmup = 4_410_usize;
            let len = 35_280_usize; // 800 ms (~3.8 cycles at 4.75 Hz)
            let mut flows = Vec::with_capacity(len);
            for i in 0..(warmup + len) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                if i >= warmup {
                    flows.push(out.volume_velocity_cm3_s);
                }
            }
            let thresh = 140.0_f32;
            let mut periods = Vec::new();
            let mut peaks = Vec::new();
            let mut last_cross = None;
            let mut cyc_peak = 0.0_f32;
            for i in 1..flows.len() {
                cyc_peak = cyc_peak.max(flows[i]);
                if flows[i - 1] < thresh && flows[i] >= thresh {
                    let frac = (thresh - flows[i - 1]) / (flows[i] - flows[i - 1]).max(1e-6);
                    let pos = (i as f32) - 1.0 + frac;
                    if let Some(prev) = last_cross {
                        periods.push(pos - prev);
                        peaks.push(cyc_peak);
                    }
                    last_cross = Some(pos);
                    cyc_peak = 0.0;
                }
            }
            let span = |xs: &[f32]| -> f32 {
                let lo = xs.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = xs.iter().copied().fold(0.0_f32, f32::max);
                hi - lo
            };
            (span(&periods), span(&peaks))
        };

        let (zero_p, zero_a) = measure_vowel_spread(0.0);
        let (live_p, live_a) = measure_vowel_spread(0.80);
        assert!(
            zero_p < 0.05 && zero_a < 0.15,
            "zero neuromuscular_drift must stay stationary (<0.07% grid quantization): p={zero_p:.4}, a={zero_a:.4}"
        );
        assert!(
            (1.0..=18.0).contains(&live_p) && live_a > 4.0,
            "held-vowel micro-drift should modulate pitch and amplitude gently: p={live_p:.2}, a={live_a:.2}"
        );
    }

    #[test]
    fn effort_coupled_rd_relaxes_calm_speech_and_firms_projection() {
        let dt = 1.0 / 44_100.0_f32;
        let measure_rd = |effort: f32, oq_override: Option<f32>| -> f32 {
            let mut prof = SpeakerProfile::neutral_male();
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.gravel = 0.0;
            prof.habits.subharmonic = 0.0;
            prof.habits.fry_tendency = 0.0;
            prof.habits.neuromuscular_drift = 0.0;
            prof.habits.fatigue_rate = 0.0;
            prof.habits.vocal_effort = effort;
            let mut g = LfGlottis::new();
            g.set_voice_quality(GlottalVoiceQuality {
                oq_override,
                ..GlottalVoiceQuality::default()
            });
            let mut rng = Rng::new(17);
            let ctrl = GlottalControl {
                target_f0_hz: 120.0,
                lung_pressure_pa: 900.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            for _ in 0..200 {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            }
            g.lf_coeffs.cached_rd
        };

        let rd_calm = measure_rd(0.15, None);
        let rd_neutral = measure_rd(0.55, None);
        let rd_projected = measure_rd(0.90, None);
        let rd_override = measure_rd(0.15, Some(0.55));
        assert!(
            rd_calm > rd_neutral + 0.12 && rd_projected < rd_neutral - 0.12,
            "vocal_effort must relax calm Rd and firm projected Rd: calm={rd_calm:.3}, neutral={rd_neutral:.3}, proj={rd_projected:.3}"
        );
        assert!(
            (rd_override - rd_neutral).abs() < 1e-4,
            "explicit OQ override must bypass effort Rd relaxation: override={rd_override:.4}, neutral={rd_neutral:.4}"
        );
    }

    #[test]
    fn conversational_low_register_and_low_pressure_activate_creak_while_modal_stays_clean() {
        let dt = 1.0 / 48_000.0_f32;
        let run_case = |fry: f32, target_f0_hz: f32, lung_pressure_pa: f32| -> (f32, f32, f32, f64) {
            let mut prof = SpeakerProfile::neutral_male();
            prof.habits.base_f0_hz = 120.0;
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.gravel = 0.0;
            prof.habits.subharmonic = 0.0;
            prof.habits.breathiness = 0.0;
            prof.habits.neuromuscular_drift = 0.0;
            prof.habits.fry_tendency = fry;

            let mut g = LfGlottis::new();
            let mut rng = Rng::new(515);
            let ctrl = GlottalControl {
                target_f0_hz,
                lung_pressure_pa,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };

            let (mut even_peaks, mut odd_peaks) = (Vec::new(), Vec::new());
            let (mut cur_peak, mut min_amp, mut min_f0) = (0.0_f32, 1.0_f32, 1.0_f32);
            let (mut last_idx, mut cur_odd, mut started) = (0_u64, false, false);
            let (mut dc_acc, mut dc_count, mut cyc_dc, mut cyc_len) = (0.0_f64, 0_usize, 0.0_f64, 0_usize);

            for idx in 0..24_000_usize {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                let st = g.last_cycle_state();
                assert!(out.excitation.is_finite() && st.flow_derivative.is_finite());
                if idx < 4_800 {
                    last_idx = g.cycle_index;
                    cur_odd = g.creak_odd;
                    continue;
                }
                min_amp = min_amp.min(g.creak_amp_scale);
                min_f0 = min_f0.min(g.creak_f0_scale);
                cur_peak = cur_peak.max(out.volume_velocity_cm3_s);
                cyc_dc += f64::from(st.flow_derivative);
                cyc_len += 1;
                if g.cycle_index != last_idx {
                    last_idx = g.cycle_index;
                    if started {
                        if cur_odd {
                            odd_peaks.push(cur_peak);
                        } else {
                            even_peaks.push(cur_peak);
                        }
                        dc_acc += cyc_dc;
                        dc_count += cyc_len;
                    }
                    started = true;
                    cur_odd = g.creak_odd;
                    cur_peak = 0.0;
                    cyc_dc = 0.0;
                    cyc_len = 0;
                }
            }
            let peak_ratio = if odd_peaks.is_empty() || even_peaks.is_empty() {
                1.0
            } else {
                let even_m = even_peaks.iter().sum::<f32>() / (even_peaks.len() as f32);
                let odd_m = odd_peaks.iter().sum::<f32>() / (odd_peaks.len() as f32);
                even_m.max(odd_m) / even_m.min(odd_m).max(1e-3)
            };
            (min_amp, min_f0, peak_ratio, (dc_acc / (dc_count.max(1) as f64)).abs())
        };

        // 1. Modal baseline (base_f0_hz & 900 Pa) and shallow unstressed dip (0.84 * base_f0)
        // must both leave conversational creak at exact 0.0.
        let (modal_amp, modal_f0, modal_ratio, _) = run_case(0.25, 120.0, 900.0);
        assert!(
            (modal_amp - 1.0).abs() < 1e-6 && (modal_f0 - 1.0).abs() < 1e-6 && modal_ratio < 1.01,
            "modal baseline must stay creak-free: amp={modal_amp:.4}, f0={modal_f0:.4}, ratio={modal_ratio:.4}"
        );
        let (shallow_amp, shallow_f0, shallow_ratio, _) = run_case(0.25, 100.8, 620.0);
        assert!(
            (shallow_amp - 1.0).abs() < 1e-6
                && (shallow_f0 - 1.0).abs() < 1e-6
                && shallow_ratio < 1.01,
            "shallow 0.84*base_f0 dip must stay creak-free: amp={shallow_amp:.4}, f0={shallow_f0:.4}, ratio={shallow_ratio:.4}"
        );

        // 2. Deep low-register dip (< 0.79*base_f0) & relaxed subglottal pressure (< 470 Pa)
        // must engage organic conversational creak on speakers with fry_tendency > 0.14.
        let (dip_amp, dip_f0, dip_ratio, dip_dc) = run_case(0.25, 76.0, 290.0);
        assert!(
            dip_amp < 0.90 && dip_f0 < 0.96 && dip_ratio > 1.10 && dip_dc < 0.02,
            "low-register/low-pressure dip should trigger zero-DC creak doublets: amp={dip_amp:.3}, f0={dip_f0:.3}, ratio={dip_ratio:.3}, dc={dip_dc:.5}"
        );

        // 3. Low-fry speaker profiles (`fry_tendency <= 0.14`) must stay 100% untouched.
        let (guard_amp, guard_f0, guard_ratio, _) = run_case(0.12, 76.0, 290.0);
        assert!(
            (guard_amp - 1.0).abs() < 1e-6 && (guard_f0 - 1.0).abs() < 1e-6 && guard_ratio < 1.01,
            "fry_tendency <= 0.14 must never trigger register creak: amp={guard_amp:.4}, f0={guard_f0:.4}, ratio={guard_ratio:.4}"
        );
    }

    #[test]
    fn low_f0_male_mucosal_return_compensation_preserves_upper_formant_harmonics() {
        let mut prof = SpeakerProfile::neutral_male();
        prof.anatomy.epilarynx_twang = 0.0;
        prof.anatomy.glottal_rest_area_cm2 = 0.012;
        prof.habits.base_f0_hz = 100.0;
        prof.habits.glottal_rd = 0.98;
        prof.habits.vocal_effort = 0.52;
        prof.habits.phonation_tension = 0.0;
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.gravel = 0.0;
        prof.habits.subharmonic = 0.0;
        prof.habits.breathiness = 0.0;
        prof.habits.fry_tendency = 0.0;
        prof.habits.neuromuscular_drift = 0.0;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let f0_male = 100.0_f32;
        let mut g_male = LfGlottis::new();
        let mut rng_m = Rng::new(711);
        let ctrl_male = GlottalControl {
            target_f0_hz: f0_male,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        for _ in 0..4_800 {
            let _ = g_male.step(ctrl_male, &prof.anatomy, &prof.habits, &mut rng_m, dt);
        }

        // Verify F0-compensated Ra scaling tightens smoothly at 100 Hz while staying 1.0 at 196 Hz.
        let comp_ra_scale = g_male.lf_coeffs.cached_ra_scale;
        let expected_comp = (100.0_f32 / 165.0).powf(0.48);
        assert!(
            (comp_ra_scale - expected_comp).abs() < 0.015,
            "100 Hz male should apply ~{expected_comp:.3}x F0 mucosal return compensation, got {comp_ra_scale:.4}"
        );

        let mut g_female = LfGlottis::new();
        let mut rng_f = Rng::new(711);
        let ctrl_female = GlottalControl {
            target_f0_hz: 196.0,
            ..ctrl_male
        };
        for _ in 0..4_800 {
            let _ = g_female.step(ctrl_female, &prof.anatomy, &prof.habits, &mut rng_f, dt);
        }
        assert!(
            (g_female.lf_coeffs.cached_ra_scale - 1.0).abs() < 1e-4,
            "196 Hz female pitch must keep f0_ra_comp == 1.0, got {:.4}",
            g_female.lf_coeffs.cached_ra_scale
        );

        // Compare 2.0-4.0 kHz analytical glottal derivative harmonic energy of the F0-compensated
        // 100 Hz male pulse against an uncompensated (`ra_scale = 1.0`) pulse at identical Rd/skew.
        let mut uncomp_coeffs = LfCycleCoeffs::uninitialized();
        uncomp_coeffs.update_modulated(LfCycleMod {
            rd: g_male.lf_coeffs.cached_rd,
            skew_mod: g_male.lf_coeffs.cached_skew,
            oq_override: None,
            sq_override: None,
            oq_offset: g_male.lf_coeffs.cached_oq_offset,
            sq_offset: g_male.lf_coeffs.cached_sq_offset,
            ra_scale: 1.0,
            glottal_skew_bias: g_male.lf_coeffs.cached_skew_bias,
            mucosal_ripple: g_male.lf_coeffs.cached_mucosal_ripple,
        });

        let n_samples = 4_800_usize; // 10 exact cycles at 100 Hz / 48 kHz
        let mut comp_wave = Vec::with_capacity(n_samples);
        let mut uncomp_wave = Vec::with_capacity(n_samples);
        for idx in 0..n_samples {
            let phi = ((idx % 480) as f32) / 480.0;
            comp_wave.push(g_male.lf_coeffs.eval_derivative(phi));
            uncomp_wave.push(uncomp_coeffs.eval_derivative(phi));
        }
        let upper_energy = |wave: &[f32]| -> f64 {
            let mut sum_sq = 0.0_f64;
            for k in 20_u32..=40_u32 {
                let mag = f64::from(dft_magnitude(wave, (k as f32) * f0_male, sr));
                sum_sq += mag * mag;
            }
            sum_sq.sqrt()
        };
        let comp_hi = upper_energy(&comp_wave);
        let uncomp_hi = upper_energy(&uncomp_wave);
        let lift_db = 20.0 * (comp_hi / uncomp_hi.max(1e-12)).log10();
        assert!(
            lift_db >= 1.4,
            "F0 mucosal return compensation must lift 100 Hz male 2-4 kHz harmonics by >= +1.4 dB, got {lift_db:+.2} dB"
        );
    }

    #[test]
    fn elena_like_female_has_zero_subharmonic_creak_at_84_percent_f0() {
        let mut prof = SpeakerProfile::neutral_female();
        prof.anatomy.glottal_rest_area_cm2 = 0.021;
        prof.habits.base_f0_hz = 196.0;
        prof.habits.fry_tendency = 0.06;
        prof.habits.glottal_rd = 1.03;
        prof.habits.breathiness = 0.082;
        prof.habits.vocal_effort = 0.53;
        prof.habits.phonation_tension = 0.02;
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.gravel = 0.0;
        prof.habits.subharmonic = 0.0;
        prof.habits.neuromuscular_drift = 0.0;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let dipped_f0 = 196.0 * 0.84; // 164.64 Hz — previously triggered severe F0/2 frog buzz!

        for &pressure_pa in &[700.0_f32, 420.0] {
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(303);
            let ctrl = GlottalControl {
                target_f0_hz: dipped_f0,
                lung_pressure_pa: pressure_pa,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let warmup = 4_800_usize;
            let len = 19_200_usize;
            let mut derivs = Vec::with_capacity(len);
            for idx in 0..(warmup + len) {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(
                    (g.creak_amp_scale - 1.0).abs() < 1e-6
                        && (g.creak_f0_scale - 1.0).abs() < 1e-6,
                    "elena-like female (fry=0.06) must never engage conv_creak at {pressure_pa} Pa"
                );
                if idx >= warmup {
                    derivs.push(g.last_flow_derivative());
                }
            }
            let h1 = dft_magnitude(&derivs, dipped_f0, sr).max(1e-6);
            let sub_half = dft_magnitude(&derivs, dipped_f0 * 0.5, sr).max(1e-9);
            let sub_below_h1_db = 20.0 * (h1 / sub_half).log10();
            assert!(
                sub_below_h1_db > 30.0,
                "elena-like vowel at 0.84*base_f0 ({pressure_pa} Pa) must have zero F0/2 frog buzz: H1/sub={sub_below_h1_db:.1} dB"
            );
        }
    }

    #[test]
    fn qcp_wavetable_bank_for_profile_properties_and_guards() {
        // Non-LivingMucosa, syrinx, and ultra-pressed synthetic voices must return None.
        let mut brass = SpeakerProfile::neutral_male();
        brass.anatomy.wall_material = WallMaterial::BrassHorn;
        assert!(GlottalWavetableBank::for_profile(&brass).is_none());

        let syrinx = SpeakerProfile::syrinx_chorus();
        assert!(GlottalWavetableBank::for_profile(&syrinx).is_none());

        let mut ultra_pressed = SpeakerProfile::neutral_male();
        ultra_pressed.habits.glottal_rd = 0.40;
        assert!(GlottalWavetableBank::for_profile(&ultra_pressed).is_none());

        let male = SpeakerProfile::neutral_male();
        let female = SpeakerProfile::neutral_female();
        let male_bank = GlottalWavetableBank::for_profile(&male).expect("male QCP bank");
        let female_bank = GlottalWavetableBank::for_profile(&female).expect("female QCP bank");

        for bank in [&male_bank, &female_bank] {
            for tab in [&bank.soft, &bank.modal, &bank.pressed] {
                assert!(tab.has_derivative && (0.25..=0.50).contains(&tab.blend));

                // Exact zero DC & exact negative peak == -1.0 at GCI bin 77.
                let dc = tab.derivative.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0;
                assert!(dc.abs() < 1e-4, "QCP derivative must be zero-DC, got {dc:.6}");
                let (min_idx, min_val) = tab
                    .derivative
                    .iter()
                    .enumerate()
                    .fold((0_usize, f32::INFINITY), |(bi, bv), (i, &v)| {
                        if v < bv { (i, v) } else { (bi, bv) }
                    });
                assert!(
                    (min_val + 1.0).abs() < 1e-4,
                    "QCP derivative min must equal -1.0, got {min_val:.5}"
                );
                assert!(
                    (76..=78).contains(&min_idx),
                    "QCP GCI trough must align near bin 77, got bin {min_idx}"
                );
                assert!(
                    (tab.derivative[0] - tab.derivative[127]).abs() < 0.05,
                    "cyclic boundary must stay continuous: d[0]={}, d[127]={}",
                    tab.derivative[0],
                    tab.derivative[127]
                );

                // Integrated flow pulse normalized cleanly in [0, 1].
                let u_min = tab.samples.iter().copied().fold(f32::INFINITY, f32::min);
                let u_max = tab.samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert!((-1e-5..=1e-3).contains(&u_min) && (u_max - 1.0).abs() < 1e-3);

                // Stochastic envelope: exact unit mean & physiological post-GCI burst peak.
                let env_mean =
                    tab.stochastic_env.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0;
                assert!(
                    (env_mean - 1.0).abs() < 1e-4,
                    "stochastic_env must have unit mean, got {env_mean:.6}"
                );
                let (pk_idx, pk_val) = tab
                    .stochastic_env
                    .iter()
                    .enumerate()
                    .fold((0_usize, 0.0_f32), |(bi, bv), (i, &v)| {
                        if v > bv { (i, v) } else { (bi, bv) }
                    });
                let dome_min = tab.stochastic_env[25..62]
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    (80..=90).contains(&pk_idx) && pk_val > 1.50 && pk_val > dome_min * 1.90,
                    "stochastic_env must spike post-GCI: pk_idx={pk_idx}, pk={pk_val:.3}, dome={dome_min:.3}"
                );
            }
        }

        let male_pos = male_bank.modal.derivative.iter().copied().fold(0.0_f32, f32::max);
        let female_pos = female_bank.modal.derivative.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            male_pos > female_pos + 0.06
                && (0.42..=0.65).contains(&male_pos)
                && (0.26..=0.45).contains(&female_pos),
            "QCP male/female pos/neg ratio should match human acoustics: male={male_pos:.3}, female={female_pos:.3}"
        );
    }

    #[test]
    fn blend_derivative_for_effort_te_warps_and_cubic_interpolates_smoothly() {
        let male = SpeakerProfile::neutral_male();
        let bank = GlottalWavetableBank::for_profile(&male).expect("male QCP bank");

        // Legacy flow-only bank must return None from `blend_derivative_for_effort`.
        let legacy = GlottalWavetableBank {
            modal: GlottalWavetable {
                samples: [0.5; 128],
                blend: 0.8,
                ..GlottalWavetable::default()
            },
            ..GlottalWavetableBank::default()
        };
        assert!(legacy.blend_derivative_for_effort(0.5, 0.6, 0.6).is_none());

        // Verify te-warping anchors the derivative minimum onto live `te` and peaks stochastic
        // turbulence right after `te` across pressed (0.45), modal (0.60), and breathy (0.78) `te`.
        for &te in &[0.45_f32, 0.60, 0.78] {
            let n_grid = 1_024_usize;
            let mut min_phi = 0.0_f32;
            let mut min_deriv = f32::INFINITY;
            let mut max_stoch_phi = 0.0_f32;
            let mut max_stoch = 0.0_f32;
            let mut vals = Vec::with_capacity(n_grid);

            for i in 0..n_grid {
                let phi = (i as f32) / (n_grid as f32);
                let (d, s, b) = bank
                    .blend_derivative_for_effort(0.5, phi, te)
                    .expect("direct derivative blend");
                assert!(d.is_finite() && (-1.35..=1.35).contains(&d));
                assert!(s.is_finite() && (0.35..=2.20).contains(&s));
                assert!((b - 0.40).abs() < 1e-4);
                vals.push(d);
                if d < min_deriv {
                    min_deriv = d;
                    min_phi = phi;
                }
                if s > max_stoch {
                    max_stoch = s;
                    max_stoch_phi = phi;
                }
            }

            assert!(
                (min_phi - te).abs() < 0.015 && min_deriv < -0.95,
                "te={te}: derivative trough must warp onto te: min_phi={min_phi:.4}, min_deriv={min_deriv:.3}"
            );
            assert!(
                (te..(te + 0.14).min(0.98)).contains(&max_stoch_phi) && max_stoch > 1.50,
                "te={te}: stochastic burst must peak right after te: phi={max_stoch_phi:.4}, peak={max_stoch:.3}"
            );

            // Cubic Catmull-Rom smoothness across bin boundaries (bounded first & second differences).
            let max_step = vals
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0_f32, f32::max);
            let max_curv = vals
                .windows(3)
                .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_step < 0.12 && max_curv < 0.04,
                "te={te}: cubic interpolation must stay smooth: step={max_step:.4}, curv={max_curv:.4}"
            );
        }
    }

    #[test]
    fn direct_qcp_wavetable_and_open_phase_f1_coupling_work_cleanly() {
        let mut prof = SpeakerProfile::neutral_male();
        let bank = GlottalWavetableBank::for_profile(&prof).expect("male QCP bank");
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.neuromuscular_drift = 0.0;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let mut g_base = LfGlottis::new();
        let mut g_ac = LfGlottis::new();
        g_base.set_wavetable_bank(bank);
        g_ac.set_wavetable_bank(bank);
        let mut rng_a = Rng::new(808);
        let mut rng_b = Rng::new(808);

        let mut deriv_sum = 0.0_f64;
        let mut open_diff_max = 0.0_f32;
        for idx in 0..9_600_usize {
            let ac_f1 = 280.0 * (TAU * 600.0 * (idx as f32) * dt).sin();
            let base_ctrl = GlottalControl {
                target_f0_hz: 120.0,
                lung_pressure_pa: 950.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let ac_ctrl = GlottalControl {
                supraglottal_pressure_pa: ac_f1,
                ..base_ctrl
            };
            let oa = g_base.step(base_ctrl, &prof.anatomy, &prof.habits, &mut rng_a, dt);
            let ob = g_ac.step(ac_ctrl, &prof.anatomy, &prof.habits, &mut rng_b, dt);
            assert!(oa.excitation.is_finite() && ob.excitation.is_finite());
            if idx >= 2_400 {
                let da = g_base.last_flow_derivative();
                let db = g_ac.last_flow_derivative();
                deriv_sum += f64::from(da);
                if g_base.last_cycle_state().open_phase_norm > 0.4 {
                    open_diff_max = open_diff_max.max((da - db).abs());
                }
            }
        }
        let dc_mean = (deriv_sum / 7_200.0).abs();
        assert!(
            dc_mean < 0.03,
            "direct QCP wavetable LfGlottis must stay zero-DC: mean={dc_mean:.5}"
        );
        assert!(
            open_diff_max > 0.015,
            "open-phase 600 Hz AC F1 pressure should imprint onto glottal derivative: diff={open_diff_max:.4}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn glottal_manifold_for_profile_generates_16_distinct_zero_dc_cycles_and_markov_walks() {
        // Guards: non-LivingMucosa, syrinx, and ultra-pressed voices must return None.
        let mut brass = SpeakerProfile::neutral_male();
        brass.anatomy.wall_material = WallMaterial::BrassHorn;
        assert!(GlottalManifold::for_profile(&brass).is_none());
        assert!(GlottalManifold::for_profile(&SpeakerProfile::syrinx_chorus()).is_none());
        let mut pressed = SpeakerProfile::neutral_male();
        pressed.habits.glottal_rd = 0.40;
        assert!(GlottalManifold::for_profile(&pressed).is_none());

        // `from_cycles` validation, sanitization, and 32-cycle cap.
        assert!(GlottalManifold::from_cycles(&[], &[], 0.4).is_none());
        assert!(GlottalManifold::from_cycles(&[[0.0; 128]], &[], 0.4).is_none());
        assert!(GlottalManifold::from_cycles(&[[1.0; 128]], &[], 0.0).is_none());

        let raw_many: Vec<[f32; 128]> = (0..40_usize)
            .map(|k| {
                std::array::from_fn(|bin| {
                    let phi = (bin as f32) / 128.0;
                    2.5 + (TAU * phi + (k as f32) * 0.05).sin()
                })
            })
            .collect();
        let capped = GlottalManifold::from_cycles(&raw_many, &[], 0.5).expect("capped manifold");
        assert_eq!(capped.cycles.len(), 32);
        assert_eq!(capped.stochastic_envs.len(), 32);
        for (cyc, env) in capped.cycles.iter().zip(&capped.stochastic_envs) {
            let dc = cyc.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0;
            let min_v = cyc.iter().copied().fold(f32::INFINITY, f32::min);
            let env_m = env.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0;
            assert!(dc.abs() < 1e-4 && (min_v + 1.0).abs() < 1e-4 && (env_m - 1.0).abs() < 1e-4);
        }

        // `for_profile`: 16 pairwise-distinct zero-DC min==-1.0 GCI-at-77 cycles.
        let male = SpeakerProfile::neutral_male();
        let female = SpeakerProfile::neutral_female();
        for prof in [&male, &female] {
            let manifold = GlottalManifold::for_profile(prof).expect("profile manifold");
            assert_eq!(manifold.cycles.len(), 16);
            assert_eq!(manifold.stochastic_envs.len(), 16);
            for (cyc, env) in manifold.cycles.iter().zip(&manifold.stochastic_envs) {
                let dc = cyc.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0;
                assert!(dc.abs() < 1e-4, "manifold cycle must be zero-DC: {dc:.6}");
                let (min_idx, min_val) = cyc
                    .iter()
                    .enumerate()
                    .fold((0_usize, f32::INFINITY), |(bi, bv), (i, &v)| {
                        if v < bv { (i, v) } else { (bi, bv) }
                    });
                assert!(
                    (min_val + 1.0).abs() < 1e-4 && (76..=78).contains(&min_idx),
                    "manifold GCI trough must be -1.0 near bin 77: idx={min_idx}, val={min_val:.4}"
                );
                let env_mean = env.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0;
                assert!(
                    (env_mean - 1.0).abs() < 1e-4,
                    "manifold stochastic_env must have unit mean: {env_mean:.6}"
                );
            }
            for (i, cyc_a) in manifold.cycles.iter().enumerate() {
                for (j, cyc_b) in manifold.cycles.iter().enumerate().skip(i + 1) {
                    let l2: f32 = cyc_a
                        .iter()
                        .zip(cyc_b.iter())
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum::<f32>()
                        .sqrt();
                    assert!(
                        l2 > 1e-3,
                        "manifold cycles {i} and {j} must be organically distinct: l2={l2:.6}"
                    );
                }
            }
        }

        // Markov-chain local neighbor walk (-2..=+2 mod 16) + zero-DC click-free playback.
        let mut prof = male;
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.neuromuscular_drift = 0.0;
        let manifold = GlottalManifold::for_profile(&prof).expect("male manifold");
        let mut g = LfGlottis::new();
        g.set_wavetable_manifold(&manifold);
        let mut rng = Rng::new(909);
        let dt = 1.0 / 48_000.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mut visited = [false; 16];
        let mut last_cyc = g.cycle_index;
        let mut prev_idx = g.manifold_index();
        visited[prev_idx] = true;
        let mut deriv_sum = 0.0_f64;
        let mut steady_count = 0_usize;
        for sample_idx in 0..19_200_usize {
            let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            let deriv = g.last_flow_derivative();
            assert!(out.excitation.is_finite() && deriv.is_finite());
            if sample_idx >= 4_800 {
                deriv_sum += f64::from(deriv);
                steady_count += 1;
            }
            if g.cycle_index != last_cyc {
                last_cyc = g.cycle_index;
                let cur_idx = g.manifold_index();
                let diff = cur_idx.abs_diff(prev_idx);
                let circ_dist = diff.min(16 - diff);
                assert!(
                    circ_dist <= 2,
                    "Markov walk step must stay within ±2 neighbors: prev={prev_idx}, cur={cur_idx}"
                );
                visited[cur_idx] = true;
                prev_idx = cur_idx;
            }
        }
        let distinct_visited = visited.iter().filter(|&&v| v).count();
        assert!(
            distinct_visited >= 5,
            "Markov walk should traverse multiple manifold cycles over 40 periods, visited {distinct_visited}"
        );
        let dc_mean = (deriv_sum / (steady_count.max(1) as f64)).abs();
        assert!(
            dc_mean < 0.03,
            "manifold LfGlottis flow_derivative must stay zero-DC: mean={dc_mean:.5}"
        );
    }

    #[test]
    fn lf_glottis_subglottal_bidirectional_impedance_modulates_open_phase_only() {
        let mut prof = SpeakerProfile::neutral_male();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.neuromuscular_drift = 0.0;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 900.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let mean_flow = |sub_pa: f32| -> f64 {
            let mut g = LfGlottis::new();
            g.set_subglottal_bwd_pa(sub_pa);
            let mut rng = Rng::new(71);
            let mut sum = 0.0_f64;
            for idx in 0..9_600_usize {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite());
                if idx >= 2_400 {
                    sum += f64::from(out.volume_velocity_cm3_s);
                }
            }
            sum / 7_200.0
        };

        let f_neg = mean_flow(-350.0);
        let f_zero = mean_flow(0.0);
        let f_pos = mean_flow(350.0);
        assert!(
            f_pos > f_zero * 1.07 && f_neg < f_zero * 0.93,
            "subglottal_bwd_pa must bidirectionally shift transglottal flow: neg={f_neg:.1}, zero={f_zero:.1}, pos={f_pos:.1}"
        );

        // AC subglottal wave imprints during open phase while staying strictly passive at P_lung = 0.
        let mut g_base = LfGlottis::new();
        let mut g_sub_ac = LfGlottis::new();
        let mut rng_a = Rng::new(72);
        let mut rng_b = Rng::new(72);
        let mut max_open_diff = 0.0_f32;
        for idx in 0..7_200_usize {
            let sub_wave = 320.0 * (TAU * 580.0 * (idx as f32) * dt).sin();
            g_sub_ac.set_subglottal_bwd_pa(sub_wave);
            let _ = g_base.step(ctrl, &prof.anatomy, &prof.habits, &mut rng_a, dt);
            let _ = g_sub_ac.step(ctrl, &prof.anatomy, &prof.habits, &mut rng_b, dt);
            if idx >= 2_400 && g_base.last_cycle_state().open_phase_norm > 0.45 {
                max_open_diff = max_open_diff
                    .max((g_base.last_flow_derivative() - g_sub_ac.last_flow_derivative()).abs());
            }
        }
        assert!(
            max_open_diff > 0.02,
            "AC subglottal wave should couple during open phase: diff={max_open_diff:.4}"
        );

        let mut g_silent = LfGlottis::new();
        g_silent.set_subglottal_bwd_pa(600.0);
        let mut rng_s = Rng::new(73);
        let silent = GlottalControl {
            lung_pressure_pa: 0.0,
            voicing: 0.0,
            ..ctrl
        };
        for _ in 0..200 {
            let out = g_silent.step(silent, &prof.anatomy, &prof.habits, &mut rng_s, dt);
            assert!(out.volume_velocity_cm3_s.abs() < 1e-6);
        }
    }

    #[test]
    fn arytenoid_adduction_peel_off_and_glottal_stop_constriction() {
        let mut prof = SpeakerProfile::neutral_male();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.gravel = 0.0;
        prof.habits.subharmonic = 0.0;
        prof.habits.fry_tendency = 0.0;
        prof.habits.neuromuscular_drift = 0.0;
        prof.habits.voicing_onset_softness = 0.85;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let mut g = LfGlottis::new();
        let mut rng = Rng::new(141);
        let silent = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 900.0,
            voicing: 0.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let voiced = GlottalControl {
            voicing: 1.0,
            ..silent
        };

        for _ in 0..480 {
            let _ = g.step(silent, &prof.anatomy, &prof.habits, &mut rng, dt);
        }
        assert!(g.arytenoid_adduction() < 0.01 && g.peel_cycles_remaining() == 0);

        // Crossing abducted (< 0.12) -> voiced (> 0.45) triggers 2 wet mucosal peel-off cycles.
        let mut rd_cyc1 = 0.0_f32;
        let mut rd_cyc2 = 0.0_f32;
        let mut rd_steady = 0.0_f32;
        let mut adduction_at_14ms = 0.0_f32;
        let mut triggered_peel = false;
        for sample_idx in 0..4_800_usize {
            let _ = g.step(voiced, &prof.anatomy, &prof.habits, &mut rng, dt);
            if sample_idx == 2 {
                triggered_peel = g.peel_cycles_remaining() == 2;
                rd_cyc1 = g.lf_coeffs.cached_rd;
            } else if g.peel_cycles_remaining() == 1 {
                rd_cyc2 = g.lf_coeffs.cached_rd;
            }
            if sample_idx == 672 {
                adduction_at_14ms = g.arytenoid_adduction();
            }
            if sample_idx == 4_799 {
                rd_steady = g.lf_coeffs.cached_rd;
            }
        }
        assert!(triggered_peel, "expected 2 wet peel-off onset cycles on voicing start");
        assert!(
            (0.55..=0.72).contains(&adduction_at_14ms),
            "arytenoid adduction at 14 ms should approach 1 - 1/e (~0.632), got {adduction_at_14ms:.3}"
        );
        assert!(
            rd_cyc1 > rd_cyc2 + 0.04 && rd_cyc2 > rd_steady + 0.02,
            "peel-off cycles must soften Rd progressively (cyc1 > cyc2 > steady): c1={rd_cyc1:.4}, c2={rd_cyc2:.4}, steady={rd_steady:.4}"
        );

        // Abduction (~22 ms) decays slower than adduction (~14 ms).
        for _ in 0..672 {
            let _ = g.step(silent, &prof.anatomy, &prof.habits, &mut rng, dt);
        }
        let abduc_rem_14ms = g.arytenoid_adduction();
        assert!(
            abduc_rem_14ms > 0.45,
            "22 ms arytenoid abduction should retain > 45% after 14 ms, got {abduc_rem_14ms:.3}"
        );

        // Glottal-stop `[ʔ]` constriction (`glottalization = 0.90 > 0.65`).
        let mut g_stop = LfGlottis::new();
        g_stop.set_voice_quality(GlottalVoiceQuality {
            glottalization: 0.90,
            ..GlottalVoiceQuality::default()
        });
        let mut rng_stop = Rng::new(142);
        let mut even_amps = Vec::new();
        let mut odd_amps = Vec::new();
        let mut even_rds = Vec::new();
        let mut last_cyc = 0_u64;
        for _ in 0..24_000_usize {
            let out = g_stop.step(voiced, &prof.anatomy, &prof.habits, &mut rng_stop, dt);
            assert!(out.excitation.is_finite());
            if g_stop.cycle_index != last_cyc {
                last_cyc = g_stop.cycle_index;
                if last_cyc.is_multiple_of(2) {
                    even_amps.push(g_stop.cycle_amp_mod);
                    even_rds.push(g_stop.cycle_rd_mod);
                } else {
                    odd_amps.push(g_stop.cycle_amp_mod);
                }
            }
        }
        let mean = |xs: &[f32]| xs.iter().sum::<f32>() / (xs.len().max(1) as f32);
        let even_a = mean(&even_amps);
        let odd_a = mean(&odd_amps);
        let even_rd = mean(&even_rds);
        assert!(
            even_a > 1.05 && odd_a < 0.62 && even_a - odd_a > 0.45 && even_rd < -0.22,
            "glottal-stop [ʔ] (glot=0.90) must tighten closure spike and suppress odd sub-pulse: even_a={even_a:.3}, odd_a={odd_a:.3}, even_rd={even_rd:.3}"
        );
    }

    #[test]
    fn tri_source_syrinx_produces_three_part_harmonic_chord() {
        let mut prof = SpeakerProfile::syrinx_chorus();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.vibrato_depth = 0.0;
        prof.habits.tremor_amount = 0.0;
        prof.habits.breathiness = 0.0;
        prof.habits.gravel = 0.0;
        prof.habits.subharmonic = 0.0;
        prof.habits.neuromuscular_drift = 0.0;
        prof.anatomy.syrinx_ratio = 1.5; // Perfect fifth

        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;
        let f0 = 160.0_f32;
        let mut glottis = LfGlottis::new();
        glottis.set_syrinx_second_ratio(1.25); // Major third -> 3-part major triad!
        assert!((glottis.syrinx_second_ratio() - 1.25).abs() < 1e-6);

        let mut rng = Rng::new(311);
        let warmup = 2_205_usize;
        let len = 22_050_usize;
        let mut flows = Vec::with_capacity(len);
        let mut derivs = Vec::with_capacity(len);
        let ctrl = GlottalControl {
            target_f0_hz: f0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        for idx in 0..(warmup + len) {
            let out = glottis.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            assert!(out.excitation.is_finite() && glottis.last_flow_derivative().is_finite());
            if idx >= warmup {
                flows.push(out.volume_velocity_cm3_s);
                derivs.push(glottis.last_flow_derivative());
            }
        }

        let mag_root = dft_magnitude(&flows, f0, sr);
        let mag_third = dft_magnitude(&flows, f0 * 1.25, sr);
        let mag_fifth = dft_magnitude(&flows, f0 * 1.5, sr);
        let mag_off = dft_magnitude(&flows, f0 * 1.13, sr).max(1e-5);
        assert!(
            mag_root > mag_off * 10.0
                && mag_third > mag_off * 8.0
                && mag_fifth > mag_off * 8.0,
            "tri-source syrinx must radiate 3-part chord peaks (root/3rd/5th): root={mag_root:.2}, third={mag_third:.2}, fifth={mag_fifth:.2}, off={mag_off:.2}"
        );

        let d_third = dft_magnitude(&derivs, f0 * 1.25, sr);
        let d_fifth = dft_magnitude(&derivs, f0 * 1.5, sr);
        let d_off = dft_magnitude(&derivs, f0 * 1.13, sr).max(1e-5);
        assert!(
            d_third > d_off * 6.0 && d_fifth > d_off * 6.0,
            "tri-source syrinx flow_derivative must carry all 3 chord tones: third={d_third:.4}, fifth={d_fifth:.4}, off={d_off:.4}"
        );
    }

    #[test]
    fn kargyraa_ventricular_subharmonics_produce_crisp_f0_half_power_and_zero_dc() {
        let mut prof = SpeakerProfile::neutral_male();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.gravel = 0.0;
        prof.habits.subharmonic = 0.0;
        prof.habits.breathiness = 0.0;
        prof.habits.fry_tendency = 0.0;
        prof.habits.neuromuscular_drift = 0.0;

        let sr = 48_000.0_f32;
        let dt = 1.0 / sr;
        let f0 = 120.0_f32;
        let ctrl = GlottalControl {
            target_f0_hz: f0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };

        let capture = |depth: f32| -> (Vec<f32>, Vec<f32>) {
            let mut g = LfGlottis::new();
            g.set_kargyraa_depth(depth);
            assert!((g.kargyraa_depth() - depth).abs() < 1e-6);
            let mut rng = Rng::new(505);
            let warmup = 4_800_usize;
            let len = 24_000_usize;
            let mut flows = Vec::with_capacity(len);
            let mut derivs = Vec::with_capacity(len);
            for idx in 0..(warmup + len) {
                let out = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                assert!(out.excitation.is_finite() && g.last_flow_derivative().is_finite());
                if idx >= warmup {
                    flows.push(out.volume_velocity_cm3_s);
                    derivs.push(g.last_flow_derivative());
                }
            }
            (flows, derivs)
        };

        let (_, clean_derivs) = capture(0.0);
        let (karg_flows, karg_derivs) = capture(0.95);

        let clean_half = dft_magnitude(&clean_derivs, f0 * 0.5, sr).max(1e-6);
        let karg_half = dft_magnitude(&karg_derivs, f0 * 0.5, sr);
        let karg_f0 = dft_magnitude(&karg_derivs, f0, sr).max(1e-6);
        let karg_odd_sub = dft_magnitude(&karg_derivs, f0 * 1.5, sr);
        let karg_off = dft_magnitude(&karg_derivs, f0 * 0.73, sr).max(1e-6);
        let lift_db = 20.0 * (karg_half / clean_half).log10();
        assert!(
            lift_db > 20.0 && karg_half > karg_off * 12.0 && karg_half > karg_f0 * 0.35,
            "Kargyraa must generate powerful F0/2 subharmonic energy: lift={lift_db:+.1} dB, half={karg_half:.4}, f0={karg_f0:.4}, off={karg_off:.4}"
        );
        assert!(
            karg_odd_sub > karg_off * 8.0,
            "Kargyraa must generate crisp 1.5*F0 odd subharmonics: 1.5*f0={karg_odd_sub:.4}, off={karg_off:.4}"
        );

        let flow_half = dft_magnitude(&karg_flows, f0 * 0.5, sr);
        let flow_off = dft_magnitude(&karg_flows, f0 * 0.73, sr).max(1e-5);
        assert!(
            flow_half > flow_off * 10.0,
            "Kargyraa alternating ventricular occlusion must imprint F0/2 onto glottal flow: half={flow_half:.2}, off={flow_off:.2}"
        );

        let dc_mean = (karg_derivs.iter().map(|&v| f64::from(v)).sum::<f64>()
            / (karg_derivs.len() as f64))
            .abs();
        assert!(
            dc_mean < 0.03,
            "Kargyraa flow_derivative must remain zero-DC: mean={dc_mean:.5}"
        );
    }

    #[test]
    fn hnm_source_achieves_human_crest_factor_calibrated_rms_and_sr_invariance() {
        for &(sr_hz, f0_hz, is_female) in &[
            (44_100.0_f64, 120.0_f32, false),
            (48_000.0_f64, 120.0_f32, false),
            (96_000.0_f64, 120.0_f32, false),
            (48_000.0_f64, 200.0_f32, true),
            (96_000.0_f64, 200.0_f32, true),
        ] {
            let mut prof = if is_female {
                SpeakerProfile::neutral_female()
            } else {
                SpeakerProfile::neutral_male()
            };
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.neuromuscular_drift = 0.0;

            let dt = (1.0 / sr_hz) as f32;
            let ctrl = GlottalControl {
                target_f0_hz: f0_hz,
                lung_pressure_pa: 950.0,
                voicing: 1.0,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: 0.0,
            };
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(4_800);
            let warmup = (sr_hz * 0.08) as usize;
            let count = (sr_hz * 0.40) as usize;
            let mut sum = 0.0_f64;
            let mut sq = 0.0_f64;
            let mut peak = 0.0_f32;
            for idx in 0..(warmup + count) {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                let d = g.last_flow_derivative();
                assert!(d.is_finite() && d.abs() <= 2.5 + 1e-5);
                if idx >= warmup {
                    sum += f64::from(d);
                    sq += f64::from(d) * f64::from(d);
                    peak = peak.max(d.abs());
                }
            }
            let dc = (sum / (count as f64)).abs();
            let rms = (sq / (count as f64)).sqrt() as f32;
            let crest = peak / rms.max(1e-6);
            assert!(
                dc < 5e-3,
                "HNM flow_derivative must be zero-DC (sr={sr_hz}, female={is_female}): dc={dc:.5}"
            );
            assert!(
                (0.16..=0.28).contains(&rms),
                "HNM RMS must stay calibrated near 0.18..0.24 (sr={sr_hz}, female={is_female}): rms={rms:.4}"
            );
            assert!(
                (1.9..=3.2).contains(&crest),
                "HNM Golden-Angle dispersion must yield natural human crest factor 2.2..2.9 (sr={sr_hz}, female={is_female}): crest={crest:.3}"
            );
        }
    }

    #[test]
    fn hnm_four_band_periodicity_matches_human_male_vs_female_and_dynamic_air_rise() {
        let sr = 48_000.0_f64;
        let dt = (1.0 / sr) as f32;

        let measure_bands = |mut prof: SpeakerProfile,
                             f0_hz: f32,
                             voicing: f32,
                             lung_pressure_pa: f32,
                             phrase_end_factor: f32|
         -> ([f64; 4], [f32; 4]) {
            prof.habits.jitter_amount = 0.0;
            prof.habits.shimmer_amount = 0.0;
            prof.habits.neuromuscular_drift = 0.0;
            prof.habits.fry_tendency = 0.0;
            let lag_t0 = (sr / f64::from(f0_hz)).round() as usize;
            let mut g = LfGlottis::new();
            let mut rng = Rng::new(7_001);
            let ctrl = GlottalControl {
                target_f0_hz: f0_hz,
                lung_pressure_pa,
                voicing,
                phrase_end_factor,
                supraglottal_pressure_pa: 0.0,
            };
            let warmup = 4_800_usize;
            let count = 24_000_usize;
            let mut derivs = Vec::with_capacity(count);
            for idx in 0..(warmup + count) {
                let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
                if idx >= warmup {
                    derivs.push(g.last_flow_derivative());
                }
            }
            let (p0, _) = bandpass_lag_autocorr_4pole(&derivs, 550.0, 2.0, sr, lag_t0);
            let (p1, _) = bandpass_lag_autocorr_4pole(&derivs, 1_650.0, 2.5, sr, lag_t0);
            let (p2, _) = bandpass_lag_autocorr_4pole(&derivs, 3_300.0, 2.5, sr, lag_t0);
            let (p3, _) = bandpass_lag_autocorr_4pole(&derivs, 5_500.0, 3.0, sr, lag_t0);
            ([p0, p1, p2, p3], g.hnm.smoothed_ap)
        };

        let (male_corr, male_ap) =
            measure_bands(SpeakerProfile::neutral_male(), 120.0, 1.0, 950.0, 0.0);
        let (female_corr, female_ap) =
            measure_bands(SpeakerProfile::neutral_female(), 200.0, 1.0, 950.0, 0.0);
        let (soft_corr, soft_ap) =
            measure_bands(SpeakerProfile::neutral_female(), 200.0, 0.30, 500.0, 0.65);

        // Verify male vs female base ap[0..4] sit in human physiological ranges.
        assert!(
            (0.20..=0.30).contains(&male_ap[0])
                && (0.40..=0.56).contains(&male_ap[1])
                && (0.56..=0.72).contains(&male_ap[2])
                && (0.72..=0.86).contains(&male_ap[3]),
            "male 4-band ap out of human range: {male_ap:?}"
        );
        assert!(
            (0.13..=0.23).contains(&female_ap[0])
                && (0.28..=0.44).contains(&female_ap[1])
                && (0.46..=0.62).contains(&female_ap[2])
                && (0.64..=0.78).contains(&female_ap[3]),
            "female 4-band ap out of human range: {female_ap:?}"
        );
        // Periodicity must decrease monotonically across the 4 frequency bands.
        assert!(
            male_corr[0] > 0.85
                && male_corr[0] > male_corr[1]
                && male_corr[1] > male_corr[2]
                && male_corr[2] > male_corr[3]
                && male_corr[3] < 0.25,
            "male 4-band periodicity must decline smoothly across bands: {male_corr:?}"
        );
        assert!(
            female_corr[0] > 0.90
                && female_corr[0] > female_corr[1]
                && female_corr[1] > female_corr[2]
                && female_corr[2] > female_corr[3]
                && female_corr[3] < 0.28,
            "female 4-band periodicity must decline smoothly across bands: {female_corr:?}"
        );
        // Female voice should have cleaner mid-band periodicity than huskier lower-F0 male.
        assert!(
            female_corr[1] > male_corr[1] + 0.04,
            "female 1.65 kHz periodicity should exceed huskier male: female={:.3}, male={:.3}",
            female_corr[1],
            male_corr[1]
        );
        // Dynamic breathy onset / low pressure / phrase end must raise aperiodicity cleanly.
        assert!(
            soft_ap[0] > female_ap[0] + 0.15
                && soft_ap[1] > female_ap[1] + 0.20
                && soft_corr[1] < female_corr[1] - 0.15,
            "low voicing/pressure/phrase-end must raise aperiodicity into soft air: base_ap={female_ap:?}, soft_ap={soft_ap:?}, base_corr={female_corr:?}, soft_corr={soft_corr:?}"
        );
    }

    #[test]
    fn hnm_micro_wander_stays_pitch_solid_with_zero_aliasing() {
        let sr = 44_100.0_f32;
        let dt = 1.0 / sr;
        let mut prof = SpeakerProfile::neutral_female();
        prof.habits.jitter_amount = 0.0;
        prof.habits.shimmer_amount = 0.0;
        prof.habits.neuromuscular_drift = 0.0;
        prof.habits.breathiness = 0.02;

        let f0 = 350.0_f32;
        let mut g = LfGlottis::new();
        let mut rng = Rng::new(8_888);
        let ctrl = GlottalControl {
            target_f0_hz: f0,
            lung_pressure_pa: 950.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
            supraglottal_pressure_pa: 0.0,
        };
        let warmup = 4_410_usize;
        let count = 44_100_usize; // Full 1.0 s verifying zero chorus detuning over time.
        let mut derivs = Vec::with_capacity(count);
        for idx in 0..(warmup + count) {
            let _ = g.step(ctrl, &prof.anatomy, &prof.habits, &mut rng, dt);
            if idx >= warmup {
                derivs.push(g.last_flow_derivative());
            }
        }
        // Harmonic h = 10 (3500 Hz) must stay razor-locked onto 3500 Hz vs ±15 Hz sidebands.
        let on_h10 = dft_magnitude(&derivs, f0 * 10.0, sr);
        let side_lo = dft_magnitude(&derivs, f0 * 10.0 - 15.0, sr).max(1e-6);
        let side_hi = dft_magnitude(&derivs, f0 * 10.0 + 15.0, sr).max(1e-6);
        assert!(
            on_h10 > side_lo * 15.0 && on_h10 > side_hi * 15.0,
            "HNM 0.00018 micro-wander must remain 100% pitch-solid without chorus smearing: on={on_h10:.5}, lo={side_lo:.5}, hi={side_hi:.5}"
        );

        // Zero harmonic aliasing near Nyquist (44.1 kHz -> 0.41*sr = 18_081 Hz, 52*350 = 18_200 Hz).
        assert!(
            (g.hnm.n_harm as f32) * f0 < 0.41 * sr,
            "active HNM harmonics must stay strictly below 0.41 * sr: n_harm={}, top_hz={:.1}",
            g.hnm.n_harm,
            (g.hnm.n_harm as f32) * f0
        );
    }
}
