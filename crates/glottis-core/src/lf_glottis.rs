//! Fant's (1995/1997) `Rd`-parameterized Liljencrants–Fant (LF) glottal source model.

use std::f32::consts::{PI, TAU};

use crate::glottis::{GlottalControl, GlottalOutput};
use crate::profile::{Anatomy, SpeakingHabits};
use crate::rng::{PinkNoise, Rng};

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
    /// Cached `Rd` parameter used to build these coefficients.
    cached_rd: f32,
    /// Cached per-cycle `Rk` skew offset used to build these coefficients.
    cached_skew: f32,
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
            cached_rd: -1.0,
            cached_skew: 0.0,
        }
    }

    /// Recomputes exact analytical LF parameters whenever `rd` or `skew_mod` changes.
    fn update(&mut self, rd: f32, skew_mod: f32) {
        let rd_clamped = rd.clamp(0.3, 2.7);
        let skew_clamped = skew_mod.clamp(-0.14, 0.14);
        if (self.cached_rd - rd_clamped).abs() < 1e-4
            && (self.cached_skew - skew_clamped).abs() < 1e-4
        {
            return;
        }

        let (tp, te, ra) = lf_timing_params(rd_clamped, skew_clamped);
        let tb = (1.0 - te).max(0.06);
        let ta = ra.min(tb * 0.46).max(0.004);

        // Solve `rho * x + exp(-x) - 1 = 0` for `x = epsilon * tb` via convex Newton iteration.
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

        // Solve exact LF area balance `G(alpha) = u_ret` for `alpha`.
        // `G(alpha)` is strictly monotonically decreasing on `G >= 0`.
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
        let alpha = f64::midpoint(lo, hi);

        // Compute exact peak flow `U_g(t_p)` so we normalize `U_g` to `[0.0, 1.0]`.
        // At `phi = t_p`, `sin(omega_g * t_p) = 0`, `cos(omega_g * t_p) = -1`.
        let peak_u = (omega_g * ((alpha * (peak_t - close_t)).exp() + (-alpha * close_t).exp()))
            / (neg_sin_te * (alpha * alpha + omega_g * omega_g));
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
        self.cached_rd = rd_clamped;
        self.cached_skew = skew_clamped;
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
            num / (self.neg_sin_te * (a * a + w * w))
        } else {
            let dt = phase - self.te;
            let e_cur = (-self.epsilon * dt).exp();
            let term = (e_cur - self.exp_neg_eps_tb) / self.epsilon
                - (1.0 - phase) * self.exp_neg_eps_tb;
            term * self.inv_one_minus_exp_tb
        };
        (u * self.inv_peak).clamp(0.0, 1.0)
    }
}

/// Optional single-cycle inverse-filtered glottal flow wavetable blended with the LF pulse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlottalWavetable {
    /// Normalized single-cycle glottal pulse samples in `[0.0, 1.0]`.
    pub samples: [f32; 128],
    /// Crossfade blend factor (`0.0` = pure parametric LF, `1.0` = pure wavetable).
    pub blend: f32,
}

impl Default for GlottalWavetable {
    fn default() -> Self {
        Self {
            samples: [0.0; 128],
            blend: 0.0,
        }
    }
}

/// Parametric LF glottal pulse generator with exact phase accumulation and biological modulation.
#[derive(Debug, Clone)]
pub struct LfGlottis {
    /// Instantaneous glottal cycle phase in `[0.0, 1.0)`.
    phase: f32,
    /// Low-frequency sub-harmonic phase for phrase-final vocal fry.
    fry_phase: f32,
    /// Smoothed voicing gain (`0.0` = abducted/unvoiced, `1.0` = modal voicing).
    smooth_voicing: f32,
    /// Pink ($1/f$) noise filter for biological fundamental-frequency jitter.
    jitter_noise: PinkNoise,
    /// Pink ($1/f$) noise filter for biological amplitude shimmer.
    shimmer_noise: PinkNoise,
    /// Pink ($1/f$) noise filter for low-frequency cycle-level gravel perturbation.
    gravel_noise: PinkNoise,
    /// One-pole low-pass filter smoothing glottal aspiration (warm breath, no ultrasonic static).
    asp_lpf: f32,
    /// One-pole low-pass filter (~1.4 kHz) for false-fold ventricular rasp noise.
    rumble_lpf: f32,
    /// One-pole high-pass state (~320 Hz) removing sub-bass mud from false-fold rasp noise.
    rumble_hpf: f32,
    /// Cached exact analytical LF cycle coefficients (recomputed on `Rd`/skew change).
    lf_coeffs: LfCycleCoeffs,
    /// Completed glottal cycle counter driving sub-harmonic diplophonia.
    cycle_index: u64,
    /// Per-cycle amplitude multiplier from diplophonia and chaotic gravel.
    cycle_amp_mod: f32,
    /// Per-cycle additive `Rd` offset from diplophonia and chaotic gravel.
    cycle_rd_mod: f32,
    /// Per-cycle `F0` multiplier from diplophonia and chaotic gravel.
    cycle_f0_mod: f32,
    /// Per-cycle closing-skew offset modulating glottal closure sharpness.
    cycle_skew_mod: f32,
    /// Deterministic logistic-map chaos state (`r = 3.82`) updated once per glottal cycle.
    chaos_state: f32,
    /// Optional real inverse-filtered glottal pulse wavetable blended with the LF pulse.
    /// Boxed to keep `LfGlottis` compact when no wavetable is attached.
    wavetable: Option<Box<GlottalWavetable>>,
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
            fry_phase: 0.0,
            smooth_voicing: 0.0,
            jitter_noise: PinkNoise::new(),
            shimmer_noise: PinkNoise::new(),
            gravel_noise: PinkNoise::new(),
            asp_lpf: 0.0,
            rumble_lpf: 0.0,
            rumble_hpf: 0.0,
            lf_coeffs: LfCycleCoeffs::uninitialized(),
            cycle_index: 0,
            cycle_amp_mod: 1.0,
            cycle_rd_mod: 0.0,
            cycle_f0_mod: 1.0,
            cycle_skew_mod: 0.0,
            chaos_state: 0.37,
            wavetable: None,
        }
    }

    /// Sets the optional inverse-filtered glottal pulse wavetable (clamping `blend` to `[0.0, 1.0]`).
    pub fn set_wavetable(&mut self, mut table: GlottalWavetable) {
        if table.blend <= 0.0 || !table.blend.is_finite() {
            self.wavetable = None;
            return;
        }
        table.blend = table.blend.clamp(0.0, 1.0);
        self.wavetable = Some(Box::new(table));
    }

    /// Updates cycle-level diplophonia (`F0/2`, `F0/3`) and chaotic gravel modulation on phase wrap.
    fn update_cycle_modulation(&mut self, habits: &SpeakingHabits, rng: &mut Rng) {
        self.cycle_index = self.cycle_index.wrapping_add(1);
        let gravel = habits.gravel.clamp(0.0, 1.0);
        let sub = habits.subharmonic.clamp(0.0, 1.0);

        if gravel <= 1e-6 && sub <= 1e-6 {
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

        // Keep pitch wobble subtle (avoids robotic FM warble) while giving authentic pulse
        // amplitude and glottal closure-sharpness (`Rd`) irregularity for gritty voices.
        self.cycle_amp_mod =
            (1.0 + sub * 0.14 * sub_signal + gravel * 0.13 * rough).clamp(0.76, 1.24);
        self.cycle_f0_mod =
            (1.0 + sub * 0.016 * sub_signal + gravel * 0.014 * rough).clamp(0.96, 1.04);
        self.cycle_rd_mod =
            (sub * 0.11 * (-sub_signal) + gravel * 0.18 * rough).clamp(-0.28, 0.34);
        self.cycle_skew_mod =
            (sub * 0.05 * sub_signal + gravel * 0.07 * rough).clamp(-0.12, 0.12);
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
        } = control;

        // Biological 1/f micro-jitter (F0) and shimmer (amplitude).
        let jitter =
            (1.0 + self.jitter_noise.next_sample(rng) * habits.jitter_amount).clamp(0.85, 1.15);
        let shimmer =
            (1.0 + self.shimmer_noise.next_sample(rng) * habits.shimmer_amount).clamp(0.75, 1.25);

        // Phrase-final sub-harmonic vocal fry modulation.
        let fry_strength = (habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let (fry_f0_mod, fry_amp_mod) = if fry_strength > 0.01 {
            let angle = self.fry_phase * TAU;
            let f0_mod = 1.0 - fry_strength * 0.06 * angle.sin().max(0.0);
            let amp_mod = 1.0 - fry_strength * 0.10 * angle.cos().max(0.0);
            (f0_mod, amp_mod)
        } else {
            (1.0, 1.0)
        };

        let effective_f0 =
            (target_f0_hz * jitter * fry_f0_mod * self.cycle_f0_mod).clamp(45.0, 600.0);

        // Smooth voicing envelope (~2 ms time constant) so transitions never click.
        let voice_alpha = if dt > 0.0 {
            (dt / (0.002 + dt)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.smooth_voicing += (voicing.clamp(0.0, 1.0) - self.smooth_voicing) * voice_alpha;

        // Evaluate exact C¹-continuous Fant LF volume-velocity pulse U_g(phase), optionally blended
        // with an inverse-filtered real glottal wavetable.
        let rd = (habits.glottal_rd + self.cycle_rd_mod).clamp(0.3, 2.7);
        self.lf_coeffs.update(rd, self.cycle_skew_mod);
        let lf_pulse = self.lf_coeffs.eval(self.phase);
        let pulse = match self.wavetable.as_deref() {
            Some(table) if table.blend > 0.0 => {
                let blend = table.blend.clamp(0.0, 1.0);
                let wt = sample_wavetable(&table.samples, self.phase);
                (lf_pulse * (1.0 - blend) + wt * blend).clamp(0.0, 1.0)
            }
            _ => lf_pulse,
        };

        // Advance exact phase accumulators after evaluating at current phase.
        let phase_now = self.phase;
        self.phase += effective_f0 * dt;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
            self.update_cycle_modulation(habits, rng);
        }
        self.fry_phase = (self.fry_phase + (target_f0_hz.max(0.0) * 0.5) * dt).fract();

        // Scale glottal volume velocity realistically (0..550 cm³/s) proportional to sqrt(P_lung).
        let pressure_pos = lung_pressure_pa.max(0.0);
        let pressure_norm = (pressure_pos / 1000.0).sqrt();
        let peak_flow =
            (420.0 * pressure_norm * shimmer * fry_amp_mod * self.cycle_amp_mod).clamp(0.0, 550.0);

        let voiced_flow = pulse * peak_flow * self.smooth_voicing;
        let unvoiced_flow = (1.0 - self.smooth_voicing) * 320.0 * pressure_norm;
        let volume_velocity_cm3_s = (voiced_flow + unvoiced_flow).clamp(0.0, 550.0);

        // Pitch-synchronous aspiration during voicing + open-glottis aspiration when abducted.
        let rd_breath_boost = ((rd - 1.0).max(0.0) / 1.7) * 0.14;
        let chink_boost = (anatomy.glottal_rest_area_cm2 / 0.05).clamp(0.0, 1.0) * 0.04;
        let voiced_asp_gain = (habits.breathiness + rd_breath_boost + chink_boost)
            * (0.25 + 0.75 * pulse)
            * pressure_norm
            * self.smooth_voicing
            * 0.13;
        let unvoiced_asp_gain = 0.85 * pressure_norm * (1.0 - self.smooth_voicing);
        let raw_asp = rng.next_bipolar() * (voiced_asp_gain + unvoiced_asp_gain);
        // Open aspiration bandwidth during unvoiced whispers (4.2 kHz) so F2/F3 remain readable,
        // while keeping voiced breath warm (2.0 kHz).
        let asp_cutoff_hz = 2000.0 + (1.0 - self.smooth_voicing) * 2200.0;
        let asp_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * asp_cutoff_hz);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.asp_lpf += (raw_asp - self.asp_lpf) * asp_alpha;
        let aspiration = self.asp_lpf;

        // Band-shaped (320–1400 Hz) epilaryngeal / false-fold friction noise peaking near the
        // high-velocity closing phase, injected into the vocal tract so vowel formants color it.
        let gravel = habits.gravel.clamp(0.0, 1.0);
        let closing_focus = if phase_now >= self.lf_coeffs.tp && phase_now <= self.lf_coeffs.te + 0.08
        {
            1.0_f32
        } else {
            0.35_f32
        };
        let raw_rumble = rng.next_bipolar()
            * gravel
            * (0.25 + 0.75 * pulse)
            * closing_focus
            * self.smooth_voicing
            * pressure_norm
            * 0.11;
        let lowpass_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 1400.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let highpass_alpha = if dt > 0.0 {
            let rc = 1.0 / (TAU * 320.0);
            (dt / (rc + dt)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.rumble_lpf += (raw_rumble - self.rumble_lpf) * lowpass_alpha;
        self.rumble_hpf += (self.rumble_lpf - self.rumble_hpf) * highpass_alpha;
        let throat_rasp = self.rumble_lpf - self.rumble_hpf;

        let voiced_flow_norm = (voiced_flow / 500.0).clamp(0.0, 2.5);
        let excitation = (voiced_flow_norm * 1.5 + aspiration + throat_rasp).clamp(-2.5, 2.5);

        let abduction_area = (1.0 - self.smooth_voicing) * 0.28;
        let glottal_area_cm2 =
            anatomy.glottal_rest_area_cm2 + abduction_area + pulse * self.smooth_voicing * 0.18;

        GlottalOutput {
            excitation,
            volume_velocity_cm3_s,
            glottal_area_cm2,
        }
    }
}

/// Computes normalized LF cycle timings `(tp, te, ra)` from Fant's `Rd` parameter and skew offset.
#[inline]
fn lf_timing_params(rd: f32, skew_mod: f32) -> (f32, f32, f32) {
    let return_param = ((-1.0 + 4.8 * rd) * 0.01).clamp(0.005, 0.14);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;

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
        });

        let mut rng_a = Rng::new(1);
        let mut rng_b = Rng::new(1);
        let dt = 1.0 / 44_100.0;
        let ctrl = GlottalControl {
            target_f0_hz: 120.0,
            lung_pressure_pa: 1000.0,
            voicing: 1.0,
            phrase_end_factor: 0.0,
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
            coeffs.update(rd, 0.0);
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
}
