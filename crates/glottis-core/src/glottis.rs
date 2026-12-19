//! Self-oscillating asymmetric two-mass (Ishizaka–Flanagan / Steinecke–Herzel) vocal-fold solver
//! with two-way nonlinear source–tract coupling, ventricular false-fold collision, vocal fatigue,
//! presbyphonic bowing, gas-density aerodynamics, and pitch-synchronous aspiration.

use std::f32::consts::TAU;

use crate::profile::{Anatomy, SpeakingHabits};
use crate::rng::{PinkNoise, Rng};

/// Reference air density in warm humid vocal-tract air (g/cm³).
const RHO_AIR: f32 = 0.001_14;
/// Minimum clamped gas density (g/cm³) for Bernoulli stability.
const MIN_GAS_DENSITY: f32 = 0.000_05;
/// Maximum clamped gas density (g/cm³) for Bernoulli stability.
const MAX_GAS_DENSITY: f32 = 0.02;

/// Mechanical state of one side (left or right) of the coupled two-mass vocal fold.
#[derive(Debug, Clone, Copy)]
struct FoldSide {
    /// Lower vocal-fold mass displacement (cm).
    x1: f32,
    /// Upper vocal-fold mass displacement (cm).
    x2: f32,
    /// Lower vocal-fold velocity (cm/s).
    v1: f32,
    /// Upper vocal-fold velocity (cm/s).
    v2: f32,
}

/// Mechanical parameters for one vocal fold side in CGS units (g, dyn/cm).
#[derive(Debug, Clone, Copy)]
struct FoldParams {
    m1: f32,
    m2: f32,
    k1: f32,
    k2: f32,
    kc: f32,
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
    /// Initializes a fold side near rest with a tiny perturbation to initiate self-oscillation.
    const fn new() -> Self {
        Self {
            x1: 0.002,
            x2: 0.001,
            v1: 0.0,
            v2: 0.0,
        }
    }

    /// Advances this fold side's two-mass ODE by one sub-step `sub_dt`.
    #[inline]
    fn step_ode(&mut self, params: FoldParams, forces: FoldForces, sub_dt: f32) {
        let damp1_ratio = if forces.closed1 {
            1.1
        } else {
            (0.06 * forces.visc_scale).min(0.45)
        };
        let damp2_ratio = if forces.closed2 {
            1.1
        } else {
            (0.14 * forces.visc_scale).min(0.65)
        };
        let damp1 = damp1_ratio * (params.m1 * params.k1).sqrt();
        let damp2 = damp2_ratio * (params.m2 * params.k2).sqrt();

        let acc1 = (forces.f1 - damp1 * self.v1 - params.k1 * self.x1
            - params.kc * (self.x1 - self.x2)
            + forces.col1)
            / params.m1;
        let acc2 = (forces.f2 - damp2 * self.v2 - params.k2 * self.x2
            - params.kc * (self.x2 - self.x1)
            + forces.col2)
            / params.m2;

        self.v1 = (self.v1 + acc1 * sub_dt).clamp(-200.0, 200.0);
        self.v2 = (self.v2 + acc2 * sub_dt).clamp(-200.0, 200.0);
        self.x1 = (self.x1 + self.v1 * sub_dt).clamp(-0.25, 0.35);
        self.x2 = (self.x2 + self.v2 * sub_dt).clamp(-0.25, 0.35);
    }
}

/// Coupled asymmetric 4-mass vocal-fold oscillator with ventricular false-fold resonator and
/// dynamic mucosal fatigue state.
#[derive(Debug, Clone)]
pub struct TwoMassGlottis {
    /// Left vocal-fold lower/upper mass state.
    left: FoldSide,
    /// Right vocal-fold lower/upper mass state (detuned by `anatomy.asymmetry`).
    right: FoldSide,
    /// Ventricular (false-fold) secondary resonator displacement (cm).
    vent_x: f32,
    /// Ventricular (false-fold) secondary resonator velocity (cm/s).
    vent_v: f32,
    /// One-pole low-pass state (~1.35 kHz) for ventricular collision rasp.
    vent_rasp_lpf: f32,
    /// One-pole high-pass state (~260 Hz) removing sub-bass rumble from ventricular rasp.
    vent_rasp_hpf: f32,
    /// Dynamic vocal-fold mucosal fatigue level (`0.0` = fresh, `1.0` = heavily fatigued).
    fatigue_level: f32,
    /// Pink noise filter for biological tension jitter.
    jitter_noise: PinkNoise,
    /// Pink noise filter for subglottal pressure shimmer.
    shimmer_noise: PinkNoise,
    /// Low-frequency vocal-fry modulation phase.
    fry_phase: f32,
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
            fatigue_level: 0.0,
            jitter_noise: PinkNoise::new(),
            shimmer_noise: PinkNoise::new(),
            fry_phase: 0.0,
        }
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
        let raw_rasp = rng.next_bipolar()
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
        let fry_strength = habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0);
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
        let visc_scale = (1.0 + self.fatigue_level * 0.55) * (1.0 + elder_bow * 0.18);

        // Effective pitch-scaling factor Q relative to a 120 Hz reference two-mass model.
        let effective_f0 = (target_f0_hz * jitter * fry_mod).clamp(45.0, 600.0);
        let q = (effective_f0 / 120.0) * anatomy.fold_stiffness_scale;

        // Canonical Ishizaka–Flanagan parameters (CGS units: cm, g, s, dyn/cm²).
        // 1 Pa = 10 dyn/cm².
        let p_sub = (lung_pressure_pa.max(0.0) * 10.0 * shimmer).max(0.0);
        let p_supra_pa = if supraglottal_pressure_pa.is_finite() {
            supraglottal_pressure_pa.clamp(-2_000.0, 2_000.0)
        } else {
            0.0
        };
        let p_supra = p_supra_pa * 10.0;
        let delta_p = (p_sub - p_supra).clamp(0.0, p_sub * 2.2 + 5_000.0);
        let p_supra_eff = p_supra.clamp(-(0.6 * p_sub + 1_000.0), 0.6 * p_sub + 1_000.0);

        let rho = if anatomy.gas_density_g_cm3.is_finite() {
            anatomy
                .gas_density_g_cm3
                .clamp(MIN_GAS_DENSITY, MAX_GAS_DENSITY)
        } else {
            RHO_AIR
        };

        let fold_len = 1.4_f32; // cm
        let d1 = 0.25_f32; // lower thickness (cm)
        let d2 = 0.05_f32; // upper thickness (cm)

        let mass_lower = (0.125 * anatomy.fold_mass_scale) / q.max(0.35);
        let mass_upper = (0.025 * anatomy.fold_mass_scale) / q.max(0.35);
        let stiff_lower = 80_000.0 * q;
        let stiff_upper = 8_000.0 * q;
        let stiff_couple = 25_000.0 * q;

        // Left/right vocal-fold asymmetry (Steinecke–Herzel): right fold detunes in mass and
        // stiffness by `q_asym = (1 - 1.10 * asym)` so moderate asymmetry produces subtle phase
        // lag and strong asymmetry (`>= 0.35`, `Q <= 0.62`) crosses the physical period-doubling
        // and biphonation bifurcation boundary. When `asymmetry == 0.0`, both folds stay symmetric.
        let asym = anatomy.asymmetry.clamp(0.0, 0.5);
        let q_asym = (1.0 - asym * 1.10).clamp(0.42, 1.0);
        let left_params = FoldParams {
            m1: mass_lower,
            m2: mass_upper,
            k1: stiff_lower,
            k2: stiff_upper,
            kc: stiff_couple,
        };
        let right_params = FoldParams {
            m1: mass_lower / q_asym,
            m2: mass_upper / q_asym,
            k1: stiff_lower * q_asym,
            k2: stiff_upper * q_asym,
            kc: stiff_couple * q_asym,
        };

        // Abduction widens the resting glottal opening when voicing approaches 0.
        // Resting glottis is slightly convergent (a01 > a02) to sustain the mucosal wave.
        let abduction_area = (1.0 - voicing_clamped) * 0.28;
        let a02 = anatomy.glottal_rest_area_cm2 + abduction_area + bow_chink + fatigue_chink;
        let a01 = a02 + 0.018 * voicing_clamped;

        // Coupled ventricular (false-fold) engagement when gravel > 0.15 or vocal_effort > 0.70.
        let gravel_eng = ((habits.gravel - 0.15).max(0.0) / 0.85).clamp(0.0, 1.0);
        let effort_eng = ((habits.vocal_effort - 0.70).max(0.0) / 0.30).clamp(0.0, 1.0);
        let vent_engage = gravel_eng.max(effort_eng) * voicing_clamped;
        let vent_a0 = (0.36 - 0.27 * vent_engage).max(0.04);
        let vent_m = (0.32 * anatomy.fold_mass_scale) / q.max(0.35);
        let vent_k = 0.25 * stiff_lower;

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
            if a_eff > 1e-5 && delta_p > 1.0 {
                flow = a_eff * (2.0 * delta_p / (1.37 * rho)).sqrt();
            } else {
                flow = 0.0;
            }

            // Two-way source–tract aerodynamic driving pressures on lower (m1) and upper (m2) masses:
            // High pressure when convergent (a1 > a2); jet separates toward supraglottal exit pressure
            // when divergent, enabling inertive tract loading to skew flow and sustain oscillation.
            let p1 = if a1 <= 1e-5 {
                p_sub
            } else if a1 > a2 {
                let bernoulli = 0.5 * rho * (flow / a1) * (flow / a1);
                (p_sub - bernoulli).clamp(p_supra_eff.min(0.0), p_sub)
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
                col1: 3.0 * left_params.k1 * pen1,
                col2: 3.0 * left_params.k2 * pen2,
                closed1,
                closed2,
                visc_scale,
            };
            let right_forces = FoldForces {
                f1,
                f2,
                col1: 3.0 * right_params.k1 * pen1,
                col2: 3.0 * right_params.k2 * pen2,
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

        // Pitch-synchronous aspiration noise + ventricular false-fold collision rasp.
        let flow_norm = (flow / 500.0).clamp(0.0, 2.5);
        let aspiration_gain = habits.breathiness
            + self.fatigue_level * 0.08
            + elder_bow * 0.05
            + (1.0 - voicing_clamped) * 0.35;
        let aspiration = rng.next_bipolar() * aspiration_gain * flow_norm * 0.45;
        let vent_rasp = self.compute_ventricular_rasp(vent_engage, vent_a, vent_a0, flow_norm, rng, dt);

        // Inject normalized glottal volume velocity plus pitch-synchronous aspiration directly;
        // the vocal tract's lip-radiation filter supplies the single +6 dB/octave differentiation.
        let excitation = (flow_norm * 1.5 * voicing_clamped + aspiration + vent_rasp).clamp(-2.5, 2.5);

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
}
