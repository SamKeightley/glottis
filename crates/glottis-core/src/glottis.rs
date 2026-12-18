//! Self-oscillating two-mass (Ishizaka–Flanagan) vocal-fold solver with pitch-synchronous aspiration.

use crate::profile::{Anatomy, SpeakingHabits};
use crate::rng::{PinkNoise, Rng};

/// Air density in warm humid vocal-tract air (g/cm³).
const RHO_AIR: f32 = 0.001_14;

/// Coupled two-mass vocal-fold oscillator state.
#[derive(Debug, Clone)]
pub struct TwoMassGlottis {
    /// Lower vocal-fold mass displacement (cm).
    x1: f32,
    /// Upper vocal-fold mass displacement (cm).
    x2: f32,
    /// Lower vocal-fold velocity (cm/s).
    v1: f32,
    /// Upper vocal-fold velocity (cm/s).
    v2: f32,
    /// Pink noise filter for biological tension jitter.
    jitter_noise: PinkNoise,
    /// Pink noise filter for subglottal pressure shimmer.
    shimmer_noise: PinkNoise,
    /// Low-frequency vocal-fry modulation phase.
    fry_phase: f32,
    /// Smoothed glottal flow for DC/derivative stability.
    prev_flow: f32,
}

/// Instantaneous control inputs to the vocal-fold solver.
#[derive(Debug, Clone, Copy)]
pub struct GlottalControl {
    /// Desired fundamental frequency in Hz from the prosody engine.
    pub target_f0_hz: f32,
    /// Subglottal lung pressure in Pascals (converted internally to dyn/cm²).
    pub lung_pressure_pa: f32,
    /// Adduction / voicing target (`0.0` = abducted/voiceless, `1.0` = modal voicing).
    pub voicing: f32,
    /// Proximity to phrase end (`0.0`..`1.0`), enabling phrase-final vocal fry.
    pub phrase_end_factor: f32,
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
    /// Creates a new vocal-fold solver initialized near rest with a tiny perturbation to start oscillation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            x1: 0.002,
            x2: 0.001,
            v1: 0.0,
            v2: 0.0,
            jitter_noise: PinkNoise::new(),
            shimmer_noise: PinkNoise::new(),
            fry_phase: 0.0,
            prev_flow: 0.0,
        }
    }

    /// Advances the coupled vocal-fold physics by one sample (`dt = 1 / sample_rate`).
    pub fn step(
        &mut self,
        control: GlottalControl,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        rng: &mut Rng,
        dt: f32,
    ) -> GlottalOutput {
        let GlottalControl {
            target_f0_hz,
            lung_pressure_pa,
            voicing,
            phrase_end_factor,
        } = control;
        // Biological 1/f micro-jitter (tension) and shimmer (lung pressure).
        let jitter = 1.0 + self.jitter_noise.next_sample(rng) * habits.jitter_amount;
        let shimmer = 1.0 + self.shimmer_noise.next_sample(rng) * habits.shimmer_amount;

        // Phrase-final vocal fry introduces gentle sub-harmonic tension modulation when pressure drops.
        let fry_strength = habits.fry_tendency * phrase_end_factor.clamp(0.0, 1.0);
        self.fry_phase = (self.fry_phase + (target_f0_hz * 0.5) * dt).fract();
        let fry_mod = if fry_strength > 0.01 {
            1.0 - fry_strength * 0.35 * (self.fry_phase * std::f32::consts::TAU).sin().max(0.0)
        } else {
            1.0
        };

        // Effective pitch-scaling factor Q relative to a 120 Hz reference two-mass model.
        let effective_f0 = (target_f0_hz * jitter * fry_mod).clamp(45.0, 600.0);
        let q = (effective_f0 / 120.0) * anatomy.fold_stiffness_scale;

        // Canonical Ishizaka–Flanagan parameters (CGS units: cm, g, s, dyn/cm²).
        // 1 Pa = 10 dyn/cm².
        let p_sub = (lung_pressure_pa * 10.0 * shimmer).max(0.0);
        let fold_len = 1.4_f32; // cm
        let d1 = 0.25_f32; // lower thickness (cm)

        let m1 = (0.125 * anatomy.fold_mass_scale) / q.max(0.35);
        let m2 = (0.025 * anatomy.fold_mass_scale) / q.max(0.35);
        let k1 = 80_000.0 * q;
        let k2 = 8_000.0 * q;
        let kc = 25_000.0 * q;

        // Abduction widens the resting glottal opening when voicing approaches 0.
        // Resting glottis is slightly convergent (a01 > a02) to sustain the mucosal wave.
        let abduction_area = (1.0 - voicing.clamp(0.0, 1.0)) * 0.28;
        let a02 = anatomy.glottal_rest_area_cm2 + abduction_area;
        let a01 = a02 + 0.018 * voicing.clamp(0.0, 1.0);

        // Sub-step twice for rock-solid ODE stability at 44.1 / 48 kHz.
        let sub_dt = dt * 0.5;
        let mut a_min = 0.0_f32;
        let mut flow = 0.0_f32;

        for _ in 0..2 {
            let a1 = a01 + 2.0 * fold_len * self.x1;
            let a2 = a02 + 2.0 * fold_len * self.x2;
            a_min = a1.min(a2).max(0.0);

            // Bernoulli + viscous resistance flow estimate (cm³/s).
            if a_min > 1e-5 && p_sub > 1.0 {
                flow = a_min * (2.0 * p_sub / (1.37 * RHO_AIR)).sqrt();
            } else {
                flow = 0.0;
            }

            // Aerodynamic driving pressure on lower mass m1:
            // High pressure when convergent (a1 > a2); jet separates (low pressure) when divergent.
            let p1 = if a1 <= 1e-5 {
                p_sub
            } else if a1 > a2 {
                let bernoulli = 0.5 * RHO_AIR * (flow / a1) * (flow / a1);
                (p_sub - bernoulli).clamp(0.0, p_sub)
            } else {
                0.0
            };
            let f1 = p1 * fold_len * d1;
            let f2 = 0.0_f32; // Jet separates at upper edge in the 2-mass model.

            // Collision restoring force + extra damping when folds close (a_i <= 0).
            let (col1, damp1) = if a1 <= 0.0 {
                let pen = -a1 / (2.0 * fold_len);
                (3.0 * k1 * pen, 1.1 * (m1 * k1).sqrt())
            } else {
                (0.0, 0.06 * (m1 * k1).sqrt())
            };
            let (col2, damp2) = if a2 <= 0.0 {
                let pen = -a2 / (2.0 * fold_len);
                (3.0 * k2 * pen, 1.1 * (m2 * k2).sqrt())
            } else {
                (0.0, 0.14 * (m2 * k2).sqrt())
            };

            let acc1 =
                (f1 - damp1 * self.v1 - k1 * self.x1 - kc * (self.x1 - self.x2) + col1) / m1;
            let acc2 =
                (f2 - damp2 * self.v2 - k2 * self.x2 - kc * (self.x2 - self.x1) + col2) / m2;

            self.v1 = (self.v1 + acc1 * sub_dt).clamp(-200.0, 200.0);
            self.v2 = (self.v2 + acc2 * sub_dt).clamp(-200.0, 200.0);
            self.x1 = (self.x1 + self.v1 * sub_dt).clamp(-0.25, 0.35);
            self.x2 = (self.x2 + self.v2 * sub_dt).clamp(-0.25, 0.35);
        }

        // Pitch-synchronous aspiration noise: turbulence modulates with instantaneous glottal flow.
        let flow_norm = (flow / 500.0).clamp(0.0, 2.5);
        let aspiration_gain = habits.breathiness + (1.0 - voicing) * 0.35;
        let aspiration = rng.next_bipolar() * aspiration_gain * flow_norm * 0.45;

        // Glottal flow derivative gives the acoustic pressure source strength (LF-like spectral tilt).
        let flow_deriv = (flow - self.prev_flow) / (dt * 200_000.0);
        self.prev_flow = flow;

        let excitation = (flow_deriv * 0.65 + flow_norm * 0.35 * voicing + aspiration).clamp(-2.5, 2.5);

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
    }
}
