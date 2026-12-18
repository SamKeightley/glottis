//! Critically damped spring-mass articulator dynamics and vocal-tract area-function synthesis.

use std::f32::consts::TAU;

use crate::profile::Anatomy;

/// A single articulatory degree of freedom modeled as a critically damped 2nd-order spring.
#[derive(Debug, Clone, Copy)]
pub struct ArticulatorSpring {
    position: f32,
    velocity: f32,
}

impl ArticulatorSpring {
    /// Creates a spring resting at `initial`.
    #[must_use]
    pub const fn new(initial: f32) -> Self {
        Self {
            position: initial,
            velocity: 0.0,
        }
    }

    /// Returns the current articulator position.
    #[must_use]
    pub const fn position(&self) -> f32 {
        self.position
    }

    /// Advances the critically damped spring toward `target` over timestep `dt` with cutoff `freq_hz`.
    #[inline]
    pub fn step(&mut self, target: f32, freq_hz: f32, dt: f32) -> f32 {
        let omega = TAU * freq_hz.max(1.0);
        // Semi-implicit Euler with sub-clamped stability for critically damped response:
        // x'' = omega^2 * (target - x) - 2 * omega * x'
        let accel = omega * omega * (target - self.position) - 2.0 * omega * self.velocity;
        self.velocity += accel * dt;
        self.position += self.velocity * dt;
        self.position
    }
}

/// Target vocal-tract posture for a phoneme or gesture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArticulatorTarget {
    /// Normalized tongue-body constriction position along the tract (`0.0` = glottis, `1.0` = lips).
    pub tongue_index: f32,
    /// Tongue-body constriction diameter in cm (`0.0` = full closure, `3.5` = wide open).
    pub tongue_diameter_cm: f32,
    /// Normalized tongue-tip / front constriction position (`0.65`–`0.95`).
    pub tip_index: f32,
    /// Tongue-tip constriction diameter in cm (`0.0` = alveolar/dental stop, `3.0` = open).
    pub tip_diameter_cm: f32,
    /// Lip aperture diameter in cm (`0.0` = bilabial stop, `0.6` = rounded `/u/`, `2.8` = open `/a/`).
    pub lip_diameter_cm: f32,
    /// Velopharyngeal port opening (`0.0` = oral, `1.0` = fully open nasal coupling).
    pub velum_open: f32,
    /// Target subglottal lung pressure in Pascals (typically `0.0` for silence, `600`–`1200` Pa for speech).
    pub lung_pressure_pa: f32,
    /// Voicing target (`0.0` = voiceless / abducted folds, `1.0` = modal voicing).
    pub voicing: f32,
}

impl ArticulatorTarget {
    /// Neutral resting schwa `/ə/` posture.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            tongue_index: 0.45,
            tongue_diameter_cm: 2.2,
            tip_index: 0.82,
            tip_diameter_cm: 2.4,
            lip_diameter_cm: 2.0,
            velum_open: 0.0,
            lung_pressure_pa: 800.0,
            voicing: 1.0,
        }
    }
}

/// Bank of coupled articulators that smoothly interpolate between phoneme targets.
#[derive(Debug, Clone)]
pub struct ArticulatorBank {
    tongue_index: ArticulatorSpring,
    tongue_diameter: ArticulatorSpring,
    tip_index: ArticulatorSpring,
    tip_diameter: ArticulatorSpring,
    lip_diameter: ArticulatorSpring,
    velum_open: ArticulatorSpring,
    lung_pressure: ArticulatorSpring,
    voicing: ArticulatorSpring,
}

impl ArticulatorBank {
    /// Initializes all articulators at `initial`.
    #[must_use]
    pub const fn new(initial: ArticulatorTarget) -> Self {
        Self {
            tongue_index: ArticulatorSpring::new(initial.tongue_index),
            tongue_diameter: ArticulatorSpring::new(initial.tongue_diameter_cm),
            tip_index: ArticulatorSpring::new(initial.tip_index),
            tip_diameter: ArticulatorSpring::new(initial.tip_diameter_cm),
            lip_diameter: ArticulatorSpring::new(initial.lip_diameter_cm),
            velum_open: ArticulatorSpring::new(initial.velum_open),
            lung_pressure: ArticulatorSpring::new(initial.lung_pressure_pa),
            voicing: ArticulatorSpring::new(initial.voicing),
        }
    }

    /// Steps every articulator spring toward `target` using anatomically weighted stiffnesses.
    pub fn step(
        &mut self,
        target: ArticulatorTarget,
        base_stiffness_hz: f32,
        dt: f32,
    ) -> ArticulatorTarget {
        // Tongue tip and lips move faster than the heavier tongue body and velum.
        let body_hz = base_stiffness_hz * 0.85;
        let tip_hz = base_stiffness_hz * 1.35;
        let lip_hz = base_stiffness_hz * 1.15;
        let velum_hz = base_stiffness_hz * 0.75;
        let breath_hz = base_stiffness_hz * 0.90;

        ArticulatorTarget {
            tongue_index: self.tongue_index.step(target.tongue_index, body_hz, dt),
            tongue_diameter_cm: self
                .tongue_diameter
                .step(target.tongue_diameter_cm, body_hz, dt)
                .clamp(0.0, 4.0),
            tip_index: self.tip_index.step(target.tip_index, tip_hz, dt),
            tip_diameter_cm: self
                .tip_diameter
                .step(target.tip_diameter_cm, tip_hz, dt)
                .clamp(0.0, 4.0),
            lip_diameter_cm: self
                .lip_diameter
                .step(target.lip_diameter_cm, lip_hz, dt)
                .clamp(0.0, 4.0),
            velum_open: self
                .velum_open
                .step(target.velum_open, velum_hz, dt)
                .clamp(0.0, 1.0),
            lung_pressure_pa: self
                .lung_pressure
                .step(target.lung_pressure_pa, breath_hz, dt)
                .max(0.0),
            voicing: self
                .voicing
                .step(target.voicing, tip_hz, dt)
                .clamp(0.0, 1.0),
        }
    }
}

/// Computes the 1D cross-sectional area function `areas_cm2` (glottis -> lips) from current
/// articulator positions and speaker [`Anatomy`].
pub fn build_tract_areas(state: &ArticulatorTarget, anatomy: &Anatomy, areas_cm2: &mut [f32]) {
    let n = areas_cm2.len();
    if n == 0 {
        return;
    }

    let n_f = (n - 1).max(1) as f32;
    let pharynx_split = anatomy.pharynx_ratio.clamp(0.35, 0.60);

    for (i, area) in areas_cm2.iter_mut().enumerate() {
        let x = (i as f32) / n_f; // 0.0 = glottis, 1.0 = lips

        // Base neutral vocal-tract diameter profile (narrow epilarynx -> wider pharynx/oral cavity).
        let mut diameter = if x < 0.12 {
            1.1 + (x / 0.12) * 0.8
        } else if x < pharynx_split {
            1.9 + 0.3 * ((x - 0.12) / (pharynx_split - 0.12))
        } else {
            2.4
        };

        // Smooth tongue-body constriction (raised-cosine window).
        let dist_body = (x - state.tongue_index).abs();
        let body_width = 0.28;
        if dist_body < body_width {
            let w = f32::midpoint(1.0, (std::f32::consts::PI * dist_body / body_width).cos());
            diameter = diameter * (1.0 - w) + state.tongue_diameter_cm * w;
        }

        // Narrower tongue-tip constriction (for alveolars, dentals, fricatives).
        let dist_tip = (x - state.tip_index).abs();
        let tip_width = 0.11;
        if dist_tip < tip_width {
            let w = f32::midpoint(1.0, (std::f32::consts::PI * dist_tip / tip_width).cos());
            let tip_d = diameter.min(state.tip_diameter_cm);
            diameter = diameter * (1.0 - w) + tip_d * w;
        }

        // Lip constriction near x = 1.0.
        if x > 0.88 {
            let w = (x - 0.88) / 0.12;
            let w_smooth = w * w * (3.0 - 2.0 * w);
            diameter = diameter * (1.0 - w_smooth) + state.lip_diameter_cm * w_smooth;
        }

        // Convert circular-equivalent diameter (cm) to cross-sectional area (cm²),
        // keeping a tiny numerical floor to avoid division by zero in reflection ratios.
        let d = diameter.max(0.02);
        *area = 0.25 * std::f32::consts::PI * d * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_converges_without_overshoot() {
        let mut spring = ArticulatorSpring::new(0.0);
        let dt = 1.0 / 1000.0;
        for _ in 0..500 {
            let p = spring.step(1.0, 20.0, dt);
            assert!(p.is_finite());
            assert!(p <= 1.05, "unexpected overshoot: {p}");
        }
        assert!((spring.position() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn tract_areas_stay_positive() {
        let anatomy = crate::profile::SpeakerProfile::neutral_male().anatomy;
        let mut areas = [0.0_f32; 44];
        let mut closed = ArticulatorTarget::neutral();
        closed.lip_diameter_cm = 0.0;
        build_tract_areas(&closed, &anatomy, &mut areas);
        assert!(areas.iter().all(|&a| a.is_finite() && a > 0.0));
    }
}
