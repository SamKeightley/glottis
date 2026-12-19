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

/// ARKit-compatible facial `BlendShape` rig for live zero-latency vocal-tract puppeteering.
///
/// All oral `BlendShape` weights are normalized in `[0.0, 1.0]`; [`Self::larynx_height`] is
/// normalized in `[-1.0, 1.0]` (`-1.0` = deeply lowered/dark, `0.0` = neutral, `+1.0` = raised).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FacialRig {
    /// Jaw opening (`0.0` = neutral, `1.0` = wide open; widens mid-oral cavity).
    pub jaw_open: f32,
    /// Lip funneling / protrusion (`0.0..=1.0`; rounds lips and lengthens effective tract).
    pub lip_funnel: f32,
    /// Tight lip puckering (`0.0..=1.0`; narrows lip segments and lengthens effective tract).
    pub lip_pucker: f32,
    /// Bilabial lip closure (`0.0..=1.0`; seals lip segments toward `0.01 cm²`).
    pub lip_close: f32,
    /// Mouth smile / horizontal retraction (`0.0..=1.0`; spreads lips and shortens tract).
    pub mouth_smile: f32,
    /// Tongue fronting / protrusion (`0.0..=1.0`; widens mid-pharynx and narrows front oral zone).
    pub tongue_out: f32,
    /// Vertical larynx height (`-1.0` = lowered/dark, `0.0` = neutral, `+1.0` = raised/bright).
    pub larynx_height: f32,
}

/// Applies live ARKit-compatible [`FacialRig`] `BlendShapes` directly onto vocal-tract
/// cross-sectional `areas` (in cm², glottis -> lips) and returns the effective vocal-tract length
/// multiplier in `0.94..=1.05` (`< 1.0` shortened by smile/raised larynx, `> 1.0` lengthened by
/// lip pucker/funnel or lowered larynx).
///
/// A default zeroed [`FacialRig`] leaves `areas` unchanged and returns `1.0`.
#[must_use]
pub fn apply_facial_rig_to_areas(rig: &FacialRig, areas: &mut [f32]) -> f32 {
    let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let jaw_open = clamp01(rig.jaw_open);
    let lip_funnel = clamp01(rig.lip_funnel);
    let lip_pucker = clamp01(rig.lip_pucker);
    let lip_close = clamp01(rig.lip_close);
    let mouth_smile = clamp01(rig.mouth_smile);
    let tongue_out = clamp01(rig.tongue_out);
    let larynx_height = if rig.larynx_height.is_finite() {
        rig.larynx_height.clamp(-1.0, 1.0)
    } else {
        0.0
    };

    // Effective acoustic tract-length scaling factor from lip protrusion/retraction & larynx height.
    let length_factor = (1.0 - 0.045 * mouth_smile
        + 0.038 * lip_pucker
        + 0.024 * lip_funnel
        - 0.032 * larynx_height)
        .clamp(0.94, 1.05);

    let len = areas.len();
    if len == 0 {
        return length_factor;
    }

    // Fast no-op path when all BlendShapes are neutral.
    if jaw_open == 0.0
        && lip_funnel == 0.0
        && lip_pucker == 0.0
        && lip_close == 0.0
        && mouth_smile == 0.0
        && tongue_out == 0.0
        && larynx_height == 0.0
    {
        return length_factor;
    }

    let pi = std::f32::consts::PI;
    let last_f = (len - 1).max(1) as f32;

    for (i, slot) in areas.iter_mut().enumerate() {
        let u = (i as f32) / last_f;
        let base = if slot.is_finite() {
            slot.max(0.01)
        } else {
            2.0
        };
        let mut log_a = base.ln();

        // 1. Larynx height scales lower hypopharynx (`u < 0.42`): lowered expands, raised narrows.
        if larynx_height != 0.0 && u < 0.42 {
            let t = 1.0 - (u / 0.42);
            log_a += -0.22 * larynx_height * t * t;
        }

        // 2. Jaw opening widens mid-oral / front cavity (`u in 0.46..0.96`).
        if jaw_open > 0.0 && u > 0.44 {
            let dist = ((u - 0.72) / 0.28).abs();
            if dist < 1.0 {
                let w = f32::midpoint(1.0, (pi * dist).cos());
                log_a += 0.62 * jaw_open * w;
            }
        }

        // 3. Tongue fronting widens lower/mid pharynx (`0.22..0.54`) and narrows front oral zone
        // (`0.68..0.90`) as tongue mass advances toward the alveolar/dental ridge.
        if tongue_out > 0.0 {
            let back_dist = ((u - 0.36) / 0.18).abs();
            if back_dist < 1.0 {
                let w = f32::midpoint(1.0, (pi * back_dist).cos());
                log_a += 0.45 * tongue_out * w;
            }
            let front_dist = ((u - 0.79) / 0.12).abs();
            if front_dist < 1.0 {
                let w = f32::midpoint(1.0, (pi * front_dist).cos());
                log_a -= 0.75 * tongue_out * w;
            }
        }

        // 4. Mouth smile spreads labial aperture (`u > 0.82`).
        if mouth_smile > 0.0 && u > 0.82 {
            let t = (u - 0.82) / 0.18;
            let w = t * t * (3.0 - 2.0 * t);
            log_a += 0.38 * mouth_smile * w;
        }

        // 5. Lip funnel widens the labial vestibule slightly (`0.74..0.86`) and rounds lip exit.
        if lip_funnel > 0.0 {
            let vest_dist = ((u - 0.80) / 0.08).abs();
            if vest_dist < 1.0 {
                let w = f32::midpoint(1.0, (pi * vest_dist).cos());
                log_a += 0.25 * lip_funnel * w;
            }
            if u > 0.85 {
                let t = (u - 0.85) / 0.15;
                let w = t * t * (3.0 - 2.0 * t);
                let target_log = 0.85_f32.ln();
                log_a = log_a * (1.0 - lip_funnel * w * 0.75) + target_log * (lip_funnel * w * 0.75);
            }
        }

        // 6. Lip pucker narrows the labial exit (`u > 0.85`) tightly toward ~0.36 cm².
        if lip_pucker > 0.0 && u > 0.85 {
            let t = (u - 0.85) / 0.15;
            let w = t * t * (3.0 - 2.0 * t);
            let target_log = 0.36_f32.ln();
            log_a = log_a * (1.0 - lip_pucker * w * 0.88) + target_log * (lip_pucker * w * 0.88);
        }

        // 7. Bilabial lip closure seals the lips (`u > 0.87`) toward `0.01 cm²`.
        if lip_close > 0.0 && u > 0.87 {
            let t = (u - 0.87) / 0.13;
            let w = t * t * (3.0 - 2.0 * t);
            let seal_log = 0.01_f32.ln();
            let blend = lip_close * w;
            log_a = log_a * (1.0 - blend) + seal_log * blend;
        }

        *slot = log_a.exp().clamp(0.01, 14.0);
    }

    length_factor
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

    #[test]
    fn facial_rig_modulates_oral_cavity_lips_and_effective_length() {
        let base = [2.5_f32; 44];

        // Default neutral rig is an exact no-op with length factor 1.0.
        let mut neutral = base;
        let len_neutral = apply_facial_rig_to_areas(&FacialRig::default(), &mut neutral);
        assert!((len_neutral - 1.0).abs() < 1e-6);
        assert_eq!(neutral, base);

        // Jaw open widens mid-oral cavity (seg ~31).
        let mut jaw_areas = base;
        let _ = apply_facial_rig_to_areas(
            &FacialRig {
                jaw_open: 1.0,
                ..FacialRig::default()
            },
            &mut jaw_areas,
        );
        assert!(jaw_areas[31] > base[31] * 1.5, "jaw_open did not widen oral cavity: {}", jaw_areas[31]);

        // Mouth smile spreads lips and shortens effective tract length (< 1.0).
        let mut smile_areas = base;
        let len_smile = apply_facial_rig_to_areas(
            &FacialRig {
                mouth_smile: 1.0,
                ..FacialRig::default()
            },
            &mut smile_areas,
        );
        assert!(
            (0.94..0.98).contains(&len_smile),
            "unexpected smile length factor: {len_smile}"
        );
        assert!(smile_areas[43] > base[43] * 1.25);

        // Lip pucker narrows lips and lengthens effective tract (> 1.0).
        let mut pucker_areas = base;
        let len_pucker = apply_facial_rig_to_areas(
            &FacialRig {
                lip_pucker: 1.0,
                ..FacialRig::default()
            },
            &mut pucker_areas,
        );
        assert!(
            (1.02..=1.05).contains(&len_pucker),
            "unexpected pucker length factor: {len_pucker}"
        );
        assert!(pucker_areas[43] < 0.6, "lip_pucker did not narrow lips: {}", pucker_areas[43]);

        // Lip close seals lips down near 0.01 cm².
        let mut closed_areas = base;
        let _ = apply_facial_rig_to_areas(
            &FacialRig {
                lip_close: 1.0,
                ..FacialRig::default()
            },
            &mut closed_areas,
        );
        assert!(closed_areas[43] < 0.02, "lip_close did not seal lips: {}", closed_areas[43]);

        // Tongue fronting widens pharynx (seg ~15) and narrows front oral zone (seg ~34).
        let mut tongue_areas = base;
        let _ = apply_facial_rig_to_areas(
            &FacialRig {
                tongue_out: 1.0,
                ..FacialRig::default()
            },
            &mut tongue_areas,
        );
        assert!(tongue_areas[15] > base[15] * 1.25);
        assert!(tongue_areas[34] < base[34] * 0.65);
        assert!(tongue_areas.iter().all(|&a| a.is_finite() && a >= 0.01));
    }
}
