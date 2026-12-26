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

/// Sanitizes a normalized `BlendShape` weight into `0.0..=1.0`, falling back to `0.0` on
/// non-finite (`NaN`/`Inf`) inputs.
#[inline]
fn sanitize01(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// `ARKit`-compatible facial `BlendShape` rig for live zero-latency vocal-tract puppeteering.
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

impl FacialRig {
    /// Converts a full `ARKit` speech/expression [`ArkitFaceFrame`] into a physical [`FacialRig`].
    #[must_use]
    pub fn from_arkit(frame: ArkitFaceFrame) -> Self {
        frame.to_facial_rig()
    }

    /// Applies this [`FacialRig`] onto vocal-tract cross-sectional `areas` (in cm², glottis -> lips)
    /// and returns the effective vocal-tract length multiplier in `0.94..=1.05`.
    #[must_use]
    pub fn apply_to_areas(&self, areas: &mut [f32]) -> f32 {
        apply_facial_rig_to_areas(self, areas)
    }

    /// Smoothly linearly interpolates between `self` and `other` (`t` clamped to `0.0..=1.0`).
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let mix_t = sanitize01(t);
        let mix = |a: f32, b: f32| a + (b - a) * mix_t;
        let clamp_lh = |v: f32| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        Self {
            jaw_open: mix(sanitize01(self.jaw_open), sanitize01(other.jaw_open)),
            lip_funnel: mix(sanitize01(self.lip_funnel), sanitize01(other.lip_funnel)),
            lip_pucker: mix(sanitize01(self.lip_pucker), sanitize01(other.lip_pucker)),
            lip_close: mix(sanitize01(self.lip_close), sanitize01(other.lip_close)),
            mouth_smile: mix(sanitize01(self.mouth_smile), sanitize01(other.mouth_smile)),
            tongue_out: mix(sanitize01(self.tongue_out), sanitize01(other.tongue_out)),
            larynx_height: mix(clamp_lh(self.larynx_height), clamp_lh(other.larynx_height)),
        }
    }
}

/// Full `ARKit`-compatible speech and expression facial-mocap `BlendShape` frame.
///
/// Every `BlendShape` weight is normalized in `0.0..=1.0` with `0.0` denoting the neutral
/// resting face. Maps physically onto [`FacialRig`] plus oral cheek-wall compliance, soft-palate
/// sneer nasality, and anterior tongue-tip fronting via [`Self::to_facial_rig`] and
/// [`apply_arkit_to_areas`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ArkitFaceFrame {
    /// Mandibular jaw opening (`jawOpen`, `0.0..=1.0`).
    pub jaw_open: f32,
    /// Bilabial lip closure (`mouthClose`, `0.0..=1.0`).
    pub mouth_close: f32,
    /// Open rounded lip funneling (`mouthFunnel`, `0.0..=1.0`).
    pub mouth_funnel: f32,
    /// Tight protruded lip puckering (`mouthPucker`, `0.0..=1.0`).
    pub mouth_pucker: f32,
    /// Left lip-corner smile retraction (`mouthSmileLeft`, `0.0..=1.0`).
    pub mouth_smile_left: f32,
    /// Right lip-corner smile retraction (`mouthSmileRight`, `0.0..=1.0`).
    pub mouth_smile_right: f32,
    /// Left horizontal lip-corner stretch (`mouthStretchLeft`, `0.0..=1.0`).
    pub mouth_stretch_left: f32,
    /// Right horizontal lip-corner stretch (`mouthStretchRight`, `0.0..=1.0`).
    pub mouth_stretch_right: f32,
    /// Bilateral buccal cheek inflation (`cheekPuff`, `0.0..=1.0`).
    pub cheek_puff: f32,
    /// Anterior tongue protrusion (`tongueOut`, `0.0..=1.0`).
    pub tongue_out: f32,
    /// Upper-lip upward shrug/eversion (`mouthShrugUpper`, `0.0..=1.0`).
    pub mouth_shrug_upper: f32,
    /// Lower-lip upward shrug/eversion (`mouthShrugLower`, `0.0..=1.0`).
    pub mouth_shrug_lower: f32,
    /// Left alar/nasal sneer lift (`noseSneerLeft`, `0.0..=1.0`).
    pub nose_sneer_left: f32,
    /// Right alar/nasal sneer lift (`noseSneerRight`, `0.0..=1.0`).
    pub nose_sneer_right: f32,
    /// Inner brow elevation expressive tension cue (`browInnerUp`, `0.0..=1.0`).
    pub brow_inner_up: f32,
}

impl ArkitFaceFrame {
    /// Clamps every `BlendShape` weight to `0.0..=1.0`, replacing non-finite values with `0.0`.
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            jaw_open: sanitize01(self.jaw_open),
            mouth_close: sanitize01(self.mouth_close),
            mouth_funnel: sanitize01(self.mouth_funnel),
            mouth_pucker: sanitize01(self.mouth_pucker),
            mouth_smile_left: sanitize01(self.mouth_smile_left),
            mouth_smile_right: sanitize01(self.mouth_smile_right),
            mouth_stretch_left: sanitize01(self.mouth_stretch_left),
            mouth_stretch_right: sanitize01(self.mouth_stretch_right),
            cheek_puff: sanitize01(self.cheek_puff),
            tongue_out: sanitize01(self.tongue_out),
            mouth_shrug_upper: sanitize01(self.mouth_shrug_upper),
            mouth_shrug_lower: sanitize01(self.mouth_shrug_lower),
            nose_sneer_left: sanitize01(self.nose_sneer_left),
            nose_sneer_right: sanitize01(self.nose_sneer_right),
            brow_inner_up: sanitize01(self.brow_inner_up),
        }
    }

    /// Smoothly linearly interpolates all `BlendShape` weights between `self` and `other`
    /// (`t` clamped to `0.0..=1.0`).
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let mix_t = sanitize01(t);
        let a = self.clamped();
        let b = other.clamped();
        let mix = |x: f32, y: f32| x + (y - x) * mix_t;
        Self {
            jaw_open: mix(a.jaw_open, b.jaw_open),
            mouth_close: mix(a.mouth_close, b.mouth_close),
            mouth_funnel: mix(a.mouth_funnel, b.mouth_funnel),
            mouth_pucker: mix(a.mouth_pucker, b.mouth_pucker),
            mouth_smile_left: mix(a.mouth_smile_left, b.mouth_smile_left),
            mouth_smile_right: mix(a.mouth_smile_right, b.mouth_smile_right),
            mouth_stretch_left: mix(a.mouth_stretch_left, b.mouth_stretch_left),
            mouth_stretch_right: mix(a.mouth_stretch_right, b.mouth_stretch_right),
            cheek_puff: mix(a.cheek_puff, b.cheek_puff),
            tongue_out: mix(a.tongue_out, b.tongue_out),
            mouth_shrug_upper: mix(a.mouth_shrug_upper, b.mouth_shrug_upper),
            mouth_shrug_lower: mix(a.mouth_shrug_lower, b.mouth_shrug_lower),
            nose_sneer_left: mix(a.nose_sneer_left, b.nose_sneer_left),
            nose_sneer_right: mix(a.nose_sneer_right, b.nose_sneer_right),
            brow_inner_up: mix(a.brow_inner_up, b.brow_inner_up),
        }
    }

    /// Returns the combined lip-rounding index (`0.60 * mouth_pucker + 0.45 * mouth_funnel`,
    /// clamped to `0.0..=1.0`).
    #[must_use]
    pub fn lip_rounding(self) -> f32 {
        let f = self.clamped();
        (0.60 * f.mouth_pucker + 0.45 * f.mouth_funnel).clamp(0.0, 1.0)
    }

    /// Maps this `ARKit` `BlendShape` frame physically onto a [`FacialRig`].
    ///
    /// - `jaw_open`: `jaw_open - 0.65 * mouth_close`
    /// - `lip_pucker`: `0.60 * mouth_pucker + 0.45 * mouth_funnel` (combined lip rounding)
    /// - `lip_funnel`: `0.75 * mouth_funnel + 0.25 * midpoint(mouth_shrug_upper, mouth_shrug_lower)`
    /// - `mouth_smile`: `midpoint(smile_l, smile_r) + 0.35 * midpoint(stretch_l, stretch_r)`
    /// - `lip_close`: `mouth_close * (1.0 - 0.7 * jaw_open)`
    /// - `tongue_out`: `tongue_out`
    /// - `larynx_height`: `0.25 * brow_inner_up - 0.20 * mouth_pucker`
    #[must_use]
    pub fn to_facial_rig(self) -> FacialRig {
        let f = self.clamped();
        let smile_avg = f32::midpoint(f.mouth_smile_left, f.mouth_smile_right);
        let stretch_avg = f32::midpoint(f.mouth_stretch_left, f.mouth_stretch_right);
        let shrug_avg = f32::midpoint(f.mouth_shrug_upper, f.mouth_shrug_lower);

        FacialRig {
            jaw_open: (f.jaw_open - 0.65 * f.mouth_close).clamp(0.0, 1.0),
            lip_funnel: (0.75 * f.mouth_funnel + 0.25 * shrug_avg).clamp(0.0, 1.0),
            lip_pucker: (0.60 * f.mouth_pucker + 0.45 * f.mouth_funnel).clamp(0.0, 1.0),
            lip_close: (f.mouth_close * (1.0 - 0.7 * f.jaw_open)).clamp(0.0, 1.0),
            mouth_smile: (smile_avg + 0.35 * stretch_avg).clamp(0.0, 1.0),
            tongue_out: f.tongue_out,
            larynx_height: (0.25 * f.brow_inner_up - 0.20 * f.mouth_pucker).clamp(-1.0, 1.0),
        }
    }

    /// Returns the fractional oral cheek-wall compliance boost (`0.0..=0.85`) driven by
    /// `cheek_puff`, increasing yielding-wall warmth and lowering `F1`/`F2`.
    #[must_use]
    pub fn cheek_compliance_boost(self) -> f32 {
        (0.85 * sanitize01(self.cheek_puff)).clamp(0.0, 0.85)
    }

    /// Returns the velopharyngeal / nasal-sheen opening bias (`0.0..=0.40`) induced by
    /// `nose_sneer_left`, `nose_sneer_right`, and subtle upper-lip levator lift.
    #[must_use]
    pub fn velum_sneer_bias(self) -> f32 {
        let sneer = f32::midpoint(
            sanitize01(self.nose_sneer_left),
            sanitize01(self.nose_sneer_right),
        );
        let shrug_upper = sanitize01(self.mouth_shrug_upper);
        (0.32 * sneer + 0.06 * shrug_upper).clamp(0.0, 0.40)
    }

    /// Returns the normalized anterior tongue-body fronting shift (`0.0..=1.0`) driven by
    /// `tongue_out`, fronting oral resonance and narrowing anterior dental clearance.
    #[must_use]
    pub fn tongue_front_shift(self) -> f32 {
        sanitize01(self.tongue_out)
    }
}

/// Applies a full `ARKit` [`ArkitFaceFrame`] directly onto vocal-tract cross-sectional `areas`
/// (in cm², glottis -> lips) on top of [`FacialRig::apply_to_areas`], expanding oral/buccal cheek
/// segments under `cheek_puff` and narrowing the anterior dental tip under `tongue_out`.
///
/// Returns the effective vocal-tract length multiplier in `0.94..=1.05`. A default zeroed
/// [`ArkitFaceFrame`] leaves `areas` unchanged and returns `1.0`.
#[must_use]
pub fn apply_arkit_to_areas(areas: &mut [f32], frame: ArkitFaceFrame) -> f32 {
    let clean = frame.clamped();
    let rig = FacialRig::from_arkit(clean);
    let length_factor = rig.apply_to_areas(areas);

    let len = areas.len();
    if len == 0 || (clean.cheek_puff == 0.0 && clean.tongue_out == 0.0) {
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
        // Preserve tight bilabial lip seals (< 0.04 cm²) when puffing cheeks behind closed lips.
        let open_mask = ((base - 0.04) / 0.16).clamp(0.0, 1.0);
        if open_mask <= 0.0 {
            continue;
        }
        let mut log_a = base.ln();

        // 1. Buccal / cheek puff inflates the mid-to-anterior oral cavity (`u in 0.52..0.96`).
        if clean.cheek_puff > 0.0 {
            let cheek_dist = ((u - 0.74) / 0.22).abs();
            if cheek_dist < 1.0 {
                let w = f32::midpoint(1.0, (pi * cheek_dist).cos());
                log_a += 0.58 * clean.cheek_puff * w * open_mask;
            }
        }

        // 2. Protruded tongue tip narrows anterior interdental/alveolar clearance (`u in 0.78..0.96`).
        if clean.tongue_out > 0.0 {
            let dental_dist = ((u - 0.87) / 0.09).abs();
            if dental_dist < 1.0 {
                let w = f32::midpoint(1.0, (pi * dental_dist).cos());
                log_a -= 0.48 * clean.tongue_out * w * open_mask;
            }
        }

        *slot = log_a.exp().clamp(0.01, 14.0);
    }

    length_factor
}

/// Applies live ARKit-compatible [`FacialRig`] `BlendShapes` directly onto vocal-tract
/// cross-sectional `areas` (in cm², glottis -> lips) and returns the effective vocal-tract length
/// multiplier in `0.94..=1.05` (`< 1.0` shortened by smile/raised larynx, `> 1.0` lengthened by
/// lip pucker/funnel or lowered larynx).
///
/// A default zeroed [`FacialRig`] leaves `areas` unchanged and returns `1.0`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn apply_facial_rig_to_areas(rig: &FacialRig, areas: &mut [f32]) -> f32 {
    let clamp01 = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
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
    let length_factor = (1.0 - 0.045 * mouth_smile + 0.038 * lip_pucker + 0.024 * lip_funnel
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
                log_a =
                    log_a * (1.0 - lip_funnel * w * 0.75) + target_log * (lip_funnel * w * 0.75);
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
        assert!(
            jaw_areas[31] > base[31] * 1.5,
            "jaw_open did not widen oral cavity: {}",
            jaw_areas[31]
        );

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
        assert!(
            pucker_areas[43] < 0.6,
            "lip_pucker did not narrow lips: {}",
            pucker_areas[43]
        );

        // Lip close seals lips down near 0.01 cm².
        let mut closed_areas = base;
        let _ = apply_facial_rig_to_areas(
            &FacialRig {
                lip_close: 1.0,
                ..FacialRig::default()
            },
            &mut closed_areas,
        );
        assert!(
            closed_areas[43] < 0.02,
            "lip_close did not seal lips: {}",
            closed_areas[43]
        );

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

    #[test]
    fn arkit_frame_maps_to_facial_rig_and_acoustic_side_effects() {
        // Default ARKit frame is an exact neutral no-op.
        let def = ArkitFaceFrame::default();
        assert_eq!(def.to_facial_rig(), FacialRig::default());
        assert_eq!(FacialRig::from_arkit(def), FacialRig::default());
        assert!(def.cheek_compliance_boost().abs() < 1e-6);
        assert!(def.velum_sneer_bias().abs() < 1e-6);
        assert!(def.tongue_front_shift().abs() < 1e-6);
        assert!(def.lip_rounding().abs() < 1e-6);

        // Non-finite and out-of-range values sanitize cleanly.
        let dirty = ArkitFaceFrame {
            jaw_open: 2.5,
            mouth_close: -0.4,
            mouth_pucker: f32::NAN,
            cheek_puff: f32::INFINITY,
            tongue_out: 1.8,
            ..ArkitFaceFrame::default()
        }
        .clamped();
        assert!((dirty.jaw_open - 1.0).abs() < 1e-6);
        assert!(dirty.mouth_close.abs() < 1e-6);
        assert!(dirty.mouth_pucker.abs() < 1e-6);
        assert!(dirty.cheek_puff.abs() < 1e-6);
        assert!((dirty.tongue_out - 1.0).abs() < 1e-6);

        // Verify exact physical ARKit -> FacialRig equations.
        let frame = ArkitFaceFrame {
            jaw_open: 0.80,
            mouth_close: 0.40,
            mouth_funnel: 0.50,
            mouth_pucker: 0.50,
            mouth_smile_left: 0.60,
            mouth_smile_right: 0.80,
            mouth_stretch_left: 0.40,
            mouth_stretch_right: 0.40,
            cheek_puff: 0.90,
            tongue_out: 0.70,
            mouth_shrug_upper: 0.20,
            mouth_shrug_lower: 0.20,
            nose_sneer_left: 0.80,
            nose_sneer_right: 0.60,
            brow_inner_up: 1.0,
        };
        let rig = frame.to_facial_rig();
        assert!((rig.jaw_open - (0.80 - 0.65 * 0.40)).abs() < 1e-5);
        assert!((rig.lip_pucker - (0.60 * 0.50 + 0.45 * 0.50)).abs() < 1e-5);
        assert!((rig.mouth_smile - (0.70 + 0.35 * 0.40)).abs() < 1e-5);
        assert!((rig.lip_close - (0.40 * (1.0 - 0.7 * 0.80))).abs() < 1e-5);
        assert!((rig.larynx_height - (0.25 * 1.0 - 0.20 * 0.50)).abs() < 1e-5);
        assert!((rig.tongue_out - 0.70).abs() < 1e-5);
        assert!(frame.cheek_compliance_boost() > 0.70);
        assert!(frame.velum_sneer_bias() > 0.20);
        assert!((frame.tongue_front_shift() - 0.70).abs() < 1e-5);
    }

    #[test]
    fn arkit_areas_modulate_cheek_puff_tongue_out_smile_and_jaw() {
        let base = [2.5_f32; 44];

        // Default ARKit frame leaves areas bit-exact unchanged with length multiplier 1.0.
        let mut neutral = base;
        let len_neutral = apply_arkit_to_areas(&mut neutral, ArkitFaceFrame::default());
        assert!((len_neutral - 1.0).abs() < 1e-6);
        assert_eq!(neutral, base);

        // Cheek puff expands mid-to-anterior oral/cheek segments (seg ~32) significantly.
        let mut cheek_areas = base;
        let _ = apply_arkit_to_areas(
            &mut cheek_areas,
            ArkitFaceFrame {
                cheek_puff: 1.0,
                ..ArkitFaceFrame::default()
            },
        );
        assert!(
            cheek_areas[32] > base[32] * 1.5,
            "cheek_puff did not expand oral cavity: {}",
            cheek_areas[32]
        );

        // Tongue out narrows anterior dental tip (seg ~37) even further than FacialRig alone.
        let tongue_frame = ArkitFaceFrame {
            tongue_out: 1.0,
            ..ArkitFaceFrame::default()
        };
        let mut rig_only = base;
        let _ = FacialRig::from_arkit(tongue_frame).apply_to_areas(&mut rig_only);
        let mut arkit_tongue = base;
        let _ = apply_arkit_to_areas(&mut arkit_tongue, tongue_frame);
        assert!(
            arkit_tongue[37] < rig_only[37] * 0.75,
            "tongue_out did not narrow anterior dental tip: arkit={} rig={}",
            arkit_tongue[37],
            rig_only[37]
        );
        assert!(arkit_tongue[15] > base[15] * 1.25);

        // Symmetric smile shortens vocal tract (< 1.0) and spreads lips.
        let mut smile_areas = base;
        let len_smile = apply_arkit_to_areas(
            &mut smile_areas,
            ArkitFaceFrame {
                mouth_smile_left: 1.0,
                mouth_smile_right: 1.0,
                ..ArkitFaceFrame::default()
            },
        );
        assert!(
            (0.94..0.98).contains(&len_smile),
            "expected ARKit smile to shorten tract: {len_smile}"
        );
        assert!(smile_areas[43] > base[43] * 1.25);

        // Jaw open widens mid-oral cavity.
        let mut jaw_areas = base;
        let _ = apply_arkit_to_areas(
            &mut jaw_areas,
            ArkitFaceFrame {
                jaw_open: 1.0,
                ..ArkitFaceFrame::default()
            },
        );
        assert!(jaw_areas[31] > base[31] * 1.5);

        // Puffed cheeks with closed lips preserve the bilabial lip seal while inflating behind it.
        let mut sealed_puff = base;
        let _ = apply_arkit_to_areas(
            &mut sealed_puff,
            ArkitFaceFrame {
                mouth_close: 1.0,
                cheek_puff: 1.0,
                ..ArkitFaceFrame::default()
            },
        );
        assert!(
            sealed_puff[43] < 0.02,
            "lip seal broken: {}",
            sealed_puff[43]
        );
        assert!(sealed_puff[32] > base[32] * 1.5);
        assert!(sealed_puff.iter().all(|&a| a.is_finite() && a >= 0.01));
    }
}
