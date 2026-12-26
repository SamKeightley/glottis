//! Biometric & physiological micro-state physics (sinus congestion, jaw clench, mucosal
//! hydration, cardiac pulse, sympathetic adrenaline, and thermoregulatory shivering) together
//! with biomechanical "Articulatory Setting" accent sculpting (Honikman 1964 / Laver 1980).
//!
//! Every effect operates purely from first-principles vocal-tract acoustics and neuromuscular
//! dynamics with zero external dependencies and zero neural networks.

use std::f32::consts::{PI, TAU};

use crate::prosody::Phoneme;
use crate::tract::DEFAULT_TRACT_SEGMENTS;

/// Minimum floor (cm²) preserved in congested nasal segments so the Kelly–Lochbaum waveguide
/// stays strictly positive and numerically stable.
const MIN_CONGESTED_NASAL_AREA_CM2: f32 = 0.025;

/// Sanitizes a floating-point parameter into `[min, max]`, falling back to `fallback` on `NaN`/`Inf`.
#[inline]
fn sanitize(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Smooth raised-cosine spatial bell peaking at `1.0` at `center` and reaching `0.0` at
/// `|u - center| >= half_width`.
#[inline]
fn raised_cosine_bell(u: f32, center: f32, half_width: f32) -> f32 {
    let dist = ((u - center) / half_width).abs();
    if dist < 1.0 {
        f32::midpoint(1.0, (PI * dist).cos())
    } else {
        0.0
    }
}

/// Instantaneous biometric & physiological micro-state perturbing the vocal tract, nasal
/// airway, mucosal hydration, and cardiovascular/neuromuscular drive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiometricState {
    /// Nasal cavity mucosal swelling (`0.0` = clear sinuses, `1.0` = severe head-cold occlusion
    /// producing physical hyponasality on `/m, n, ŋ/`).
    pub sinus_congestion: f32,
    /// Mandibular clenching / gritted teeth (`0.0` = relaxed jaw, `1.0` = tightly clenched jaw
    /// limiting open oral area while keeping tongue and lip gestures active).
    pub jaw_clench: f32,
    /// Vocal-fold and oral mucosal hydration (`0.0` = parched dry throat, `0.8` = well hydrated,
    /// `1.0` = peak mucosal lubrication).
    pub hydration: f32,
    /// Instantaneous cardiac pulse rate in beats per minute (`50.0..=190.0`, default `72.0`).
    pub heart_rate_bpm: f32,
    /// Sympathetic arousal / adrenaline drive (`0.0` = calm, `1.0` = high fight-or-flight arousal
    /// elevating 6–9 Hz physiological tremor, cricothyroid pitch tension, and breath demand).
    pub adrenaline: f32,
    /// Thermoregulatory cold shivering drive (`0.0` = warm, `1.0` = intense 7–10 Hz rhythmic
    /// respiratory and laryngeal shiver bursts).
    pub shiver: f32,
}

impl Default for BiometricState {
    fn default() -> Self {
        Self::healthy()
    }
}

impl BiometricState {
    /// Healthy resting physiological baseline (`72 BPM`, well hydrated, clear sinuses).
    #[must_use]
    pub const fn healthy() -> Self {
        Self {
            sinus_congestion: 0.0,
            jaw_clench: 0.0,
            hydration: 0.8,
            heart_rate_bpm: 72.0,
            adrenaline: 0.0,
            shiver: 0.0,
        }
    }

    /// Severe head cold / rhinitis preset with heavy anterior-middle turbinate nasal occlusion.
    #[must_use]
    pub const fn head_cold() -> Self {
        Self {
            sinus_congestion: 0.88,
            jaw_clench: 0.05,
            hydration: 0.55,
            heart_rate_bpm: 78.0,
            adrenaline: 0.0,
            shiver: 0.0,
        }
    }

    /// Gritted-teeth / clenched-jaw physical tension preset with mild sympathetic arousal.
    #[must_use]
    pub const fn clenched_grit() -> Self {
        Self {
            sinus_congestion: 0.0,
            jaw_clench: 0.85,
            hydration: 0.70,
            heart_rate_bpm: 96.0,
            adrenaline: 0.40,
            shiver: 0.0,
        }
    }

    /// Parched / dehydrated vocal-fold and oral mucosa preset with sticky clicks and rapid fatigue.
    #[must_use]
    pub const fn parched() -> Self {
        Self {
            sinus_congestion: 0.05,
            jaw_clench: 0.10,
            hydration: 0.10,
            heart_rate_bpm: 84.0,
            adrenaline: 0.10,
            shiver: 0.0,
        }
    }

    /// Acute panic / high-adrenaline preset with elevated heart rate (`158 BPM`) and 6–9 Hz tremor.
    #[must_use]
    pub const fn panicked() -> Self {
        Self {
            sinus_congestion: 0.0,
            jaw_clench: 0.25,
            hydration: 0.50,
            heart_rate_bpm: 158.0,
            adrenaline: 0.92,
            shiver: 0.15,
        }
    }

    /// Freezing cold preset with intense 7–10 Hz clonic respiratory/laryngeal shivering bursts.
    #[must_use]
    pub const fn freezing() -> Self {
        Self {
            sinus_congestion: 0.20,
            jaw_clench: 0.35,
            hydration: 0.65,
            heart_rate_bpm: 102.0,
            adrenaline: 0.25,
            shiver: 0.90,
        }
    }

    /// Live running / physical exertion / panting preset scaled continuously by `level`
    /// (`0.0` = healthy resting baseline at `72 BPM`, `1.0` = peak sprinting/panting exertion at
    /// `168 BPM` with sympathetic adrenaline surge, mouth-breathing dryness, mandibular effort
    /// tension, and breathless clonic quiver).
    #[must_use]
    pub fn exertion_preset(level: f32) -> Self {
        let lvl = sanitize(level, 0.0, 1.0, 0.0);
        if lvl <= 0.0 {
            return Self::healthy();
        }
        let lvl_sq = lvl * lvl;
        let exhaust = ((lvl - 0.55) / 0.45).clamp(0.0, 1.0);
        Self {
            sinus_congestion: 0.0,
            jaw_clench: (0.22 * lvl_sq).clamp(0.0, 1.0),
            hydration: (0.80 - 0.42 * lvl - 0.10 * lvl_sq).clamp(0.0, 1.0),
            heart_rate_bpm: (72.0 + 96.0 * lvl).clamp(50.0, 190.0),
            adrenaline: (0.65 * lvl + 0.25 * lvl_sq).clamp(0.0, 1.0),
            shiver: (0.18 * exhaust).clamp(0.0, 1.0),
        }
    }

    /// Clamps every physiological field to its valid physical range, replacing non-finite values
    /// with healthy defaults.
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            sinus_congestion: sanitize(self.sinus_congestion, 0.0, 1.0, 0.0),
            jaw_clench: sanitize(self.jaw_clench, 0.0, 1.0, 0.0),
            hydration: sanitize(self.hydration, 0.0, 1.0, 0.8),
            heart_rate_bpm: sanitize(self.heart_rate_bpm, 50.0, 190.0, 72.0),
            adrenaline: sanitize(self.adrenaline, 0.0, 1.0, 0.0),
            shiver: sanitize(self.shiver, 0.0, 1.0, 0.0),
        }
    }

    /// Smoothly linearly interpolates between `self` and `other` (`t` clamped to `0.0..=1.0`).
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let mix_t = sanitize(t, 0.0, 1.0, 0.0);
        let a = self.clamped();
        let b = other.clamped();
        let mix = |x: f32, y: f32| x + (y - x) * mix_t;
        Self {
            sinus_congestion: mix(a.sinus_congestion, b.sinus_congestion),
            jaw_clench: mix(a.jaw_clench, b.jaw_clench),
            hydration: mix(a.hydration, b.hydration),
            heart_rate_bpm: mix(a.heart_rate_bpm, b.heart_rate_bpm),
            adrenaline: mix(a.adrenaline, b.adrenaline),
            shiver: mix(a.shiver, b.shiver),
        }
    }
}

/// Default exponential physiological slew time constant in seconds (`35 ms`), eliminating
/// step clicks during real-time [`BiometricState`] transitions.
pub const DEFAULT_BIOMETRIC_SLEW_S: f32 = 0.035;

/// Returns `true` when two [`BiometricState`] snapshots are effectively converged.
#[inline]
fn biometric_states_close(a: BiometricState, b: BiometricState) -> bool {
    (a.sinus_congestion - b.sinus_congestion).abs() < 1e-4
        && (a.jaw_clench - b.jaw_clench).abs() < 1e-4
        && (a.hydration - b.hydration).abs() < 1e-4
        && (a.heart_rate_bpm - b.heart_rate_bpm).abs() < 0.025
        && (a.adrenaline - b.adrenaline).abs() < 1e-4
        && (a.shiver - b.shiver).abs() < 1e-4
}

/// Lightweight zero-allocation real-time physiological envelope follower that smoothly slews a
/// live [`BiometricState`] toward a changing target state sample-by-sample without step artifacts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiometricEnvelope {
    current: BiometricState,
    target: BiometricState,
    tau_s: f32,
}

impl Default for BiometricEnvelope {
    fn default() -> Self {
        Self::new(BiometricState::healthy())
    }
}

impl BiometricEnvelope {
    /// Creates a [`BiometricEnvelope`] resting at `initial` with the default `35 ms` slew time
    /// constant ([`DEFAULT_BIOMETRIC_SLEW_S`]).
    #[must_use]
    pub fn new(initial: BiometricState) -> Self {
        Self::with_tau(initial, DEFAULT_BIOMETRIC_SLEW_S)
    }

    /// Creates a [`BiometricEnvelope`] resting at `initial` with an explicit exponential slew time
    /// constant `tau_s` in seconds (clamped to `0.001..=5.0`).
    #[must_use]
    pub fn with_tau(initial: BiometricState, tau_s: f32) -> Self {
        let clean = initial.clamped();
        Self {
            current: clean,
            target: clean,
            tau_s: sanitize(tau_s, 0.001, 5.0, DEFAULT_BIOMETRIC_SLEW_S),
        }
    }

    /// Schedules a smooth transition toward `target` over subsequent [`Self::step`] calls.
    pub fn set_target(&mut self, target: BiometricState) {
        self.target = target.clamped();
    }

    /// Immediately sets both the current and target physiological state without slewing.
    pub fn set_immediate(&mut self, state: BiometricState) {
        let clean = state.clamped();
        self.current = clean;
        self.target = clean;
    }

    /// Updates the exponential slew time constant `tau_s` in seconds (`0.001..=5.0`).
    pub fn set_tau(&mut self, tau_s: f32) {
        self.tau_s = sanitize(tau_s, 0.001, 5.0, DEFAULT_BIOMETRIC_SLEW_S);
    }

    /// Returns the current slewed [`BiometricState`].
    #[must_use]
    pub const fn current(&self) -> BiometricState {
        self.current
    }

    /// Returns the target [`BiometricState`].
    #[must_use]
    pub const fn target(&self) -> BiometricState {
        self.target
    }

    /// Returns the active exponential slew time constant in seconds.
    #[must_use]
    pub const fn tau_s(&self) -> f32 {
        self.tau_s
    }

    /// Advances the physiological state toward [`Self::target`] over timestep `dt_s` (seconds)
    /// and returns the updated instantaneous [`BiometricState`].
    #[inline]
    pub fn step(&mut self, dt_s: f32) -> BiometricState {
        let dt = sanitize(dt_s, 0.0, 10.0, 0.0);
        if dt <= 0.0 || self.current == self.target {
            return self.current;
        }
        let alpha = (1.0 - (-dt / self.tau_s).exp()).clamp(0.0, 1.0);
        let next = self.current.lerp(&self.target, alpha);
        self.current = if biometric_states_close(next, self.target) {
            self.target
        } else {
            next
        };
        self.current
    }
}

/// Physical laryngeal and oral mucosal effects derived from [`BiometricState::hydration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydrationEffects {
    /// Additive offset to the LF glottal shape parameter `Rd` (dry mucosa raises `Rd`/roughness).
    pub rd_offset: f32,
    /// Multiplier on vocal-fold fatigue accumulation rate (`1.0` when well hydrated, up to `~2.8×`
    /// when parched).
    pub fatigue_rate_mult: f32,
    /// Multiplier on oral lip/tongue moisture click amplitude (`1.0` hydrated, louder when sticky).
    pub click_gain_mult: f32,
    /// Mucosal fold adhesion / phonation onset stickiness in `0.0..=1.0`.
    pub onset_stickiness: f32,
    /// Additive glottal aspiration turbulence boost (`0.0..=0.25`) from incomplete dry closure.
    pub aspiration_boost: f32,
}

/// Computes physical vocal-fold and oral mucosal [`HydrationEffects`] from `hydration` (`0.0..=1.0`,
/// where `0.8` is the well-hydrated neutral baseline).
#[must_use]
pub fn hydration_effects(hydration: f32) -> HydrationEffects {
    let h = sanitize(hydration, 0.0, 1.0, 0.8);
    let dry = ((0.8 - h) / 0.8).clamp(0.0, 1.0);
    let wet = ((h - 0.8) / 0.2).clamp(0.0, 1.0);
    let dry_sq = dry * dry;

    HydrationEffects {
        rd_offset: (0.14 * dry + 0.26 * dry_sq - 0.04 * wet).clamp(-0.08, 0.45),
        fatigue_rate_mult: (1.0 + 0.65 * dry + 1.15 * dry_sq - 0.15 * wet).clamp(0.80, 3.0),
        click_gain_mult: (1.0 + 0.80 * dry + 1.40 * dry_sq - 0.15 * wet).clamp(0.80, 3.5),
        onset_stickiness: (0.35 * dry + 0.65 * dry_sq).clamp(0.0, 1.0),
        aspiration_boost: (0.06 * dry + 0.14 * dry_sq).clamp(0.0, 0.25),
    }
}

/// Instantaneous cardiovascular, sympathetic-tremor, and shivering modulation factors applied to
/// laryngeal `F0`, subglottal pressure, respiratory rate, and tremor depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardiacModulation {
    /// Multiplicative instantaneous `F0` ratio (`1.0` = neutral baseline).
    pub f0_ratio: f32,
    /// Multiplicative instantaneous subglottal pressure ratio (`1.0` = neutral baseline).
    pub pressure_ratio: f32,
    /// Multiplier on respiratory breath demand / inhalation rate (`1.0` at resting heart rate).
    pub breath_rate_mult: f32,
    /// Combined physiological neuromuscular tremor depth in `0.0..=1.0`.
    pub tremor_depth: f32,
}

/// Evaluates realistic systolic/diastolic cardiac pulse modulation (Orlikoff & Baken 1989)
/// together with 6–9 Hz sympathetic adrenaline tremor and 7–10 Hz clonic cold-shiver bursts
/// at time `time_s` (seconds).
#[must_use]
pub fn cardiac_modulation(
    time_s: f32,
    heart_rate_bpm: f32,
    adrenaline: f32,
    shiver: f32,
) -> CardiacModulation {
    let t = sanitize(time_s, 0.0, 1.0e9, 0.0);
    let bpm = sanitize(heart_rate_bpm, 50.0, 190.0, 72.0);
    let arousal = sanitize(adrenaline, 0.0, 1.0, 0.0);
    let cold = sanitize(shiver, 0.0, 1.0, 0.0);

    // Windkessel-shaped arterial pulse wave periodic at `bpm / 60.0` Hz:
    // sharp systolic upstroke (`phi ≈ 0.14`) + dicrotic diastolic wave (`phi ≈ 0.42`).
    let cardiac_hz = bpm / 60.0;
    let phase = (t * cardiac_hz).rem_euclid(1.0);
    let systolic_phase = (phase - 0.14) / 0.095;
    let systolic_wave = (-0.5 * systolic_phase * systolic_phase).exp();
    let diastolic_phase = (phase - 0.42) / 0.16;
    let diastolic_wave = 0.32 * (-0.5 * diastolic_phase * diastolic_phase).exp();
    let cardiac_pulse = (systolic_wave + diastolic_wave - 0.36).clamp(-0.5, 1.0);

    let hr_drive = ((bpm - 72.0) / 118.0).clamp(0.0, 1.0);
    let pulse_gain = 0.15 + 0.85 * hr_drive + 0.35 * arousal;
    let cardiac_pitch_delta = 0.009 * pulse_gain * cardiac_pulse;
    let cardiac_pressure_delta = 0.032 * pulse_gain * cardiac_pulse;

    // 6–9 Hz physiological adrenaline tremor (frequency-modulated phase stays bounded in 6.7..8.3 Hz)
    // plus subtle cricothyroid pitch brightening and pressure lift.
    let arousal_wave = (TAU * 7.5 * t + 1.1 * (TAU * 0.7 * t).sin()).sin();
    let arousal_pitch_bias = 0.07 * arousal;
    let arousal_pitch_osc = 0.022 * arousal * arousal_wave;
    let arousal_pressure_bias = 0.08 * arousal;
    let arousal_pressure_osc = 0.045 * arousal * arousal_wave;

    // 7–10 Hz rhythmic respiratory + laryngeal cold-shiver bursts (~1.35 Hz burst cadence).
    let shiver_envelope = 0.45 + 0.55 * f32::midpoint(1.0, (TAU * 1.35 * t).sin()).powi(2);
    let shiver_wave = (TAU * 8.6 * t + 0.8 * (TAU * 0.9 * t).sin()).sin();
    let shiver_signal = shiver_envelope * shiver_wave;
    let shiver_pitch_osc = 0.035 * cold * shiver_signal;
    let shiver_pressure_osc = 0.14 * cold * shiver_signal;

    CardiacModulation {
        f0_ratio: (1.0
            + arousal_pitch_bias
            + cardiac_pitch_delta
            + arousal_pitch_osc
            + shiver_pitch_osc)
            .clamp(0.85, 1.25),
        pressure_ratio: (1.0
            + arousal_pressure_bias
            + cardiac_pressure_delta
            + arousal_pressure_osc
            + shiver_pressure_osc)
            .clamp(0.70, 1.35),
        breath_rate_mult: (1.0 + 0.55 * hr_drive + 0.45 * arousal + 0.35 * cold).clamp(0.85, 2.50),
        tremor_depth: (0.55 * arousal + 0.72 * cold * shiver_envelope + 0.06 * hr_drive)
            .clamp(0.0, 1.0),
    }
}

/// Physically constricts branching `nasal_areas` (ordered velopharyngeal port -> nostrils)
/// according to `congestion` (`0.0..=1.0`), with strongest mucosal swelling across the
/// anterior/middle turbinates (down to `~8%` cross-sectional area at `congestion = 1.0`) while
/// maintaining a strict `> 0.02 cm²` waveguide stability floor.
pub fn apply_nasal_congestion(nasal_areas: &mut [f32], congestion: f32) {
    let len = nasal_areas.len();
    if len == 0 {
        return;
    }
    let level = sanitize(congestion, 0.0, 1.0, 0.0);
    if level <= 0.0 {
        return;
    }

    let last_f = (len - 1).max(1) as f32;
    for (idx, area) in nasal_areas.iter_mut().enumerate() {
        let u = if len == 1 {
            0.65
        } else {
            (idx as f32) / last_f
        };
        // Anterior/middle turbinate engorgement peaks around u = 0.65 along the nasal tract.
        let dist = (u - 0.65) / 0.32;
        let turbinate_bell = (-1.6 * dist * dist).exp();
        let swelling = (0.42 + 0.58 * turbinate_bell).clamp(0.0, 1.0);
        let area_scale = (1.0 - level * 0.92 * swelling).clamp(0.08, 1.0);

        let safe_in = sanitize(*area, MIN_CONGESTED_NASAL_AREA_CM2, 14.0, 1.5);
        *area = (safe_in * area_scale).max(MIN_CONGESTED_NASAL_AREA_CM2);
    }
}

/// Applies mandibular jaw clenching (`clench` in `0.0..=1.0`) to a 44-segment vocal-tract area
/// function, compressing open oral cavity segments `24..43` toward a clamped ceiling proportional
/// to `1.0 - 0.62 * clench` while leaving tight consonant constrictions (`<= 0.38 cm²`) intact.
pub fn apply_jaw_clench(tract_areas: &mut [f32; DEFAULT_TRACT_SEGMENTS], clench: f32) {
    let level = sanitize(clench, 0.0, 1.0, 0.0);
    if level <= 0.0 {
        return;
    }

    let open_ratio = 1.0 - 0.62 * level;
    let jaw_ceiling = 7.25 * open_ratio;

    for (offset, area) in tract_areas[24..43].iter_mut().enumerate() {
        let seg = 24 + offset;
        let current = sanitize(*area, 0.01, 14.0, 2.0);
        // Never alter tight stop closures, fricative grooves, or narrow palatal constrictions.
        let open_mask = ((current - 0.38) / 0.62).clamp(0.0, 1.0);
        if open_mask <= 0.0 {
            continue;
        }

        // Smoothly feather entry (segs 24..25) and exit (segs 41..42) around the mandibular arch.
        let zone_weight = if seg < 26 {
            ((seg - 23) as f32) / 3.0
        } else if seg > 40 {
            1.0 - ((seg - 40) as f32) * 0.20
        } else {
            1.0
        };

        let eff_weight = zone_weight * open_mask;
        let compressed = current * (1.0 - 0.62 * level * eff_weight);
        let eff_ceiling = current + (jaw_ceiling - current) * eff_weight;
        *area = compressed.min(eff_ceiling).max(0.38);
    }
}

/// Biomechanical "Articulatory Setting" (Honikman 1964 / Laver 1980) encoding habitual long-term
/// vocal-tract posture biases that sculpt regional and character accents purely from physics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArticulatorySetting {
    /// Habitual tongue-body retraction/fronting (`-1.0` = fronted bright, `0.0` = neutral,
    /// `+1.0` = retracted dark pharynx).
    pub tongue_backing: f32,
    /// Coronal/alveolar place bias (`-1.0` = postalveolar retracted, `0.0` = neutral alveolar,
    /// `+1.0` = dentalized forward toward upper teeth).
    pub dentalization: f32,
    /// Rhotic bunching strength (`0.0` = non-rhotic British/RP softening, `1.0` = full American
    /// bunched `/ɹ, ɝ/`).
    pub rhoticity: f32,
    /// Habitual lip aperture bias (`-1.0` = spread/retracted lips, `0.0` = neutral,
    /// `+1.0` = protruded/rounded lips).
    pub lip_rounding_bias: f32,
    /// Habitual velopharyngeal lowering / nasal twang bias (`-0.3..=0.5`, `0.0` = neutral).
    pub nasal_bias: f32,
    /// Habitual jaw aperture bias (`-1.0` = tight closed jaw, `0.0` = neutral,
    /// `+1.0` = open resonant jaw).
    pub jaw_bias: f32,
    /// Habitual vertical larynx height setting (`-1.0` = lowered/dark, `0.0` = neutral,
    /// `+1.0` = raised/bright).
    pub larynx_bias: f32,
    /// Habitual lateral velarization (`0.0..=1.0`; enabled at `0.5`).
    pub lateral_velarization: f32,
    /// Multiplier for stop aspiration duration (`0.5..=1.5`, `1.0` = unchanged).
    pub vot_scale: f32,
    /// Voiced excitation bias for speech /h/ (`0.0..=1.0`).
    pub h_voicing: f32,
}

impl Default for ArticulatorySetting {
    fn default() -> Self {
        Self::neutral()
    }
}

impl ArticulatorySetting {
    /// Neutral identity articulatory setting that leaves canonical vocal-tract areas unchanged.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            tongue_backing: 0.0,
            dentalization: 0.0,
            rhoticity: 1.0,
            lip_rounding_bias: 0.0,
            nasal_bias: 0.0,
            jaw_bias: 0.0,
            larynx_bias: 0.0,
            lateral_velarization: 0.0,
            vot_scale: 1.0,
            h_voicing: 0.0,
        }
    }

    /// Clamps every setting parameter to its documented physical bounds.
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            tongue_backing: sanitize(self.tongue_backing, -1.0, 1.0, 0.0),
            dentalization: sanitize(self.dentalization, -1.0, 1.0, 0.0),
            rhoticity: sanitize(self.rhoticity, 0.0, 1.0, 1.0),
            lip_rounding_bias: sanitize(self.lip_rounding_bias, -1.0, 1.0, 0.0),
            nasal_bias: sanitize(self.nasal_bias, -0.3, 0.5, 0.0),
            jaw_bias: sanitize(self.jaw_bias, -1.0, 1.0, 0.0),
            larynx_bias: sanitize(self.larynx_bias, -1.0, 1.0, 0.0),
            lateral_velarization: sanitize(self.lateral_velarization, 0.0, 1.0, 0.0),
            vot_scale: sanitize(self.vot_scale, 0.5, 1.5, 1.0),
            h_voicing: sanitize(self.h_voicing, 0.0, 1.0, 0.0),
        }
    }
}

/// Built-in biomechanical articulatory-setting accent presets grounded in Honikman (1964) and
/// Laver (1980).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccentPreset {
    /// Neutral identity setting leaving canonical MRI vocal-tract postures unmodified.
    #[default]
    Neutral,
    /// General American setting: full bunched rhoticity, relaxed open jaw, subtle mid-back warmth.
    GeneralAmerican,
    /// Non-rhotic Received Pronunciation (RP): softened rhotics, crisp fronted posture, clean oral velum.
    ReceivedPronunciation,
    /// Dark Slavic setting: strong velar/pharyngeal tongue backing, dentalized coronals, deep larynx.
    DarkSlavic,
    /// Nasal Twang setting: habitual velopharyngeal lowering, bright fronted tongue, spread lips, raised larynx.
    NasalTwang,
    /// Crisp French setting: fronted anterior tongue body, active lip protrusion, dentalized coronals.
    CrispFrench,
    /// Gritted Tough setting: tightly restricted jaw, lowered dark larynx, retracted pharynx.
    GrittedTough,
    /// Ukrainian setting: slightly retracted tongue, velarized laterals, shorter VOT, and voiced /h/.
    UkrainianZone,
}

impl AccentPreset {
    /// Returns all eight built-in [`AccentPreset`] variants in canonical order.
    #[must_use]
    pub const fn all() -> [Self; 8] {
        [
            Self::Neutral,
            Self::GeneralAmerican,
            Self::ReceivedPronunciation,
            Self::DarkSlavic,
            Self::NasalTwang,
            Self::CrispFrench,
            Self::GrittedTough,
            Self::UkrainianZone,
        ]
    }

    /// Returns the canonical lowercase slug name for this accent preset.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::GeneralAmerican => "general-american",
            Self::ReceivedPronunciation => "rp",
            Self::DarkSlavic => "dark-slavic",
            Self::NasalTwang => "nasal-twang",
            Self::CrispFrench => "crisp-french",
            Self::GrittedTough => "gritted-tough",
            Self::UkrainianZone => "ukrainian-zone",
        }
    }

    /// Parses an [`AccentPreset`] from a canonical name or common alias (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "neutral" | "default" | "none" => Some(Self::Neutral),
            "general-american" | "general_american" | "american" | "us" | "ga" | "genam" => {
                Some(Self::GeneralAmerican)
            }
            "rp"
            | "received-pronunciation"
            | "received_pronunciation"
            | "british"
            | "uk"
            | "bbc" => Some(Self::ReceivedPronunciation),
            "dark-slavic" | "dark_slavic" | "slavic" | "russian" | "eastern" => {
                Some(Self::DarkSlavic)
            }
            "nasal-twang" | "nasal_twang" | "twang" | "nasal" | "southern" => {
                Some(Self::NasalTwang)
            }
            "crisp-french" | "crisp_french" | "french" | "fr" => Some(Self::CrispFrench),
            "gritted-tough" | "gritted_tough" | "gritted" | "tough" | "grit" => {
                Some(Self::GrittedTough)
            }
            "ukrainian-zone" | "ukrainian_zone" | "ukrainian" | "ukraine" | "ua" => {
                Some(Self::UkrainianZone)
            }
            _ => None,
        }
    }

    /// Returns the biomechanical [`ArticulatorySetting`] vector for this accent preset.
    #[must_use]
    pub const fn setting(self) -> ArticulatorySetting {
        match self {
            Self::Neutral => ArticulatorySetting::neutral(),
            Self::GeneralAmerican => ArticulatorySetting {
                tongue_backing: 0.12,
                dentalization: -0.10,
                rhoticity: 1.0,
                lip_rounding_bias: 0.05,
                nasal_bias: 0.06,
                jaw_bias: 0.22,
                larynx_bias: -0.05,
                ..ArticulatorySetting::neutral()
            },
            Self::ReceivedPronunciation => ArticulatorySetting {
                tongue_backing: -0.18,
                dentalization: 0.10,
                rhoticity: 0.15,
                lip_rounding_bias: -0.18,
                nasal_bias: -0.08,
                jaw_bias: -0.12,
                larynx_bias: 0.12,
                ..ArticulatorySetting::neutral()
            },
            Self::DarkSlavic => ArticulatorySetting {
                tongue_backing: 0.72,
                dentalization: 0.65,
                rhoticity: 0.45,
                lip_rounding_bias: 0.22,
                nasal_bias: -0.05,
                jaw_bias: -0.18,
                larynx_bias: -0.50,
                ..ArticulatorySetting::neutral()
            },
            Self::NasalTwang => ArticulatorySetting {
                tongue_backing: -0.35,
                dentalization: 0.15,
                rhoticity: 0.85,
                lip_rounding_bias: -0.45,
                nasal_bias: 0.36,
                jaw_bias: 0.15,
                larynx_bias: 0.42,
                ..ArticulatorySetting::neutral()
            },
            Self::CrispFrench => ArticulatorySetting {
                tongue_backing: -0.58,
                dentalization: 0.55,
                rhoticity: 0.20,
                lip_rounding_bias: 0.62,
                nasal_bias: 0.18,
                jaw_bias: -0.08,
                larynx_bias: 0.15,
                ..ArticulatorySetting::neutral()
            },
            Self::GrittedTough => ArticulatorySetting {
                tongue_backing: 0.38,
                dentalization: 0.25,
                rhoticity: 0.80,
                lip_rounding_bias: -0.25,
                nasal_bias: -0.10,
                jaw_bias: -0.78,
                larynx_bias: -0.45,
                ..ArticulatorySetting::neutral()
            },
            Self::UkrainianZone => ArticulatorySetting {
                tongue_backing: 0.12,
                dentalization: 0.48,
                rhoticity: 0.35,
                lip_rounding_bias: 0.08,
                nasal_bias: 0.02,
                jaw_bias: 0.05,
                larynx_bias: -0.12,
                lateral_velarization: 1.0,
                vot_scale: 0.72,
                h_voicing: 0.55,
            },
        }
    }
}

/// Smoothly shifts coronal/alveolar constrictions forward toward the upper incisors
/// (`dentalization > 0`) or backward toward the postalveolar zone (`dentalization < 0`) in
/// log-area space across segments `26..42`.
fn shift_coronal_place(tract_areas: &mut [f32; DEFAULT_TRACT_SEGMENTS], dentalization: f32) {
    let snapshot = *tract_areas;
    let max_idx = (DEFAULT_TRACT_SEGMENTS - 1) as f32;

    for (offset, slot) in tract_areas[26..42].iter_mut().enumerate() {
        let seg = 26 + offset;
        let dist = (((seg as f32) - 36.0) / 8.0).abs().min(1.0);
        let weight = f32::midpoint(1.0, (PI * dist).cos());
        let src_pos = ((seg as f32) - 2.2 * dentalization * weight).clamp(0.0, max_idx);

        let idx0 = (src_pos as usize).min(DEFAULT_TRACT_SEGMENTS - 2);
        let idx1 = idx0 + 1;
        let frac = src_pos - (idx0 as f32);

        let a0 = sanitize(snapshot[idx0], 0.01, 14.0, 2.0);
        let a1 = sanitize(snapshot[idx1], 0.01, 14.0, 2.0);
        let log_interp = a0.ln() + (a1.ln() - a0.ln()) * frac;
        *slot = log_interp.exp().clamp(0.01, 14.0);
    }
}

/// Applies biomechanical [`ArticulatorySetting`] sculpting directly onto a 44-segment vocal-tract
/// cross-sectional area function (glottis `0` -> lips `43`) for `phoneme`:
///
/// 1. **Dentalization**: shifts coronal consonant constrictions (`T, D, N, S, Z, L, Sh, Zh`)
///    forward toward the incisors or backward toward the palate.
/// 2. **Rhoticity softening**: relaxes bunched `/ɹ, ɝ/` constrictions and sublingual pockets
///    toward a central vowel posture for non-rhotic accents.
/// 3. **Tongue-body backing/fronting**: perturbs pharyngeal vs. palatal cavities in log-area space
///    to physically darken (`F2` down) or brighten (`F2` up) resonance.
/// 4. **Larynx height**, **jaw aperture**, and **lip rounding/spreading** biases preserving tight
///    consonant seals and safe vowel Reynolds floors (`>= 0.36 cm²`).
pub fn apply_articulatory_setting(
    tract_areas: &mut [f32; DEFAULT_TRACT_SEGMENTS],
    phoneme: Phoneme,
    setting: &ArticulatorySetting,
) {
    let s = setting.clamped();
    let is_identity = s.tongue_backing.abs() < 1e-6
        && s.dentalization.abs() < 1e-6
        && s.rhoticity > 1.0 - 1e-6
        && s.lip_rounding_bias.abs() < 1e-6
        && s.jaw_bias.abs() < 1e-6
        && s.larynx_bias.abs() < 1e-6;
    if is_identity {
        return;
    }

    let is_coronal = matches!(
        phoneme,
        Phoneme::T
            | Phoneme::D
            | Phoneme::N
            | Phoneme::S
            | Phoneme::Z
            | Phoneme::L
            | Phoneme::Sh
            | Phoneme::Zh
    );
    if is_coronal && s.dentalization.abs() > 1e-5 {
        shift_coronal_place(tract_areas, s.dentalization);
    }

    let is_rhotic = matches!(phoneme, Phoneme::R | Phoneme::Er);
    let rhotic_soften = (1.0 - s.rhoticity).clamp(0.0, 1.0);
    let is_vowel = phoneme.is_vowel();
    let inv_last = 1.0 / ((DEFAULT_TRACT_SEGMENTS - 1) as f32);

    for (idx, slot) in tract_areas.iter_mut().enumerate() {
        let u = (idx as f32) * inv_last;
        let base_area = sanitize(*slot, 0.01, 14.0, 2.0);
        let mut log_area = base_area.ln();

        // Keep tight consonant seals (< 0.05 cm²) closed under vocalic posture biases.
        let open_mask = ((base_area - 0.05) / 0.25).clamp(0.0, 1.0);

        // Non-rhotic softening relaxes bunched /r, ɝ/ toward a neutral central vowel tube.
        if is_rhotic && rhotic_soften > 1e-4 {
            let neutral_area = if idx < 5 {
                1.12 + 0.22 * (idx as f32)
            } else {
                2.58
            };
            let blend = (rhotic_soften * 0.82).clamp(0.0, 0.85);
            log_area = log_area * (1.0 - blend) + neutral_area.ln() * blend;
        }

        // Tongue-body backing (+1 = narrow pharynx + open front -> lower F2) vs. fronting (-1).
        if s.tongue_backing.abs() > 1e-5 {
            let back_w = raised_cosine_bell(u, 0.33, 0.21);
            let front_w = raised_cosine_bell(u, 0.71, 0.18);
            log_area += (-0.42 * back_w + 0.32 * front_w) * s.tongue_backing * open_mask;
        }

        // Habitual larynx height setting scales lower hypopharynx (u < 0.42).
        if s.larynx_bias.abs() > 1e-5 && u < 0.42 {
            let taper = 1.0 - (u / 0.42);
            log_area += -0.28 * s.larynx_bias * taper * taper * open_mask;
        }

        // Habitual mandibular jaw aperture bias across oral cavity (preserving consonant seals).
        if s.jaw_bias.abs() > 1e-5 {
            let jaw_w = raised_cosine_bell(u, 0.76, 0.24);
            let jaw_mask = if s.jaw_bias < 0.0 {
                ((base_area - 0.36) / 0.64).clamp(0.0, 1.0)
            } else {
                open_mask
            };
            log_area += 0.42 * s.jaw_bias * jaw_w * jaw_mask;
        }

        // Habitual lip rounding (+1 narrows/protrudes exit) vs. spreading (-1 widens exit).
        if s.lip_rounding_bias.abs() > 1e-5 && u > 0.80 {
            let lip_t = ((u - 0.80) / 0.20).clamp(0.0, 1.0);
            let lip_w = lip_t * lip_t * (3.0 - 2.0 * lip_t);
            log_area += -0.52 * s.lip_rounding_bias * lip_w * open_mask;
        }

        let floor = if is_vowel { 0.36 } else { 0.01 };
        *slot = log_area.exp().clamp(floor, 14.0);
    }
}

/// Applies the habitual velopharyngeal lowering / nasal twang bias from `setting` onto
/// `base_velum`, returning a clamped velum opening in `0.0..=1.0`.
#[must_use]
pub fn accent_velum_bias(base_velum: f32, setting: &ArticulatorySetting) -> f32 {
    let base = sanitize(base_velum, 0.0, 1.0, 0.0);
    let nasal_offset = sanitize(setting.nasal_bias, -0.3, 0.5, 0.0);
    (base + nasal_offset).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::area_tables::mri_area_table;
    use crate::tract::DEFAULT_NASAL_SEGMENTS;

    #[test]
    fn biometric_state_defaults_presets_and_clamping() {
        let def = BiometricState::default();
        assert_eq!(def, BiometricState::healthy());
        assert!((def.hydration - 0.8).abs() < 1e-6);
        assert!((def.heart_rate_bpm - 72.0).abs() < 1e-6);

        let presets = [
            BiometricState::healthy(),
            BiometricState::head_cold(),
            BiometricState::clenched_grit(),
            BiometricState::parched(),
            BiometricState::panicked(),
            BiometricState::freezing(),
        ];
        for state in presets {
            assert_eq!(state, state.clamped());
        }

        assert!(BiometricState::head_cold().sinus_congestion > 0.75);
        assert!(BiometricState::clenched_grit().jaw_clench > 0.75);
        assert!(BiometricState::parched().hydration < 0.20);
        assert!(BiometricState::panicked().heart_rate_bpm > 140.0);
        assert!(BiometricState::panicked().adrenaline > 0.80);
        assert!(BiometricState::freezing().shiver > 0.80);

        let dirty = BiometricState {
            sinus_congestion: 4.0,
            jaw_clench: -2.0,
            hydration: f32::NAN,
            heart_rate_bpm: 300.0,
            adrenaline: f32::INFINITY,
            shiver: -0.5,
        }
        .clamped();
        assert!((dirty.sinus_congestion - 1.0).abs() < 1e-6);
        assert!(dirty.jaw_clench.abs() < 1e-6);
        assert!((dirty.hydration - 0.8).abs() < 1e-6);
        assert!((dirty.heart_rate_bpm - 190.0).abs() < 1e-6);
        assert!(dirty.adrenaline.abs() < 1e-6);
        assert!(dirty.shiver.abs() < 1e-6);

        let mid = BiometricState::healthy().lerp(&BiometricState::panicked(), 0.5);
        assert!((mid.heart_rate_bpm - 115.0).abs() < 1e-4);
        assert!((mid.adrenaline - 0.46).abs() < 1e-4);
    }

    #[test]
    fn hydration_effects_monotonically_worsen_when_parched() {
        let hydrated = hydration_effects(0.8);
        assert!(hydrated.rd_offset.abs() < 1e-6);
        assert!((hydrated.fatigue_rate_mult - 1.0).abs() < 1e-6);
        assert!((hydrated.click_gain_mult - 1.0).abs() < 1e-6);
        assert!(hydrated.onset_stickiness.abs() < 1e-6);
        assert!(hydrated.aspiration_boost.abs() < 1e-6);

        let mild = hydration_effects(0.4);
        let parched = hydration_effects(0.0);
        assert!(parched.rd_offset > mild.rd_offset && mild.rd_offset > hydrated.rd_offset);
        assert!(
            parched.fatigue_rate_mult > mild.fatigue_rate_mult
                && mild.fatigue_rate_mult > hydrated.fatigue_rate_mult
        );
        assert!(
            parched.click_gain_mult > mild.click_gain_mult
                && mild.click_gain_mult > hydrated.click_gain_mult
        );
        assert!(
            parched.onset_stickiness > mild.onset_stickiness
                && mild.onset_stickiness > hydrated.onset_stickiness
        );
        assert!(
            parched.aspiration_boost > mild.aspiration_boost
                && mild.aspiration_boost > hydrated.aspiration_boost
        );

        // Non-finite input falls back cleanly to healthy 0.8 baseline.
        let fallback = hydration_effects(f32::NAN);
        assert!((fallback.fatigue_rate_mult - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cardiac_modulation_is_periodic_and_responds_to_arousal_and_shiver() {
        for &bpm in &[60.0_f32, 90.0_f32, 120.0_f32] {
            let period = 60.0 / bpm;
            for step in 0..8 {
                let t = (step as f32) * 0.11;
                let a = cardiac_modulation(t, bpm, 0.0, 0.0);
                let b = cardiac_modulation(t + period, bpm, 0.0, 0.0);
                assert!(
                    (a.f0_ratio - b.f0_ratio).abs() < 1e-4,
                    "cardiac F0 not periodic at {bpm} BPM: {} vs {}",
                    a.f0_ratio,
                    b.f0_ratio
                );
                assert!(
                    (a.pressure_ratio - b.pressure_ratio).abs() < 1e-4,
                    "cardiac pressure not periodic at {bpm} BPM: {} vs {}",
                    a.pressure_ratio,
                    b.pressure_ratio
                );
            }

            // Systolic upstroke (phase 0.14) exceeds late diastole (phase 0.85).
            let systole = cardiac_modulation(0.14 * period, bpm, 0.0, 0.0);
            let diastole = cardiac_modulation(0.85 * period, bpm, 0.0, 0.0);
            assert!(systole.f0_ratio > diastole.f0_ratio);
            assert!(systole.pressure_ratio > diastole.pressure_ratio);
        }

        let calm = cardiac_modulation(0.25, 72.0, 0.0, 0.0);
        let panicked = cardiac_modulation(0.25, 160.0, 0.9, 0.0);
        let freezing = cardiac_modulation(0.25, 95.0, 0.1, 0.95);
        assert!(panicked.breath_rate_mult > calm.breath_rate_mult + 0.5);
        assert!(panicked.tremor_depth > calm.tremor_depth + 0.4);
        assert!(freezing.tremor_depth > calm.tremor_depth + 0.3);
        assert!(panicked.f0_ratio > calm.f0_ratio);
    }

    #[test]
    fn nasal_congestion_constricts_turbinates_safely() {
        let mut baseline = [0.0_f32; DEFAULT_NASAL_SEGMENTS];
        for (idx, area) in baseline.iter_mut().enumerate() {
            let x = (idx as f32) / ((DEFAULT_NASAL_SEGMENTS - 1) as f32);
            *area = if x < 0.25 {
                1.2 + x * 3.2
            } else if x < 0.75 {
                2.0
            } else {
                (2.0 - (x - 0.75) * 4.4).max(0.45)
            };
        }

        // Zero congestion leaves nasal areas bit-exact unchanged.
        let mut clear = baseline;
        apply_nasal_congestion(&mut clear, 0.0);
        for i in 0..DEFAULT_NASAL_SEGMENTS {
            assert_eq!(clear[i].to_bits(), baseline[i].to_bits());
        }

        // Full congestion narrows anterior/middle turbinates (~seg 18) down to ~8% while keeping > 0.02 cm².
        let mut congested = baseline;
        apply_nasal_congestion(&mut congested, 1.0);
        for (idx, &a) in congested.iter().enumerate() {
            assert!(
                a.is_finite() && a > 0.02,
                "congested nasal seg {idx} fell below stability floor: {a}"
            );
            assert!(a <= baseline[idx] + 1e-6);
        }
        let turbinate_ratio = congested[18] / baseline[18];
        let posterior_ratio = congested[0] / baseline[0];
        assert!(
            (0.06..=0.12).contains(&turbinate_ratio),
            "expected ~8% area at turbinates, got ratio {turbinate_ratio}"
        );
        assert!(
            turbinate_ratio < posterior_ratio * 0.35,
            "expected strongest swelling at anterior/middle turbinates ({turbinate_ratio}) vs posterior ({posterior_ratio})"
        );

        // Edge cases: empty and 1-element slices never panic.
        apply_nasal_congestion(&mut [], 1.0);
        let mut single = [1.5_f32];
        apply_nasal_congestion(&mut single, 1.0);
        assert!(single[0] > 0.02 && single[0] < 0.25);
    }

    #[test]
    fn jaw_clench_compresses_oral_cavity_without_destroying_consonants() {
        let ah_base = *mri_area_table(Phoneme::Ah);
        let mut ah_zero = ah_base;
        apply_jaw_clench(&mut ah_zero, 0.0);
        for i in 0..DEFAULT_TRACT_SEGMENTS {
            assert_eq!(ah_zero[i].to_bits(), ah_base[i].to_bits());
        }

        let mut ah_clenched = ah_base;
        apply_jaw_clench(&mut ah_clenched, 1.0);
        // Pharynx (0..24) and outer lip rim (43) are untouched.
        for i in 0..24 {
            assert_eq!(ah_clenched[i].to_bits(), ah_base[i].to_bits());
        }
        assert_eq!(ah_clenched[43].to_bits(), ah_base[43].to_bits());
        // Core open oral cavity (segs 26..41) is compressed strongly (~38% of original).
        for seg in 26..41 {
            assert!(
                ah_clenched[seg] < ah_base[seg] * 0.45,
                "expected strong jaw compression on /a/ seg {seg}: {} vs {}",
                ah_clenched[seg],
                ah_base[seg]
            );
            assert!(ah_clenched[seg] >= 0.38);
        }

        // Tight consonant constrictions (/p/ lips and /s/ alveolar groove) remain completely intact.
        let stop_base = *mri_area_table(Phoneme::P);
        let mut stop_clenched = stop_base;
        apply_jaw_clench(&mut stop_clenched, 1.0);
        for seg in 40..DEFAULT_TRACT_SEGMENTS {
            assert_eq!(
                stop_clenched[seg].to_bits(),
                stop_base[seg].to_bits(),
                "/p/ bilabial seal altered at seg {seg}"
            );
        }

        let fric_base = *mri_area_table(Phoneme::S);
        let mut fric_clenched = fric_base;
        apply_jaw_clench(&mut fric_clenched, 1.0);
        for seg in 33..=38 {
            assert_eq!(
                fric_clenched[seg].to_bits(),
                fric_base[seg].to_bits(),
                "/s/ groove altered at seg {seg}"
            );
        }
    }

    #[test]
    fn accent_presets_roundtrip_names_and_neutral_identity() {
        for preset in AccentPreset::all() {
            assert_eq!(AccentPreset::from_name(preset.as_str()), Some(preset));
            let setting = preset.setting();
            assert_eq!(setting, setting.clamped());
        }
        assert_eq!(
            AccentPreset::from_name("BRITISH"),
            Some(AccentPreset::ReceivedPronunciation)
        );
        assert_eq!(
            AccentPreset::from_name("dark_slavic"),
            Some(AccentPreset::DarkSlavic)
        );
        assert_eq!(
            AccentPreset::from_name("French"),
            Some(AccentPreset::CrispFrench)
        );
        assert_eq!(
            AccentPreset::from_name("tough"),
            Some(AccentPreset::GrittedTough)
        );
        assert_eq!(AccentPreset::from_name("unknown-accent"), None);

        // Neutral setting is an exact identity transform on areas and velum.
        let schwa = *mri_area_table(Phoneme::Schwa);
        let mut neutral_areas = schwa;
        apply_articulatory_setting(
            &mut neutral_areas,
            Phoneme::Schwa,
            &AccentPreset::Neutral.setting(),
        );
        for i in 0..DEFAULT_TRACT_SEGMENTS {
            assert_eq!(neutral_areas[i].to_bits(), schwa[i].to_bits());
        }
        assert!((accent_velum_bias(0.25, &AccentPreset::Neutral.setting()) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn ukrainian_zone_alias_and_setting_parameters_are_valid() {
        assert_eq!(
            AccentPreset::from_name("Ukrainian-Zone"),
            Some(AccentPreset::UkrainianZone)
        );
        assert_eq!(
            AccentPreset::from_name("UA"),
            Some(AccentPreset::UkrainianZone)
        );
        assert_eq!(AccentPreset::UkrainianZone.as_str(), "ukrainian-zone");
        assert_eq!(
            AccentPreset::all().last(),
            Some(&AccentPreset::UkrainianZone)
        );

        let setting = AccentPreset::UkrainianZone.setting();
        assert!((-1.0..=1.0).contains(&setting.tongue_backing));
        assert!((-1.0..=1.0).contains(&setting.dentalization));
        assert!((0.0..=1.0).contains(&setting.rhoticity));
        assert!((-1.0..=1.0).contains(&setting.lip_rounding_bias));
        assert!((-0.3..=0.5).contains(&setting.nasal_bias));
        assert!((-1.0..=1.0).contains(&setting.jaw_bias));
        assert!((-1.0..=1.0).contains(&setting.larynx_bias));
        assert!(setting.tongue_backing > 0.0 && setting.tongue_backing < 0.3);
        assert_eq!(setting.lateral_velarization, 1.0);
        assert_eq!(setting.vot_scale, 0.72);
        assert!(setting.h_voicing > 0.0 && setting.h_voicing <= 1.0);
        assert_eq!(setting, setting.clamped());

        let out_of_bounds = ArticulatorySetting {
            lateral_velarization: 2.0,
            vot_scale: -1.0,
            h_voicing: f32::NAN,
            ..setting
        }
        .clamped();
        assert_eq!(out_of_bounds.lateral_velarization, 1.0);
        assert_eq!(out_of_bounds.vot_scale, 0.5);
        assert_eq!(out_of_bounds.h_voicing, 0.0);

        let opposite = ArticulatorySetting {
            lateral_velarization: -1.0,
            vot_scale: 2.0,
            h_voicing: 2.0,
            ..setting
        }
        .clamped();
        assert_eq!(opposite.lateral_velarization, 0.0);
        assert_eq!(opposite.vot_scale, 1.5);
        assert_eq!(opposite.h_voicing, 1.0);

        let nonfinite = ArticulatorySetting {
            lateral_velarization: f32::INFINITY,
            vot_scale: f32::NAN,
            h_voicing: f32::NEG_INFINITY,
            ..setting
        }
        .clamped();
        assert_eq!(nonfinite.lateral_velarization, 0.0);
        assert_eq!(nonfinite.vot_scale, 1.0);
        assert_eq!(nonfinite.h_voicing, 0.0);

        let mut neutral_areas = *mri_area_table(Phoneme::Ah);
        let mut backed_areas = neutral_areas;
        apply_articulatory_setting(
            &mut neutral_areas,
            Phoneme::Ah,
            &ArticulatorySetting::neutral(),
        );
        apply_articulatory_setting(
            &mut backed_areas,
            Phoneme::Ah,
            &ArticulatorySetting {
                tongue_backing: setting.tongue_backing,
                ..ArticulatorySetting::neutral()
            },
        );
        assert!(backed_areas[14] < neutral_areas[14]);
    }

    #[test]
    fn articulatory_setting_sculpts_backing_lips_rhoticity_dentalization_and_velum() {
        let schwa = *mri_area_table(Phoneme::Schwa);

        // DarkSlavic backs tongue (narrower pharynx seg 14, wider front seg 31) vs CrispFrench.
        let mut slavic = schwa;
        let mut french = schwa;
        apply_articulatory_setting(
            &mut slavic,
            Phoneme::Schwa,
            &AccentPreset::DarkSlavic.setting(),
        );
        apply_articulatory_setting(
            &mut french,
            Phoneme::Schwa,
            &AccentPreset::CrispFrench.setting(),
        );
        assert!(
            slavic[14] < french[14] * 0.75,
            "expected DarkSlavic narrower pharynx than CrispFrench: {} vs {}",
            slavic[14],
            french[14]
        );
        assert!(
            slavic[31] > french[31] * 1.25,
            "expected DarkSlavic wider front cavity than CrispFrench: {} vs {}",
            slavic[31],
            french[31]
        );

        // CrispFrench rounds lips relative to spread NasalTwang.
        let mut twang = schwa;
        apply_articulatory_setting(
            &mut twang,
            Phoneme::Schwa,
            &AccentPreset::NasalTwang.setting(),
        );
        assert!(
            french[43] < twang[43] * 0.70,
            "expected CrispFrench rounded lips ({}) narrower than NasalTwang ({})",
            french[43],
            twang[43]
        );

        // Non-rhotic RP softens bunched /ɝ/ constriction (seg 26 opens) vs rhotic GeneralAmerican.
        let mut british_er = *mri_area_table(Phoneme::Er);
        let mut american_er = *mri_area_table(Phoneme::Er);
        apply_articulatory_setting(
            &mut british_er,
            Phoneme::Er,
            &AccentPreset::ReceivedPronunciation.setting(),
        );
        apply_articulatory_setting(
            &mut american_er,
            Phoneme::Er,
            &AccentPreset::GeneralAmerican.setting(),
        );
        assert!(
            british_er[26] > american_er[26] * 1.8,
            "expected RP non-rhotic softening at seg 26: british={} american={}",
            british_er[26],
            american_er[26]
        );

        // Dentalization shifts /t/ coronal constriction forward toward upper incisors (seg 39).
        let mut dental_t = *mri_area_table(Phoneme::T);
        let mut retro_t = *mri_area_table(Phoneme::T);
        let dental_setting = ArticulatorySetting {
            dentalization: 0.85,
            ..ArticulatorySetting::neutral()
        };
        let retro_setting = ArticulatorySetting {
            dentalization: -0.85,
            ..ArticulatorySetting::neutral()
        };
        apply_articulatory_setting(&mut dental_t, Phoneme::T, &dental_setting);
        apply_articulatory_setting(&mut retro_t, Phoneme::T, &retro_setting);
        assert!(
            dental_t[39] < retro_t[39] * 0.2,
            "expected dentalized /t/ tighter anteriorly at seg 39: dental={} retro={}",
            dental_t[39],
            retro_t[39]
        );

        // NasalTwang lowers velum noticeably while keeping output clamped in 0.0..=1.0.
        let twang_velum = accent_velum_bias(0.0, &AccentPreset::NasalTwang.setting());
        assert!((0.26..=0.5).contains(&twang_velum));
        assert!((accent_velum_bias(0.95, &AccentPreset::NasalTwang.setting()) - 1.0).abs() < 1e-6);
        assert!(accent_velum_bias(0.0, &AccentPreset::GrittedTough.setting()).abs() < 1e-6);
    }

    #[test]
    fn exertion_preset_scales_heart_rate_adrenaline_dryness_and_shiver() {
        let rest = BiometricState::exertion_preset(0.0);
        assert_eq!(rest, BiometricState::healthy());
        assert_eq!(
            BiometricState::exertion_preset(-0.5),
            BiometricState::healthy()
        );
        assert_eq!(
            BiometricState::exertion_preset(f32::NAN),
            BiometricState::healthy()
        );

        let jog = BiometricState::exertion_preset(0.5);
        let sprint = BiometricState::exertion_preset(1.0);
        assert_eq!(jog, jog.clamped());
        assert_eq!(sprint, sprint.clamped());
        assert_eq!(BiometricState::exertion_preset(2.5), sprint);

        // Heart rate elevates smoothly from 72 BPM -> 120 BPM -> 168 BPM.
        assert!((rest.heart_rate_bpm - 72.0).abs() < 1e-5);
        assert!((jog.heart_rate_bpm - 120.0).abs() < 1e-4);
        assert!((sprint.heart_rate_bpm - 168.0).abs() < 1e-4);

        // Adrenaline surges, hydration drops (dryness), and exhausted shiver engages at high level.
        assert!(sprint.adrenaline > jog.adrenaline && jog.adrenaline > rest.adrenaline);
        assert!(sprint.hydration < jog.hydration && jog.hydration < rest.hydration);
        assert!(sprint.shiver > 0.10 && rest.shiver.abs() < 1e-6);
        assert!(sprint.jaw_clench > jog.jaw_clench);

        // Lerp between resting and sprinting stays monotonic and exact at endpoints.
        assert_eq!(rest.lerp(&sprint, 0.0), rest);
        assert_eq!(rest.lerp(&sprint, 1.0), sprint);
        let quarter = rest.lerp(&sprint, 0.25);
        assert!((quarter.heart_rate_bpm - 96.0).abs() < 1e-4);
        assert!(quarter.adrenaline > rest.adrenaline && quarter.adrenaline < sprint.adrenaline);
    }

    #[test]
    fn biometric_envelope_slews_smoothly_without_step_discontinuities() {
        let mut env = BiometricEnvelope::default();
        assert_eq!(env.current(), BiometricState::healthy());
        assert!((env.tau_s() - DEFAULT_BIOMETRIC_SLEW_S).abs() < 1e-6);

        let target = BiometricState::exertion_preset(1.0);
        env.set_target(target);
        assert_eq!(env.target(), target);

        let dt = 1.0 / 44_100.0;
        let mut prev_hr = env.current().heart_rate_bpm;
        let mut max_step_hr = 0.0_f32;
        // Step for 35 ms (one tau = 1543 samples): should cross ~63% smoothly without spikes.
        for _ in 0..1_543 {
            let cur = env.step(dt);
            let delta = (cur.heart_rate_bpm - prev_hr).abs();
            assert!(cur.heart_rate_bpm >= prev_hr - 1e-5);
            max_step_hr = max_step_hr.max(delta);
            prev_hr = cur.heart_rate_bpm;
        }
        assert!(
            max_step_hr < 0.15,
            "excessive per-sample heart-rate step: {max_step_hr}"
        );
        let expected_1tau = 72.0 + (168.0 - 72.0) * (1.0 - (-1.0_f32).exp());
        assert!(
            (env.current().heart_rate_bpm - expected_1tau).abs() < 0.5,
            "expected ~{expected_1tau:.2} BPM at 1 tau, got {:.2}",
            env.current().heart_rate_bpm
        );

        // Stepping another 350 ms (~10 tau) converges cleanly to exact target.
        for _ in 0..15_435 {
            let _ = env.step(dt);
        }
        assert_eq!(env.current(), target);

        // Immediate update snaps both current and target without waiting.
        let cold = BiometricState::head_cold();
        env.set_immediate(cold);
        assert_eq!(env.current(), cold);
        assert_eq!(env.target(), cold);
    }
}
