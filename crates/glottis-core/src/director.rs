//! Physical acting director: emotion presets, expressive vocal states, singing pitch locks,
//! close-mic/far-field acoustics, and time-stamped keyframe interpolation tracks.

use crate::profile::SpeakerProfile;
use crate::prosody::{
    DiphthongKind, DiscourseMelody, EventDirectorMod, NEUTRAL_MIC_DISTANCE_M, ScheduledPhoneme,
};

/// Canonical expressive acting presets mapped to physical vocal-tract and glottal motor parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmotionPreset {
    /// Balanced conversational baseline with neutral larynx, effort, and mic distance.
    #[default]
    Neutral,
    /// Deep lowered larynx, false-fold gravel/subharmonic engagement, and firm broadcast crispness.
    GravellyAuthority,
    /// Close-mic proximity, low vocal effort, relaxed epilarynx, and soft breathy delivery.
    IntimateWhisper,
    /// High vocal effort, strong epilaryngeal twang projection, raised larynx, and crisp articulation.
    UrgentShout,
    /// Low vocal effort, heavy respiratory exertion, sluggish articulators, and weary larynx drop.
    Exhausted,
    /// Tense raised larynx, strong 4–8 Hz emotional voice tremor, and breathless exertion.
    Terrified,
    /// Stable covered larynx, singer's formant epilaryngeal ring, warm smile, and singing vibrato.
    WarmSinging,
}

impl EmotionPreset {
    /// Returns all seven built-in [`EmotionPreset`] variants in canonical order.
    #[must_use]
    pub const fn all() -> [Self; 7] {
        [
            Self::Neutral,
            Self::GravellyAuthority,
            Self::IntimateWhisper,
            Self::UrgentShout,
            Self::Exhausted,
            Self::Terrified,
            Self::WarmSinging,
        ]
    }

    /// Returns the canonical short tag name for this emotion preset.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::GravellyAuthority => "authority",
            Self::IntimateWhisper => "whisper",
            Self::UrgentShout => "shout",
            Self::Exhausted => "exhausted",
            Self::Terrified => "terrified",
            Self::WarmSinging => "singing",
        }
    }

    /// Parses an emotion preset from a short tag or canonical name (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "neutral" | "default" | "normal" => Some(Self::Neutral),
            "authority" | "gravelly-authority" | "gravelly_authority" | "gravelly" => {
                Some(Self::GravellyAuthority)
            }
            "whisper" | "intimate-whisper" | "intimate_whisper" | "intimate" => {
                Some(Self::IntimateWhisper)
            }
            "shout" | "urgent-shout" | "urgent_shout" | "urgent" | "yell" => {
                Some(Self::UrgentShout)
            }
            "exhausted" | "tired" | "weary" => Some(Self::Exhausted),
            "terrified" | "fear" | "scared" | "panicked" => Some(Self::Terrified),
            "singing" | "warm-singing" | "warm_singing" | "sing" | "warm" => {
                Some(Self::WarmSinging)
            }
            _ => None,
        }
    }

    /// Converts this preset into its physical [`DirectorState`] parameter vector.
    #[must_use]
    pub fn to_state(self) -> DirectorState {
        EventDirectorMod::from_emotion_name(self.name())
            .map_or_else(DirectorState::neutral, DirectorState::from_event_mod)
    }
}

/// Instantaneous physical acting & spatial-recording control state applied on top of a base
/// [`SpeakerProfile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectorState {
    /// Dynamic larynx height offset (`-1.0` = deeply lowered/dark, `0.0` = neutral, `+1.0` = raised/bright).
    pub larynx_height_offset: f32,
    /// Epilaryngeal tube narrowing / "twang" offset (`-0.5..=1.0`, `0.0` = neutral).
    pub epilarynx_twang_offset: f32,
    /// False-fold engagement (`0.0..=1.0`) boosting gravel, subharmonic diplophonia, and asymmetry.
    pub false_fold_engagement: f32,
    /// Vocal effort drive (`0.0` = whisper-soft, `0.5` = neutral, `1.0` = shout) scaling pressure, `F0` lift, and `Rd`.
    pub effort: f32,
    /// Lip rounding vs. smiling polarity (`-1.0` = protruding/dark, `+1.0` = smiling tract shortening).
    pub smile: f32,
    /// Emotional 4–8 Hz laryngeal/respiratory voice tremor (`0.0..=1.0`).
    pub tremor: f32,
    /// Singing cricothyroid vibrato depth in semitones (`0.0..=1.5`).
    pub vibrato_depth: f32,
    /// Articulator stiffness multiplier (`0.4` = slurred/exhausted, `1.0` = neutral, `1.6` = broadcast-crisp).
    pub precision: f32,
    /// Speaker-to-microphone distance in meters (`0.05` = close proximity, `0.35` = studio neutral, `20.0` = far-field Lombard).
    pub mic_distance_m: f32,
    /// Speaker head azimuth relative to microphone in degrees (`-180.0..=180.0`, `0.0` = on-axis).
    pub head_angle_deg: f32,
    /// Physical respiratory exertion / panting drive (`0.0..=1.0`).
    pub exertion: f32,
    /// Optional musical singing target pitch in Hz (`Some(hz)` locks `F0`, engages vibrato & singer's formant twang).
    pub sing_f0_hz: Option<f32>,
    /// Laver (1980) phonation tension offset (`-1.0` = slack/breathy, `0.0` = neutral, `+1.0` = tense/pressed).
    pub register_tension: f32,
    /// Dynamic velopharyngeal nasality offset (`-0.5` = denasal, `0.0` = neutral, `+0.5` = nasal mask).
    pub nasality: f32,
}

impl Default for DirectorState {
    fn default() -> Self {
        Self::neutral()
    }
}

impl DirectorState {
    /// Returns the neutral identity [`DirectorState`] that leaves a base [`SpeakerProfile`] unmodified.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            larynx_height_offset: 0.0,
            epilarynx_twang_offset: 0.0,
            false_fold_engagement: 0.0,
            effort: 0.5,
            smile: 0.0,
            tremor: 0.0,
            vibrato_depth: 0.0,
            precision: 1.0,
            mic_distance_m: NEUTRAL_MIC_DISTANCE_M,
            head_angle_deg: 0.0,
            exertion: 0.0,
            sing_f0_hz: None,
            register_tension: 0.0,
            nasality: 0.0,
        }
    }

    /// Returns a specialized Tuvan *Kargyraa* subharmonic throat-singing [`DirectorState`]
    /// locked to `drone_f0_hz` (deeply lowered larynx, strong ventricular false-fold engagement,
    /// and firm subglottal effort).
    #[must_use]
    pub const fn tuvan_kargyraa(drone_f0_hz: f32) -> Self {
        let f0 = if drone_f0_hz.is_finite() {
            drone_f0_hz.clamp(45.0, 1200.0)
        } else {
            65.0
        };
        Self {
            larynx_height_offset: -0.75,
            epilarynx_twang_offset: 0.25,
            false_fold_engagement: 0.90,
            effort: 0.78,
            smile: -0.35,
            tremor: 0.0,
            vibrato_depth: 0.0,
            precision: 1.10,
            mic_distance_m: NEUTRAL_MIC_DISTANCE_M,
            head_angle_deg: 0.0,
            exertion: 0.0,
            sing_f0_hz: Some(f0),
            register_tension: 0.45,
            nasality: 0.0,
        }
    }

    /// Returns a specialized Tuvan *Sygyt* whistle-overtone throat-singing [`DirectorState`]
    /// locked to `drone_f0_hz` (strong epilaryngeal twang narrowing, bright smiling front cavity,
    /// and high articulatory precision for resonant upper-harmonic focus).
    #[must_use]
    pub const fn tuvan_sygit(drone_f0_hz: f32) -> Self {
        let f0 = if drone_f0_hz.is_finite() {
            drone_f0_hz.clamp(45.0, 1200.0)
        } else {
            130.0
        };
        Self {
            larynx_height_offset: 0.15,
            epilarynx_twang_offset: 0.85,
            false_fold_engagement: 0.0,
            effort: 0.72,
            smile: 0.45,
            tremor: 0.0,
            vibrato_depth: 0.0,
            precision: 1.45,
            mic_distance_m: NEUTRAL_MIC_DISTANCE_M,
            head_angle_deg: 0.0,
            exertion: 0.0,
            sing_f0_hz: Some(f0),
            register_tension: 0.50,
            nasality: 0.0,
        }
    }

    /// Clamps every parameter to its documented physical bounds.
    #[must_use]
    pub fn clamped(self) -> Self {
        let cf = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            larynx_height_offset: cf(self.larynx_height_offset, -1.0, 1.0, 0.0),
            epilarynx_twang_offset: cf(self.epilarynx_twang_offset, -0.5, 1.0, 0.0),
            false_fold_engagement: cf(self.false_fold_engagement, 0.0, 1.0, 0.0),
            effort: cf(self.effort, 0.0, 1.0, 0.5),
            smile: cf(self.smile, -1.0, 1.0, 0.0),
            tremor: cf(self.tremor, 0.0, 1.0, 0.0),
            vibrato_depth: cf(self.vibrato_depth, 0.0, 1.5, 0.0),
            precision: cf(self.precision, 0.4, 1.6, 1.0),
            mic_distance_m: cf(self.mic_distance_m, 0.05, 20.0, NEUTRAL_MIC_DISTANCE_M),
            head_angle_deg: cf(self.head_angle_deg, -180.0, 180.0, 0.0),
            exertion: cf(self.exertion, 0.0, 1.0, 0.0),
            sing_f0_hz: self.sing_f0_hz.and_then(|hz| {
                if hz.is_finite() {
                    Some(hz.clamp(45.0, 1200.0))
                } else {
                    None
                }
            }),
            register_tension: cf(self.register_tension, -1.0, 1.0, 0.0),
            nasality: cf(self.nasality, -0.5, 0.5, 0.0),
        }
    }

    /// Converts an [`EventDirectorMod`] from the prosody timeline into a [`DirectorState`].
    #[must_use]
    pub const fn from_event_mod(m: EventDirectorMod) -> Self {
        Self {
            larynx_height_offset: m.larynx_height,
            epilarynx_twang_offset: m.twang,
            false_fold_engagement: m.false_fold_engagement,
            effort: m.effort,
            smile: m.smile,
            tremor: m.tremor,
            vibrato_depth: m.vibrato_depth,
            precision: m.precision,
            mic_distance_m: m.mic_distance_m,
            head_angle_deg: m.head_angle_deg,
            exertion: m.exertion,
            sing_f0_hz: m.sing_f0_hz,
            register_tension: m.register_tension,
            nasality: m.nasality,
        }
    }

    /// Converts this [`DirectorState`] into a lightweight [`EventDirectorMod`].
    #[must_use]
    pub const fn to_event_mod(self) -> EventDirectorMod {
        let mut out = EventDirectorMod::neutral();
        out.larynx_height = self.larynx_height_offset;
        out.twang = self.epilarynx_twang_offset;
        out.false_fold_engagement = self.false_fold_engagement;
        out.effort = self.effort;
        out.smile = self.smile;
        out.tremor = self.tremor;
        out.vibrato_depth = self.vibrato_depth;
        out.precision = self.precision;
        out.mic_distance_m = self.mic_distance_m;
        out.head_angle_deg = self.head_angle_deg;
        out.exertion = self.exertion;
        out.sing_f0_hz = self.sing_f0_hz;
        out.register_tension = self.register_tension;
        out.nasality = self.nasality;
        out.diphthong = DiphthongKind::None;
        out.discourse_melody = DiscourseMelody::Normal;
        out.prominence = 0.75;
        out.is_syllabic = false;
        out
    }

    /// Smoothly linearly interpolates between `self` and `other` (`t` clamped to `0.0..=1.0`),
    /// using musical log-frequency portamento when both endpoints specify `sing_f0_hz`.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let sing_f0_hz = match (self.sing_f0_hz, other.sing_f0_hz) {
            (Some(a), Some(b)) => Some((a * (b / a).powf(t)).clamp(45.0, 1200.0)),
            (Some(a), None) => (t < 0.5).then_some(a),
            (None, Some(b)) => (t >= 0.5).then_some(b),
            (None, None) => None,
        };
        Self {
            larynx_height_offset: mix(self.larynx_height_offset, other.larynx_height_offset),
            epilarynx_twang_offset: mix(self.epilarynx_twang_offset, other.epilarynx_twang_offset),
            false_fold_engagement: mix(self.false_fold_engagement, other.false_fold_engagement),
            effort: mix(self.effort, other.effort),
            smile: mix(self.smile, other.smile),
            tremor: mix(self.tremor, other.tremor),
            vibrato_depth: mix(self.vibrato_depth, other.vibrato_depth),
            precision: mix(self.precision, other.precision),
            mic_distance_m: mix(self.mic_distance_m, other.mic_distance_m),
            head_angle_deg: mix(self.head_angle_deg, other.head_angle_deg),
            exertion: mix(self.exertion, other.exertion),
            sing_f0_hz,
            register_tension: mix(self.register_tension, other.register_tension),
            nasality: mix(self.nasality, other.nasality),
        }
    }

    /// Applies this acting & acoustic [`DirectorState`] onto `base`, returning a physically
    /// modulated [`SpeakerProfile`].
    ///
    /// Applying [`DirectorState::neutral`] is an exact identity transform on `base`.
    #[must_use]
    pub fn apply_to_profile(&self, base: &SpeakerProfile) -> SpeakerProfile {
        let s = self.clamped();
        let mut out = base.clone();

        // 1. Larynx height & smile modulate vocal-tract length and lip flare eigenmode.
        out.anatomy.larynx_height =
            (base.anatomy.larynx_height + s.larynx_height_offset).clamp(-1.0, 1.0);
        let tract_scale = (1.0 - 0.07 * s.larynx_height_offset) * (1.0 - 0.045 * s.smile);
        out.anatomy.tract_length_cm =
            (base.anatomy.tract_length_cm * tract_scale).clamp(10.5, 34.0);
        out.anatomy.tract_eigenmodes[3] =
            (base.anatomy.tract_eigenmodes[3] + 0.25 * s.smile).clamp(-0.5, 0.5);

        // 2. Close-mic proximity boost (< 0.25 m) vs. far-field Lombard reflex (> 1.2 m).
        let prox = if s.mic_distance_m < 0.25 {
            ((0.25 - s.mic_distance_m) / 0.20).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let far = if s.mic_distance_m > 1.2 {
            ((s.mic_distance_m / 1.2).ln() / (20.0_f32 / 1.2).ln()).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if prox > 0.0 {
            out.anatomy.chest_resonance =
                (base.anatomy.chest_resonance + 0.25 * prox).clamp(0.0, 1.0);
            out.anatomy.timbre_eq_db[0] += 3.5 * prox;
            out.anatomy.timbre_eq_db[1] += 2.0 * prox;
            out.anatomy.room_mix = (base.anatomy.room_mix * (1.0 - 0.5 * prox)).clamp(0.0, 0.4);
        }
        if far > 0.0 {
            out.anatomy.room_mix = (out.anatomy.room_mix + 0.22 * far).clamp(0.0, 0.4);
            out.anatomy.timbre_eq_db[6] -= 2.5 * far;
            out.anatomy.timbre_eq_db[7] -= 4.5 * far;
        }

        // 3. Head azimuth off-axis high-frequency shadowing (0 deg = on-axis).
        let off_axis = (s.head_angle_deg.abs() / 180.0).clamp(0.0, 1.0);
        if off_axis > 0.0 {
            out.anatomy.timbre_eq_db[4] -= 1.5 * off_axis;
            out.anatomy.timbre_eq_db[5] -= 3.5 * off_axis;
            out.anatomy.timbre_eq_db[6] -= 6.5 * off_axis;
            out.anatomy.timbre_eq_db[7] -= 9.5 * off_axis;
            out.anatomy.room_mix = (out.anatomy.room_mix + 0.10 * off_axis).clamp(0.0, 0.4);
        }

        // 4. Epilarynx twang projection (plus singer's formant ring & far-field Lombard boost).
        let sing_twang = if s.sing_f0_hz.is_some() { 0.22 } else { 0.0 };
        let lombard_twang = 0.28 * far;
        out.anatomy.epilarynx_twang =
            (base.anatomy.epilarynx_twang + s.epilarynx_twang_offset + sing_twang + lombard_twang)
                .clamp(0.0, 1.0);

        // 5. False-fold engagement drives gravel, subharmonic diplophonia, and fold asymmetry.
        if s.false_fold_engagement > 0.0 {
            out.habits.gravel =
                (base.habits.gravel + 0.58 * s.false_fold_engagement).clamp(0.0, 1.0);
            out.habits.subharmonic =
                (base.habits.subharmonic + 0.42 * s.false_fold_engagement).clamp(0.0, 1.0);
            out.anatomy.asymmetry =
                (base.anatomy.asymmetry + 0.14 * s.false_fold_engagement).clamp(0.0, 0.5);
        }

        // 6. Vocal effort + Lombard reflex modulate pressure drive, glottal Rd, breathiness, and F0.
        let lombard_effort = 0.35 * far;
        let effort_delta = (s.effort - 0.5 + lombard_effort).clamp(-0.5, 0.5);
        out.habits.vocal_effort = (base.habits.vocal_effort + effort_delta).clamp(0.0, 1.0);
        out.habits.glottal_rd = (base.habits.glottal_rd - 0.55 * effort_delta).clamp(0.35, 2.5);
        out.habits.breathiness =
            (base.habits.breathiness - 0.14 * effort_delta + 0.18 * s.exertion).clamp(0.02, 0.45);

        // 7. Singing pitch lock + vibrato, or spoken effort/larynx F0 lift.
        if let Some(sing_hz) = s.sing_f0_hz {
            out.habits.base_f0_hz = sing_hz;
            let sing_vib = s.vibrato_depth.max(0.45);
            out.habits.vibrato_depth = (base.habits.vibrato_depth + sing_vib).clamp(0.0, 1.5);
        } else {
            let f0_lift_st = effort_delta * 3.2 + 0.8 * s.larynx_height_offset.max(0.0);
            if f0_lift_st.abs() > 1e-6 {
                out.habits.base_f0_hz =
                    (base.habits.base_f0_hz * 2.0_f32.powf(f0_lift_st / 12.0)).clamp(45.0, 600.0);
            }
            out.habits.vibrato_depth =
                (base.habits.vibrato_depth + s.vibrato_depth).clamp(0.0, 1.5);
        }

        // 8. Emotional voice tremor, articulator precision, and respiratory exertion.
        if s.tremor > 0.0 {
            out.habits.tremor_amount = (base.habits.tremor_amount + s.tremor).clamp(0.0, 1.0);
            out.habits.jitter_amount =
                (base.habits.jitter_amount + 0.008 * s.tremor).clamp(0.002, 0.03);
            out.habits.shimmer_amount =
                (base.habits.shimmer_amount + 0.015 * s.tremor).clamp(0.005, 0.06);
        }
        out.habits.articulator_stiffness_hz =
            (base.habits.articulator_stiffness_hz * s.precision).clamp(8.0, 48.0);
        if s.exertion > 0.0 {
            out.anatomy.glottal_rest_area_cm2 =
                (base.anatomy.glottal_rest_area_cm2 + 0.014 * s.exertion).clamp(0.005, 0.065);
            out.habits.shimmer_amount =
                (out.habits.shimmer_amount + 0.018 * s.exertion).clamp(0.005, 0.06);
            out.habits.fatigue_rate =
                (base.habits.fatigue_rate + 0.30 * s.exertion).clamp(0.0, 1.0);
        }

        // 9. Phonation register tension & dynamic velopharyngeal nasality bias.
        out.habits.phonation_tension =
            (out.habits.phonation_tension + s.register_tension).clamp(-1.0, 1.0);
        out.anatomy.nasal_coupling_bias =
            (out.anatomy.nasal_coupling_bias + s.nasality).clamp(-0.5, 0.5);

        out
    }
}

/// Coupled four-axis neuromuscular acting synergy mapping continuous affective and
/// interpersonal drives onto coordinated laryngeal, supraglottal, articulatory, and
/// respiratory motor commands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuromuscularSynergy {
    /// Physiological activation (`-1.0` = calm/weary, `0.0` = neutral, `+1.0` = urgent/electrified).
    pub arousal: f32,
    /// Facial/affective warmth (`-1.0` = cold/stern, `0.0` = neutral, `+1.0` = smiling/warm).
    pub warmth: f32,
    /// Interpersonal stance (`-1.0` = hesitant/intimate, `0.0` = neutral, `+1.0` = commanding/resonant).
    pub dominance: f32,
    /// Ventricular false-fold constriction and vocal grit drive (`0.0..=1.0`).
    pub vocal_grit: f32,
}

impl Default for NeuromuscularSynergy {
    fn default() -> Self {
        Self::neutral()
    }
}

impl NeuromuscularSynergy {
    /// Returns the strictly neutral synergy vector (`0.0, 0.0, 0.0, 0.0`).
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            arousal: 0.0,
            warmth: 0.0,
            dominance: 0.0,
            vocal_grit: 0.0,
        }
    }

    /// Sanitizes non-finite inputs to `0.0` and clamps every axis to its valid physical range.
    #[must_use]
    pub fn clamped(self) -> Self {
        let clamp_signed = |v: f32| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        let clamp_unit = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        Self {
            arousal: clamp_signed(self.arousal),
            warmth: clamp_signed(self.warmth),
            dominance: clamp_signed(self.dominance),
            vocal_grit: clamp_unit(self.vocal_grit),
        }
    }

    /// Maps these four coupled physiological axes cohesively onto a physical [`DirectorState`].
    ///
    /// [`NeuromuscularSynergy::neutral`] maps identically to [`DirectorState::neutral`].
    #[must_use]
    pub fn to_director_state(self) -> DirectorState {
        let syn = self.clamped();
        let arousal = syn.arousal;
        let warmth = syn.warmth;
        let dom = syn.dominance;
        let grit = syn.vocal_grit;

        let larynx_height_offset =
            (0.34 * arousal + 0.14 * warmth - 0.36 * dom - 0.16 * grit).clamp(-1.0, 1.0);
        let epilarynx_twang_offset =
            (0.42 * arousal + 0.24 * dom + 0.10 * warmth.max(0.0) + 0.14 * grit).clamp(-0.5, 1.0);
        let drive_grit = 0.18 * (arousal - 0.35).max(0.0) * (0.5 + 0.5 * dom.max(0.0));
        let false_fold_engagement = (grit + drive_grit).clamp(0.0, 1.0);
        let effort = (0.5 + 0.36 * arousal + 0.16 * dom + 0.06 * grit).clamp(0.0, 1.0);
        let smile = (0.80 * warmth - 0.12 * dom).clamp(-1.0, 1.0);
        let anxious_tremor = (arousal - 0.25).max(0.0) * (-dom).max(0.0) * 0.72;
        let weary_tremor = (-arousal - 0.55).max(0.0) * 0.28;
        let tremor = (anxious_tremor + weary_tremor).clamp(0.0, 1.0);
        let precision =
            (1.0 + 0.28 * arousal + 0.20 * dom - 0.08 * grit * (-arousal).max(0.0)).clamp(0.4, 1.6);
        let register_tension =
            (0.42 * arousal - 0.18 * warmth + 0.22 * dom + 0.26 * grit).clamp(-1.0, 1.0);
        let mic_distance_m =
            (NEUTRAL_MIC_DISTANCE_M * 2.0_f32.powf(0.55 * arousal + 0.75 * dom)).clamp(0.08, 2.5);
        let exertion =
            (0.55 * (-arousal - 0.40).max(0.0) + 0.45 * (arousal - 0.60).max(0.0)).clamp(0.0, 1.0);

        DirectorState {
            larynx_height_offset,
            epilarynx_twang_offset,
            false_fold_engagement,
            effort,
            smile,
            tremor,
            vibrato_depth: 0.0,
            precision,
            mic_distance_m,
            head_angle_deg: 0.0,
            exertion,
            sing_f0_hz: None,
            register_tension,
            nasality: 0.0,
        }
    }

    /// Applies this neuromuscular synergy onto `profile`, coupling laryngeal/tract acting controls
    /// together with `vowel_space_expansion` and `prosodic_dynamics`.
    #[must_use]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    pub fn apply_synergy_to_profile(&self, profile: &SpeakerProfile) -> SpeakerProfile {
        let s = self.clamped();
        let mut out = s.to_director_state().apply_to_profile(profile);

        let vspace_delta = 0.16 * s.arousal + 0.06 * s.dominance + 0.04 * s.warmth;
        out.anatomy.vowel_space_expansion =
            (profile.anatomy.vowel_space_expansion + vspace_delta).clamp(0.75, 1.25);

        let dyn_delta = 0.30 * s.arousal + 0.14 * s.warmth + 0.10 * s.dominance;
        out.habits.prosodic_dynamics =
            (profile.habits.prosodic_dynamics + dyn_delta).clamp(0.4, 1.8);

        out
    }
}

/// Time-stamped animation curve of `(time_s, DirectorState)` keyframes with smooth linear
/// interpolation for expressive mid-utterance acting transitions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DirectorTrack {
    keyframes: Vec<(f32, DirectorState)>,
}

impl DirectorTrack {
    /// Creates an empty [`DirectorTrack`] (evaluates to [`DirectorState::neutral`]).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keyframes: Vec::new(),
        }
    }

    /// Creates a constant [`DirectorTrack`] holding `state` for all timestamps.
    #[must_use]
    pub fn constant(state: DirectorState) -> Self {
        Self {
            keyframes: vec![(0.0, state.clamped())],
        }
    }

    /// Builds a [`DirectorTrack`] from unsorted `(time_s, DirectorState)` keyframes, clamping
    /// timestamps to `>= 0.0` and sorting chronologically.
    #[must_use]
    pub fn from_keyframes(keyframes: Vec<(f32, DirectorState)>) -> Self {
        let mut track = Self::new();
        for (t_s, state) in keyframes {
            track.add_keyframe(t_s, state);
        }
        track
    }

    /// Builds a smooth [`DirectorTrack`] directly from a scheduled phoneme timeline carrying
    /// inline [`EventDirectorMod`] tags.
    #[must_use]
    pub fn from_scheduled(scheduled: &[ScheduledPhoneme]) -> Self {
        let mut track = Self::new();
        let mut prev_state: Option<DirectorState> = None;
        let mut prev_t = 0.0_f32;

        for seg in scheduled {
            let state = DirectorState::from_event_mod(seg.director).clamped();
            match prev_state {
                None => {
                    track.add_keyframe(seg.start_s, state);
                    prev_state = Some(state);
                    prev_t = seg.start_s;
                }
                Some(last) if last != state => {
                    // Hold previous state until shortly before the change, then ramp smoothly.
                    let ramp = 0.035_f32.min((seg.start_s - prev_t) * 0.5);
                    if ramp > 1e-4 && seg.start_s - ramp > prev_t + 1e-4 {
                        track.add_keyframe(seg.start_s - ramp, last);
                    }
                    track.add_keyframe(seg.start_s, state);
                    prev_state = Some(state);
                    prev_t = seg.start_s;
                }
                Some(_) => {}
            }
        }
        track
    }

    /// Inserts a keyframe at `t_s` (clamped to `>= 0.0`), maintaining chronological order.
    /// Replaces an existing keyframe if one already exists within `1e-5` seconds.
    pub fn add_keyframe(&mut self, t_s: f32, state: DirectorState) {
        let t = t_s.max(0.0);
        let clamped = state.clamped();
        if let Some(existing) = self
            .keyframes
            .iter_mut()
            .find(|(kt, _)| (*kt - t).abs() < 1e-5)
        {
            existing.1 = clamped;
            return;
        }
        let insert_idx = self.keyframes.partition_point(|(kt, _)| *kt < t);
        self.keyframes.insert(insert_idx, (t, clamped));
    }

    /// Returns the sorted `(time_s, DirectorState)` keyframes in this track.
    #[must_use]
    pub fn keyframes(&self) -> &[(f32, DirectorState)] {
        &self.keyframes
    }

    /// Returns `true` if this track has no keyframes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.keyframes.is_empty()
    }

    /// Evaluates the interpolated [`DirectorState`] at time `t_s` in seconds.
    #[must_use]
    pub fn evaluate(&self, t_s: f32) -> DirectorState {
        let Some(&(first_t, first_state)) = self.keyframes.first() else {
            return DirectorState::neutral();
        };
        if t_s <= first_t || self.keyframes.len() == 1 {
            return first_state;
        }
        if let Some(&(last_t, last_state)) = self.keyframes.last()
            && t_s >= last_t
        {
            return last_state;
        }

        let hi_idx = self.keyframes.partition_point(|(kt, _)| *kt <= t_s);
        let lo_idx = hi_idx.saturating_sub(1);
        let (t0, s0) = self.keyframes[lo_idx];
        let (t1, s1) = self.keyframes[hi_idx];
        let span = (t1 - t0).max(1e-6);
        let frac = ((t_s - t0) / span).clamp(0.0, 1.0);
        s0.lerp(&s1, frac)
    }

    /// Applies `state` onto `base`, returning a physically modulated [`SpeakerProfile`].
    #[must_use]
    #[allow(clippy::unused_self)]
    pub fn apply_to_profile(&self, base: &SpeakerProfile, state: &DirectorState) -> SpeakerProfile {
        state.apply_to_profile(base)
    }

    /// Convenience helper evaluating the track at `t_s` and applying it to `base`.
    #[must_use]
    pub fn evaluate_profile(&self, base: &SpeakerProfile, t_s: f32) -> SpeakerProfile {
        let state = self.evaluate(t_s);
        self.apply_to_profile(base, &state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::{Phoneme, PhonemeEvent, Utterance, schedule_utterance};

    #[test]
    fn emotion_presets_parse_and_match_event_director_mod() {
        for preset in EmotionPreset::all() {
            let name = preset.name();
            assert_eq!(EmotionPreset::from_name(name), Some(preset));
            let state = preset.to_state();
            let ev_mod = EventDirectorMod::from_emotion_name(name).expect("matching event mod");
            assert_eq!(DirectorState::from_event_mod(ev_mod), state);
            assert_eq!(state.clamped(), state);
        }
        assert_eq!(
            EmotionPreset::from_name("Gravelly-Authority"),
            Some(EmotionPreset::GravellyAuthority)
        );
        assert_eq!(
            EmotionPreset::from_name("INTIMATE_WHISPER"),
            Some(EmotionPreset::IntimateWhisper)
        );
        assert_eq!(
            EmotionPreset::from_name("urgent-shout"),
            Some(EmotionPreset::UrgentShout)
        );
        assert_eq!(
            EmotionPreset::from_name("warm-singing"),
            Some(EmotionPreset::WarmSinging)
        );
        assert!(EmotionPreset::from_name("unknown").is_none());
    }

    #[test]
    fn neutral_director_state_is_exact_identity_on_profile() {
        let base = SpeakerProfile::gravelly_veteran();
        let track = DirectorTrack::new();
        let neutral = track.evaluate(0.5);
        assert_eq!(neutral, DirectorState::neutral());
        let applied = track.apply_to_profile(&base, &neutral);
        assert_eq!(applied, base);
    }

    #[test]
    fn director_track_smoothly_interpolates_keyframes() {
        let whisper = EmotionPreset::IntimateWhisper.to_state();
        let shout = EmotionPreset::UrgentShout.to_state();
        let track = DirectorTrack::from_keyframes(vec![(2.0, shout), (0.0, whisper)]);

        assert_eq!(track.evaluate(-0.5), whisper);
        assert_eq!(track.evaluate(0.0), whisper);
        assert_eq!(track.evaluate(3.0), shout);

        let mid = track.evaluate(1.0);
        assert!((mid.effort - f32::midpoint(whisper.effort, shout.effort)).abs() < 1e-5);
        assert!(
            (mid.epilarynx_twang_offset
                - f32::midpoint(whisper.epilarynx_twang_offset, shout.epilarynx_twang_offset))
            .abs()
                < 1e-5
        );
        assert!(
            (mid.larynx_height_offset
                - f32::midpoint(whisper.larynx_height_offset, shout.larynx_height_offset))
            .abs()
                < 1e-5
        );
    }

    #[test]
    fn apply_to_profile_models_emotions_proximity_lombard_angle_and_singing() {
        let base = SpeakerProfile::neutral_male();
        let track = DirectorTrack::new();

        // GravellyAuthority lowers larynx, boosts gravel/subharmonic, sharpens precision.
        let auth = track.apply_to_profile(&base, &EmotionPreset::GravellyAuthority.to_state());
        assert!(auth.anatomy.larynx_height < base.anatomy.larynx_height);
        assert!(auth.anatomy.tract_length_cm > base.anatomy.tract_length_cm);
        assert!(auth.habits.gravel > base.habits.gravel + 0.25);
        assert!(auth.habits.subharmonic > base.habits.subharmonic + 0.15);
        assert!(auth.habits.articulator_stiffness_hz > base.habits.articulator_stiffness_hz);

        // Exhausted lowers stiffness & effort, raises exertion breathiness.
        let exh = track.apply_to_profile(&base, &EmotionPreset::Exhausted.to_state());
        assert!(exh.habits.articulator_stiffness_hz < base.habits.articulator_stiffness_hz);
        assert!(exh.habits.breathiness > base.habits.breathiness);
        assert!(exh.habits.vocal_effort < base.habits.vocal_effort);

        // Terrified raises larynx and drives emotional tremor.
        let terr = track.apply_to_profile(&base, &EmotionPreset::Terrified.to_state());
        assert!(terr.anatomy.larynx_height > base.anatomy.larynx_height + 0.4);
        assert!(terr.habits.tremor_amount > 0.6);

        // Close-mic proximity warms low-frequency chest/EQ; far-field Lombard boosts effort & rolls off HF.
        let mut close_s = DirectorState::neutral();
        close_s.mic_distance_m = 0.08;
        let close_p = track.apply_to_profile(&base, &close_s);
        assert!(close_p.anatomy.timbre_eq_db[0] > 2.0);
        assert!(close_p.anatomy.chest_resonance > base.anatomy.chest_resonance);

        let mut far_s = DirectorState::neutral();
        far_s.mic_distance_m = 10.0;
        let far_p = track.apply_to_profile(&base, &far_s);
        assert!(far_p.habits.vocal_effort > base.habits.vocal_effort);
        assert!(far_p.anatomy.epilarynx_twang > base.anatomy.epilarynx_twang);
        assert!(far_p.anatomy.timbre_eq_db[7] < -2.0);

        // Off-axis head angle attenuates upper EQ bands.
        let mut off_s = DirectorState::neutral();
        off_s.head_angle_deg = 90.0;
        let off_p = track.apply_to_profile(&base, &off_s);
        assert!(off_p.anatomy.timbre_eq_db[7] < -4.0);

        // Singing locks F0, engages vibrato & singer's formant twang.
        let mut sing_s = DirectorState::neutral();
        sing_s.sing_f0_hz = Some(220.0);
        let sing_p = track.apply_to_profile(&base, &sing_s);
        assert!((sing_p.habits.base_f0_hz - 220.0).abs() < 1e-4);
        assert!(sing_p.habits.vibrato_depth >= 0.45);
        assert!(sing_p.anatomy.epilarynx_twang > base.anatomy.epilarynx_twang + 0.15);
    }

    #[test]
    fn singing_portamento_interpolates_logarithmically_in_semitones() {
        let mut a = DirectorState::neutral();
        a.sing_f0_hz = Some(220.0); // A3
        let mut b = DirectorState::neutral();
        b.sing_f0_hz = Some(440.0); // A4 (one octave above)
        let mid = a.lerp(&b, 0.5);
        let expected_half_octave = 220.0 * 2.0_f32.sqrt();
        assert!((mid.sing_f0_hz.expect("mid pitch") - expected_half_octave).abs() < 1e-3);
    }

    #[test]
    fn builds_smooth_track_from_scheduled_phonemes() {
        let base = SpeakerProfile::neutral_male();
        let mut shout_mod = EventDirectorMod::from_emotion_name("shout").expect("shout");
        shout_mod.sing_f0_hz = Some(330.0);
        let utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.25),
                PhonemeEvent::with_duration(Phoneme::Ee, 0.85, 0.25).with_director(shout_mod),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &base.habits);
        let track = DirectorTrack::from_scheduled(&sched);
        assert!(track.keyframes().len() >= 2);
        let s_start = track.evaluate(0.01);
        let s_end = track.evaluate(sched[1].start_s + 0.01);
        assert!((s_start.effort - 0.5).abs() < 1e-4);
        assert!((s_end.effort - 0.95).abs() < 1e-4);
        assert!((s_end.sing_f0_hz.expect("sing hz") - 330.0).abs() < 1e-3);
    }

    #[test]
    fn register_tension_and_nasality_propagate_clamp_and_interpolate() {
        let base = SpeakerProfile::neutral_male();

        // Out-of-bounds values clamp cleanly to physical ranges.
        let mut extreme = DirectorState::neutral();
        extreme.register_tension = 2.5;
        extreme.nasality = -1.2;
        let clamped = extreme.clamped();
        assert!((clamped.register_tension - 1.0).abs() < 1e-6);
        assert!((clamped.nasality - (-0.5)).abs() < 1e-6);

        // `EventDirectorMod` round-trip preserves register_tension and nasality.
        let mut ev_mod = EventDirectorMod::neutral();
        ev_mod.register_tension = 0.55;
        ev_mod.nasality = 0.25;
        let from_mod = DirectorState::from_event_mod(ev_mod);
        assert!((from_mod.register_tension - 0.55).abs() < 1e-6);
        assert!((from_mod.nasality - 0.25).abs() < 1e-6);
        let back_mod = from_mod.to_event_mod();
        assert!((back_mod.register_tension - 0.55).abs() < 1e-6);
        assert!((back_mod.nasality - 0.25).abs() < 1e-6);

        // `apply_to_profile` additively modulates phonation_tension & nasal_coupling_bias with clamping.
        let applied = from_mod.apply_to_profile(&base);
        let expected_tension = (base.habits.phonation_tension + 0.55).clamp(-1.0, 1.0);
        let expected_nasality = (base.anatomy.nasal_coupling_bias + 0.25).clamp(-0.5, 0.5);
        assert!((applied.habits.phonation_tension - expected_tension).abs() < 1e-6);
        assert!((applied.anatomy.nasal_coupling_bias - expected_nasality).abs() < 1e-6);

        let applied_clamped = extreme.apply_to_profile(&base);
        assert!((applied_clamped.habits.phonation_tension - 1.0).abs() < 1e-6);
        assert!((applied_clamped.anatomy.nasal_coupling_bias - (-0.5)).abs() < 1e-6);

        // Keyframe track interpolation linearly interpolates both parameters.
        let mut start_s = DirectorState::neutral();
        start_s.register_tension = -0.4;
        start_s.nasality = -0.2;
        let mut end_s = DirectorState::neutral();
        end_s.register_tension = 0.8;
        end_s.nasality = 0.4;
        let track = DirectorTrack::from_keyframes(vec![(0.0, start_s), (1.0, end_s)]);
        let mid = track.evaluate(0.5);
        assert!((mid.register_tension - 0.2).abs() < 1e-5);
        assert!((mid.nasality - 0.1).abs() < 1e-5);
    }

    #[test]
    fn neuromuscular_synergy_maps_axes_and_couples_vowel_space_and_prosodic_dynamics() {
        let base = SpeakerProfile::neutral_male();

        // Neutral synergy is an exact identity on DirectorState and SpeakerProfile.
        let neutral = NeuromuscularSynergy::neutral();
        assert_eq!(neutral.to_director_state(), DirectorState::neutral());
        assert_eq!(neutral.apply_synergy_to_profile(&base), base);

        // Urgent commanding synergy expands vowel space, prosodic dynamics, effort, twang, and precision.
        let urgent = NeuromuscularSynergy {
            arousal: 0.85,
            warmth: 0.20,
            dominance: 0.70,
            vocal_grit: 0.45,
        };
        let urgent_state = urgent.to_director_state();
        assert_eq!(urgent_state.clamped(), urgent_state);
        assert!(urgent_state.effort > 0.85);
        assert!(urgent_state.epilarynx_twang_offset > 0.50);
        assert!(urgent_state.false_fold_engagement > 0.45);
        assert!(urgent_state.precision > 1.30);
        assert!(urgent_state.register_tension > 0.50);
        assert!(urgent_state.mic_distance_m > NEUTRAL_MIC_DISTANCE_M);

        let urgent_prof = urgent.apply_synergy_to_profile(&base);
        assert!(
            urgent_prof.anatomy.vowel_space_expansion > base.anatomy.vowel_space_expansion + 0.12
        );
        assert!(urgent_prof.habits.prosodic_dynamics > base.habits.prosodic_dynamics + 0.25);
        assert!(urgent_prof.habits.gravel > base.habits.gravel + 0.20);

        // Exhausted intimate synergy compresses vowel space, softens precision/effort, and pulls mic closer.
        let weary = NeuromuscularSynergy {
            arousal: -0.85,
            warmth: 0.40,
            dominance: -0.75,
            vocal_grit: 0.0,
        };
        let weary_state = weary.to_director_state();
        assert!(weary_state.effort < 0.20);
        assert!(weary_state.precision < 0.70);
        assert!(weary_state.smile > 0.30);
        assert!(weary_state.mic_distance_m < 0.20);
        assert!(weary_state.register_tension < -0.45);

        let weary_prof = weary.apply_synergy_to_profile(&base);
        assert!(
            weary_prof.anatomy.vowel_space_expansion < base.anatomy.vowel_space_expansion - 0.10
        );
        assert!(weary_prof.habits.prosodic_dynamics < base.habits.prosodic_dynamics - 0.20);

        // High arousal + low dominance induces physiological 4-8 Hz voice tremor.
        let fearful = NeuromuscularSynergy {
            arousal: 0.90,
            warmth: -0.30,
            dominance: -0.85,
            vocal_grit: 0.0,
        };
        assert!(fearful.to_director_state().tremor > 0.35);

        // Non-finite and out-of-bounds inputs clamp safely without NaN propagation.
        let wild = NeuromuscularSynergy {
            arousal: f32::NAN,
            warmth: 5.0,
            dominance: -3.0,
            vocal_grit: 2.0,
        }
        .clamped();
        assert!(wild.arousal.abs() < 1e-6);
        assert!((wild.warmth - 1.0).abs() < 1e-6);
        assert!((wild.dominance - (-1.0)).abs() < 1e-6);
        assert!((wild.vocal_grit - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tuvan_kargyraa_and_sygit_presets_configure_physical_throat_singing_states() {
        let base = SpeakerProfile::neutral_male();

        let karg = DirectorState::tuvan_kargyraa(65.0);
        assert_eq!(karg.clamped(), karg);
        assert!((karg.larynx_height_offset - (-0.75)).abs() < 1e-6);
        assert!((karg.false_fold_engagement - 0.90).abs() < 1e-6);
        assert!((karg.effort - 0.78).abs() < 1e-6);
        assert!((karg.sing_f0_hz.expect("karg f0") - 65.0).abs() < 1e-6);

        let karg_prof = karg.apply_to_profile(&base);
        assert!(karg_prof.anatomy.larynx_height < base.anatomy.larynx_height - 0.70);
        assert!(karg_prof.habits.gravel > base.habits.gravel + 0.45);
        assert!(karg_prof.habits.subharmonic > base.habits.subharmonic + 0.30);
        assert!((karg_prof.habits.base_f0_hz - 65.0).abs() < 1e-4);

        let sygit = DirectorState::tuvan_sygit(130.0);
        assert_eq!(sygit.clamped(), sygit);
        assert!((sygit.epilarynx_twang_offset - 0.85).abs() < 1e-6);
        assert!((sygit.smile - 0.45).abs() < 1e-6);
        assert!((sygit.precision - 1.45).abs() < 1e-6);
        assert!((sygit.sing_f0_hz.expect("sygit f0") - 130.0).abs() < 1e-6);

        let sygit_prof = sygit.apply_to_profile(&base);
        assert!(sygit_prof.anatomy.epilarynx_twang > 0.95);
        assert!(
            sygit_prof.habits.articulator_stiffness_hz
                > base.habits.articulator_stiffness_hz * 1.40
        );
        assert!((sygit_prof.habits.base_f0_hz - 130.0).abs() < 1e-4);

        let nan_clamped = DirectorState {
            effort: f32::NAN,
            smile: f32::INFINITY,
            precision: f32::NEG_INFINITY,
            sing_f0_hz: Some(f32::NAN),
            ..DirectorState::neutral()
        }
        .clamped();
        assert!((nan_clamped.effort - 0.5).abs() < 1e-6);
        assert!(nan_clamped.smile.abs() < 1e-6);
        assert!((nan_clamped.precision - 1.0).abs() < 1e-6);
        assert!(nan_clamped.sing_f0_hz.is_none());
        assert!(
            DirectorState::tuvan_kargyraa(f32::NAN)
                .sing_f0_hz
                .expect("karg fallback")
                .is_finite()
        );
        assert!(
            DirectorState::tuvan_sygit(f32::INFINITY)
                .sing_f0_hz
                .expect("sygit fallback")
                .is_finite()
        );
    }
}
