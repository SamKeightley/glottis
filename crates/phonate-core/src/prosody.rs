//! Phoneme inventory, Klatt-style duration scaling, Fujisaki-inspired `F0` intonation,
//! and automatic pre-phrase inhalation breath scheduling.

use crate::articulator::ArticulatorTarget;
use crate::biometrics::{AccentPreset, ArticulatorySetting};
use crate::profile::{GasMedium, SpeakingHabits, WallMaterial};

/// English phoneme inventory covering vowels, nasals, liquids, glides, fricatives, and stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phoneme {
    /// Silence / pause.
    Silence,
    /// Audible pre-phrase inhalation breath.
    Breath,
    /// Open back vowel `/a/` ("father").
    Ah,
    /// Near-open front vowel `/æ/` ("cat").
    Ae,
    /// Close front vowel `/i/` ("see").
    Ee,
    /// Near-close front vowel `/ɪ/` ("sit").
    Ih,
    /// Mid front vowel `/e/` ("bed").
    Eh,
    /// Open-mid back unrounded vowel `/ʌ/` ("cup").
    Uh,
    /// Close back rounded vowel `/u/` ("blue").
    Oo,
    /// Near-close back rounded vowel `/ʊ/` ("book").
    Uu,
    /// Mid back rounded vowel `/o/` ("go").
    Oh,
    /// Open-mid back rounded vowel `/ɔ/` ("thought").
    Aw,
    /// R-colored central vowel `/ɝ/` ("bird").
    Er,
    /// Neutral mid central vowel `/ə/` (schwa).
    Schwa,
    /// Bilabial nasal `/m/`.
    M,
    /// Alveolar nasal `/n/`.
    N,
    /// Velar nasal `/ŋ/` ("sing").
    Ng,
    /// Alveolar lateral approximant `/l/`.
    L,
    /// Alveolar/postalveolar approximant `/ɹ/`.
    R,
    /// Labio-velar glide `/w/`.
    W,
    /// Palatal glide `/j/` ("yes").
    Y,
    /// Voiceless labiodental fricative `/f/`.
    F,
    /// Voiced labiodental fricative `/v/`.
    V,
    /// Voiceless dental fricative `/θ/` ("think").
    Th,
    /// Voiced dental fricative `/ð/` ("this").
    Dh,
    /// Voiceless alveolar fricative `/s/`.
    S,
    /// Voiced alveolar fricative `/z/`.
    Z,
    /// Voiceless postalveolar fricative `/ʃ/` ("ship").
    Sh,
    /// Voiced postalveolar fricative `/ʒ/` ("measure").
    Zh,
    /// Voiceless glottal fricative `/h/`.
    H,
    /// Voiceless bilabial stop `/p/`.
    P,
    /// Voiced bilabial stop `/b/`.
    B,
    /// Voiceless alveolar stop `/t/`.
    T,
    /// Voiced alveolar stop `/d/`.
    D,
    /// Voiceless velar stop `/k/`.
    K,
    /// Voiced velar stop `/ɡ/`.
    G,
}

/// Sub-phonemic articulation phase used to model 3-phase plosive stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArticulationPhase {
    /// Steady-state or continuous phoneme articulation (vowels, fricatives, nasals, etc.).
    #[default]
    Normal,
    /// Complete oral closure with supraglottal air-pressure buildup (plosive phase 1).
    Closure,
    /// Transient release burst at the place of articulation (plosive phase 2).
    Burst,
    /// Post-release aspiration / voice onset time (VOT) interval (plosive phase 3).
    Aspiration,
}

/// Contextual allophonic realization of a scheduled phoneme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Allophone {
    /// Default canonical realization (light `/l/`, released stop, standard fricative).
    #[default]
    Default,
    /// Pre-consonantal unreleased stop (`p̚, t̚, k̚, b̚, d̚, g̚`) with suppressed burst/aspiration.
    Unreleased,
    /// Intervocalic alveolar tap/flap (`/ɾ/` for `T`/`D` between a stressed and unstressed vowel).
    Flapped,
    /// Velarized coda/post-vocalic dark `/ɫ/` (`"world"`, `"deal"`, `"all"`).
    DarkL,
    /// Stop closure/burst portion of a fused English affricate (`/tʃ/`, `/dʒ/`).
    AffricateStop,
    /// Crisp fricative release portion of a fused English affricate (`/tʃ/`, `/dʒ/`).
    AffricateFric,
    /// Glottally reinforced / pre-glottalized coda stop (`[ʔt̚]` before syllabic nasals or casual pauses).
    Glottalized,
    /// Softened intervocalic voiced obstruent (`/b, d, g, v, ð/`) with reduced constriction
    /// and gentle voicing continuity.
    Lenited,
    /// Syllabic coda sonorant (`/n̩, l̩, r̩/` as in *"button"*, *"little"*, *"settles"*, *"water"*)
    /// with sustained resonant nucleus duration.
    Syllabic,
}

/// Native English diphthong trajectory class for single-nucleus gliding formant synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiphthongKind {
    /// Pure monophthong (no diphthong offglide).
    #[default]
    None,
    /// `/aɪ/` as in *"time"*, *"price"*, *"my"*.
    Ai,
    /// `/eɪ/` as in *"say"*, *"face"*, *"day"*.
    Ei,
    /// `/oʊ/` as in *"go"*, *"home"*, *"no"*.
    Ou,
    /// `/aʊ/` as in *"now"*, *"mouth"*, *"sound"*.
    Au,
    /// `/ɔɪ/` as in *"voice"*, *"choice"*, *"boy"*.
    Oi,
}

impl DiphthongKind {
    /// Returns `true` when this vowel carries a native diphthong offglide trajectory.
    #[must_use]
    pub const fn is_diphthong(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns the canonical offglide target formants `[F1, F2, F3, F4]` in Hz for this
    /// diphthong class (neutral central schwa formants for [`DiphthongKind::None`]).
    #[must_use]
    pub const fn offglide_formants(self) -> [f32; 4] {
        match self {
            Self::None => [500.0, 1500.0, 2500.0, 3500.0],
            Self::Ai => [360.0, 2120.0, 2780.0, 3550.0],
            Self::Ei => [340.0, 2180.0, 2820.0, 3550.0],
            Self::Ou => [380.0, 820.0, 2280.0, 3300.0],
            Self::Au => [390.0, 860.0, 2280.0, 3300.0],
            Self::Oi => [360.0, 2100.0, 2760.0, 3520.0],
        }
    }
}

/// Discourse-level intonational melody contour tag for expressive pitch and phrasing control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiscourseMelody {
    /// Standard unmarked clause melody.
    #[default]
    Normal,
    /// Non-final item in a spoken list (`"A, B, ..."`), receiving a continuation pitch lift.
    ListItem,
    /// Final item in a spoken list (`"... and C"`), receiving decisive nuclear closure.
    ListFinal,
    /// Parenthetical aside or age appositive (`", eighteen,"`, `"( ... )"`), dropped in pitch and effort.
    Parenthetical,
    /// Clause-final conversational tag question (`", right?"`, `", isn't it?"`) with rising cue.
    TagQuestion,
    /// Opening vocative or greeting (`"Hello dear,"`, `"Good morning."`) with warm friendly lift.
    Vocative,
    /// Contrastive focal target elevated after a discourse pivot (`"but"`, `"however"`).
    ContrastTarget,
}

/// Spoken vs. non-speech physical vocalization mode for an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VocalEventKind {
    /// Standard spoken or sung phoneme articulation.
    #[default]
    Speech,
    /// Relaxed audible exhalation sigh (`[sigh]`).
    Sigh,
    /// Rhythmic voiced/aspirated laugh burst (`[laugh]`).
    Laugh,
    /// Short pressed effort grunt (`[grunt]`).
    Grunt,
    /// Double-pulse pharyngeal/glottal throat clear (`[throat-clear]`).
    ThroatClear,
    /// Sharp startled inhalation gasp (`[gasp]`).
    Gasp,
}

/// Neutral reference studio microphone distance in meters.
pub const NEUTRAL_MIC_DISTANCE_M: f32 = 0.35;

/// Lightweight per-event director physics overrides carried on [`PhonemeEvent`] and
/// [`ScheduledPhoneme`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventDirectorMod {
    /// Epilaryngeal "twang" projection offset (`-0.5..=1.0`, `0.0` = neutral).
    pub twang: f32,
    /// Dynamic larynx height offset (`-1.0..=1.0`, `0.0` = neutral).
    pub larynx_height: f32,
    /// False-fold engagement boost for gravel and subharmonic grit (`0.0..=1.0`).
    pub false_fold_engagement: f32,
    /// Vocal effort drive (`0.0` = whisper-soft, `0.5` = conversational neutral, `1.0` = shout).
    pub effort: f32,
    /// Emotional laryngeal/respiratory micro-tremor (`0.0..=1.0`).
    pub tremor: f32,
    /// Singing cricothyroid vibrato depth in semitones (`0.0..=1.5`).
    pub vibrato_depth: f32,
    /// Lip rounding vs. smiling tract-shortening polarity (`-1.0` = dark/rounded, `+1.0` = smiling).
    pub smile: f32,
    /// Articulator stiffness multiplier (`0.4` = slurred/exhausted, `1.0` = neutral, `1.6` = crisp).
    pub precision: f32,
    /// Speaker-to-microphone distance in meters (`0.05..=20.0`, neutral `0.35`).
    pub mic_distance_m: f32,
    /// Speaker head azimuth relative to the microphone in degrees (`-180.0..=180.0`, `0.0` = on-axis).
    pub head_angle_deg: f32,
    /// Physical exertion / panting respiratory drive (`0.0..=1.0`).
    pub exertion: f32,
    /// Optional musical singing target pitch in Hz (`Some(hz)` locks `F0` to the note).
    pub sing_f0_hz: Option<f32>,
    /// Spoken vs. non-speech physical vocalization mode.
    pub vocal_kind: VocalEventKind,
    /// Optional vocal-tract gas-medium override (`[gas:helium]`, `[gas:sf6]`, etc.).
    pub gas_override: Option<GasMedium>,
    /// Semitone pitch shift offset applied to spoken prosody (`-24.0..=24.0`, `0.0` = neutral).
    pub f0_shift_st: f32,
    /// Optional physical vocal-tract wall impedance material override (`[material:cello]`, etc.).
    pub wall_material: Option<WallMaterial>,
    /// Nasal/sinus congestion level (`0.0..=1.0`, `0.0` = clear, `1.0` = heavily congested).
    pub congestion: f32,
    /// Jaw clenching / teeth-gritting constriction (`0.0..=1.0`, `0.0` = relaxed).
    pub jaw_clench: f32,
    /// Vocal-fold mucosal hydration level (`0.0..=1.0`, `0.8` = hydrated baseline, `0.0` = dry).
    pub hydration: f32,
    /// Instantaneous physiological heart rate in beats per minute (`45.0..=200.0`, `72.0` = rest).
    pub heart_rate_bpm: f32,
    /// Sympathetic adrenaline drive (`0.0..=1.0`, `0.0` = calm).
    pub adrenaline: f32,
    /// Bone-conduction self-voice monitoring mix (`0.0..=1.0`, `0.0` = external listener).
    pub self_voice_mix: f32,
    /// Binaural horizontal listener azimuth in degrees (`-180.0..=180.0`, `0.0` = front center).
    pub azimuth_deg: f32,
    /// Optional regional/character accent code (`0` = `Neutral`, `1` = `GeneralAmerican`,
    /// `2` = `ReceivedPronunciation`, `3` = `DarkSlavic`, `4` = `NasalTwang`, `5` = `CrispFrench`,
    /// `6` = `GrittedTough`, `7` = `UkrainianZone`).
    pub accent_code: Option<u8>,
    /// Optional open quotient (`OQ`) glottal override (`0.25..=0.88`, `None` = automatic).
    pub oq: Option<f32>,
    /// Optional speed quotient (`SQ`) glottal asymmetry override (`1.0..=5.0`, `None` = automatic).
    pub sq: Option<f32>,
    /// Optional Klatt spectral tilt override in dB at 3 kHz (`0.0..=28.0`, `None` = automatic).
    pub tilt_db: Option<f32>,
    /// Local speaking-rate tempo multiplier (`0.45..=2.0`, `1.0` = neutral).
    pub rate_scale: f32,
    /// `true` on unstressed function words for natural vowel reduction and rhythm compression.
    pub is_function_word: bool,
    /// `true` on the first phoneme of each spoken word for onset glottalization and cluster rules.
    pub word_initial: bool,
    /// Laver (1980) phonation tension override (`-1.0` = slack/breathy, `0.0` = neutral, `+1.0` = pressed/tense).
    pub register_tension: f32,
    /// Dynamic nasality coupling override (`-0.5..=0.5`, `0.0` = neutral).
    pub nasality: f32,
    /// Narrow/contrastive focus prominence boost (`0.0..=1.0`) triggering `L+H*` accent & post-focal compression.
    pub focus_boost: f32,
    /// Native single-nucleus diphthong offglide trajectory class (`DiphthongKind::None` for monophthongs).
    pub diphthong: DiphthongKind,
    /// Discourse-level intonational melody tag (`DiscourseMelody::Normal` by default).
    pub discourse_melody: DiscourseMelody,
    /// Unified linguistic prominence (`0.0..=1.5`, default `0.75`) driving pitch, lung pressure,
    /// spectral clarity, and duration cohesively.
    pub prominence: f32,
    /// Marks a coda sonorant (`/n̩, l̩, r̩/`) as a syllabic nucleus (`Allophone::Syllabic`).
    pub is_syllabic: bool,
}

/// Parses a regional or character accent name into its numeric [`EventDirectorMod::accent_code`].
///
/// Mapping:
/// - `0`: `"neutral"`
/// - `1`: `"american"` / `"ga"`
/// - `2`: `"rp"` / `"british"`
/// - `3`: `"slavic"`
/// - `4`: `"twang"`
/// - `5`: `"french"`
/// - `6`: `"tough"` / `"gritted"`
/// - `7`: `"ukrainian"` / `"ukrainian-zone"` / `"ua"`
#[must_use]
pub fn accent_code_from_name(name: &str) -> Option<u8> {
    match name.trim().to_ascii_lowercase().as_str() {
        "neutral" | "default" | "none" => Some(0),
        "american" | "ga" | "general-american" | "general_american" | "us" => Some(1),
        "rp" | "british" | "uk" | "received-pronunciation" | "received_pronunciation" => Some(2),
        "slavic" | "dark-slavic" | "dark_slavic" | "russian" => Some(3),
        "twang" | "nasal-twang" | "nasal_twang" | "southern" => Some(4),
        "french" | "crisp-french" | "crisp_french" => Some(5),
        "tough" | "gritted" | "gritted-tough" | "gritted_tough" => Some(6),
        "ukrainian-zone" | "ukrainian_zone" | "ukrainian" | "ukraine" | "ua" => Some(7),
        _ => None,
    }
}

impl Default for EventDirectorMod {
    fn default() -> Self {
        Self::neutral()
    }
}

impl EventDirectorMod {
    /// Returns neutral director modifiers that leave speaker anatomy and habits unchanged.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            twang: 0.0,
            larynx_height: 0.0,
            false_fold_engagement: 0.0,
            effort: 0.5,
            tremor: 0.0,
            vibrato_depth: 0.0,
            smile: 0.0,
            precision: 1.0,
            mic_distance_m: NEUTRAL_MIC_DISTANCE_M,
            head_angle_deg: 0.0,
            exertion: 0.0,
            sing_f0_hz: None,
            vocal_kind: VocalEventKind::Speech,
            gas_override: None,
            f0_shift_st: 0.0,
            wall_material: None,
            congestion: 0.0,
            jaw_clench: 0.0,
            hydration: 0.8,
            heart_rate_bpm: 72.0,
            adrenaline: 0.0,
            self_voice_mix: 0.0,
            azimuth_deg: 0.0,
            accent_code: None,
            oq: None,
            sq: None,
            tilt_db: None,
            rate_scale: 1.0,
            is_function_word: false,
            word_initial: false,
            register_tension: 0.0,
            nasality: 0.0,
            focus_boost: 0.0,
            diphthong: DiphthongKind::None,
            discourse_melody: DiscourseMelody::Normal,
            prominence: 0.75,
            is_syllabic: false,
        }
    }

    /// Clamps every field to its valid physical range.
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            twang: self.twang.clamp(-0.5, 1.0),
            larynx_height: self.larynx_height.clamp(-1.0, 1.0),
            false_fold_engagement: self.false_fold_engagement.clamp(0.0, 1.0),
            effort: self.effort.clamp(0.0, 1.0),
            tremor: self.tremor.clamp(0.0, 1.0),
            vibrato_depth: self.vibrato_depth.clamp(0.0, 1.5),
            smile: self.smile.clamp(-1.0, 1.0),
            precision: self.precision.clamp(0.4, 1.6),
            mic_distance_m: self.mic_distance_m.clamp(0.05, 20.0),
            head_angle_deg: self.head_angle_deg.clamp(-180.0, 180.0),
            exertion: self.exertion.clamp(0.0, 1.0),
            sing_f0_hz: self.sing_f0_hz.map(|hz| hz.clamp(45.0, 1200.0)),
            vocal_kind: self.vocal_kind,
            gas_override: self.gas_override,
            f0_shift_st: self.f0_shift_st.clamp(-24.0, 24.0),
            wall_material: self.wall_material,
            congestion: self.congestion.clamp(0.0, 1.0),
            jaw_clench: self.jaw_clench.clamp(0.0, 1.0),
            hydration: self.hydration.clamp(0.0, 1.0),
            heart_rate_bpm: self.heart_rate_bpm.clamp(45.0, 200.0),
            adrenaline: self.adrenaline.clamp(0.0, 1.0),
            self_voice_mix: self.self_voice_mix.clamp(0.0, 1.0),
            azimuth_deg: self.azimuth_deg.clamp(-180.0, 180.0),
            accent_code: self.accent_code.map(|c| c.min(7)),
            oq: self.oq.map(|v| v.clamp(0.25, 0.88)),
            sq: self.sq.map(|v| v.clamp(1.0, 5.0)),
            tilt_db: self.tilt_db.map(|v| v.clamp(0.0, 28.0)),
            rate_scale: self.rate_scale.clamp(0.45, 2.0),
            is_function_word: self.is_function_word,
            word_initial: self.word_initial,
            register_tension: self.register_tension.clamp(-1.0, 1.0),
            nasality: self.nasality.clamp(-0.5, 0.5),
            focus_boost: self.focus_boost.clamp(0.0, 1.0),
            diphthong: self.diphthong,
            discourse_melody: self.discourse_melody,
            prominence: self.prominence.clamp(0.0, 1.5),
            is_syllabic: self.is_syllabic,
        }
    }

    /// Merges any non-neutral overrides from `other` into `self`.
    ///
    /// Fields in `other` equal to [`EventDirectorMod::neutral`] leave `self` unchanged.
    #[allow(clippy::too_many_lines)]
    pub fn merge_from(&mut self, other: &Self) {
        let neutral = Self::neutral();
        if (other.twang - neutral.twang).abs() > 1e-6 {
            self.twang = other.twang;
        }
        if (other.larynx_height - neutral.larynx_height).abs() > 1e-6 {
            self.larynx_height = other.larynx_height;
        }
        if (other.false_fold_engagement - neutral.false_fold_engagement).abs() > 1e-6 {
            self.false_fold_engagement = other.false_fold_engagement;
        }
        if (other.effort - neutral.effort).abs() > 1e-6 {
            self.effort = other.effort;
        }
        if (other.tremor - neutral.tremor).abs() > 1e-6 {
            self.tremor = other.tremor;
        }
        if (other.vibrato_depth - neutral.vibrato_depth).abs() > 1e-6 {
            self.vibrato_depth = other.vibrato_depth;
        }
        if (other.smile - neutral.smile).abs() > 1e-6 {
            self.smile = other.smile;
        }
        if (other.precision - neutral.precision).abs() > 1e-6 {
            self.precision = other.precision;
        }
        if (other.mic_distance_m - neutral.mic_distance_m).abs() > 1e-6 {
            self.mic_distance_m = other.mic_distance_m;
        }
        if (other.head_angle_deg - neutral.head_angle_deg).abs() > 1e-6 {
            self.head_angle_deg = other.head_angle_deg;
        }
        if (other.exertion - neutral.exertion).abs() > 1e-6 {
            self.exertion = other.exertion;
        }
        if other.sing_f0_hz.is_some() {
            self.sing_f0_hz = other.sing_f0_hz;
        }
        if other.vocal_kind != neutral.vocal_kind {
            self.vocal_kind = other.vocal_kind;
        }
        if other.gas_override.is_some() {
            self.gas_override = other.gas_override;
        }
        if (other.f0_shift_st - neutral.f0_shift_st).abs() > 1e-6 {
            self.f0_shift_st = other.f0_shift_st;
        }
        if other.wall_material.is_some() {
            self.wall_material = other.wall_material;
        }
        if (other.congestion - neutral.congestion).abs() > 1e-6 {
            self.congestion = other.congestion;
        }
        if (other.jaw_clench - neutral.jaw_clench).abs() > 1e-6 {
            self.jaw_clench = other.jaw_clench;
        }
        if (other.hydration - neutral.hydration).abs() > 1e-6 {
            self.hydration = other.hydration;
        }
        if (other.heart_rate_bpm - neutral.heart_rate_bpm).abs() > 1e-6 {
            self.heart_rate_bpm = other.heart_rate_bpm;
        }
        if (other.adrenaline - neutral.adrenaline).abs() > 1e-6 {
            self.adrenaline = other.adrenaline;
        }
        if (other.self_voice_mix - neutral.self_voice_mix).abs() > 1e-6 {
            self.self_voice_mix = other.self_voice_mix;
        }
        if (other.azimuth_deg - neutral.azimuth_deg).abs() > 1e-6 {
            self.azimuth_deg = other.azimuth_deg;
        }
        if other.accent_code.is_some() {
            self.accent_code = other.accent_code;
        }
        if other.oq.is_some() {
            self.oq = other.oq;
        }
        if other.sq.is_some() {
            self.sq = other.sq;
        }
        if other.tilt_db.is_some() {
            self.tilt_db = other.tilt_db;
        }
        if (other.rate_scale - neutral.rate_scale).abs() > 1e-6 {
            self.rate_scale = other.rate_scale;
        }
        self.is_function_word |= other.is_function_word;
        self.word_initial |= other.word_initial;
        if (other.register_tension - neutral.register_tension).abs() > 1e-6 {
            self.register_tension = other.register_tension;
        }
        if (other.nasality - neutral.nasality).abs() > 1e-6 {
            self.nasality = other.nasality;
        }
        if (other.focus_boost - neutral.focus_boost).abs() > 1e-6 {
            self.focus_boost = other.focus_boost;
        }
        if other.diphthong != neutral.diphthong {
            self.diphthong = other.diphthong;
        }
        if other.discourse_melody != neutral.discourse_melody {
            self.discourse_melody = other.discourse_melody;
        }
        if (other.prominence - neutral.prominence).abs() > 1e-6 {
            self.prominence = other.prominence;
        }
        self.is_syllabic |= other.is_syllabic;
    }

    /// Looks up canonical director physics modifiers for a named emotion preset
    /// (`neutral`, `authority`, `whisper`, `shout`, `exhausted`, `terrified`, `singing`).
    #[must_use]
    pub fn from_emotion_name(name: &str) -> Option<Self> {
        let mut out = Self::neutral();
        match name.trim().to_ascii_lowercase().as_str() {
            "neutral" | "default" | "normal" => {}
            "authority" | "gravelly-authority" | "gravelly_authority" | "gravelly" => {
                out.larynx_height = -0.45;
                out.twang = 0.18;
                out.false_fold_engagement = 0.55;
                out.effort = 0.68;
                out.smile = -0.25;
                out.precision = 1.18;
                out.mic_distance_m = 0.28;
            }
            "whisper" | "intimate-whisper" | "intimate_whisper" | "intimate" => {
                out.larynx_height = -0.10;
                out.twang = -0.25;
                out.effort = 0.12;
                out.smile = 0.10;
                out.precision = 0.88;
                out.mic_distance_m = 0.08;
                out.exertion = 0.05;
            }
            "shout" | "urgent-shout" | "urgent_shout" | "urgent" | "yell" => {
                out.larynx_height = 0.25;
                out.twang = 0.68;
                out.false_fold_engagement = 0.30;
                out.effort = 0.95;
                out.smile = -0.10;
                out.tremor = 0.06;
                out.precision = 1.28;
                out.mic_distance_m = 0.65;
                out.exertion = 0.35;
            }
            "exhausted" | "tired" | "weary" => {
                out.larynx_height = -0.22;
                out.twang = -0.20;
                out.false_fold_engagement = 0.18;
                out.effort = 0.22;
                out.smile = -0.20;
                out.tremor = 0.12;
                out.precision = 0.58;
                out.exertion = 0.78;
            }
            "terrified" | "fear" | "scared" | "panicked" => {
                out.larynx_height = 0.55;
                out.twang = 0.22;
                out.false_fold_engagement = 0.08;
                out.effort = 0.76;
                out.smile = -0.15;
                out.tremor = 0.68;
                out.precision = 1.22;
                out.exertion = 0.65;
            }
            "singing" | "warm-singing" | "warm_singing" | "sing" | "warm" => {
                out.larynx_height = -0.20;
                out.twang = 0.48;
                out.effort = 0.66;
                out.smile = 0.22;
                out.vibrato_depth = 0.65;
                out.precision = 1.08;
                out.mic_distance_m = 0.40;
            }
            _ => return None,
        }
        Some(out)
    }

    /// Applies an emotion preset's acting parameters while preserving orthogonal scene overrides
    /// (`sing_f0_hz`, `gas_override`, `head_angle_deg`, and `vocal_kind`).
    pub const fn apply_emotion(&mut self, emotion: Self) {
        self.twang = emotion.twang;
        self.larynx_height = emotion.larynx_height;
        self.false_fold_engagement = emotion.false_fold_engagement;
        self.effort = emotion.effort;
        self.tremor = emotion.tremor;
        self.vibrato_depth = emotion.vibrato_depth;
        self.smile = emotion.smile;
        self.precision = emotion.precision;
        self.mic_distance_m = emotion.mic_distance_m;
        self.exertion = emotion.exertion;
    }

    /// Smoothly linearly interpolates between two [`EventDirectorMod`] snapshots (`t` in `[0.0, 1.0]`).
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let mix_opt = |a: Option<f32>, b: Option<f32>, lo: f32, hi: f32| match (a, b) {
            (Some(x), Some(y)) => Some(mix(x, y).clamp(lo, hi)),
            (Some(x), None) => (t < 0.5).then_some(x.clamp(lo, hi)),
            (None, Some(y)) => (t >= 0.5).then_some(y.clamp(lo, hi)),
            (None, None) => None,
        };
        let sing_f0_hz = match (self.sing_f0_hz, other.sing_f0_hz) {
            (Some(a), Some(b)) => Some((a * (b / a).powf(t)).clamp(45.0, 1200.0)),
            (Some(a), None) => (t < 0.5).then_some(a),
            (None, Some(b)) => (t >= 0.5).then_some(b),
            (None, None) => None,
        };
        Self {
            twang: mix(self.twang, other.twang),
            larynx_height: mix(self.larynx_height, other.larynx_height),
            false_fold_engagement: mix(self.false_fold_engagement, other.false_fold_engagement),
            effort: mix(self.effort, other.effort),
            tremor: mix(self.tremor, other.tremor),
            vibrato_depth: mix(self.vibrato_depth, other.vibrato_depth),
            smile: mix(self.smile, other.smile),
            precision: mix(self.precision, other.precision),
            mic_distance_m: mix(self.mic_distance_m, other.mic_distance_m),
            head_angle_deg: mix(self.head_angle_deg, other.head_angle_deg),
            exertion: mix(self.exertion, other.exertion),
            sing_f0_hz,
            vocal_kind: if t < 0.5 {
                self.vocal_kind
            } else {
                other.vocal_kind
            },
            gas_override: if t < 0.5 {
                self.gas_override
            } else {
                other.gas_override
            },
            f0_shift_st: mix(self.f0_shift_st, other.f0_shift_st),
            wall_material: if t < 0.5 {
                self.wall_material
            } else {
                other.wall_material
            },
            congestion: mix(self.congestion, other.congestion),
            jaw_clench: mix(self.jaw_clench, other.jaw_clench),
            hydration: mix(self.hydration, other.hydration),
            heart_rate_bpm: mix(self.heart_rate_bpm, other.heart_rate_bpm),
            adrenaline: mix(self.adrenaline, other.adrenaline),
            self_voice_mix: mix(self.self_voice_mix, other.self_voice_mix),
            azimuth_deg: mix(self.azimuth_deg, other.azimuth_deg),
            accent_code: if t < 0.5 {
                self.accent_code
            } else {
                other.accent_code
            },
            oq: mix_opt(self.oq, other.oq, 0.25, 0.88),
            sq: mix_opt(self.sq, other.sq, 1.0, 5.0),
            tilt_db: mix_opt(self.tilt_db, other.tilt_db, 0.0, 28.0),
            rate_scale: mix(self.rate_scale, other.rate_scale),
            is_function_word: if t < 0.5 {
                self.is_function_word
            } else {
                other.is_function_word
            },
            word_initial: if t < 0.5 {
                self.word_initial
            } else {
                other.word_initial
            },
            register_tension: mix(self.register_tension, other.register_tension),
            nasality: mix(self.nasality, other.nasality),
            focus_boost: mix(self.focus_boost, other.focus_boost),
            diphthong: if t < 0.5 {
                self.diphthong
            } else {
                other.diphthong
            },
            discourse_melody: if t < 0.5 {
                self.discourse_melody
            } else {
                other.discourse_melody
            },
            prominence: mix(self.prominence, other.prominence),
            is_syllabic: if t < 0.5 {
                self.is_syllabic
            } else {
                other.is_syllabic
            },
        }
    }
}

impl Phoneme {
    /// Returns `true` if this phoneme is a vowel nucleus.
    #[must_use]
    pub const fn is_vowel(self) -> bool {
        matches!(
            self,
            Self::Ah
                | Self::Ae
                | Self::Ee
                | Self::Ih
                | Self::Eh
                | Self::Uh
                | Self::Oo
                | Self::Uu
                | Self::Oh
                | Self::Aw
                | Self::Er
                | Self::Schwa
        )
    }

    /// Returns `true` if this phoneme is an oral plosive (stop) consonant.
    #[must_use]
    pub const fn is_plosive(self) -> bool {
        matches!(
            self,
            Self::P | Self::B | Self::T | Self::D | Self::K | Self::G
        )
    }

    /// Returns `true` if this phoneme is a voiceless obstruent or glottal fricative.
    #[must_use]
    pub const fn is_voiceless(self) -> bool {
        matches!(
            self,
            Self::P | Self::T | Self::K | Self::F | Self::Th | Self::S | Self::Sh | Self::H
        )
    }

    /// Returns `(center_hz, q, gain)` bandpass filter parameters for shaped consonant
    /// turbulence noise in the given [`ArticulationPhase`], or `None` when silent/voiced-only.
    #[must_use]
    pub const fn noise_spec(self, phase: ArticulationPhase) -> Option<(f32, f32, f32)> {
        match (self, phase) {
            // Plosive release bursts
            (Self::P | Self::B, ArticulationPhase::Burst) => Some((850.0, 1.3, 0.82)),
            (Self::T | Self::D, ArticulationPhase::Burst) => Some((3700.0, 2.0, 0.92)),
            (Self::K | Self::G, ArticulationPhase::Burst) => Some((2100.0, 1.8, 0.88)),
            // Plosive aspiration (VOT)
            (Self::P | Self::T | Self::K, ArticulationPhase::Aspiration) => {
                Some((1850.0, 0.85, 0.36))
            }
            (Self::B | Self::D | Self::G, ArticulationPhase::Aspiration) => {
                Some((1400.0, 0.9, 0.12))
            }
            // Fricatives
            (Self::S, ArticulationPhase::Normal) => Some((6300.0, 3.0, 0.72)),
            (Self::Z, ArticulationPhase::Normal) => Some((6000.0, 2.8, 0.44)),
            (Self::Sh, ArticulationPhase::Normal) => Some((3300.0, 2.1, 0.72)),
            (Self::Zh, ArticulationPhase::Normal) => Some((3100.0, 2.0, 0.42)),
            (Self::F, ArticulationPhase::Normal) => Some((4600.0, 0.70, 0.44)),
            (Self::V, ArticulationPhase::Normal) => Some((4200.0, 0.75, 0.28)),
            (Self::Th, ArticulationPhase::Normal) => Some((5000.0, 0.65, 0.42)),
            (Self::Dh, ArticulationPhase::Normal) => Some((4400.0, 0.70, 0.24)),
            (Self::H, ArticulationPhase::Normal) => Some((1600.0, 0.85, 0.30)),
            _ => None,
        }
    }

    /// Returns `(segment_norm_0_to_1, in_tract_mix)` locating the physical aerodynamic noise
    /// constriction along the normalized vocal tract (`0.0` = glottis, `1.0` = lips) together
    /// with the fraction of turbulence injected into the waveguide vs. radiated downstream.
    #[must_use]
    pub const fn constriction_segment_norm(self) -> Option<(f32, f32)> {
        match self {
            Self::S | Self::Z | Self::T | Self::D => Some((0.84, 0.55)),
            Self::Sh | Self::Zh => Some((0.76, 0.65)),
            Self::K | Self::G => Some((0.55, 0.72)),
            Self::F | Self::V | Self::P | Self::B => Some((0.94, 0.45)),
            Self::Th | Self::Dh => Some((0.89, 0.48)),
            Self::H => Some((0.04, 0.90)),
            _ => None,
        }
    }

    /// Base intrinsic duration in seconds (before Klatt stress & speaking-rate scaling).
    #[must_use]
    pub const fn intrinsic_duration_s(self) -> f32 {
        match self {
            Self::Breath => 0.09,
            Self::Ah | Self::Ae | Self::Oh | Self::Aw | Self::Er => 0.105,
            Self::Silence => 0.115,
            Self::Ee | Self::Oo | Self::Eh => 0.092,
            Self::S | Self::Sh | Self::F | Self::Th => 0.082,
            Self::Ih | Self::Uh | Self::Uu | Self::M | Self::N | Self::Ng => 0.080,
            Self::Z | Self::Zh | Self::V | Self::Dh | Self::L | Self::R => 0.072,
            Self::H | Self::W | Self::Y => 0.062,
            Self::P | Self::B | Self::T | Self::D | Self::K | Self::G => 0.060,
            // Unstressed schwas compress crisply (~48 ms) for stress-timed English rhythm.
            Self::Schwa => 0.058,
        }
    }

    /// Physical articulatory target posture for this phoneme.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn target(self) -> ArticulatorTarget {
        match self {
            Self::Silence => ArticulatorTarget {
                lung_pressure_pa: 0.0,
                voicing: 0.0,
                ..ArticulatorTarget::neutral()
            },
            Self::Breath => ArticulatorTarget {
                tongue_index: 0.45,
                tongue_diameter_cm: 2.6,
                tip_index: 0.82,
                tip_diameter_cm: 2.6,
                lip_diameter_cm: 2.4,
                velum_open: 0.2,
                lung_pressure_pa: 90.0,
                voicing: 0.0,
            },
            // Vowels
            Self::Ah => ArticulatorTarget {
                tongue_index: 0.24,
                tongue_diameter_cm: 0.75,
                tip_index: 0.82,
                tip_diameter_cm: 3.0,
                lip_diameter_cm: 3.2,
                velum_open: 0.0,
                lung_pressure_pa: 900.0,
                voicing: 1.0,
            },
            Self::Ae => ArticulatorTarget {
                tongue_index: 0.52,
                tongue_diameter_cm: 1.4,
                tip_index: 0.82,
                tip_diameter_cm: 2.6,
                lip_diameter_cm: 2.7,
                velum_open: 0.0,
                lung_pressure_pa: 890.0,
                voicing: 1.0,
            },
            Self::Ee => ArticulatorTarget {
                tongue_index: 0.66,
                tongue_diameter_cm: 0.75,
                tip_index: 0.84,
                tip_diameter_cm: 1.6,
                lip_diameter_cm: 2.4,
                velum_open: 0.0,
                lung_pressure_pa: 850.0,
                voicing: 1.0,
            },
            Self::Ih => ArticulatorTarget {
                tongue_index: 0.64,
                tongue_diameter_cm: 1.05,
                tip_index: 0.82,
                tip_diameter_cm: 1.8,
                lip_diameter_cm: 2.2,
                velum_open: 0.0,
                lung_pressure_pa: 860.0,
                voicing: 1.0,
            },
            Self::Eh => ArticulatorTarget {
                tongue_index: 0.60,
                tongue_diameter_cm: 1.35,
                tip_index: 0.82,
                tip_diameter_cm: 2.1,
                lip_diameter_cm: 2.3,
                velum_open: 0.0,
                lung_pressure_pa: 880.0,
                voicing: 1.0,
            },
            Self::Uh => ArticulatorTarget {
                tongue_index: 0.38,
                tongue_diameter_cm: 1.55,
                tip_index: 0.82,
                tip_diameter_cm: 2.5,
                lip_diameter_cm: 2.3,
                velum_open: 0.0,
                lung_pressure_pa: 870.0,
                voicing: 1.0,
            },
            Self::Oo => ArticulatorTarget {
                tongue_index: 0.45,
                tongue_diameter_cm: 0.80,
                tip_index: 0.82,
                tip_diameter_cm: 2.8,
                lip_diameter_cm: 0.72,
                velum_open: 0.0,
                lung_pressure_pa: 850.0,
                voicing: 1.0,
            },
            Self::Uu => ArticulatorTarget {
                tongue_index: 0.40,
                tongue_diameter_cm: 1.15,
                tip_index: 0.82,
                tip_diameter_cm: 2.3,
                lip_diameter_cm: 1.05,
                velum_open: 0.0,
                lung_pressure_pa: 860.0,
                voicing: 1.0,
            },
            Self::Oh => ArticulatorTarget {
                tongue_index: 0.34,
                tongue_diameter_cm: 1.15,
                tip_index: 0.82,
                tip_diameter_cm: 2.5,
                lip_diameter_cm: 1.15,
                velum_open: 0.0,
                lung_pressure_pa: 880.0,
                voicing: 1.0,
            },
            Self::Aw => ArticulatorTarget {
                tongue_index: 0.32,
                tongue_diameter_cm: 1.10,
                tip_index: 0.82,
                tip_diameter_cm: 2.6,
                lip_diameter_cm: 1.55,
                velum_open: 0.0,
                lung_pressure_pa: 890.0,
                voicing: 1.0,
            },
            Self::Er => ArticulatorTarget {
                tongue_index: 0.54,
                tongue_diameter_cm: 1.15,
                tip_index: 0.76,
                tip_diameter_cm: 0.95,
                lip_diameter_cm: 1.45,
                velum_open: 0.0,
                lung_pressure_pa: 860.0,
                voicing: 1.0,
            },
            Self::Schwa => ArticulatorTarget::neutral(),
            // Nasals
            Self::M => ArticulatorTarget {
                tongue_index: 0.45,
                tongue_diameter_cm: 2.2,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 0.0,
                velum_open: 0.95,
                lung_pressure_pa: 820.0,
                voicing: 1.0,
            },
            Self::N => ArticulatorTarget {
                tongue_index: 0.50,
                tongue_diameter_cm: 2.0,
                tip_index: 0.84,
                tip_diameter_cm: 0.0,
                lip_diameter_cm: 1.8,
                velum_open: 0.95,
                lung_pressure_pa: 820.0,
                voicing: 1.0,
            },
            Self::Ng => ArticulatorTarget {
                tongue_index: 0.46,
                tongue_diameter_cm: 0.0,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 1.9,
                velum_open: 0.95,
                lung_pressure_pa: 820.0,
                voicing: 1.0,
            },
            // Liquids & Glides
            Self::L => ArticulatorTarget {
                tongue_index: 0.44,
                tongue_diameter_cm: 1.7,
                tip_index: 0.85,
                tip_diameter_cm: 0.55,
                lip_diameter_cm: 2.0,
                velum_open: 0.0,
                lung_pressure_pa: 840.0,
                voicing: 1.0,
            },
            Self::R => ArticulatorTarget {
                tongue_index: 0.52,
                tongue_diameter_cm: 1.2,
                tip_index: 0.77,
                tip_diameter_cm: 0.75,
                lip_diameter_cm: 1.25,
                velum_open: 0.0,
                lung_pressure_pa: 840.0,
                voicing: 1.0,
            },
            Self::W => ArticulatorTarget {
                tongue_index: 0.40,
                tongue_diameter_cm: 0.85,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 0.55,
                velum_open: 0.0,
                lung_pressure_pa: 840.0,
                voicing: 1.0,
            },
            Self::Y => ArticulatorTarget {
                tongue_index: 0.70,
                tongue_diameter_cm: 0.55,
                tip_index: 0.84,
                tip_diameter_cm: 1.2,
                lip_diameter_cm: 2.0,
                velum_open: 0.0,
                lung_pressure_pa: 840.0,
                voicing: 1.0,
            },
            // Fricatives
            Self::F => ArticulatorTarget {
                tongue_index: 0.48,
                tongue_diameter_cm: 2.0,
                tip_index: 0.82,
                tip_diameter_cm: 2.0,
                lip_diameter_cm: 0.22,
                velum_open: 0.0,
                lung_pressure_pa: 1020.0,
                voicing: 0.0,
            },
            Self::V => ArticulatorTarget {
                tongue_index: 0.48,
                tongue_diameter_cm: 2.0,
                tip_index: 0.82,
                tip_diameter_cm: 2.0,
                lip_diameter_cm: 0.28,
                velum_open: 0.0,
                lung_pressure_pa: 920.0,
                voicing: 0.85,
            },
            Self::Th => ArticulatorTarget {
                tongue_index: 0.56,
                tongue_diameter_cm: 1.8,
                tip_index: 0.90,
                tip_diameter_cm: 0.24,
                lip_diameter_cm: 1.8,
                velum_open: 0.0,
                lung_pressure_pa: 1020.0,
                voicing: 0.0,
            },
            Self::Dh => ArticulatorTarget {
                tongue_index: 0.56,
                tongue_diameter_cm: 1.8,
                tip_index: 0.90,
                tip_diameter_cm: 0.30,
                lip_diameter_cm: 1.8,
                velum_open: 0.0,
                lung_pressure_pa: 920.0,
                voicing: 0.85,
            },
            Self::S => ArticulatorTarget {
                tongue_index: 0.62,
                tongue_diameter_cm: 1.6,
                tip_index: 0.86,
                tip_diameter_cm: 0.22,
                lip_diameter_cm: 1.6,
                velum_open: 0.0,
                lung_pressure_pa: 1050.0,
                voicing: 0.0,
            },
            Self::Z => ArticulatorTarget {
                tongue_index: 0.62,
                tongue_diameter_cm: 1.6,
                tip_index: 0.86,
                tip_diameter_cm: 0.28,
                lip_diameter_cm: 1.6,
                velum_open: 0.0,
                lung_pressure_pa: 950.0,
                voicing: 0.85,
            },
            Self::Sh => ArticulatorTarget {
                tongue_index: 0.64,
                tongue_diameter_cm: 1.2,
                tip_index: 0.80,
                tip_diameter_cm: 0.26,
                lip_diameter_cm: 1.15,
                velum_open: 0.0,
                lung_pressure_pa: 1050.0,
                voicing: 0.0,
            },
            Self::Zh => ArticulatorTarget {
                tongue_index: 0.64,
                tongue_diameter_cm: 1.2,
                tip_index: 0.80,
                tip_diameter_cm: 0.32,
                lip_diameter_cm: 1.15,
                velum_open: 0.0,
                lung_pressure_pa: 940.0,
                voicing: 0.85,
            },
            Self::H => ArticulatorTarget {
                tongue_index: 0.45,
                tongue_diameter_cm: 2.3,
                tip_index: 0.82,
                tip_diameter_cm: 2.3,
                lip_diameter_cm: 2.1,
                velum_open: 0.0,
                lung_pressure_pa: 850.0,
                voicing: 0.0,
            },
            // Plosives
            Self::P => ArticulatorTarget {
                tongue_index: 0.45,
                tongue_diameter_cm: 2.2,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 0.0,
                velum_open: 0.0,
                lung_pressure_pa: 1100.0,
                voicing: 0.0,
            },
            Self::B => ArticulatorTarget {
                tongue_index: 0.45,
                tongue_diameter_cm: 2.2,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 0.0,
                velum_open: 0.0,
                lung_pressure_pa: 950.0,
                voicing: 0.85,
            },
            Self::T => ArticulatorTarget {
                tongue_index: 0.55,
                tongue_diameter_cm: 1.9,
                tip_index: 0.85,
                tip_diameter_cm: 0.0,
                lip_diameter_cm: 1.8,
                velum_open: 0.0,
                lung_pressure_pa: 1100.0,
                voicing: 0.0,
            },
            Self::D => ArticulatorTarget {
                tongue_index: 0.55,
                tongue_diameter_cm: 1.9,
                tip_index: 0.85,
                tip_diameter_cm: 0.0,
                lip_diameter_cm: 1.8,
                velum_open: 0.0,
                lung_pressure_pa: 950.0,
                voicing: 0.85,
            },
            Self::K => ArticulatorTarget {
                tongue_index: 0.48,
                tongue_diameter_cm: 0.0,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 1.9,
                velum_open: 0.0,
                lung_pressure_pa: 1100.0,
                voicing: 0.0,
            },
            Self::G => ArticulatorTarget {
                tongue_index: 0.48,
                tongue_diameter_cm: 0.0,
                tip_index: 0.82,
                tip_diameter_cm: 2.2,
                lip_diameter_cm: 1.9,
                velum_open: 0.0,
                lung_pressure_pa: 950.0,
                voicing: 0.85,
            },
        }
    }
}

/// Intonational phrase / clause contour type driving phrase-level `F0` shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClauseKind {
    /// Declarative statement (`.`): expressive onset arch with firm final fall.
    #[default]
    Statement,
    /// Non-final clause (`,`, `;`, `:`): moderate declination with a slight continuation lift.
    Continuation,
    /// Polar yes/no question (`?` without a WH-word): final rising contour.
    YesNoQuestion,
    /// WH-question (`who/what/where/when/why/how ...?`): elevated focus onset with firm fall
    /// and subtle dramatic tail hook.
    WhQuestion,
    /// Exclamatory clause (`!`): expanded dynamic pitch range with energetic high onset.
    Exclamation,
    /// Syntactic intermediate phrase (`ip`, `ToBI` break index 3): subtle pre-boundary lengthening
    /// and gentle continuation phrase accent (`H-`) inside long clauses without punctuation.
    IntermediatePhrase,
}

/// A single timed phoneme event with prosodic stress weight, whisper flag, and director modifiers.
#[derive(Debug, Clone, Copy)]
pub struct PhonemeEvent {
    /// Phoneme identity.
    pub phoneme: Phoneme,
    /// Stress level (`0.0` = unstressed/reduced, `0.5` = normal, `1.0` = primary focus).
    pub stress: f32,
    /// Optional explicit duration override in seconds.
    pub duration_s: Option<f32>,
    /// When `true`, suppresses vocal-fold adduction for whispered delivery.
    pub whisper: bool,
    /// Optional clause-boundary intonation tag attached to punctuation/final silence events.
    pub clause_kind: Option<ClauseKind>,
    /// Per-event expressive director modifiers, singing pitch target, gas override, and vocalization kind.
    pub director: EventDirectorMod,
}

impl PhonemeEvent {
    /// Creates an event with default intrinsic duration and given stress (`0.0`..`1.0`).
    #[must_use]
    pub const fn new(phoneme: Phoneme, stress: f32) -> Self {
        Self {
            phoneme,
            stress,
            duration_s: None,
            whisper: false,
            clause_kind: None,
            director: EventDirectorMod::neutral(),
        }
    }

    /// Creates an event with an explicit duration override in seconds.
    #[must_use]
    pub const fn with_duration(phoneme: Phoneme, stress: f32, duration_s: f32) -> Self {
        Self {
            phoneme,
            stress,
            duration_s: Some(duration_s),
            whisper: false,
            clause_kind: None,
            director: EventDirectorMod::neutral(),
        }
    }

    /// Creates a non-speech physical vocalization event (`[sigh]`, `[laugh]`, `[grunt]`,
    /// `[throat-clear]`, `[gasp]`) with an appropriate carrier posture and duration.
    #[must_use]
    pub const fn non_speech(kind: VocalEventKind, duration_s: f32) -> Self {
        let (phoneme, stress) = match kind {
            VocalEventKind::Speech => (Phoneme::Schwa, 0.5),
            VocalEventKind::Sigh => (Phoneme::H, 0.35),
            VocalEventKind::Laugh => (Phoneme::Ah, 0.75),
            VocalEventKind::Grunt => (Phoneme::Uh, 0.85),
            VocalEventKind::ThroatClear => (Phoneme::H, 0.60),
            VocalEventKind::Gasp => (Phoneme::Breath, 0.80),
        };
        let mut director = EventDirectorMod::neutral();
        director.vocal_kind = kind;
        Self {
            phoneme,
            stress,
            duration_s: Some(duration_s),
            whisper: false,
            clause_kind: None,
            director,
        }
    }

    /// Marks this boundary event as terminating a clause of the given [`ClauseKind`].
    #[must_use]
    pub const fn with_clause_kind(mut self, kind: ClauseKind) -> Self {
        self.clause_kind = Some(kind);
        self
    }

    /// Attaches an [`EventDirectorMod`] override to this event.
    #[must_use]
    pub const fn with_director(mut self, director: EventDirectorMod) -> Self {
        self.director = director;
        self
    }

    /// Sets the [`VocalEventKind`] on this event's director metadata.
    #[must_use]
    pub const fn with_vocal_kind(mut self, vocal_kind: VocalEventKind) -> Self {
        self.director.vocal_kind = vocal_kind;
        self
    }

    /// Locks this event's fundamental frequency to a musical singing pitch in Hz.
    #[must_use]
    pub const fn with_sing_f0(mut self, f0_hz: f32) -> Self {
        self.director.sing_f0_hz = Some(f0_hz);
        self
    }

    /// Overrides the vocal-tract acoustic [`GasMedium`] for this event.
    #[must_use]
    pub const fn with_gas(mut self, gas: GasMedium) -> Self {
        self.director.gas_override = Some(gas);
        self
    }
}

/// An utterance composed of ordered [`PhonemeEvent`] items.
#[derive(Debug, Clone)]
pub struct Utterance {
    /// Ordered sequence of phoneme events.
    pub events: Vec<PhonemeEvent>,
    /// Whether the utterance ends with a rising question intonation.
    pub is_question: bool,
}

impl Utterance {
    /// Scales punctuation and phrase pauses toward a speaker's measured median pause.
    ///
    /// `pause_median_s` of `0.0` leaves the default timing unchanged. The neutral comma
    /// pause is `0.210 s`.
    pub fn scale_pauses_to_speaker(&mut self, pause_median_s: f32) {
        if !pause_median_s.is_finite() || pause_median_s < 0.05 {
            return;
        }
        let scale = (pause_median_s / 0.210).clamp(0.55, 1.85);
        for event in &mut self.events {
            if event.phoneme != Phoneme::Silence {
                continue;
            }
            let Some(duration) = event.duration_s else {
                continue;
            };
            if duration >= 0.070 {
                event.duration_s = Some((duration * scale).clamp(0.045, 0.620));
            }
        }
    }
}

#[cfg(test)]
mod pause_scale_tests {
    use super::*;

    #[test]
    fn speaker_pause_scales_a_comma_silence() {
        let mut utterance = Utterance {
            events: vec![PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.210)],
            is_question: false,
        };
        utterance.scale_pauses_to_speaker(0.315);
        let scaled = utterance.events[0].duration_s.expect("pause");
        assert!((scaled - 0.315).abs() < 0.002);
    }
}

impl Utterance {
    /// Builds a demonstration utterance sweeping cardinal vowels, nasals, and fricatives
    /// (preceded by a natural inhalation breath).
    #[must_use]
    pub fn demo_phrase() -> Self {
        Self {
            events: vec![
                PhonemeEvent::new(Phoneme::Breath, 0.0),
                PhonemeEvent::new(Phoneme::H, 0.3),
                PhonemeEvent::new(Phoneme::Eh, 0.6),
                PhonemeEvent::new(Phoneme::M, 0.4),
                PhonemeEvent::new(Phoneme::Ah, 1.0),
                PhonemeEvent::new(Phoneme::N, 0.4),
                PhonemeEvent::new(Phoneme::Ee, 0.8),
                PhonemeEvent::new(Phoneme::S, 0.5),
                PhonemeEvent::new(Phoneme::Oh, 0.9),
                PhonemeEvent::new(Phoneme::Oo, 0.7),
                PhonemeEvent::new(Phoneme::Silence, 0.0),
            ],
            is_question: false,
        }
    }
}

/// Resolved timeline entry with concrete start/end times in seconds.
#[derive(Debug, Clone, Copy)]
pub struct ScheduledPhoneme {
    /// Phoneme identity.
    pub phoneme: Phoneme,
    /// Sub-phonemic articulation phase (for 3-phase plosives).
    pub phase: ArticulationPhase,
    /// Contextual allophonic realization (unreleased stop, flap, dark `/l/`, affricate).
    pub allophone: Allophone,
    /// Start time in seconds.
    pub start_s: f32,
    /// End time in seconds.
    pub end_s: f32,
    /// Stress weight (`0.0`..`1.0`).
    pub stress: f32,
    /// Whether this phoneme carries the clause's primary nuclear pitch accent.
    pub is_nuclear_accent: bool,
    /// Whether this phoneme should be whispered.
    pub whisper: bool,
    /// Anticipatory or carryover nasalization weight (`0.0..=1.0`) for early velum opening.
    pub nasal_anticipate: f32,
    /// Extra vocal-fold gravel/creak boost (`0.0..=1.0`) on stressed and phrase-final vowels.
    pub gravel_boost: f32,
    /// Start time of the prosodic clause containing this phoneme (seconds).
    pub clause_start_s: f32,
    /// End time of the prosodic clause containing this phoneme (seconds).
    pub clause_end_s: f32,
    /// Intonation contour type for the clause containing this phoneme.
    pub clause_kind: ClauseKind,
    /// Per-event expressive director modifiers, singing target, gas override, and vocalization kind.
    pub director: EventDirectorMod,
}

const fn is_nasal(phoneme: Phoneme) -> bool {
    matches!(phoneme, Phoneme::M | Phoneme::N | Phoneme::Ng)
}

const fn is_voiced_obstruent(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::B | Phoneme::D | Phoneme::G | Phoneme::V | Phoneme::Dh | Phoneme::Z | Phoneme::Zh
    )
}

const fn is_obstruent_or_nasal(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::P
            | Phoneme::B
            | Phoneme::T
            | Phoneme::D
            | Phoneme::K
            | Phoneme::G
            | Phoneme::M
            | Phoneme::N
            | Phoneme::Ng
            | Phoneme::F
            | Phoneme::V
            | Phoneme::Th
            | Phoneme::Dh
            | Phoneme::S
            | Phoneme::Z
            | Phoneme::Sh
            | Phoneme::Zh
    )
}

const fn is_affricate_pair(first: Phoneme, second: Phoneme) -> bool {
    matches!(
        (first, second),
        (Phoneme::T, Phoneme::Sh) | (Phoneme::D, Phoneme::Zh)
    )
}

const fn is_diphthong_pair(first: Phoneme, second: Phoneme) -> bool {
    matches!(
        (first, second),
        (Phoneme::Ah | Phoneme::Eh | Phoneme::Aw, Phoneme::Ee)
            | (Phoneme::Oh, Phoneme::Uu)
            | (Phoneme::Ah, Phoneme::Oo)
    )
}

const fn is_homorganic_stop_pair(first: Phoneme, second: Phoneme) -> bool {
    matches!(
        (first, second),
        (Phoneme::P | Phoneme::B, Phoneme::P | Phoneme::B)
            | (Phoneme::T | Phoneme::D, Phoneme::T | Phoneme::D)
            | (Phoneme::K | Phoneme::G, Phoneme::K | Phoneme::G)
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PlosivePlan {
    Normal,
    ElideTrapped,
    FuseIntoNext,
    GeminateHeld { closure_mult: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhraseBreakKind {
    None,
    Intermediate,
    Continuation,
    Terminal,
}

const fn break_kind_from_clause(kind: Option<ClauseKind>) -> PhraseBreakKind {
    match kind {
        Some(ClauseKind::IntermediatePhrase) => PhraseBreakKind::Intermediate,
        Some(ClauseKind::Continuation) => PhraseBreakKind::Continuation,
        _ => PhraseBreakKind::Terminal,
    }
}

fn weighted_rhythm_scale(base_scale: f32, prosodic_dynamics: f32) -> f32 {
    let dyn_w = if prosodic_dynamics.is_finite() {
        prosodic_dynamics.clamp(0.4, 1.8)
    } else {
        1.0
    };
    (1.0 + (base_scale - 1.0) * dyn_w).clamp(0.55, 1.45)
}

fn is_glottalized_t(events: &[PhonemeEvent], idx: usize) -> bool {
    let ev = events[idx];
    if ev.director.vocal_kind != VocalEventKind::Speech
        || ev.phoneme != Phoneme::T
        || ev.duration_s.is_some()
    {
        return false;
    }

    // Word-internal `/t/` immediately before a syllabic nasal (`T + Schwa + N` or `T + N`,
    // e.g. "button", "mountain", "important", "written", "certain", "sentence").
    if let Some(next) = events.get(idx + 1)
        && next.director.vocal_kind == VocalEventKind::Speech
        && !next.director.word_initial
    {
        if next.phoneme == Phoneme::N {
            return true;
        }
        if next.phoneme == Phoneme::Schwa
            && next.stress.clamp(0.0, 1.0) < 0.45
            && let Some(next2) = events.get(idx + 2)
            && next2.director.vocal_kind == VocalEventKind::Speech
            && !next2.director.word_initial
            && next2.phoneme == Phoneme::N
        {
            return true;
        }
    }

    // Phrase-final post-nasal `/t/` before a pause or utterance end (e.g. "didn't", "can't").
    let prev_is_n = idx > 0
        && events[idx - 1].director.vocal_kind == VocalEventKind::Speech
        && events[idx - 1].phoneme == Phoneme::N;
    let next_is_pause = events.get(idx + 1).is_none_or(|n| {
        matches!(n.phoneme, Phoneme::Silence | Phoneme::Breath) || n.clause_kind.is_some()
    });
    prev_is_n && next_is_pause
}

fn is_flapped_alveolar(events: &[PhonemeEvent], idx: usize) -> bool {
    let ev = events[idx];
    if ev.director.vocal_kind != VocalEventKind::Speech
        || !matches!(ev.phoneme, Phoneme::T | Phoneme::D)
        || idx == 0
        || idx + 1 >= events.len()
    {
        return false;
    }

    let prev = events[idx - 1];
    let next = events[idx + 1];
    if prev.director.vocal_kind != VocalEventKind::Speech
        || next.director.vocal_kind != VocalEventKind::Speech
        || !prev.phoneme.is_vowel()
        || !next.phoneme.is_vowel()
    {
        return false;
    }

    let prev_is_diphthong_offglide = idx >= 2
        && events[idx - 2].director.vocal_kind == VocalEventKind::Speech
        && is_diphthong_pair(events[idx - 2].phoneme, prev.phoneme);
    let prev_eff_stress = if prev_is_diphthong_offglide {
        prev.stress
            .clamp(0.0, 1.0)
            .max(events[idx - 2].stress.clamp(0.0, 1.0) * 0.62)
    } else {
        prev.stress.clamp(0.0, 1.0)
    };
    let next_stress = next.stress.clamp(0.0, 1.0);

    let next_is_unstressed = next_stress < 0.45;
    // Cross-word resyllabification: word-final `/t, d/` after any vowel before an unstressed
    // vowel-initial word ("let it", "what a", "get a", "at a", "put it", "not a") always flaps.
    let cross_word_flap = !ev.director.word_initial && next.director.word_initial;
    let prev_prominent = prev_eff_stress >= 0.45
        || prev_is_diphthong_offglide
        || cross_word_flap
        || (prev.phoneme != Phoneme::Schwa
            && next.phoneme == Phoneme::Schwa
            && prev_eff_stress >= 0.25);

    next_is_unstressed && prev_prominent
}

fn is_lenited_voiced_obstruent(events: &[PhonemeEvent], idx: usize) -> bool {
    let ev = events[idx];
    if ev.director.vocal_kind != VocalEventKind::Speech
        || ev.duration_s.is_some()
        || !matches!(
            ev.phoneme,
            Phoneme::B | Phoneme::D | Phoneme::G | Phoneme::V | Phoneme::Dh
        )
        || idx == 0
        || idx + 1 >= events.len()
    {
        return false;
    }
    let prev = events[idx - 1];
    let next = events[idx + 1];
    if prev.director.vocal_kind != VocalEventKind::Speech
        || next.director.vocal_kind != VocalEventKind::Speech
        || !prev.phoneme.is_vowel()
        || !next.phoneme.is_vowel()
    {
        return false;
    }
    let next_stress = next.stress.clamp(0.0, 1.0);
    let weak_onset =
        !ev.director.word_initial || ev.director.is_function_word || next_stress < 0.35;
    next_stress < 0.45 && weak_onset
}

fn is_syllabic_sonorant(events: &[PhonemeEvent], idx: usize) -> bool {
    let ev = events[idx];
    if ev.director.vocal_kind != VocalEventKind::Speech
        || !matches!(
            ev.phoneme,
            Phoneme::N | Phoneme::L | Phoneme::R | Phoneme::M
        )
    {
        return false;
    }
    if ev.director.is_syllabic {
        return true;
    }
    if ev.duration_s.is_some()
        || ev.director.word_initial
        || !matches!(ev.phoneme, Phoneme::N | Phoneme::L)
        || idx == 0
    {
        return false;
    }
    let prev = events[idx - 1];
    let prev_obstruent = prev.director.vocal_kind == VocalEventKind::Speech
        && matches!(
            prev.phoneme,
            Phoneme::P
                | Phoneme::B
                | Phoneme::T
                | Phoneme::D
                | Phoneme::K
                | Phoneme::G
                | Phoneme::F
                | Phoneme::V
                | Phoneme::S
                | Phoneme::Z
                | Phoneme::Sh
                | Phoneme::Zh
        );
    let next_same_word_vowel = events.get(idx + 1).is_some_and(|n| {
        n.director.vocal_kind == VocalEventKind::Speech
            && !n.director.word_initial
            && n.phoneme.is_vowel()
    });
    prev_obstruent && !next_same_word_vowel
}

fn is_phrase_break(event: &PhonemeEvent) -> bool {
    event.clause_kind.is_some()
        || event.phoneme == Phoneme::Breath
        || event.director.vocal_kind != VocalEventKind::Speech
        || (event.phoneme == Phoneme::Silence && event.duration_s.unwrap_or(0.115) >= 0.10)
}

fn is_in_phrase_final_syllable(events: &[PhonemeEvent], vowel_idx: usize) -> bool {
    let mut seen_boundary = false;
    for ev in &events[vowel_idx + 1..] {
        if is_phrase_break(ev) {
            break;
        }
        if ev.phoneme == Phoneme::Silence || !ev.phoneme.is_vowel() {
            seen_boundary = true;
        } else if seen_boundary {
            return false;
        }
    }
    true
}

fn upcoming_vowel_phrase_break(events: &[PhonemeEvent], vowel_idx: usize) -> PhraseBreakKind {
    if !is_in_phrase_final_syllable(events, vowel_idx) {
        return PhraseBreakKind::None;
    }
    for ev in &events[vowel_idx + 1..] {
        if is_phrase_break(ev) {
            return break_kind_from_clause(ev.clause_kind);
        }
    }
    if vowel_idx + 2 >= events.len() {
        PhraseBreakKind::Terminal
    } else {
        PhraseBreakKind::None
    }
}

fn upcoming_coda_phrase_break(events: &[PhonemeEvent], cons_idx: usize) -> PhraseBreakKind {
    let ev = events[cons_idx];
    if ev.duration_s.is_some()
        || ev.phoneme.is_vowel()
        || matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
        || ev.director.vocal_kind != VocalEventKind::Speech
    {
        return PhraseBreakKind::None;
    }

    // Must follow at least one vowel in the same clause to be a rime coda consonant.
    let mut has_preceding_vowel = false;
    for prev in events[..cons_idx].iter().rev() {
        if is_phrase_break(prev) {
            break;
        }
        if prev.director.vocal_kind == VocalEventKind::Speech && prev.phoneme.is_vowel() {
            has_preceding_vowel = true;
            break;
        }
    }
    if !has_preceding_vowel {
        return PhraseBreakKind::None;
    }

    for next in &events[cons_idx + 1..] {
        if is_phrase_break(next) {
            return break_kind_from_clause(next.clause_kind);
        }
        if next.director.vocal_kind == VocalEventKind::Speech && next.phoneme.is_vowel() {
            return PhraseBreakKind::None;
        }
    }

    if ev.phoneme.is_plosive() {
        PhraseBreakKind::None
    } else {
        PhraseBreakKind::Terminal
    }
}

/// Identifies continuant onset consonants belonging specifically to a phrase-final syllable
/// (Wightman et al. 1992 / Klatt 1976), separating minimal onset slowing (`1.03–1.07×`) from
/// strong rime (vowel nucleus + coda) lengthening.
fn upcoming_onset_phrase_break(events: &[PhonemeEvent], cons_idx: usize) -> PhraseBreakKind {
    let ev = events[cons_idx];
    if ev.duration_s.is_some()
        || ev.phoneme.is_vowel()
        || ev.phoneme.is_plosive()
        || ev.director.is_syllabic
        || matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
        || ev.director.vocal_kind != VocalEventKind::Speech
    {
        return PhraseBreakKind::None;
    }

    for (offset, next) in events[cons_idx + 1..].iter().enumerate() {
        if is_phrase_break(next) || matches!(next.phoneme, Phoneme::Silence | Phoneme::Breath) {
            return PhraseBreakKind::None;
        }
        if next.director.vocal_kind == VocalEventKind::Speech && next.phoneme.is_vowel() {
            return upcoming_vowel_phrase_break(events, cons_idx + 1 + offset);
        }
    }
    PhraseBreakKind::None
}

/// Returns the clamped stress (`0.0..=1.0`) of the vowel nucleus preceding coda consonant
/// `cons_idx` within the same prosodic clause, defaulting to `1.0` if none is found.
fn preceding_syllable_vowel_stress(events: &[PhonemeEvent], cons_idx: usize) -> f32 {
    for prev in events[..cons_idx].iter().rev() {
        if is_phrase_break(prev) {
            break;
        }
        if prev.director.vocal_kind == VocalEventKind::Speech && prev.phoneme.is_vowel() {
            return prev.stress.clamp(0.0, 1.0);
        }
    }
    1.0
}

/// Returns the clamped stress (`0.0..=1.0`) of the vowel nucleus following onset consonant
/// `cons_idx` within the same prosodic clause, defaulting to `1.0` if none is found.
fn upcoming_onset_vowel_stress(events: &[PhonemeEvent], cons_idx: usize) -> f32 {
    for next in &events[cons_idx + 1..] {
        if is_phrase_break(next) || matches!(next.phoneme, Phoneme::Silence | Phoneme::Breath) {
            break;
        }
        if next.director.vocal_kind == VocalEventKind::Speech && next.phoneme.is_vowel() {
            return next.stress.clamp(0.0, 1.0);
        }
    }
    1.0
}

/// Returns the primary syllable vowel stress for a word-initial content voiceless stop
/// (`P`, `T`, `K`), looking past optional same-word onset liquids/glides (`L, R, W, Y` as in
/// *"closely"*, *"quiet"*, *"crisp"*, *"play"*, *"true"*).
fn onset_voiceless_stop_syllable_stress(events: &[PhonemeEvent], stop_idx: usize) -> Option<f32> {
    let ev = events[stop_idx];
    if !ev.director.word_initial
        || ev.director.is_function_word
        || !matches!(ev.phoneme, Phoneme::P | Phoneme::T | Phoneme::K)
    {
        return None;
    }
    let mut look = stop_idx + 1;
    while look < events.len()
        && look <= stop_idx + 2
        && events[look].director.vocal_kind == VocalEventKind::Speech
        && !events[look].director.word_initial
        && matches!(
            events[look].phoneme,
            Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y
        )
    {
        look += 1;
    }
    events
        .get(look)
        .filter(|n| {
            n.director.vocal_kind == VocalEventKind::Speech
                && !n.director.word_initial
                && n.phoneme.is_vowel()
        })
        .map(|n| n.stress.clamp(0.0, 1.0))
}

fn mark_clause_nuclear(events: &[PhonemeEvent], mask: &mut [bool], start: usize, end: usize) {
    let clause = &events[start..end];
    let mut nuclear_rel: Option<usize> = clause
        .iter()
        .enumerate()
        .filter(|(_, ev)| {
            ev.director.vocal_kind == VocalEventKind::Speech
                && ev.phoneme.is_vowel()
                && ev.director.focus_boost > 0.05
        })
        .max_by(|(ia, a), (ib, b)| a.stress.total_cmp(&b.stress).then_with(|| ia.cmp(ib)))
        .map(|(i, _)| i);

    if nuclear_rel.is_none() {
        for i in (0..clause.len()).rev() {
            let ev = clause[i];
            if ev.director.vocal_kind == VocalEventKind::Speech
                && ev.phoneme.is_vowel()
                && ev.stress >= 0.40
            {
                if i > 0
                    && clause[i - 1].director.vocal_kind == VocalEventKind::Speech
                    && is_diphthong_pair(clause[i - 1].phoneme, ev.phoneme)
                    && clause[i - 1].stress >= 0.40
                {
                    nuclear_rel = Some(i - 1);
                } else {
                    nuclear_rel = Some(i);
                }
                break;
            }
        }
    }

    if let Some(rel) = nuclear_rel {
        let abs = start + rel;
        mask[abs] = true;
        if rel + 1 < clause.len() && is_diphthong_pair(clause[rel].phoneme, clause[rel + 1].phoneme)
        {
            mask[abs + 1] = true;
        }
    }
}

fn compute_clause_nuclear_mask(events: &[PhonemeEvent]) -> Vec<bool> {
    let len = events.len();
    let mut mask = vec![false; len];
    let mut clause_start = 0usize;
    let mut clause_has_speech = false;

    for (idx, ev) in events.iter().enumerate() {
        let is_speech = ev.director.vocal_kind == VocalEventKind::Speech
            && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath);
        if is_speech {
            clause_has_speech = true;
        }
        if ev.clause_kind.is_some() && clause_has_speech {
            mark_clause_nuclear(events, &mut mask, clause_start, idx + 1);
            clause_start = idx + 1;
            clause_has_speech = false;
        }
    }
    if clause_start < len && clause_has_speech {
        mark_clause_nuclear(events, &mut mask, clause_start, len);
    }

    mask
}

fn elastic_vowel_deceleration_scale(ev: &PhonemeEvent, is_nuclear: bool, elasticity: f32) -> f32 {
    if ev.director.vocal_kind != VocalEventKind::Speech
        || !ev.phoneme.is_vowel()
        || ev.duration_s.is_some()
        || ev.director.is_function_word
    {
        return 1.0;
    }
    let stress = ev.stress.clamp(0.0, 1.0);
    let focus = ev.director.focus_boost.clamp(0.0, 1.0);
    let mut scale = if focus > 0.05 || stress >= 0.95 {
        1.0 + (0.10 + 0.04 * focus) * elasticity
    } else if stress >= 0.75 {
        1.0 + 0.09 * elasticity
    } else {
        1.0
    };

    let is_contrast = ev.director.discourse_melody == DiscourseMelody::ContrastTarget;
    let is_anchor = is_nuclear || focus > 0.25 || is_contrast;
    if is_anchor && stress >= 0.65 {
        let mut anchor_lean = 0.06_f32;
        if is_contrast {
            anchor_lean += 0.025;
        }
        if focus > 0.25 {
            anchor_lean += 0.025 * ((focus - 0.25) / 0.75).clamp(0.0, 1.0);
        }
        if is_nuclear && (is_contrast || focus > 0.25) {
            anchor_lean += 0.01;
        }
        scale *= 1.0 + anchor_lean.min(0.10) * elasticity;
    }
    scale
}

/// Computes Campbell (1992) elastic clause tempo modulation multipliers scaled by
/// `habits.tempo_elasticity` (`0.0..=1.0`):
/// - Runs of `>= 2` consecutive unstressed function words (e.g., *"to the"*, *"through the"*,
///   *"of how we"*) compress elastically by `-13%..-18%` at `tempo_elasticity = 1.0`.
/// - Primary-stressed and focused content-word vowel nuclei decelerate elastically by
///   `+9%..+14%`, with an extra `+6%..+10%` expressive anchor lean on clause-nuclear,
///   narrow-focus (`focus_boost > 0.25`), or [`DiscourseMelody::ContrastTarget`] peaks.
/// - Strictly returns exact `1.0` for every event when `tempo_elasticity == 0.0`.
fn compute_elastic_tempo_scales(events: &[PhonemeEvent], tempo_elasticity: f32) -> Vec<f32> {
    let len = events.len();
    let elasticity = if tempo_elasticity.is_finite() {
        tempo_elasticity.clamp(0.0, 1.0)
    } else {
        0.55
    };
    let mut scales = vec![1.0_f32; len];
    if elasticity <= 1e-4 {
        return scales;
    }

    // 1. Segment into contiguous spoken words inside each prosodic phrase to locate runs of
    //    `>= 2` consecutive unstressed function words.
    let mut words: Vec<(usize, usize, bool)> = Vec::new();
    let mut idx = 0usize;
    while idx < len {
        let ev = events[idx];
        let is_speech = ev.director.vocal_kind == VocalEventKind::Speech
            && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath);
        if !is_speech {
            // Sentinel break so function-word runs never bridge across silences/breaths/clauses.
            words.push((idx, idx, false));
            idx += 1;
            continue;
        }
        let w_start = idx;
        idx += 1;
        while idx < len {
            let cur = events[idx];
            let cur_speech = cur.director.vocal_kind == VocalEventKind::Speech
                && !matches!(cur.phoneme, Phoneme::Silence | Phoneme::Breath);
            if !cur_speech || cur.director.word_initial {
                break;
            }
            idx += 1;
        }
        let is_unstr_fn = events[w_start..idx]
            .iter()
            .all(|e| e.director.is_function_word && e.stress.clamp(0.0, 1.0) < 0.45);
        words.push((w_start, idx, is_unstr_fn));
    }

    let mut w = 0usize;
    while w < words.len() {
        if !words[w].2 {
            w += 1;
            continue;
        }
        let run_start_w = w;
        while w < words.len() && words[w].2 {
            w += 1;
        }
        let run_count = w - run_start_w;
        if run_count >= 2 {
            let base_compress = if run_count == 2 { 0.13_f32 } else { 0.18_f32 };
            let ev_start = words[run_start_w].0;
            let ev_end = words[w - 1].1;
            for (slot, ev) in scales[ev_start..ev_end]
                .iter_mut()
                .zip(&events[ev_start..ev_end])
            {
                if ev.duration_s.is_none() && !ev.phoneme.is_plosive() {
                    let frac = if ev.phoneme.is_vowel() { 1.0 } else { 0.70 };
                    *slot *= 1.0 - base_compress * frac * elasticity;
                }
            }
        }
    }

    // 2. Elastic deceleration on primary-stressed and focused content-word vowel nuclei, with
    //    expressive anchor lean (+6%..+10%) on clause-nuclear, focal, or contrastive peaks.
    let nuclear_mask = compute_clause_nuclear_mask(events);
    for ((slot, ev), &is_nuclear) in scales.iter_mut().zip(events).zip(&nuclear_mask) {
        *slot *= elastic_vowel_deceleration_scale(ev, is_nuclear, elasticity);
    }

    scales
}

fn compute_word_syllable_counts(events: &[PhonemeEvent]) -> Vec<usize> {
    let len = events.len();
    if !events.iter().any(|e| e.director.word_initial) {
        return vec![1; len];
    }

    let mut counts = vec![1usize; len];
    let mut idx = 0usize;
    while idx < len {
        let ev = events[idx];
        let is_speech = ev.director.vocal_kind == VocalEventKind::Speech
            && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath);
        if !is_speech {
            idx += 1;
            continue;
        }

        let start = idx;
        idx += 1;
        while idx < len {
            let cur = events[idx];
            let cur_speech = cur.director.vocal_kind == VocalEventKind::Speech
                && !matches!(cur.phoneme, Phoneme::Silence | Phoneme::Breath);
            if !cur_speech || cur.director.word_initial {
                break;
            }
            idx += 1;
        }

        let mut syl_count = 0usize;
        let mut j = start;
        while j < idx {
            if events[j].phoneme.is_vowel() {
                syl_count += 1;
                if j + 1 < idx
                    && events[j + 1].phoneme.is_vowel()
                    && is_diphthong_pair(events[j].phoneme, events[j + 1].phoneme)
                {
                    j += 2;
                    continue;
                }
            }
            j += 1;
        }

        let final_count = syl_count.max(1);
        for slot in &mut counts[start..idx] {
            *slot = final_count;
        }
    }

    counts
}

fn compute_foot_scales(events: &[PhonemeEvent], prosodic_dynamics: f32) -> Vec<f32> {
    let len = events.len();
    let mut scales = vec![1.0_f32; len];
    let mut idx = 0usize;

    while idx < len {
        if is_phrase_break(&events[idx])
            || matches!(events[idx].phoneme, Phoneme::Silence | Phoneme::Breath)
        {
            idx += 1;
            continue;
        }

        let phrase_start = idx;
        while idx < len && !is_phrase_break(&events[idx]) {
            idx += 1;
        }
        let phrase_end = idx;

        // Collect syllable vowel nuclei `(start_idx, end_idx_excl, max_stress)` inside this phrase.
        let mut nuclei: Vec<(usize, usize, f32)> = Vec::new();
        let mut j = phrase_start;
        while j < phrase_end {
            let ev = events[j];
            if ev.director.vocal_kind == VocalEventKind::Speech && ev.phoneme.is_vowel() {
                let mut end = j + 1;
                let mut s = ev.stress.clamp(0.0, 1.0);
                if end < phrase_end
                    && events[end].director.vocal_kind == VocalEventKind::Speech
                    && events[end].phoneme.is_vowel()
                    && is_diphthong_pair(ev.phoneme, events[end].phoneme)
                {
                    s = s.max(events[end].stress.clamp(0.0, 1.0));
                    end += 1;
                }
                nuclei.push((j, end, s));
                j = end;
            } else {
                j += 1;
            }
        }

        // 1. Phrase-initial unstressed anacrusis chain (`>= 3` unstressed syllables before first
        //    stressed beat in a multi-word phrase) receives smooth Lehiste–Klatt compression.
        if len > 6 {
            let first_stressed = nuclei
                .iter()
                .position(|n| n.2 >= 0.55)
                .unwrap_or(nuclei.len());
            if first_stressed >= 3 {
                let extra_n = (first_stressed - 3) as f32;
                let lk_compress = 0.08 + 0.06 * (1.0 - (-0.70 * (extra_n + 1.0)).exp());
                let base = (1.0 - lk_compress).clamp(0.84, 0.92);
                let vowel_scale = weighted_rhythm_scale(base, prosodic_dynamics);
                let cons_scale = f32::midpoint(1.0, vowel_scale);
                let chain_end = nuclei[first_stressed - 1].1;
                for slot in &mut scales[phrase_start..chain_end] {
                    *slot = cons_scale;
                }
                for &(ns, ne, _) in &nuclei[..first_stressed] {
                    for slot in &mut scales[ns..ne] {
                        *slot = vowel_scale;
                    }
                }
            }
        }

        // 2. Group into stress-timed metrical feet: stressed head (`>= 0.55`) + trailing unstressed
        //    syllables up to the next stressed beat or phrase end, applying Lehiste–Klatt non-linear
        //    compression when 3+ unstressed syllables span between stressed nuclei.
        let mut k = 0usize;
        while k < nuclei.len() {
            if nuclei[k].2 < 0.55 {
                k += 1;
                continue;
            }
            let tail_start = k + 1;
            let mut m = tail_start;
            while m < nuclei.len() && nuclei[m].2 < 0.55 {
                m += 1;
            }
            let unstressed_count = m - tail_start;
            if unstressed_count >= 2 {
                let base = if unstressed_count == 2 {
                    0.86
                } else if len > 6 {
                    let extra_n = (unstressed_count - 3) as f32;
                    let lk_compress = 0.08 + 0.06 * (1.0 - (-0.70 * (extra_n + 1.0)).exp());
                    (0.86 * (1.0 - lk_compress)).clamp(0.72, 0.80)
                } else {
                    0.78
                };
                let vowel_scale = weighted_rhythm_scale(base, prosodic_dynamics);
                let cons_scale = f32::midpoint(1.0, vowel_scale);
                let tail_ev_start = nuclei[k].1;
                let tail_ev_end = nuclei[m - 1].1;
                for slot in &mut scales[tail_ev_start..tail_ev_end] {
                    *slot = cons_scale;
                }
                for &(ns, ne, _) in &nuclei[tail_start..m] {
                    for slot in &mut scales[ns..ne] {
                        *slot = vowel_scale;
                    }
                }
            }
            k = m;
        }
    }

    scales
}

/// Computes Morton–Marcus–Frankish (1976/1981) P-center onset compensation multipliers:
/// when a stressed syllable (`stress >= 0.55`, non-function word) begins with a heavy word-initial
/// consonant onset cluster (`>= 2` onset consonants such as `/sp, st, kr, kl, bl, fr/`), tightens
/// the onset cluster and trims the immediately preceding unstressed boundary by `8–12%` so the
/// stressed vowel's perceptual center lands smoothly on the rhythmic beat.
fn compute_pcenter_scales(events: &[PhonemeEvent], plans: &[PlosivePlan]) -> Vec<f32> {
    let len = events.len();
    let mut scales = vec![1.0_f32; len];

    for v_idx in 0..len {
        let v_ev = events[v_idx];
        if v_ev.director.vocal_kind != VocalEventKind::Speech
            || !v_ev.phoneme.is_vowel()
            || v_ev.director.is_function_word
            || v_ev.stress.clamp(0.0, 1.0) < 0.55
            || v_ev.director.word_initial
        {
            continue;
        }

        // Walk backward to the start of this word's onset consonant cluster.
        let mut c_start = v_idx;
        let mut onset_units = 0usize;
        let mut reached_word_init = false;
        while c_start > 0 {
            let prev = events[c_start - 1];
            let is_speech_cons = prev.director.vocal_kind == VocalEventKind::Speech
                && !prev.phoneme.is_vowel()
                && !matches!(prev.phoneme, Phoneme::Silence | Phoneme::Breath);
            if !is_speech_cons {
                break;
            }
            c_start -= 1;
            let active_cons = !matches!(
                plans[c_start],
                PlosivePlan::ElideTrapped | PlosivePlan::FuseIntoNext
            );
            let is_affricate_head = c_start + 1 < v_idx
                && is_affricate_pair(events[c_start].phoneme, events[c_start + 1].phoneme);
            if active_cons && !is_affricate_head {
                onset_units += 1;
            }
            if prev.director.word_initial {
                reached_word_init = true;
                break;
            }
        }

        if !reached_word_init || onset_units < 2 {
            continue;
        }

        let (cons_mult, stop_closure_mult, prev_trim) = if onset_units >= 3 {
            (0.88_f32, 0.90_f32, 0.88_f32)
        } else {
            (0.90_f32, 0.92_f32, 0.90_f32)
        };

        for k in c_start..v_idx {
            if events[k].duration_s.is_none()
                && !matches!(
                    plans[k],
                    PlosivePlan::ElideTrapped | PlosivePlan::FuseIntoNext
                )
            {
                let m = if events[k].phoneme.is_plosive() {
                    stop_closure_mult
                } else {
                    cons_mult
                };
                scales[k] = scales[k].min(m);
            }
        }

        if c_start > 0 {
            let prev_idx = c_start - 1;
            let prev = events[prev_idx];
            if prev.director.vocal_kind == VocalEventKind::Speech
                && !matches!(prev.phoneme, Phoneme::Silence | Phoneme::Breath)
                && prev.duration_s.is_none()
                && !prev.phoneme.is_plosive()
                && prev.stress.clamp(0.0, 1.0) < 0.45
            {
                scales[prev_idx] = scales[prev_idx].min(prev_trim);
            }
        }
    }

    scales
}

/// Returns `true` when an upcoming window of speech events within the current clause contains a
/// contrastive target or high-prominence focal turn.
fn has_upcoming_contrast_or_focus(events: &[PhonemeEvent], start_idx: usize) -> bool {
    let mut seen_speech = 0usize;
    for ev in &events[start_idx..] {
        if ev.clause_kind.is_some()
            || matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
            || ev.director.vocal_kind != VocalEventKind::Speech
        {
            break;
        }
        if ev.director.discourse_melody == DiscourseMelody::ContrastTarget
            || (ev.director.focus_boost >= 0.45 && ev.director.prominence >= 1.12)
        {
            return true;
        }
        seen_speech += 1;
        if seen_speech >= 12 {
            break;
        }
    }
    false
}

fn compute_plosive_plans(events: &[PhonemeEvent]) -> Vec<PlosivePlan> {
    let len = events.len();
    let mut plans = vec![PlosivePlan::Normal; len];

    // Pass 1: Triple-cluster coronal stop elision (`S+T+N`, `K+S+T+D`, `S+T+P`, etc.),
    // preserving affricates (`T+Sh`, `D+Zh`) and word-initial stops.
    for i in 1..len.saturating_sub(1) {
        let ev = events[i];
        if ev.director.vocal_kind != VocalEventKind::Speech
            || ev.duration_s.is_some()
            || !matches!(ev.phoneme, Phoneme::T | Phoneme::D)
            || ev.director.word_initial
            || plans[i - 1] == PlosivePlan::ElideTrapped
        {
            continue;
        }
        let prev = events[i - 1];
        let next = events[i + 1];
        if prev.director.vocal_kind == VocalEventKind::Speech
            && next.director.vocal_kind == VocalEventKind::Speech
            && is_obstruent_or_nasal(prev.phoneme)
            && is_obstruent_or_nasal(next.phoneme)
            && !is_affricate_pair(ev.phoneme, next.phoneme)
        {
            plans[i] = PlosivePlan::ElideTrapped;
        }
    }

    // Pass 2: Homorganic geminate stop fusion (`P+P`, `P+B`, `T+T`, `T+D`, `K+K`, `K+G`)
    // into a single 1.35× held closure followed by the second stop's release.
    for i in 0..len.saturating_sub(1) {
        if plans[i] != PlosivePlan::Normal || plans[i + 1] != PlosivePlan::Normal {
            continue;
        }
        let first = events[i];
        let second = events[i + 1];
        if first.director.vocal_kind != VocalEventKind::Speech
            || second.director.vocal_kind != VocalEventKind::Speech
            || first.duration_s.is_some()
            || second.duration_s.is_some()
            || !first.phoneme.is_plosive()
            || !second.phoneme.is_plosive()
            || !is_homorganic_stop_pair(first.phoneme, second.phoneme)
        {
            continue;
        }
        let second_is_affricate = events.get(i + 2).is_some_and(|n2| {
            n2.director.vocal_kind == VocalEventKind::Speech
                && is_affricate_pair(second.phoneme, n2.phoneme)
        });
        if second_is_affricate {
            continue;
        }
        plans[i] = PlosivePlan::FuseIntoNext;
        plans[i + 1] = PlosivePlan::GeminateHeld { closure_mult: 1.35 };
    }

    plans
}

fn is_non_affricate_consonant(events: &[PhonemeEvent], plans: &[PlosivePlan], idx: usize) -> bool {
    let ev = events[idx];
    if ev.director.vocal_kind != VocalEventKind::Speech
        || ev.phoneme.is_vowel()
        || matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
        || matches!(
            plans[idx],
            PlosivePlan::ElideTrapped | PlosivePlan::FuseIntoNext
        )
    {
        return false;
    }
    let starts_affricate = events.get(idx + 1).is_some_and(|n| {
        n.director.vocal_kind == VocalEventKind::Speech && is_affricate_pair(ev.phoneme, n.phoneme)
    });
    let ends_affricate = idx > 0
        && events[idx - 1].director.vocal_kind == VocalEventKind::Speech
        && is_affricate_pair(events[idx - 1].phoneme, ev.phoneme);
    !starts_affricate && !ends_affricate
}

fn is_in_consonant_cluster(events: &[PhonemeEvent], plans: &[PlosivePlan], idx: usize) -> bool {
    if !is_non_affricate_consonant(events, plans, idx) {
        return false;
    }
    let mut prev_idx = idx;
    while prev_idx > 0 {
        prev_idx -= 1;
        if matches!(
            plans[prev_idx],
            PlosivePlan::ElideTrapped | PlosivePlan::FuseIntoNext
        ) {
            continue;
        }
        if is_non_affricate_consonant(events, plans, prev_idx) {
            return true;
        }
        break;
    }
    let mut next_idx = idx + 1;
    while next_idx < events.len() {
        if matches!(
            plans[next_idx],
            PlosivePlan::ElideTrapped | PlosivePlan::FuseIntoNext
        ) {
            next_idx += 1;
            continue;
        }
        if is_non_affricate_consonant(events, plans, next_idx) {
            return true;
        }
        break;
    }
    false
}

fn finalize_clause(
    items: &mut [ScheduledPhoneme],
    from_idx: usize,
    c_start: f32,
    c_end: f32,
    kind: ClauseKind,
) {
    let span_end = c_end.max(c_start + 1e-4);
    let clause = &mut items[from_idx..];
    for item in clause.iter_mut() {
        item.clause_start_s = c_start;
        item.clause_end_s = span_end;
        item.clause_kind = kind;
    }

    // Nuclear clause accent focus: prefer explicit contrastive `[focus]` vowels when present,
    // otherwise identify the last stressed content vowel nucleus in this clause and boost its
    // stress (×1.15, clamped to 1.0) and F0 prominence.
    let mut nuclear_idx: Option<usize> = clause
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            item.director.vocal_kind == VocalEventKind::Speech
                && item.phoneme.is_vowel()
                && item.director.focus_boost > 0.05
        })
        .max_by(|(ia, a), (ib, b)| a.stress.total_cmp(&b.stress).then_with(|| ia.cmp(ib)))
        .map(|(i, _)| i);

    if nuclear_idx.is_none() {
        for i in (0..clause.len()).rev() {
            let item = clause[i];
            if item.director.vocal_kind == VocalEventKind::Speech
                && item.phoneme.is_vowel()
                && item.stress >= 0.40
            {
                if i > 0
                    && clause[i - 1].director.vocal_kind == VocalEventKind::Speech
                    && is_diphthong_pair(clause[i - 1].phoneme, item.phoneme)
                    && clause[i - 1].stress >= 0.40
                {
                    nuclear_idx = Some(i - 1);
                } else {
                    nuclear_idx = Some(i);
                }
                break;
            }
        }
    }

    if let Some(n_idx) = nuclear_idx {
        let boosted = (clause[n_idx].stress * 1.15).min(1.0);
        clause[n_idx].stress = boosted;
        clause[n_idx].is_nuclear_accent = true;
        if n_idx + 1 < clause.len()
            && is_diphthong_pair(clause[n_idx].phoneme, clause[n_idx + 1].phoneme)
        {
            clause[n_idx + 1].stress = clause[n_idx + 1].stress.max(boosted * 0.62);
            clause[n_idx + 1].is_nuclear_accent = true;
        }
    }
}

/// Resolves an [`Utterance`] into concrete Klatt-scaled timestamps, applying connected English
/// allophonic phonology (unreleased stops, glottalized coda `/t/`, single-closure affricates,
/// homorganic geminate stop fusion, triple-cluster coronal elision, intervocalic/cross-word
/// flapping, dark `/l/`, stress-timed metrical foot compression, polysyllabic shortening,
/// pre-fortis clipping, progressive pre-boundary lengthening, and nuclear clause focus).
#[must_use]
pub fn schedule_utterance(utterance: &Utterance, habits: &SpeakingHabits) -> Vec<ScheduledPhoneme> {
    schedule_utterance_with_accent(utterance, habits, ArticulatorySetting::neutral())
}

#[allow(clippy::too_many_lines)]
pub(crate) fn schedule_utterance_with_accent(
    utterance: &Utterance,
    habits: &SpeakingHabits,
    accent: ArticulatorySetting,
) -> Vec<ScheduledPhoneme> {
    let rate = habits.speaking_rate.clamp(0.4, 2.5);
    let total_events = utterance.events.len();
    let mut cursor = 0.0_f32;
    let mut out = Vec::with_capacity(total_events + total_events / 2);

    let has_word_boundaries = utterance.events.iter().any(|e| e.director.word_initial);
    let word_syllables = compute_word_syllable_counts(&utterance.events);
    let foot_scales = compute_foot_scales(&utterance.events, habits.prosodic_dynamics);
    let elastic_scales = compute_elastic_tempo_scales(&utterance.events, habits.tempo_elasticity);
    let plosive_plans = compute_plosive_plans(&utterance.events);
    let pcenter_scales = compute_pcenter_scales(&utterance.events, &plosive_plans);
    let breath_level = if habits.breath_intake_level.is_finite() {
        habits.breath_intake_level.clamp(0.0, 1.0)
    } else {
        0.35
    };
    let tempo_elasticity = if habits.tempo_elasticity.is_finite() {
        habits.tempo_elasticity.clamp(0.0, 1.0)
    } else {
        0.55
    };

    // Track clause spans (indices into `out`) so each clause receives its own F0 contour arc.
    let mut clause_first_idx = 0usize;
    let mut clause_start_s = 0.0_f32;
    let mut clause_has_speech = false;
    let mut last_speech_end_s = 0.0_f32;
    let mut speech_since_pause_s = 0.0_f32;

    for (idx, ev) in utterance.events.iter().enumerate() {
        let local_rate = rate * ev.director.rate_scale.clamp(0.45, 2.0);
        let stress = ev.stress.clamp(0.0, 1.0);
        let is_non_speech = ev.director.vocal_kind != VocalEventKind::Speech;
        let is_speech = !is_non_speech && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath);

        // Cognitive micro-pause (`~55–85 ms`): before an unpaused high-prominence contrastive
        // turn inside a longer phrase (`>= 0.55 s` continuous speech), insert a natural breathing
        // beat so spoken duty cycle stays human without interrupting singing.
        if is_speech
            && ev.director.word_initial
            && ev.director.sing_f0_hz.is_none()
            && total_events >= 18
            && speech_since_pause_s >= 0.55
            && out.last().is_some_and(|s: &ScheduledPhoneme| {
                !matches!(s.phoneme, Phoneme::Silence | Phoneme::Breath)
            })
            && (ev.director.discourse_melody == DiscourseMelody::ContrastTarget
                || (ev.director.focus_boost >= 0.55 && ev.director.prominence >= 1.15))
        {
            let cog_dur = ((0.058 + 0.024 * tempo_elasticity) / rate).clamp(0.048, 0.090);
            out.push(ScheduledPhoneme {
                phoneme: Phoneme::Silence,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s: cursor,
                end_s: cursor + cog_dur,
                stress: 0.0,
                is_nuclear_accent: false,
                whisper: false,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s,
                clause_end_s: cursor + cog_dur,
                clause_kind: ClauseKind::Statement,
                director: EventDirectorMod::neutral(),
            });
            cursor += cog_dur;
            speech_since_pause_s = 0.0;
        }

        if is_speech && !clause_has_speech {
            clause_start_s = cursor;
            clause_has_speech = true;
        }

        let prev_ev = idx.checked_sub(1).map(|i| utterance.events[i]);
        let next_ev = utterance.events.get(idx + 1).copied();

        // Non-speech physical vocalizations ([sigh], [laugh], [grunt], [throat-clear], [gasp])
        // bypass speech plosive expansion and allophonic rules.
        if is_non_speech {
            let dur = ev
                .duration_s
                .unwrap_or_else(|| ev.phoneme.intrinsic_duration_s())
                / local_rate;
            out.push(ScheduledPhoneme {
                phoneme: ev.phoneme,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s: cursor,
                end_s: cursor + dur,
                stress,
                is_nuclear_accent: false,
                whisper: ev.whisper,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s,
                clause_end_s: cursor + dur,
                clause_kind: ClauseKind::Statement,
                director: ev.director,
            });
            cursor += dur;
            speech_since_pause_s = 0.0;
            if let Some(kind) = ev.clause_kind
                && clause_has_speech
            {
                finalize_clause(
                    &mut out,
                    clause_first_idx,
                    clause_start_s,
                    last_speech_end_s,
                    kind,
                );
                clause_first_idx = out.len();
                clause_start_s = cursor;
                clause_has_speech = false;
            }
            continue;
        }

        if ev.phoneme.is_plosive() {
            let plan = plosive_plans[idx];
            if matches!(plan, PlosivePlan::ElideTrapped | PlosivePlan::FuseIntoNext) {
                continue;
            }

            let next_speech = next_ev.filter(|n| n.director.vocal_kind == VocalEventKind::Speech);

            // Rule 2: True single-closure affricates `/tʃ, dʒ/` (38 ms Closure + 8 ms Burst,
            // zero 42 ms aspiration gap before the fused 58 ms `Sh`/`Zh`).
            if next_speech.is_some_and(|n| is_affricate_pair(ev.phoneme, n.phoneme)) {
                let closure_dur = 0.038 / local_rate;
                let burst_dur = 0.008 / local_rate;
                for (phase, dur) in [
                    (ArticulationPhase::Closure, closure_dur),
                    (ArticulationPhase::Burst, burst_dur),
                ] {
                    out.push(ScheduledPhoneme {
                        phoneme: ev.phoneme,
                        phase,
                        allophone: Allophone::AffricateStop,
                        start_s: cursor,
                        end_s: cursor + dur,
                        stress,
                        is_nuclear_accent: false,
                        whisper: ev.whisper,
                        nasal_anticipate: 0.0,
                        gravel_boost: 0.0,
                        clause_start_s,
                        clause_end_s: cursor + dur,
                        clause_kind: ClauseKind::Statement,
                        director: ev.director,
                    });
                    cursor += dur;
                    speech_since_pause_s += dur;
                }
                last_speech_end_s = cursor;
                continue;
            }

            // Rule 2b: Glottalized coda `/t/` (`[ʔt̚]`) before syllabic nasals or phrase-final `-nt`
            // ("button", "mountain", "important", "written", "certain", "didn't") -> 42 ms closure
            // + 10 ms glottalized phase.
            if plan == PlosivePlan::Normal && is_glottalized_t(&utterance.events, idx) {
                let closure_dur = 0.042 / local_rate;
                let glot_dur = 0.010 / local_rate;
                for (phase, dur, gravel) in [
                    (ArticulationPhase::Closure, closure_dur, 0.25_f32),
                    (ArticulationPhase::Normal, glot_dur, 0.55_f32),
                ] {
                    out.push(ScheduledPhoneme {
                        phoneme: ev.phoneme,
                        phase,
                        allophone: Allophone::Glottalized,
                        start_s: cursor,
                        end_s: cursor + dur,
                        stress,
                        is_nuclear_accent: false,
                        whisper: ev.whisper,
                        nasal_anticipate: 0.0,
                        gravel_boost: gravel,
                        clause_start_s,
                        clause_end_s: cursor + dur,
                        clause_kind: ClauseKind::Statement,
                        director: ev.director,
                    });
                    cursor += dur;
                    speech_since_pause_s += dur;
                }
                last_speech_end_s = cursor;
                continue;
            }

            // Rule 3: Intervocalic & cross-word alveolar flapping (`T`/`D` -> 24 ms voiced tap `/ɾ/`).
            if plan == PlosivePlan::Normal && is_flapped_alveolar(&utterance.events, idx) {
                let flap_dur = 0.024 / local_rate;
                out.push(ScheduledPhoneme {
                    phoneme: ev.phoneme,
                    phase: ArticulationPhase::Normal,
                    allophone: Allophone::Flapped,
                    start_s: cursor,
                    end_s: cursor + flap_dur,
                    stress,
                    is_nuclear_accent: false,
                    whisper: ev.whisper,
                    nasal_anticipate: 0.0,
                    gravel_boost: 0.0,
                    clause_start_s,
                    clause_end_s: cursor + flap_dur,
                    clause_kind: ClauseKind::Statement,
                    director: ev.director,
                });
                cursor += flap_dur;
                speech_since_pause_s += flap_dur;
                last_speech_end_s = cursor;
                continue;
            }

            // Rule 3b: Intervocalic weak voiced stop lenition (`/b, d, g/` -> brief 0.76× closure
            // + softened 7 ms burst with smooth voicing continuity and no aspiration gap).
            if plan == PlosivePlan::Normal && is_lenited_voiced_obstruent(&utterance.events, idx) {
                let closure_dur = (0.048 * 0.76) / local_rate;
                let burst_dur = 0.007 / local_rate;
                for (phase, dur) in [
                    (ArticulationPhase::Closure, closure_dur),
                    (ArticulationPhase::Burst, burst_dur),
                ] {
                    out.push(ScheduledPhoneme {
                        phoneme: ev.phoneme,
                        phase,
                        allophone: Allophone::Lenited,
                        start_s: cursor,
                        end_s: cursor + dur,
                        stress,
                        is_nuclear_accent: false,
                        whisper: ev.whisper,
                        nasal_anticipate: 0.0,
                        gravel_boost: 0.0,
                        clause_start_s,
                        clause_end_s: cursor + dur,
                        clause_kind: ClauseKind::Statement,
                        director: ev.director,
                    });
                    cursor += dur;
                    speech_since_pause_s += dur;
                }
                last_speech_end_s = cursor;
                continue;
            }

            let voiceless = ev.phoneme.is_voiceless();
            let prev_ph = prev_ev.map(|p| p.phoneme);
            let preceded_by_s = prev_ph == Some(Phoneme::S);
            let preceded_by_s_or_n = matches!(prev_ph, Some(Phoneme::S | Phoneme::N));
            let closure_scale = if preceded_by_s_or_n { 0.75 } else { 1.0 };
            let geminate_mult = match plan {
                PlosivePlan::GeminateHeld { closure_mult } => closure_mult,
                _ => 1.0,
            };
            let base_closure = if voiceless { 0.052 } else { 0.048 };

            // Rule 1: Unreleased pre-consonantal stops (`p̚, t̚, k̚, b̚, d̚, g̚`) before another
            // stop, nasal, obstruent, OR cross-word consonant/glide (e.g., `"but where's"`,
            // `"world wakes"`, `"hold back"`) -> shortened Closure + 6 ms gentle release (no
            // explosive burst/VOT hiss). Coda `/t, d/` trapped in a cross-word heavy cluster
            // (`C + {t, d} + C`) smooths to a short `~32 ms` coarticulated transition (`26 + 6 ms`).
            let word_final_before_cons = next_speech.is_some_and(|n| {
                n.director.word_initial
                    && !n.phoneme.is_vowel()
                    && !matches!(n.phoneme, Phoneme::Silence | Phoneme::Breath)
            });
            if next_speech.is_some_and(|n| is_obstruent_or_nasal(n.phoneme))
                || word_final_before_cons
            {
                let heavy_cluster_coronal = matches!(ev.phoneme, Phoneme::T | Phoneme::D)
                    && !ev.director.word_initial
                    && ev.duration_s.is_none()
                    && matches!(plan, PlosivePlan::Normal)
                    && prev_ev.is_some_and(|p| {
                        p.director.vocal_kind == VocalEventKind::Speech
                            && !p.phoneme.is_vowel()
                            && !matches!(p.phoneme, Phoneme::Silence | Phoneme::Breath)
                    })
                    && word_final_before_cons;
                let closure_dur = if heavy_cluster_coronal {
                    0.026 / local_rate
                } else {
                    base_closure * closure_scale * geminate_mult * 0.85 / local_rate
                };
                let release_dur = 0.006 / local_rate;
                for (phase, dur) in [
                    (ArticulationPhase::Closure, closure_dur),
                    (ArticulationPhase::Normal, release_dur),
                ] {
                    out.push(ScheduledPhoneme {
                        phoneme: ev.phoneme,
                        phase,
                        allophone: Allophone::Unreleased,
                        start_s: cursor,
                        end_s: cursor + dur,
                        stress,
                        is_nuclear_accent: false,
                        whisper: ev.whisper,
                        nasal_anticipate: 0.0,
                        gravel_boost: 0.0,
                        clause_start_s,
                        clause_end_s: cursor + dur,
                        clause_kind: ClauseKind::Statement,
                        director: ev.director,
                    });
                    cursor += dur;
                    speech_since_pause_s += dur;
                }
                last_speech_end_s = cursor;
                continue;
            }

            // Standard released 3-phase plosive (before vowels, approximants, or phrase boundary).
            let next_is_clause_boundary = next_ev.is_none_or(|n| {
                matches!(n.phoneme, Phoneme::Silence | Phoneme::Breath)
                    || n.clause_kind.is_some()
                    || n.director.vocal_kind != VocalEventKind::Speech
            });
            let is_clause_final_voiceless = voiceless && next_is_clause_boundary;
            let stop_coda_break = upcoming_coda_phrase_break(&utterance.events, idx);
            let stop_coda_unstressed = (stop_coda_break != PhraseBreakKind::None
                || is_clause_final_voiceless)
                && preceding_syllable_vowel_stress(&utterance.events, idx) < 0.35;
            let coda_boundary_scale = match stop_coda_break {
                PhraseBreakKind::Terminal => {
                    if stop_coda_unstressed {
                        1.05
                    } else {
                        1.20
                    }
                }
                PhraseBreakKind::Continuation => {
                    if stop_coda_unstressed {
                        1.03
                    } else {
                        1.14
                    }
                }
                PhraseBreakKind::Intermediate => {
                    if stop_coda_unstressed {
                        1.01
                    } else {
                        1.08
                    }
                }
                PhraseBreakKind::None => 1.0,
            };
            let is_medial_unstressed = !ev.director.word_initial
                && matches!(plan, PlosivePlan::Normal)
                && next_speech.is_some_and(|n| n.phoneme.is_vowel() && n.stress < 0.45);
            let onset_closure_mult = if is_medial_unstressed { 0.80 } else { 1.0 };
            let raw_closure = base_closure
                * closure_scale
                * onset_closure_mult
                * geminate_mult
                * coda_boundary_scale;
            let pcentered_closure = if (pcenter_scales[idx] - 1.0).abs() > 1e-4 {
                (raw_closure * pcenter_scales[idx]).max(0.030_f32.min(raw_closure))
            } else {
                raw_closure
            };
            let closure_dur = pcentered_closure / local_rate;
            // Lisker & Abramson (1964) authentic English VOT allophony:
            // stressed word-initial voiceless stops (not after `/s/`) separate cleanly by place
            // of articulation (`P`: 12 ms burst + 32–38 ms asp, `T`: 14 ms + 40–48 ms,
            // `K`: 16 ms + 46–56 ms); clause-final voiceless stops before `Silence`/`Breath`/end
            // emit a gentle burst + soft 28–42 ms studio release puff; onset `/s+stop/` stays
            // unaspirated (12 ms) and unstressed medial stops stay brisk (18 ms).
            let stressed_initial_nuc = if voiceless && !preceded_by_s {
                onset_voiceless_stop_syllable_stress(&utterance.events, idx)
                    .filter(|&nuc_s| nuc_s >= 0.45)
            } else {
                None
            };
            let (base_burst, base_aspiration) = if let Some(nuc_s) = stressed_initial_nuc {
                let s_w = ((nuc_s - 0.45) / 0.55).clamp(0.0, 1.0);
                match ev.phoneme {
                    Phoneme::P => (0.012, 0.032 + 0.006 * s_w),
                    Phoneme::T => (0.014, 0.040 + 0.008 * s_w),
                    Phoneme::K => (0.016, 0.046 + 0.010 * s_w),
                    _ => (0.011, 0.042),
                }
            } else if is_clause_final_voiceless {
                let (place_burst, place_asp) = match ev.phoneme {
                    Phoneme::P => (0.011_f32, 0.032_f32),
                    Phoneme::T => (0.012_f32, 0.036_f32),
                    _ => (0.013_f32, 0.040_f32),
                };
                let boundary_scale = match stop_coda_break {
                    PhraseBreakKind::Continuation | PhraseBreakKind::Intermediate => 0.92,
                    PhraseBreakKind::Terminal | PhraseBreakKind::None => 1.0,
                };
                let stress_scale = if stop_coda_unstressed { 0.86 } else { 1.0 };
                let dyn_w = if habits.prosodic_dynamics.is_finite() {
                    habits.prosodic_dynamics.clamp(0.5, 1.5)
                } else {
                    1.0
                };
                let style_scale = (0.92 + 0.08 * dyn_w).clamp(0.92, 1.06);
                let asp =
                    (place_asp * boundary_scale * stress_scale * style_scale).clamp(0.028, 0.042);
                (place_burst, asp)
            } else {
                let burst = if is_medial_unstressed { 0.008 } else { 0.011 };
                let asp = if voiceless {
                    if preceded_by_s {
                        0.012
                    } else if is_medial_unstressed {
                        0.018
                    } else {
                        0.042
                    }
                } else {
                    0.008
                };
                (burst, asp)
            };
            let vot_scale = if habits.vot_scale.is_finite() {
                habits.vot_scale.clamp(0.65, 1.55)
            } else {
                1.0
            };
            let event_accent = ev
                .director
                .accent_code
                .and_then(|code| AccentPreset::all().get(code as usize).copied())
                .map_or(accent, AccentPreset::setting)
                .clamped();
            let burst_dur = (base_burst * vot_scale.sqrt() * event_accent.vot_scale) / local_rate;
            let aspiration_dur =
                (base_aspiration * vot_scale * event_accent.vot_scale) / local_rate;

            for (phase, dur) in [
                (ArticulationPhase::Closure, closure_dur),
                (ArticulationPhase::Burst, burst_dur),
                (ArticulationPhase::Aspiration, aspiration_dur),
            ] {
                out.push(ScheduledPhoneme {
                    phoneme: ev.phoneme,
                    phase,
                    allophone: Allophone::Default,
                    start_s: cursor,
                    end_s: cursor + dur,
                    stress,
                    is_nuclear_accent: false,
                    whisper: ev.whisper,
                    nasal_anticipate: 0.0,
                    gravel_boost: 0.0,
                    clause_start_s,
                    clause_end_s: cursor + dur,
                    clause_kind: ClauseKind::Statement,
                    director: ev.director,
                });
                cursor += dur;
                speech_since_pause_s += dur;
            }
            last_speech_end_s = cursor;
            continue;
        }

        // Contextual allophone selection for non-plosive speech segments.
        let is_affricate_fric = prev_ev.is_some_and(|p| {
            p.director.vocal_kind == VocalEventKind::Speech
                && is_affricate_pair(p.phoneme, ev.phoneme)
        });
        let allophone = if is_affricate_fric {
            Allophone::AffricateFric
        } else if is_syllabic_sonorant(&utterance.events, idx) {
            Allophone::Syllabic
        } else if is_lenited_voiced_obstruent(&utterance.events, idx) {
            Allophone::Lenited
        } else if ev.phoneme == Phoneme::L
            && (ev
                .director
                .accent_code
                .and_then(|code| AccentPreset::all().get(code as usize).copied())
                .map_or(accent, AccentPreset::setting)
                .clamped()
                .lateral_velarization
                >= 0.5
                || !next_ev.is_some_and(|n| {
                    n.director.vocal_kind == VocalEventKind::Speech && n.phoneme.is_vowel()
                }))
        {
            // Rule 4: Coda / pre-consonantal / final `/l/` is velarized dark `/ɫ/`.
            Allophone::DarkL
        } else {
            Allophone::Default
        };

        let base = ev
            .duration_s
            .unwrap_or_else(|| ev.phoneme.intrinsic_duration_s());

        let is_native_diphthong = ev.duration_s.is_none()
            && ev.phoneme.is_vowel()
            && ev.director.diphthong.is_diphthong();
        let is_diphthong_nucleus = !is_native_diphthong
            && ev.duration_s.is_none()
            && ev.phoneme.is_vowel()
            && next_ev.is_some_and(|n| is_diphthong_pair(ev.phoneme, n.phoneme));
        let is_diphthong_offglide = !is_native_diphthong
            && ev.duration_s.is_none()
            && ev.phoneme.is_vowel()
            && prev_ev.is_some_and(|p| {
                !p.director.diphthong.is_diphthong() && is_diphthong_pair(p.phoneme, ev.phoneme)
            });

        // Keep diphthong offglides smoothly energized instead of dropping abruptly.
        let effective_stress = if is_diphthong_offglide {
            let prev_s = prev_ev.map_or(stress, |p| p.stress.clamp(0.0, 1.0));
            stress.max(prev_s * 0.62)
        } else {
            stress
        };

        // Klatt (1976), Wightman (1992), and Campbell (1992) elastic English rhythm scaling:
        // polysyllabic shortening, metrical foot compression, Campbell elastic tempo modulation,
        // unhurried stressed-nucleus & list-item dwell, true pre-fortis clipping (0.74× vs 1.16×),
        // consonant-cluster compression, and rime-specific pre-boundary lengthening (minimal onset
        // vs. strong nucleus + coda + trailing voiceless fricative air).
        let dur = if ev.phoneme == Phoneme::Breath {
            let breath_dur_scale = 0.72 + 0.80 * breath_level;
            (base * breath_dur_scale) / local_rate
        } else if ev.phoneme == Phoneme::Silence {
            let pause_scale = if matches!(
                ev.clause_kind,
                Some(ClauseKind::Continuation | ClauseKind::IntermediatePhrase)
            ) {
                1.08 + 0.16 * tempo_elasticity
            } else if ev.clause_kind.is_some() && base >= 0.14 {
                1.20
            } else {
                1.0
            };
            let mut scaled_pause = base * pause_scale;
            // Extend mid-clause cognitive micro-pauses before contrastive turns (`but/yet/however`)
            // and long-phrase intermediate breaks into a natural 55-85 ms breathing beat.
            if total_events >= 18
                && ev.clause_kind.is_none()
                && (0.035..=0.055).contains(&base)
                && speech_since_pause_s >= 0.25
                && has_upcoming_contrast_or_focus(&utterance.events, idx + 1)
            {
                let cog_target = (0.058 + 0.024 * tempo_elasticity).clamp(0.055, 0.085);
                scaled_pause = scaled_pause.max(cog_target);
            } else if total_events >= 20
                && ev.clause_kind == Some(ClauseKind::IntermediatePhrase)
                && speech_since_pause_s >= 0.65
            {
                let cog_target = (0.058 + 0.022 * tempo_elasticity).clamp(0.055, 0.082);
                scaled_pause = scaled_pause.max(cog_target);
            }
            scaled_pause / local_rate
        } else if is_affricate_fric {
            ev.duration_s.unwrap_or(0.058) / local_rate
        } else {
            let stress_scale = if ev.phoneme.is_vowel() {
                0.66 + 0.56 * stress
            } else {
                0.84 + 0.28 * stress
            };
            let prom = if ev.director.prominence.is_finite() {
                ev.director.prominence.clamp(0.0, 1.5)
            } else {
                0.75
            };
            let is_stressed_vowel_event = |p: PhonemeEvent| {
                p.director.vocal_kind == VocalEventKind::Speech
                    && p.phoneme.is_vowel()
                    && !p.director.is_function_word
                    && (p.stress.clamp(0.0, 1.0) >= 0.70 || p.director.prominence >= 0.95)
            };
            let post_vocalic_sonorant = ev.duration_s.is_none()
                && matches!(
                    ev.phoneme,
                    Phoneme::L | Phoneme::R | Phoneme::M | Phoneme::N | Phoneme::Ng
                )
                && !ev.director.word_initial
                && !ev.director.is_function_word
                && allophone != Allophone::Syllabic
                && (prev_ev.is_some_and(is_stressed_vowel_event)
                    || (idx >= 2
                        && prev_ev.is_some_and(|p| {
                            !p.director.word_initial && matches!(p.phoneme, Phoneme::L | Phoneme::R)
                        })
                        && is_stressed_vowel_event(utterance.events[idx - 2])));
            // Unhurried human stressed-vs-unstressed contrast: +12..+22% dwell on primary-stressed
            // and prominent content vowels/diphthongs and +13..+18% resonant sustain on
            // post-vocalic sonorants, keeping unstressed function syllables compact and nimble.
            let stressed_dwell_scale = if ev.duration_s.is_none() && !ev.director.is_function_word {
                if ev.phoneme.is_vowel() && (effective_stress >= 0.70 || prom >= 0.95) {
                    let stress_w = ((effective_stress - 0.70) / 0.30).clamp(0.0, 1.0);
                    let prom_w = ((prom - 0.85) / 0.45).clamp(0.0, 1.0);
                    let focus_w = ev.director.focus_boost.clamp(0.0, 1.0);
                    let dwell_drive = stress_w.max(prom_w).max(focus_w);
                    let anchor_hold = if prom >= 0.96 {
                        0.04 * ((prom - 0.95) / 0.25).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    1.12 + 0.10 * dwell_drive + anchor_hold
                } else if post_vocalic_sonorant {
                    let prom_w = ((prom - 0.85) / 0.45).clamp(0.0, 1.0);
                    1.13 + 0.05 * prom_w
                } else {
                    1.0
                }
            } else {
                1.0
            };
            // Dramatic vocal weight (+12..+18%) on spoken list items and list-final anchors.
            let list_dwell_scale = if ev.duration_s.is_none()
                && !ev.director.is_function_word
                && matches!(
                    ev.director.discourse_melody,
                    DiscourseMelody::ListItem | DiscourseMelody::ListFinal
                ) {
                let is_final_item = ev.director.discourse_melody == DiscourseMelody::ListFinal;
                if ev.phoneme.is_vowel() && effective_stress >= 0.55 {
                    if is_final_item { 1.18 } else { 1.14 }
                } else if post_vocalic_sonorant {
                    if is_final_item { 1.15 } else { 1.12 }
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let diphthong_scale = if is_native_diphthong {
                if effective_stress >= 0.45 { 1.42 } else { 1.22 }
            } else if is_diphthong_nucleus {
                0.80
            } else if is_diphthong_offglide {
                0.60
            } else {
                1.0
            };
            let allophone_dur_scale = if ev.duration_s.is_none() {
                match allophone {
                    Allophone::Syllabic => 1.35,
                    Allophone::Lenited => 0.76,
                    _ => 1.0,
                }
            } else {
                1.0
            };
            // True English pre-fortis clipping & pre-lenis lengthening (Klatt 1976 Rules 6–7):
            // - Vowels & full diphthongs shorten (`0.74×`) before tautosyllabic voiceless coda
            //   obstruents and lengthen (`1.16×`) before voiced coda obstruents.
            // - Vowels before `sonorant + coda obstruent` clusters (`"sent"` vs `"send"`) scale
            //   anticipatorily (`0.86×` vs `1.10×`), and the coda sonorant itself scales (`0.80×`
            //   vs `1.16×`).
            let is_coda_sonorant_ph = |ph: Phoneme| {
                matches!(
                    ph,
                    Phoneme::M | Phoneme::N | Phoneme::Ng | Phoneme::L | Phoneme::R
                )
            };
            let same_word_speech = |cand: Option<PhonemeEvent>| {
                cand.filter(|n| {
                    n.director.vocal_kind == VocalEventKind::Speech && !n.director.word_initial
                })
            };
            let is_tautosyllabic_coda_obs = |obs_idx: usize| -> bool {
                has_word_boundaries
                    && !same_word_speech(utterance.events.get(obs_idx + 1).copied()).is_some_and(
                        |after| {
                            after.phoneme.is_vowel()
                                || matches!(
                                    after.phoneme,
                                    Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y
                                )
                        },
                    )
            };
            let coda_scale = if ev.duration_s.is_none() && ev.phoneme.is_vowel() {
                let post_vowel_ev = if is_diphthong_nucleus {
                    same_word_speech(utterance.events.get(idx + 2).copied())
                } else {
                    same_word_speech(next_ev)
                };
                if let Some(n) = post_vowel_ev {
                    if n.phoneme.is_voiceless() && n.phoneme != Phoneme::H {
                        0.74
                    } else if is_voiced_obstruent(n.phoneme) {
                        1.16
                    } else if is_coda_sonorant_ph(n.phoneme) {
                        let after_son_idx = if is_diphthong_nucleus {
                            idx + 3
                        } else {
                            idx + 2
                        };
                        if is_tautosyllabic_coda_obs(after_son_idx)
                            && let Some(obs) =
                                same_word_speech(utterance.events.get(after_son_idx).copied())
                        {
                            if obs.phoneme.is_voiceless() && obs.phoneme != Phoneme::H {
                                0.86
                            } else if is_voiced_obstruent(obs.phoneme) {
                                1.10
                            } else {
                                1.0
                            }
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    }
                } else {
                    1.0
                }
            } else if ev.duration_s.is_none()
                && !ev.director.word_initial
                && allophone != Allophone::Syllabic
                && is_coda_sonorant_ph(ev.phoneme)
                && prev_ev.is_some_and(|p| {
                    p.director.vocal_kind == VocalEventKind::Speech && p.phoneme.is_vowel()
                })
                && is_tautosyllabic_coda_obs(idx + 1)
            {
                if let Some(obs) = same_word_speech(next_ev) {
                    if obs.phoneme.is_voiceless() && obs.phoneme != Phoneme::H {
                        0.80
                    } else if is_voiced_obstruent(obs.phoneme) {
                        1.16
                    } else {
                        1.0
                    }
                } else {
                    1.0
                }
            } else {
                1.0
            };
            // Klatt (1976) polysyllabic word compression weighted by `habits.prosodic_dynamics`:
            // progressive compression through 4+ syllable words on stressed nuclei (`1.0 -> 0.90 ->
            // 0.81 -> 0.75 -> 0.72`) plus brisk compression on non-final unstressed medial vowels
            // inside 3+ syllable words.
            let poly_scale = if ev.duration_s.is_none() && ev.phoneme.is_vowel() {
                if effective_stress >= 0.45 {
                    let base_poly = match word_syllables[idx] {
                        0 | 1 => 1.0,
                        2 => 0.90,
                        3 => 0.81,
                        4 => 0.75,
                        _ => 0.72,
                    };
                    weighted_rhythm_scale(base_poly, habits.prosodic_dynamics)
                } else if word_syllables[idx] >= 3
                    && upcoming_vowel_phrase_break(&utterance.events, idx) == PhraseBreakKind::None
                {
                    let base_unstr_poly = if word_syllables[idx] == 3 { 0.90 } else { 0.85 };
                    weighted_rhythm_scale(base_unstr_poly, habits.prosodic_dynamics)
                } else {
                    1.0
                }
            } else {
                1.0
            };
            // Consonant-cluster compression (`0.84×`) on adjacent non-affricate consonants
            // (excluding syllabic nuclei and lenited intervocalic obstruents).
            let cluster_scale = if ev.duration_s.is_none()
                && !ev.phoneme.is_vowel()
                && !matches!(allophone, Allophone::Syllabic | Allophone::Lenited)
                && is_in_consonant_cluster(&utterance.events, &plosive_plans, idx)
            {
                0.84
            } else {
                1.0
            };
            // Wightman et al. (1992) / Klatt (1976) rime-specific pre-boundary lengthening:
            // warm natural dwell on stressed clause-final nuclei (`+36%..+48%`) and codas
            // (`+26%..+36%`), tightened sharply on unstressed clause-final suffixes/codas
            // (`stress < 0.35`, e.g., "-ing" in "morning.", "-ly", "-ley") so unstressed tails
            // finish briskly instead of droning, plus +15% trailing air on stressed clause-final
            // voiceless fricatives (`/f, θ, s, ʃ/`).
            let is_polysyl_word = word_syllables[idx] >= 2;
            let final_scale = if ev.phoneme.is_vowel() {
                match upcoming_vowel_phrase_break(&utterance.events, idx) {
                    PhraseBreakKind::Terminal => {
                        if effective_stress >= 0.45 {
                            1.48
                        } else if effective_stress >= 0.35 {
                            1.24
                        } else if is_polysyl_word {
                            0.88
                        } else {
                            1.06
                        }
                    }
                    PhraseBreakKind::Continuation => {
                        if effective_stress >= 0.45 {
                            1.36
                        } else if effective_stress >= 0.35 {
                            1.18
                        } else if is_polysyl_word {
                            0.92
                        } else {
                            1.04
                        }
                    }
                    PhraseBreakKind::Intermediate => {
                        if effective_stress >= 0.45 {
                            1.16
                        } else if effective_stress >= 0.35 {
                            1.10
                        } else {
                            1.02
                        }
                    }
                    PhraseBreakKind::None => 1.0,
                }
            } else {
                let coda_break = upcoming_coda_phrase_break(&utterance.events, idx);
                let unstressed_coda = coda_break != PhraseBreakKind::None
                    && preceding_syllable_vowel_stress(&utterance.events, idx) < 0.35;
                let base_coda_final = match coda_break {
                    PhraseBreakKind::Terminal => {
                        if unstressed_coda {
                            if is_polysyl_word { 0.85 } else { 1.05 }
                        } else {
                            1.36
                        }
                    }
                    PhraseBreakKind::Continuation => {
                        if unstressed_coda {
                            if is_polysyl_word { 0.90 } else { 1.03 }
                        } else {
                            1.26
                        }
                    }
                    PhraseBreakKind::Intermediate => {
                        if unstressed_coda {
                            1.01
                        } else {
                            1.12
                        }
                    }
                    PhraseBreakKind::None => {
                        let onset_break = upcoming_onset_phrase_break(&utterance.events, idx);
                        let unstressed_onset = onset_break != PhraseBreakKind::None
                            && upcoming_onset_vowel_stress(&utterance.events, idx) < 0.35;
                        if unstressed_onset {
                            if is_polysyl_word { 0.90 } else { 1.0 }
                        } else {
                            match onset_break {
                                PhraseBreakKind::Terminal => 1.07,
                                PhraseBreakKind::Continuation => 1.05,
                                PhraseBreakKind::Intermediate => 1.03,
                                PhraseBreakKind::None => 1.0,
                            }
                        }
                    }
                };
                let fric_air_tail = if ev.duration_s.is_none()
                    && !unstressed_coda
                    && matches!(
                        ev.phoneme,
                        Phoneme::F | Phoneme::Th | Phoneme::S | Phoneme::Sh
                    )
                    && matches!(
                        coda_break,
                        PhraseBreakKind::Terminal | PhraseBreakKind::Continuation
                    ) {
                    1.15
                } else {
                    1.0
                };
                base_coda_final * fric_air_tail
            };

            let linking_glide_scale = if matches!(ev.phoneme, Phoneme::Y | Phoneme::W)
                && !ev.director.word_initial
                && ev.duration_s.is_some_and(|d| (d - 0.032).abs() < 1e-4)
                && stress <= 0.22
                && prev_ev.is_some_and(|p| {
                    p.director.vocal_kind == VocalEventKind::Speech && p.phoneme.is_vowel()
                })
                && next_ev.is_some_and(|n| {
                    n.director.vocal_kind == VocalEventKind::Speech && n.phoneme.is_vowel()
                }) {
                0.84
            } else {
                1.0
            };

            let unscaled = base
                * stress_scale
                * stressed_dwell_scale
                * list_dwell_scale
                * diphthong_scale
                * allophone_dur_scale
                * coda_scale
                * poly_scale
                * cluster_scale
                * final_scale
                * linking_glide_scale;
            // Apply stress-timed metrical foot compression (respecting the 36 ms vowel floor),
            // unstressed function-word compression, and Campbell (1992) elastic tempo push/pull
            // without creating sub-24 ms micro-artifacts.
            let seg_floor = if ev.phoneme == Phoneme::Schwa {
                0.036_f32
            } else if ev.phoneme.is_vowel() {
                0.044_f32
            } else {
                0.024_f32
            };
            let footed = if ev.duration_s.is_none() && (foot_scales[idx] - 1.0).abs() > 1e-4 {
                let scaled = unscaled * foot_scales[idx];
                if ev.phoneme.is_vowel() {
                    scaled.max(seg_floor.min(unscaled))
                } else {
                    scaled
                }
            } else {
                unscaled
            };
            let rhythmic =
                if ev.director.is_function_word && stress < 0.35 && ev.duration_s.is_none() {
                    if ev.phoneme.is_vowel() {
                        let fn_mult = if prom <= 0.35 {
                            let red = ((0.35 - prom) / 0.17).clamp(0.0, 1.0);
                            0.88 - 0.08 * red
                        } else {
                            0.88
                        };
                        (footed * fn_mult).max(seg_floor.min(footed))
                    } else if !ev.phoneme.is_plosive() && prom <= 0.35 {
                        (footed * 0.90).max(seg_floor.min(footed))
                    } else {
                        footed
                    }
                } else {
                    footed
                };
            let elastic = if ev.duration_s.is_none() && (elastic_scales[idx] - 1.0).abs() > 1e-4 {
                let scaled = rhythmic * elastic_scales[idx];
                if elastic_scales[idx] < 1.0 {
                    let elastic_floor = if ev.phoneme.is_vowel() {
                        0.036_f32
                    } else {
                        0.022_f32
                    };
                    scaled.max(elastic_floor.min(rhythmic))
                } else {
                    scaled
                }
            } else {
                rhythmic
            };
            let pcentered = if ev.duration_s.is_none() && (pcenter_scales[idx] - 1.0).abs() > 1e-4 {
                let pc_floor = if ev.phoneme.is_vowel() {
                    0.036_f32
                } else {
                    0.022_f32
                };
                (elastic * pcenter_scales[idx]).max(pc_floor.min(elastic))
            } else {
                elastic
            };
            let final_base = if ev.duration_s.is_none() && allophone == Allophone::Syllabic {
                pcentered.max(0.072)
            } else {
                pcentered
            };
            final_base / local_rate
        };

        let nasal_anticipate = if ev.phoneme.is_vowel() {
            let next_non_silence_is_nasal = utterance.events[idx + 1..]
                .iter()
                .map(|e| e.phoneme)
                .find(|&p| p != Phoneme::Silence)
                .is_some_and(is_nasal);
            let prev_is_nasal = idx
                .checked_sub(1)
                .is_some_and(|i| is_nasal(utterance.events[i].phoneme));
            if next_non_silence_is_nasal {
                0.38
            } else if prev_is_nasal {
                0.18
            } else {
                0.0
            }
        } else {
            0.0
        };

        let gravel_boost = if ev.phoneme.is_vowel() {
            if is_in_phrase_final_syllable(&utterance.events, idx) && effective_stress >= 0.45 {
                0.42
            } else if effective_stress >= 0.85 {
                0.28
            } else {
                0.0
            }
        } else {
            0.0
        };

        out.push(ScheduledPhoneme {
            phoneme: ev.phoneme,
            phase: ArticulationPhase::Normal,
            allophone,
            start_s: cursor,
            end_s: cursor + dur,
            stress: if ev.phoneme == Phoneme::Breath {
                breath_level
            } else {
                effective_stress
            },
            is_nuclear_accent: false,
            whisper: ev.whisper,
            nasal_anticipate,
            gravel_boost,
            clause_start_s,
            clause_end_s: cursor + dur,
            clause_kind: ClauseKind::Statement,
            director: ev.director,
        });
        cursor += dur;
        if is_speech {
            last_speech_end_s = cursor;
            speech_since_pause_s += dur;
        } else if matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath) {
            speech_since_pause_s = 0.0;
        }

        if let Some(kind) = ev.clause_kind
            && clause_has_speech
        {
            finalize_clause(
                &mut out,
                clause_first_idx,
                clause_start_s,
                last_speech_end_s,
                kind,
            );
            clause_first_idx = out.len();
            clause_start_s = cursor;
            clause_has_speech = false;
        }
    }

    if clause_first_idx < out.len() {
        let default_kind = if utterance.is_question {
            ClauseKind::YesNoQuestion
        } else {
            ClauseKind::Statement
        };
        let end_s = if clause_has_speech {
            last_speech_end_s
        } else {
            cursor
        };
        finalize_clause(
            &mut out,
            clause_first_idx,
            clause_start_s,
            end_s,
            default_kind,
        );
    }

    out
}

/// Evaluates a clause-aware Fujisaki/ToBI-inspired `F0` pitch contour (in Hz) at time `t_s`,
/// or locks directly to the musical target note when `active.director.sing_f0_hz` is set.
#[must_use]
pub fn evaluate_f0_hz(
    t_s: f32,
    total_dur_s: f32,
    active: &ScheduledPhoneme,
    is_question: bool,
    habits: &SpeakingHabits,
) -> f32 {
    if let Some(sing_hz) = active.director.sing_f0_hz {
        return sing_hz.clamp(45.0, 1200.0);
    }

    let clause_span = active.clause_end_s - active.clause_start_s;
    let (progress, clause_kind) = if clause_span > 1e-4 {
        (
            ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0),
            active.clause_kind,
        )
    } else {
        let p = if total_dur_s > 1e-4 {
            (t_s / total_dur_s).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let kind = if is_question {
            ClauseKind::YesNoQuestion
        } else {
            active.clause_kind
        };
        (p, kind)
    };

    // Clause-level declination & boundary intonation contour.
    let phrase_semitones = match clause_kind {
        ClauseKind::YesNoQuestion => {
            if progress > 0.76 {
                let tail = (progress - 0.76) / 0.24;
                -0.76 + tail * habits.f0_range_semitones * 0.85
            } else {
                -progress
            }
        }
        ClauseKind::WhQuestion => {
            // WH-questions start high/focused and decline firmly with a subtle dramatic hook.
            let base = 2.0 + (progress * std::f32::consts::PI).sin() * 0.8 - 4.8 * progress;
            let hook = if progress > 0.86 {
                ((progress - 0.86) / 0.14) * 0.9
            } else {
                0.0
            };
            base + hook
        }
        ClauseKind::Continuation => {
            // Non-final comma clause: gentle declination with slight upward continuation cue.
            let base = 1.2 - 2.6 * progress;
            let lift = if progress > 0.78 {
                ((progress - 0.78) / 0.22) * 1.8
            } else {
                0.0
            };
            base + lift
        }
        ClauseKind::Statement => {
            // Declarative statement: onset +1.6 st arching to -3.8 st at clause end (~5.4 st fall).
            let arch = (progress * std::f32::consts::PI).sin() * 0.9;
            1.6 + arch - 5.4 * progress
        }
        ClauseKind::Exclamation => {
            // Exclamation: energetic high onset (+2.6 st), expanded arch, and decisive fall.
            let arch = (progress * std::f32::consts::PI).sin() * 1.4;
            2.6 + arch - 5.2 * progress
        }
        ClauseKind::IntermediatePhrase => {
            // Syntactic intermediate phrase: smooth declination with subtle H- continuation cue.
            let base = 1.0 - 1.8 * progress;
            let lift = if progress > 0.80 {
                ((progress - 0.80) / 0.20) * 1.0
            } else {
                0.0
            };
            base + lift
        }
    };

    // Syllable-aligned H* pitch accent peaking smoothly across stressed vowels, with extra
    // prominence on the clause's primary nuclear accent.
    let accent_semitones = if active.phoneme.is_vowel() {
        let dur = (active.end_s - active.start_s).max(1e-4);
        let u = ((t_s - active.start_s) / dur).clamp(0.0, 1.0);
        let gesture = 0.62 + 0.38 * (u * std::f32::consts::PI).sin();
        let nuclear_boost = if active.is_nuclear_accent { 1.35 } else { 1.0 };
        active.stress * habits.f0_range_semitones * 0.28 * gesture * nuclear_boost
    } else {
        0.0
    };

    let total_semitones = phrase_semitones + accent_semitones + active.director.f0_shift_st;
    habits.base_f0_hz * 2.0_f32.powf(total_semitones / 12.0)
}

/// Evaluates the biomechanical subglottal syllable pressure arc multiplier for `active` at
/// normalized segment progression `u` (`0.0..=1.0`) and clause progress `clause_progress`
/// (`0.0..=1.0`).
///
/// Models two coupled respiratory forces (Ladefoged 1967; Lieberman 1967; Strik & Boves 1995):
/// 1. **Syllable-nucleus chest pulse**: primary stressed, nuclear, and linguistically prominent
///    content vowels (`director.prominence`) receive a smooth raised-sine diaphragm push
///    (`+12%` at neutral prominence, swelling to `+18%..+28%` on focused/contrastive peaks),
///    while unstressed function words and [`DiscourseMelody::Parenthetical`] asides relax
///    smoothly by `-14%..-22%` for effortless stress-timed gliding.
/// 2. **Breath-group phrase-final taper**: gradual elastic recoil across the clause followed
///    by a smoothstep terminal subglottal pressure decay whose depth tracks [`ClauseKind`]
///    (deepest on declarative statements, well-supported on yes/no questions and continuations).
#[must_use]
pub fn subglottal_pressure_arc_scale(
    active: &ScheduledPhoneme,
    u: f32,
    clause_progress: f32,
    prosodic_dynamics: f32,
) -> f32 {
    let u_clamped = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let prog = if clause_progress.is_finite() {
        clause_progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dyn_w = if prosodic_dynamics.is_finite() {
        prosodic_dynamics.clamp(0.5, 1.5)
    } else {
        1.0
    };
    let stress = active.stress.clamp(0.0, 1.0);
    let salience = if active.director.prominence.is_finite() {
        active.director.prominence.clamp(0.0, 1.5)
    } else {
        0.75
    };

    // 1. Syllable-nucleus respiratory swell coupled to linguistic prominence & discourse melody.
    let nucleus_arch = (std::f32::consts::PI * u_clamped).sin();
    let syllable_scale = if active.phoneme.is_vowel() {
        if active.director.discourse_melody == DiscourseMelody::Parenthetical {
            let drop = (0.16 + 0.08 * (0.75 - salience).clamp(0.0, 0.60)) * dyn_w;
            (1.0 - drop.min(0.24)) * (0.96 + 0.04 * nucleus_arch)
        } else if active.is_nuclear_accent || stress >= 0.75 || salience >= 1.05 {
            let prom_w = if active.is_nuclear_accent {
                1.0
            } else if stress >= 0.75 {
                ((stress - 0.65) / 0.20).clamp(0.5, 1.0)
            } else {
                0.65
            };
            let focus_extra = 0.04 * active.director.focus_boost.clamp(0.0, 1.0);
            let prom_extra = (salience - 0.75).max(0.0) * 0.24;
            let push = (0.12 * prom_w + focus_extra + prom_extra) * dyn_w;
            1.0 + push * (0.30 + 0.70 * nucleus_arch)
        } else if stress < 0.45 {
            let unstr_w = ((0.55 - stress) / 0.25).clamp(0.0, 1.0);
            let prom_drop = (0.75 - salience).max(0.0) * 0.11;
            let fn_drop = if active.director.is_function_word {
                0.01
            } else {
                0.0
            };
            let relax = (0.14 * unstr_w + prom_drop + fn_drop).min(0.24) * dyn_w;
            (1.0 - relax) * (0.97 + 0.03 * nucleus_arch)
        } else {
            let blend = ((stress - 0.45) / 0.30).clamp(0.0, 1.0);
            let prom_shift = (salience - 0.75) * 0.18;
            let mid_offset = (-0.056 + 0.116 * blend + prom_shift) * dyn_w;
            1.0 + mid_offset * (0.40 + 0.60 * nucleus_arch)
        }
    } else {
        1.0
    };

    // 2. Breath-group elastic recoil + smoothstep phrase-final subglottal pressure taper.
    let recoil = 0.06 * prog;
    let tail = ((prog - 0.72) / 0.28).clamp(0.0, 1.0);
    let tail_smooth = tail * tail * (3.0 - 2.0 * tail);
    let final_drop = match active.clause_kind {
        ClauseKind::Statement | ClauseKind::WhQuestion => 0.22,
        ClauseKind::Exclamation => 0.14,
        ClauseKind::Continuation | ClauseKind::IntermediatePhrase => 0.10,
        ClauseKind::YesNoQuestion => 0.06,
    };
    let phrase_scale = (1.0 - (recoil + final_drop * tail_smooth) * dyn_w).clamp(0.65, 1.05);

    (syllable_scale * phrase_scale).clamp(0.55, 1.32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;

    #[test]
    fn ukrainian_accent_shortens_vot_and_velarizes_onset_l() {
        let utterance = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::P, 0.8),
                PhonemeEvent::new(Phoneme::Ah, 0.8),
                PhonemeEvent::new(Phoneme::L, 0.5),
                PhonemeEvent::new(Phoneme::Ee, 0.5),
            ],
            is_question: false,
        };
        let habits = SpeakingHabits::default();
        let neutral = schedule_utterance(&utterance, &habits);
        let uk = schedule_utterance_with_accent(
            &utterance,
            &habits,
            AccentPreset::UkrainianZone.setting(),
        );
        let aspiration = |events: &[ScheduledPhoneme]| {
            let p = events
                .iter()
                .find(|e| e.phoneme == Phoneme::P && e.phase == ArticulationPhase::Aspiration)
                .unwrap();
            p.end_s - p.start_s
        };
        assert!((aspiration(&uk) / aspiration(&neutral) - 0.72).abs() < 1e-5);
        let release = |events: &[ScheduledPhoneme]| {
            events
                .iter()
                .filter(|e| {
                    e.phoneme == Phoneme::P
                        && matches!(
                            e.phase,
                            ArticulationPhase::Burst | ArticulationPhase::Aspiration
                        )
                })
                .map(|e| e.end_s - e.start_s)
                .sum::<f32>()
        };
        assert!((release(&uk) / release(&neutral) - 0.72).abs() < 1e-5);
        assert_eq!(
            neutral
                .iter()
                .find(|e| e.phoneme == Phoneme::L)
                .unwrap()
                .allophone,
            Allophone::Default
        );
        assert_eq!(
            uk.iter()
                .find(|e| e.phoneme == Phoneme::L)
                .unwrap()
                .allophone,
            Allophone::DarkL
        );

        let mut tagged = utterance.clone();
        for event in &mut tagged.events {
            event.director.accent_code = Some(7);
        }
        let inline = schedule_utterance(&tagged, &habits);
        assert!((aspiration(&inline) - aspiration(&uk)).abs() < 1e-6);
        assert_eq!(
            inline
                .iter()
                .find(|e| e.phoneme == Phoneme::L)
                .unwrap()
                .allophone,
            Allophone::DarkL
        );
        tagged.events[0].director.accent_code = Some(0);
        let overridden =
            schedule_utterance_with_accent(&tagged, &habits, AccentPreset::UkrainianZone.setting());
        assert!((aspiration(&overridden) - aspiration(&neutral)).abs() < 1e-6);
    }

    #[test]
    fn expands_plosives_into_three_phases() {
        let profile = SpeakerProfile::neutral_male();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::P, 0.5),
                PhonemeEvent::new(Phoneme::Ah, 0.9),
                PhonemeEvent::new(Phoneme::B, 0.4),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);
        assert_eq!(sched.len(), 7);
        assert_eq!(sched[0].phase, ArticulationPhase::Closure);
        assert_eq!(sched[1].phase, ArticulationPhase::Burst);
        assert_eq!(sched[2].phase, ArticulationPhase::Aspiration);
        assert!((sched[0].end_s - sched[0].start_s - 0.052).abs() < 1e-5);
        assert!((sched[1].end_s - sched[1].start_s - 0.011).abs() < 1e-5);
        assert!((sched[2].end_s - sched[2].start_s - 0.042).abs() < 1e-5);

        assert_eq!(sched[3].phase, ArticulationPhase::Normal);

        assert_eq!(sched[4].phase, ArticulationPhase::Closure);
        assert_eq!(sched[5].phase, ArticulationPhase::Burst);
        assert_eq!(sched[6].phase, ArticulationPhase::Aspiration);
        assert!((sched[4].end_s - sched[4].start_s - 0.048).abs() < 1e-5);
        assert!((sched[5].end_s - sched[5].start_s - 0.011).abs() < 1e-5);
        assert!((sched[6].end_s - sched[6].start_s - 0.008).abs() < 1e-5);
    }

    #[test]
    fn noise_spec_matches_consonant_classes() {
        assert_eq!(
            Phoneme::P.noise_spec(ArticulationPhase::Burst),
            Some((850.0, 1.3, 0.82))
        );
        assert_eq!(
            Phoneme::T.noise_spec(ArticulationPhase::Aspiration),
            Some((1850.0, 0.85, 0.36))
        );
        assert_eq!(
            Phoneme::D.noise_spec(ArticulationPhase::Aspiration),
            Some((1400.0, 0.9, 0.12))
        );
        assert_eq!(
            Phoneme::S.noise_spec(ArticulationPhase::Normal),
            Some((6300.0, 3.0, 0.72))
        );
        assert_eq!(Phoneme::P.noise_spec(ArticulationPhase::Closure), None);
        assert_eq!(Phoneme::Ah.noise_spec(ArticulationPhase::Normal), None);
    }

    #[test]
    fn f0_contour_is_expressive_for_statements_and_questions() {
        let profile = SpeakerProfile::neutral_male();
        let active_unstressed = ScheduledPhoneme {
            phoneme: Phoneme::Ah,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s: 0.0,
            end_s: 1.0,
            stress: 0.0,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.0,
            clause_kind: ClauseKind::Statement,
            director: EventDirectorMod::neutral(),
        };
        let f0_start = evaluate_f0_hz(0.0, 1.0, &active_unstressed, false, &profile.habits);
        let f0_end = evaluate_f0_hz(1.0, 1.0, &active_unstressed, false, &profile.habits);
        let drop_st = 12.0 * (f0_start / f0_end).log2();
        assert!((drop_st - 5.4).abs() < 0.05);

        let q_pre = evaluate_f0_hz(0.76, 1.0, &active_unstressed, true, &profile.habits);
        let q_end = evaluate_f0_hz(1.0, 1.0, &active_unstressed, true, &profile.habits);
        let rise_st = 12.0 * (q_end / q_pre).log2();
        assert!((rise_st - profile.habits.f0_range_semitones * 0.85).abs() < 0.05);
    }

    #[test]
    fn schedules_coarticulation_and_cluster_closure_shortening() {
        let profile = SpeakerProfile::neutral_male();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::S, 0.3),
                PhonemeEvent::new(Phoneme::T, 0.3),
                PhonemeEvent::new(Phoneme::Ah, 0.9),
                PhonemeEvent::new(Phoneme::N, 0.3),
                PhonemeEvent::new(Phoneme::D, 0.3),
                PhonemeEvent::new(Phoneme::Oh, 0.85),
                PhonemeEvent::new(Phoneme::Uu, 0.3),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);
        let t_closure = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::T && s.phase == ArticulationPhase::Closure)
            .expect("missing /t/ closure");
        assert!((t_closure.end_s - t_closure.start_s - 0.052 * 0.75).abs() < 1e-5);
        let t_asp = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::T && s.phase == ArticulationPhase::Aspiration)
            .expect("missing /t/ aspiration");
        assert!((t_asp.end_s - t_asp.start_s - 0.012).abs() < 1e-5);

        let d_closure = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::D && s.phase == ArticulationPhase::Closure)
            .expect("missing /d/ closure");
        assert!((d_closure.end_s - d_closure.start_s - 0.048 * 0.75).abs() < 1e-5);

        let ah = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Ah)
            .expect("missing /a/");
        assert!((ah.nasal_anticipate - 0.38).abs() < 1e-5);
        assert!(ah.gravel_boost >= 0.25);

        let oh = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Oh)
            .expect("missing /o/");
        assert!(oh.gravel_boost >= 0.35);

        // Carryover nasalization: "no" -> /n/ /o/
        let utt_no = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::N, 0.3),
                PhonemeEvent::new(Phoneme::Oh, 0.85),
                PhonemeEvent::new(Phoneme::Uu, 0.3),
            ],
            is_question: false,
        };
        let sched_no = schedule_utterance(&utt_no, &profile.habits);
        let no_oh = sched_no
            .iter()
            .find(|s| s.phoneme == Phoneme::Oh)
            .expect("missing /o/");
        assert!((no_oh.nasal_anticipate - 0.18).abs() < 1e-5);
    }

    #[test]
    fn unreleased_preconsonantal_stops_suppress_burst_and_aspiration() {
        let profile = SpeakerProfile::neutral_male();
        // "let my" -> /l eh t m ah ee/ (T before nasal M) and "I'd pay" -> D before P.
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::L, 0.3),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::T, 0.3),
                PhonemeEvent::new(Phoneme::M, 0.2),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::D, 0.3),
                PhonemeEvent::new(Phoneme::P, 0.3),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);

        let t_spans: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::T).collect();
        assert_eq!(
            t_spans.len(),
            2,
            "unreleased /t/ must emit Closure + 6 ms release only"
        );
        assert_eq!(t_spans[0].phase, ArticulationPhase::Closure);
        assert_eq!(t_spans[0].allophone, Allophone::Unreleased);
        assert!((t_spans[0].end_s - t_spans[0].start_s - 0.052 * 0.85).abs() < 1e-5);
        assert_eq!(t_spans[1].phase, ArticulationPhase::Normal);
        assert_eq!(t_spans[1].allophone, Allophone::Unreleased);
        assert!((t_spans[1].end_s - t_spans[1].start_s - 0.006).abs() < 1e-5);

        let d_spans: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::D).collect();
        assert_eq!(
            d_spans.len(),
            2,
            "unreleased /d/ before /p/ must emit 2 spans"
        );
        assert_eq!(d_spans[0].allophone, Allophone::Unreleased);
        assert!((d_spans[0].end_s - d_spans[0].start_s - 0.048 * 0.85).abs() < 1e-5);
        assert!((d_spans[1].end_s - d_spans[1].start_s - 0.006).abs() < 1e-5);

        // Following P before vowel Eh must remain a released 3-phase stop.
        let p_spans: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::P).collect();
        assert_eq!(p_spans.len(), 3);
        assert_eq!(p_spans[0].allophone, Allophone::Default);
    }

    #[test]
    fn fuses_english_affricates_without_aspiration_gap() {
        let profile = SpeakerProfile::neutral_male();
        // "actually" (/ae k t sh oo/) + "just" (/d zh uh s t/)
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::K, 0.25),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::Sh, 0.25),
                PhonemeEvent::new(Phoneme::Oo, 0.30),
                PhonemeEvent::new(Phoneme::D, 0.25),
                PhonemeEvent::new(Phoneme::Zh, 0.25),
                PhonemeEvent::new(Phoneme::Uh, 0.85),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);

        // K before T is unreleased.
        let k_spans: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::K).collect();
        assert_eq!(k_spans.len(), 2);
        assert_eq!(k_spans[0].allophone, Allophone::Unreleased);

        // T + Sh fused into 38 ms Closure + 8 ms Burst + 58 ms AffricateFric (zero Aspiration).
        let t_spans: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::T).collect();
        assert_eq!(t_spans.len(), 2);
        assert_eq!(t_spans[0].phase, ArticulationPhase::Closure);
        assert_eq!(t_spans[0].allophone, Allophone::AffricateStop);
        assert!((t_spans[0].end_s - t_spans[0].start_s - 0.038).abs() < 1e-5);
        assert_eq!(t_spans[1].phase, ArticulationPhase::Burst);
        assert_eq!(t_spans[1].allophone, Allophone::AffricateStop);
        assert!((t_spans[1].end_s - t_spans[1].start_s - 0.008).abs() < 1e-5);
        assert!(
            !t_spans
                .iter()
                .any(|s| s.phase == ArticulationPhase::Aspiration),
            "affricate /tʃ/ must not emit an aspiration phase"
        );

        let sh = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Sh)
            .expect("missing /sh/");
        assert_eq!(sh.allophone, Allophone::AffricateFric);
        assert!((sh.end_s - sh.start_s - 0.058).abs() < 1e-5);

        // D + Zh fused identically.
        let d_spans: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::D).collect();
        assert_eq!(d_spans.len(), 2);
        assert_eq!(d_spans[0].allophone, Allophone::AffricateStop);
        assert!((d_spans[0].end_s - d_spans[0].start_s - 0.038).abs() < 1e-5);
        assert!((d_spans[1].end_s - d_spans[1].start_s - 0.008).abs() < 1e-5);

        let zh = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Zh)
            .expect("missing /zh/");
        assert_eq!(zh.allophone, Allophone::AffricateFric);
        assert!((zh.end_s - zh.start_s - 0.058).abs() < 1e-5);
    }

    #[test]
    fn flaps_intervocalic_alveolars_only_before_unstressed_vowels() {
        let profile = SpeakerProfile::neutral_male();
        // "better" -> /b eh t er/ (flaps) and "later" -> /l eh ee t er/ (flaps after diphthong).
        let better = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::B, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::Er, 0.30),
            ],
            is_question: false,
        };
        let b_sched = schedule_utterance(&better, &profile.habits);
        let t_spans: Vec<_> = b_sched.iter().filter(|s| s.phoneme == Phoneme::T).collect();
        assert_eq!(t_spans.len(), 1, "flapped /t/ must be a single 24 ms tap");
        assert_eq!(t_spans[0].phase, ArticulationPhase::Normal);
        assert_eq!(t_spans[0].allophone, Allophone::Flapped);
        assert!((t_spans[0].end_s - t_spans[0].start_s - 0.024).abs() < 1e-5);

        // "today" -> /t schwa d eh ee/ (D precedes stressed Eh -> must NOT flap!).
        let today = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::Schwa, 0.30),
                PhonemeEvent::new(Phoneme::D, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::Ee, 0.30),
            ],
            is_question: false,
        };
        let t_sched = schedule_utterance(&today, &profile.habits);
        let d_spans: Vec<_> = t_sched.iter().filter(|s| s.phoneme == Phoneme::D).collect();
        assert_eq!(
            d_spans.len(),
            3,
            "/d/ before stressed vowel must stay 3-phase"
        );
        assert_eq!(d_spans[0].allophone, Allophone::Default);
    }

    #[test]
    fn distinguishes_dark_coda_l_from_light_onset_l() {
        let profile = SpeakerProfile::neutral_male();
        // "let" (/l eh t/) -> light L; "world" (/w er l d/) and "deal" (/d ee l/) -> dark L.
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::W, 0.25),
                PhonemeEvent::new(Phoneme::Er, 0.85),
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::D, 0.25),
                PhonemeEvent::new(Phoneme::Ee, 0.85),
                PhonemeEvent::new(Phoneme::L, 0.25),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);
        let ls: Vec<_> = sched.iter().filter(|s| s.phoneme == Phoneme::L).collect();
        assert_eq!(ls.len(), 3);
        assert_eq!(
            ls[0].allophone,
            Allophone::Default,
            "prevocalic /l/ is light"
        );
        assert_eq!(
            ls[1].allophone,
            Allophone::DarkL,
            "pre-consonantal /l/ is dark"
        );
        assert_eq!(
            ls[2].allophone,
            Allophone::DarkL,
            "utterance-final /l/ is dark"
        );
    }

    #[test]
    fn boosts_nuclear_clause_accent_and_compresses_unstressed_schwa() {
        let profile = SpeakerProfile::neutral_male();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::H, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.80),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Schwa, 0.30),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.80),
                PhonemeEvent::new(Phoneme::Ee, 0.28),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);

        let ah = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Ah)
            .expect("missing /a/");
        let eh = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Eh)
            .expect("missing /eh/");
        assert!(!ah.is_nuclear_accent);
        assert!(eh.is_nuclear_accent);
        assert!((eh.stress - 0.80 * 1.15).abs() < 1e-5);

        let schwa = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Schwa)
            .expect("missing schwa");
        let schwa_ms = (schwa.end_s - schwa.start_s) * 1000.0;
        assert!(
            (42.0..=52.0).contains(&schwa_ms),
            "expected crisp ~48 ms unstressed schwa, got {schwa_ms:.1} ms"
        );

        // Nuclear accent raises F0 prominence compared to an identical non-nuclear vowel.
        let mut non_nuclear = *eh;
        non_nuclear.is_nuclear_accent = false;
        let mid_t = f32::midpoint(eh.start_s, eh.end_s);
        let total = sched.last().map_or(1.0, |s| s.end_s);
        let f0_nuc = evaluate_f0_hz(mid_t, total, eh, false, &profile.habits);
        let f0_reg = evaluate_f0_hz(mid_t, total, &non_nuclear, false, &profile.habits);
        assert!(
            f0_nuc > f0_reg + 1.0,
            "nuclear accent must lift F0 ({f0_nuc} vs {f0_reg})"
        );
    }

    #[test]
    fn constriction_segment_norm_covers_obstruents_and_aspirates() {
        assert_eq!(Phoneme::S.constriction_segment_norm(), Some((0.84, 0.55)));
        assert_eq!(Phoneme::T.constriction_segment_norm(), Some((0.84, 0.55)));
        assert_eq!(Phoneme::Sh.constriction_segment_norm(), Some((0.76, 0.65)));
        assert_eq!(Phoneme::Zh.constriction_segment_norm(), Some((0.76, 0.65)));
        assert_eq!(Phoneme::K.constriction_segment_norm(), Some((0.55, 0.72)));
        assert_eq!(Phoneme::G.constriction_segment_norm(), Some((0.55, 0.72)));
        assert_eq!(Phoneme::F.constriction_segment_norm(), Some((0.94, 0.45)));
        assert_eq!(Phoneme::P.constriction_segment_norm(), Some((0.94, 0.45)));
        assert_eq!(Phoneme::Th.constriction_segment_norm(), Some((0.89, 0.48)));
        assert_eq!(Phoneme::Dh.constriction_segment_norm(), Some((0.89, 0.48)));
        assert_eq!(Phoneme::H.constriction_segment_norm(), Some((0.04, 0.90)));
        assert_eq!(Phoneme::Ah.constriction_segment_norm(), None);
        assert_eq!(Phoneme::M.constriction_segment_norm(), None);
        assert_eq!(Phoneme::L.constriction_segment_norm(), None);
    }

    #[test]
    fn singing_f0_override_locks_pitch_and_non_speech_schedules_cleanly() {
        let profile = SpeakerProfile::neutral_male();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::non_speech(VocalEventKind::Sigh, 0.42),
                PhonemeEvent::new(Phoneme::Ah, 0.85).with_sing_f0(220.0),
                PhonemeEvent::non_speech(VocalEventKind::Gasp, 0.24),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);
        assert_eq!(sched.len(), 3);
        assert_eq!(sched[0].director.vocal_kind, VocalEventKind::Sigh);
        assert!((sched[0].end_s - sched[0].start_s - 0.42).abs() < 1e-5);
        assert_eq!(sched[2].director.vocal_kind, VocalEventKind::Gasp);

        let f0 = evaluate_f0_hz(
            f32::midpoint(sched[1].start_s, sched[1].end_s),
            sched[2].end_s,
            &sched[1],
            false,
            &profile.habits,
        );
        assert!((f0 - 220.0).abs() < 1e-4);
    }

    #[test]
    fn accent_codes_and_extended_director_mod_defaults_clamp_and_lerp() {
        assert_eq!(accent_code_from_name("neutral"), Some(0));
        assert_eq!(accent_code_from_name("american"), Some(1));
        assert_eq!(accent_code_from_name("GA"), Some(1));
        assert_eq!(accent_code_from_name("rp"), Some(2));
        assert_eq!(accent_code_from_name("british"), Some(2));
        assert_eq!(accent_code_from_name("slavic"), Some(3));
        assert_eq!(accent_code_from_name("twang"), Some(4));
        assert_eq!(accent_code_from_name("french"), Some(5));
        assert_eq!(accent_code_from_name("tough"), Some(6));
        assert_eq!(accent_code_from_name("gritted"), Some(6));
        assert_eq!(accent_code_from_name("ukrainian-zone"), Some(7));
        assert_eq!(accent_code_from_name("Ukrainian"), Some(7));
        assert_eq!(accent_code_from_name("ua"), Some(7));
        assert_eq!(accent_code_from_name("martian"), None);

        let a = EventDirectorMod::neutral();
        assert_eq!(a.wall_material, None);
        assert!((a.congestion - 0.0).abs() < 1e-6);
        assert!((a.jaw_clench - 0.0).abs() < 1e-6);
        assert!((a.hydration - 0.8).abs() < 1e-6);
        assert!((a.heart_rate_bpm - 72.0).abs() < 1e-6);
        assert!((a.adrenaline - 0.0).abs() < 1e-6);
        assert!((a.self_voice_mix - 0.0).abs() < 1e-6);
        assert!((a.azimuth_deg - 0.0).abs() < 1e-6);
        assert_eq!(a.accent_code, None);

        let mut b = EventDirectorMod::neutral();
        b.wall_material = Some(WallMaterial::BrassHorn);
        b.congestion = 1.4;
        b.jaw_clench = 0.8;
        b.hydration = -0.2;
        b.heart_rate_bpm = 260.0;
        b.adrenaline = 0.9;
        b.self_voice_mix = 0.6;
        b.azimuth_deg = -210.0;
        b.accent_code = Some(9);
        let b = b.clamped();
        assert!((b.congestion - 1.0).abs() < 1e-6);
        assert!((b.hydration - 0.0).abs() < 1e-6);
        assert!((b.heart_rate_bpm - 200.0).abs() < 1e-6);
        assert!((b.azimuth_deg - (-180.0)).abs() < 1e-6);
        assert_eq!(b.accent_code, Some(7));

        let mid = a.lerp(&b, 0.5);
        assert_eq!(mid.wall_material, Some(WallMaterial::BrassHorn));
        assert_eq!(mid.accent_code, Some(7));
        assert!((mid.congestion - 0.5).abs() < 1e-5);
        assert!((mid.jaw_clench - 0.4).abs() < 1e-5);
        assert!((mid.hydration - 0.4).abs() < 1e-5);
        assert!((mid.heart_rate_bpm - 136.0).abs() < 1e-4);
        assert!((mid.azimuth_deg - (-90.0)).abs() < 1e-4);
    }

    #[test]
    fn exclamation_clause_has_higher_onset_than_statement() {
        let habits = SpeakerProfile::neutral_male().habits;
        let stmt = ScheduledPhoneme {
            phoneme: Phoneme::Ah,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s: 0.0,
            end_s: 1.0,
            stress: 0.5,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 1.0,
            clause_kind: ClauseKind::Statement,
            director: EventDirectorMod::neutral(),
        };
        let excl = ScheduledPhoneme {
            clause_kind: ClauseKind::Exclamation,
            ..stmt
        };
        let f0_stmt = evaluate_f0_hz(0.1, 1.0, &stmt, false, &habits);
        let f0_excl = evaluate_f0_hz(0.1, 1.0, &excl, false, &habits);
        assert!(
            f0_excl > f0_stmt + 4.0,
            "exclamation should have a higher energetic onset than statement: excl={f0_excl:.1}, stmt={f0_stmt:.1}"
        );
    }

    #[test]
    fn fine_grained_director_mod_fields_clamp_merge_and_scale_durations() {
        let neutral = EventDirectorMod::neutral();
        assert_eq!(neutral.oq, None);
        assert_eq!(neutral.sq, None);
        assert_eq!(neutral.tilt_db, None);
        assert!((neutral.rate_scale - 1.0).abs() < 1e-6);
        assert!(!neutral.is_function_word);
        assert!(!neutral.word_initial);

        let mut custom = EventDirectorMod::neutral();
        custom.oq = Some(0.95);
        custom.sq = Some(0.5);
        custom.tilt_db = Some(35.0);
        custom.rate_scale = 3.0;
        custom.is_function_word = true;
        custom.word_initial = true;
        let clamped = custom.clamped();
        assert_eq!(clamped.oq, Some(0.88));
        assert_eq!(clamped.sq, Some(1.0));
        assert_eq!(clamped.tilt_db, Some(28.0));
        assert!((clamped.rate_scale - 2.0).abs() < 1e-6);
        assert!(clamped.is_function_word);
        assert!(clamped.word_initial);

        // `merge_from` overlays non-neutral fields and ignores neutral ones.
        let mut target = EventDirectorMod::neutral();
        target.twang = 0.4;
        target.merge_from(&clamped);
        assert!((target.twang - 0.4).abs() < 1e-6);
        assert_eq!(target.oq, Some(0.88));
        assert_eq!(target.sq, Some(1.0));
        assert_eq!(target.tilt_db, Some(28.0));
        assert!((target.rate_scale - 2.0).abs() < 1e-6);
        assert!(target.is_function_word);
        assert!(target.word_initial);
        target.merge_from(&EventDirectorMod::neutral());
        assert_eq!(target.oq, Some(0.88));

        // Local `rate_scale` slows/accelerates individual scheduled segments cleanly.
        let habits = SpeakerProfile::neutral_male().habits;
        let mut slow_dir = EventDirectorMod::neutral();
        slow_dir.rate_scale = 0.5;
        let utt_normal = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Ah, 0.8),
                PhonemeEvent::new(Phoneme::T, 0.3),
                PhonemeEvent::new(Phoneme::Ee, 0.8),
            ],
            is_question: false,
        };
        let mut utt_slow = utt_normal.clone();
        utt_slow.events[0].director = slow_dir;
        let sched_norm = schedule_utterance(&utt_normal, &habits);
        let sched_slow = schedule_utterance(&utt_slow, &habits);
        let dur_norm = sched_norm[0].end_s - sched_norm[0].start_s;
        let dur_slow = sched_slow[0].end_s - sched_slow[0].start_s;
        assert!(
            (dur_slow - dur_norm * 2.0).abs() < 1e-5,
            "rate_scale=0.5 should double segment duration: norm={dur_norm}, slow={dur_slow}"
        );

        // Unstressed function-word vowel receives gentle 0.88x compression while respecting floor.
        let mut fn_dir = EventDirectorMod::neutral();
        fn_dir.is_function_word = true;
        let utt_fn = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Ih, 0.15),
                PhonemeEvent::new(Phoneme::Ih, 0.15).with_director(fn_dir),
                PhonemeEvent::new(Phoneme::M, 0.3),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let sched_fn = schedule_utterance(&utt_fn, &habits);
        let content_ih = sched_fn[0].end_s - sched_fn[0].start_s;
        let func_ih = sched_fn[1].end_s - sched_fn[1].start_s;
        assert!(
            (func_ih - content_ih * 0.88).abs() < 1e-5,
            "unstressed function vowel should compress by 0.88x: content={content_ih}, func={func_ih}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn elides_trapped_coronals_fuses_geminate_stops_and_glottalizes_coda_t() {
        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Triple-cluster coronal stop elision: S + T + N ("last night"), K + S + T + D ("next day").
        let last_night = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::S, 0.25),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::Ee, 0.30),
            ],
            is_question: false,
        };
        let ln_sched = schedule_utterance(&last_night, &habits);
        assert!(
            !ln_sched.iter().any(|s| s.phoneme == Phoneme::T),
            "trapped coronal /t/ in S+T+N must be elided cleanly"
        );

        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;
        let next_day = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::N, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::K, 0.25),
                PhonemeEvent::new(Phoneme::S, 0.25),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::D, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::Ee, 0.30),
            ],
            is_question: false,
        };
        let nd_sched = schedule_utterance(&next_day, &habits);
        assert!(
            !nd_sched.iter().any(|s| s.phoneme == Phoneme::T),
            "trapped /t/ in K+S+T+D must be elided"
        );
        assert_eq!(
            nd_sched.iter().filter(|s| s.phoneme == Phoneme::D).count(),
            3,
            "following word-initial /d/ before vowel must release cleanly in 3 phases"
        );

        // 2. Homorganic geminate stop fusion: "black cat" (K+K) and "red door" (D+D).
        let black_cat = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::B, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::K, 0.25),
                PhonemeEvent::new(Phoneme::K, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::T, 0.25),
            ],
            is_question: false,
        };
        let bc_sched = schedule_utterance(&black_cat, &habits);
        let k_closures: Vec<_> = bc_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::K && s.phase == ArticulationPhase::Closure)
            .collect();
        let k_bursts: Vec<_> = bc_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::K && s.phase == ArticulationPhase::Burst)
            .collect();
        assert_eq!(
            k_closures.len(),
            1,
            "geminate K+K must fuse into one closure"
        );
        assert_eq!(
            k_bursts.len(),
            1,
            "geminate K+K must emit zero double burst"
        );
        assert!(
            (k_closures[0].end_s - k_closures[0].start_s - 0.052 * 1.35).abs() < 1e-5,
            "fused K+K closure must hold 1.35x duration"
        );

        // 3. Glottalized coda /t/ before syllabic nasal ("button": B Uh T Schwa N).
        let button = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::B, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Uh, 0.85),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::Schwa, 0.25),
                PhonemeEvent::new(Phoneme::N, 0.25),
            ],
            is_question: false,
        };
        let btn_sched = schedule_utterance(&button, &habits);
        let t_glot: Vec<_> = btn_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::T)
            .collect();
        assert_eq!(
            t_glot.len(),
            2,
            "glottalized /t/ must emit 42 ms closure + 10 ms glottal phase"
        );
        assert_eq!(t_glot[0].allophone, Allophone::Glottalized);
        assert_eq!(t_glot[0].phase, ArticulationPhase::Closure);
        assert!((t_glot[0].end_s - t_glot[0].start_s - 0.042).abs() < 1e-5);
        assert_eq!(t_glot[1].allophone, Allophone::Glottalized);
        assert_eq!(t_glot[1].phase, ArticulationPhase::Normal);
        assert!((t_glot[1].end_s - t_glot[1].start_s - 0.010).abs() < 1e-5);
    }

    #[test]
    fn enforces_pre_fortis_clipping_and_polysyllabic_shortening() {
        let habits = SpeakerProfile::neutral_male().habits;
        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;

        // 1. True pre-fortis clipping: "bet" (0.74x) markedly shorter than "bed" (1.16x).
        let bet = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::B, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            ],
            is_question: false,
        };
        let bed = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::B, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::D, 0.25),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            ],
            is_question: false,
        };
        let voiceless_eh = schedule_utterance(&bet, &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::Eh)
            .expect("bet /eh/");
        let voiced_eh = schedule_utterance(&bed, &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::Eh)
            .expect("bed /eh/");
        let ratio =
            (voiced_eh.end_s - voiced_eh.start_s) / (voiceless_eh.end_s - voiceless_eh.start_s);
        assert!(
            (ratio - (1.16 / 0.74)).abs() < 0.02,
            "expected ~1.57x voiced/voiceless pre-fortis ratio, got {ratio:.3}"
        );

        // 2. Polysyllabic shortening: 1-syl > 2-syl > 3-syl stressed vowel duration.
        let one_syl = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let two_syl = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Er, 0.30),
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let three_syl = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ae, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Schwa, 0.25),
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::Ee, 0.30),
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let dur_ae = |u: &Utterance| -> f32 {
            let s = schedule_utterance(u, &habits)
                .into_iter()
                .find(|s| s.phoneme == Phoneme::Ae)
                .expect("Ae");
            s.end_s - s.start_s
        };
        let d1 = dur_ae(&one_syl);
        let d2 = dur_ae(&two_syl);
        let d3 = dur_ae(&three_syl);
        assert!(
            d1 > d2 && d2 > d3,
            "polysyllabic shortening must order 1-syl ({d1:.4}) > 2-syl ({d2:.4}) > 3-syl ({d3:.4})"
        );
        assert!((d2 / d1 - 0.90).abs() < 0.01);
        assert!((d3 / d1 - 0.81).abs() < 0.01);
    }

    #[test]
    fn compresses_stress_timed_feet_and_lengthens_pre_boundary_rhymes() {
        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Stress-timed metrical foot compression: 3 unstressed syllables compress more than 1.
        let one_unstr = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Ih, 0.20),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let three_unstr = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Ih, 0.20),
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.20),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Uh, 0.20),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let ih_1 = schedule_utterance(&one_unstr, &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::Ih)
            .expect("Ih 1");
        let ih_3 = schedule_utterance(&three_unstr, &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::Ih)
            .expect("Ih 3");
        let dur_ih_1 = ih_1.end_s - ih_1.start_s;
        let dur_ih_3 = ih_3.end_s - ih_3.start_s;
        assert!(
            dur_ih_3 < dur_ih_1 * 0.85 && dur_ih_3 >= 0.034 - 1e-5,
            "3-unstressed foot should compress /ih/ cleanly above 34 ms floor: 1={dur_ih_1:.4}, 3={dur_ih_3:.4}"
        );

        // 2. Progressive pre-boundary rhyme lengthening (vowel + coda): medial < Intermediate < FullIp.
        let make_phrase = |boundary: Option<ClauseKind>| {
            let mut evs = vec![
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ee, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
            ];
            if let Some(kind) = boundary {
                let dur = if kind == ClauseKind::IntermediatePhrase {
                    0.032
                } else {
                    0.16
                };
                evs.push(
                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, dur).with_clause_kind(kind),
                );
            }
            evs.push(PhonemeEvent::new(Phoneme::M, 0.25));
            evs.push(PhonemeEvent::new(Phoneme::Ah, 0.85));
            Utterance {
                events: evs,
                is_question: false,
            }
        };
        let measure_rhyme = |u: &Utterance| -> (f32, f32) {
            let sc = schedule_utterance(u, &habits);
            let v = sc.iter().find(|s| s.phoneme == Phoneme::Ee).expect("Ee");
            let c = sc.iter().find(|s| s.phoneme == Phoneme::N).expect("N");
            (v.end_s - v.start_s, c.end_s - c.start_s)
        };
        let (v_med, c_med) = measure_rhyme(&make_phrase(None));
        let (v_ip, c_ip) = measure_rhyme(&make_phrase(Some(ClauseKind::IntermediatePhrase)));
        let (v_full, c_full) = measure_rhyme(&make_phrase(Some(ClauseKind::Statement)));
        assert!(
            v_med < v_ip && v_ip < v_full,
            "vowel must lengthen progressively: med={v_med:.4}, ip={v_ip:.4}, full={v_full:.4}"
        );
        assert!(
            c_med < c_ip && c_ip < c_full,
            "coda consonant must lengthen progressively: med={c_med:.4}, ip={c_ip:.4}, full={c_full:.4}"
        );
    }

    #[test]
    fn subglottal_pressure_arc_swells_stressed_nuclei_relaxes_unstressed_and_tapers_phrase_end() {
        let make_vowel =
            |stress: f32, is_nuclear_accent: bool, clause_kind: ClauseKind| ScheduledPhoneme {
                phoneme: Phoneme::Ah,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s: 0.0,
                end_s: 0.12,
                stress,
                is_nuclear_accent,
                whisper: false,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s: 0.0,
                clause_end_s: 1.0,
                clause_kind,
                director: EventDirectorMod::neutral(),
            };

        let nuclear = make_vowel(0.90, true, ClauseKind::Statement);
        let unstressed = make_vowel(0.25, false, ClauseKind::Statement);
        let question = make_vowel(0.90, true, ClauseKind::YesNoQuestion);

        // Primary stressed / nuclear vowel swells ~+12% at nucleus core vs edges and early clause.
        let nuc_edge = subglottal_pressure_arc_scale(&nuclear, 0.0, 0.0, 1.0);
        let nuc_core = subglottal_pressure_arc_scale(&nuclear, 0.5, 0.0, 1.0);
        assert!(
            (nuc_core - 1.12).abs() < 0.01 && nuc_core > nuc_edge + 0.06,
            "nuclear vowel must swell smoothly to ~1.12x at core: edge={nuc_edge:.3}, core={nuc_core:.3}"
        );

        // Unstressed vowel relaxes ~-14% for natural stress-timed glide.
        let unstr_core = subglottal_pressure_arc_scale(&unstressed, 0.5, 0.0, 1.0);
        assert!(
            (unstr_core - 0.86).abs() < 0.01 && unstr_core < nuc_core - 0.20,
            "unstressed vowel must relax to ~0.86x: unstr={unstr_core:.3}, nuc={nuc_core:.3}"
        );

        // Phrase-final breath-group decay tapers declarative statements cleanly while keeping
        // polar yes/no questions better supported at clause end.
        let stmt_early = subglottal_pressure_arc_scale(&nuclear, 0.5, 0.25, 1.0);
        let stmt_end = subglottal_pressure_arc_scale(&nuclear, 0.5, 0.98, 1.0);
        let ques_end = subglottal_pressure_arc_scale(&question, 0.5, 0.98, 1.0);
        assert!(
            stmt_end < stmt_early * 0.82 && ques_end > stmt_end + 0.12,
            "declarative phrase end must taper smoothly below early clause and polar question: early={stmt_early:.3}, stmt_end={stmt_end:.3}, ques_end={ques_end:.3}"
        );
    }

    #[test]
    fn rime_specific_phrase_final_lengthening_stretches_nucleus_and_coda_far_more_than_onset() {
        let habits = SpeakerProfile::neutral_male().habits;

        // Compare medial vs. continuation vs. terminal CVC syllable `/m oo n/` ("moon"):
        // onset `/m/` gets minimal slowing (~1.05-1.07x), while rime nucleus `/oo/` (+36..48%)
        // and coda `/n/` (+26..36%) stretch strongly.
        let build = |boundary: Option<ClauseKind>| {
            let mut evs = vec![
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Oo, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
            ];
            if let Some(kind) = boundary {
                evs.push(
                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16).with_clause_kind(kind),
                );
            }
            evs.push(PhonemeEvent::new(Phoneme::Ah, 0.85));
            Utterance {
                events: evs,
                is_question: false,
            }
        };

        let measure = |u: &Utterance| -> (f32, f32, f32) {
            let sc = schedule_utterance(u, &habits);
            let onset = sc
                .iter()
                .find(|s| s.phoneme == Phoneme::M)
                .expect("onset M");
            let vowel = sc
                .iter()
                .find(|s| s.phoneme == Phoneme::Oo)
                .expect("vowel Oo");
            let coda = sc.iter().find(|s| s.phoneme == Phoneme::N).expect("coda N");
            (
                onset.end_s - onset.start_s,
                vowel.end_s - vowel.start_s,
                coda.end_s - coda.start_s,
            )
        };

        let (onset_med, vowel_med, coda_med) = measure(&build(None));
        let (onset_cont, vowel_cont, coda_cont) = measure(&build(Some(ClauseKind::Continuation)));
        let (onset_term, vowel_term, coda_term) = measure(&build(Some(ClauseKind::Statement)));

        let onset_ratio = onset_term / onset_med;
        let vowel_ratio = vowel_term / vowel_med;
        let coda_ratio = coda_term / coda_med;
        assert!(
            (1.02..=1.10).contains(&onset_ratio),
            "final-syllable onset should lengthen minimally (1.03..1.08x), got {onset_ratio:.3}"
        );
        assert!(
            vowel_ratio > 1.35 && coda_ratio > 1.25,
            "phrase-final rime must lengthen strongly: vowel={vowel_ratio:.3}x, coda={coda_ratio:.3}x"
        );
        assert!(
            vowel_ratio > onset_ratio + 0.25 && coda_ratio > onset_ratio + 0.18,
            "rime must lengthen far more than onset: onset={onset_ratio:.3}, vowel={vowel_ratio:.3}, coda={coda_ratio:.3}"
        );
        assert!(
            vowel_med < vowel_cont
                && vowel_cont < vowel_term
                && coda_med < coda_cont
                && coda_cont < coda_term
                && onset_med < onset_cont
                && onset_cont < onset_term,
            "lengthening must grade smoothly medial < continuation < terminal"
        );
    }

    #[test]
    fn tempo_elasticity_increases_stressed_to_unstressed_duration_contrast() {
        use crate::text::text_to_utterance;

        let utt =
            text_to_utterance("She walked in the quiet garden to be near the clear water today.");
        let mut rigid = SpeakerProfile::neutral_male().habits;
        rigid.tempo_elasticity = 0.0;
        let mut elastic = rigid;
        elastic.tempo_elasticity = 0.90;

        let contrast_ratio = |habits: &SpeakingHabits| -> f32 {
            let sched = schedule_utterance(&utt, habits);
            let mut stressed_sum = 0.0_f32;
            let mut stressed_cnt = 0usize;
            let mut fn_sum = 0.0_f32;
            let mut fn_cnt = 0usize;
            for seg in &sched {
                if seg.phoneme.is_vowel() {
                    let dur = seg.end_s - seg.start_s;
                    assert!(
                        dur >= 0.022,
                        "elastic compression must never create < 22 ms vowel artifacts: {dur:.4}"
                    );
                    if seg.director.is_function_word && seg.stress < 0.45 {
                        fn_sum += dur;
                        fn_cnt += 1;
                    } else if !seg.director.is_function_word && seg.stress >= 0.75 {
                        stressed_sum += dur;
                        stressed_cnt += 1;
                    }
                }
            }
            (stressed_sum / (stressed_cnt.max(1) as f32)) / (fn_sum / (fn_cnt.max(1) as f32))
        };

        let ratio_rigid = contrast_ratio(&rigid);
        let ratio_elastic = contrast_ratio(&elastic);
        assert!(
            ratio_elastic > ratio_rigid * 1.10,
            "tempo_elasticity=0.90 must widen stressed-to-unstressed ratio over 0.0: elastic={ratio_elastic:.3}, rigid={ratio_rigid:.3}"
        );
    }

    #[test]
    fn breath_intake_level_scales_scheduled_breath_duration_and_intensity() {
        use crate::text::text_to_utterance;

        let utt = text_to_utterance("Hello world.");
        let mut quiet = SpeakerProfile::neutral_male().habits;
        quiet.breath_intake_level = 0.0;
        let mut studio = quiet;
        studio.breath_intake_level = 0.35;
        let mut dramatic = quiet;
        dramatic.breath_intake_level = 0.90;

        let first_breath = |habits: &SpeakingHabits| -> (f32, f32) {
            let sched = schedule_utterance(&utt, habits);
            let br = sched
                .iter()
                .find(|s| s.phoneme == Phoneme::Breath)
                .expect("scheduled breath");
            (br.end_s - br.start_s, br.stress)
        };

        let (dur_quiet, level_quiet) = first_breath(&quiet);
        let (dur_studio, level_studio) = first_breath(&studio);
        let (dur_dramatic, level_dramatic) = first_breath(&dramatic);

        assert!(
            dur_quiet < dur_studio && dur_studio < dur_dramatic,
            "breath duration must grow monotonically with breath_intake_level: quiet={dur_quiet:.4}, studio={dur_studio:.4}, dramatic={dur_dramatic:.4}"
        );
        assert!(
            level_quiet.abs() < 1e-6
                && (level_studio - 0.35).abs() < 1e-5
                && (level_dramatic - 0.90).abs() < 1e-5,
            "scheduled breath intensity must carry breath_intake_level cleanly"
        );
    }

    #[test]
    fn native_diphthong_scales_duration_for_stressed_and_unstressed_nuclei() {
        let habits = SpeakerProfile::neutral_male().habits;

        let assert_formants = |got: [f32; 4], expected: [f32; 4]| {
            for (g, e) in got.into_iter().zip(expected) {
                assert!((g - e).abs() < 1e-4, "expected {e}, got {g}");
            }
        };
        assert!(!DiphthongKind::None.is_diphthong());
        assert!(DiphthongKind::Ai.is_diphthong());
        assert_formants(
            DiphthongKind::Ai.offglide_formants(),
            [360.0, 2120.0, 2780.0, 3550.0],
        );
        assert_formants(
            DiphthongKind::Ei.offglide_formants(),
            [340.0, 2180.0, 2820.0, 3550.0],
        );
        assert_formants(
            DiphthongKind::Ou.offglide_formants(),
            [380.0, 820.0, 2280.0, 3300.0],
        );
        assert_formants(
            DiphthongKind::Au.offglide_formants(),
            [390.0, 860.0, 2280.0, 3300.0],
        );
        assert_formants(
            DiphthongKind::Oi.offglide_formants(),
            [360.0, 2100.0, 2760.0, 3520.0],
        );

        let measure_first_ah = |stress: f32, diph: DiphthongKind| -> f32 {
            let mut dir = EventDirectorMod::neutral();
            dir.diphthong = diph;
            let utt = Utterance {
                events: vec![
                    PhonemeEvent::new(Phoneme::M, 0.25),
                    PhonemeEvent::new(Phoneme::Ah, stress).with_director(dir),
                    PhonemeEvent::new(Phoneme::N, 0.25),
                    PhonemeEvent::new(Phoneme::Ee, 0.85),
                ],
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &habits);
            let ah = sched.iter().find(|s| s.phoneme == Phoneme::Ah).expect("Ah");
            ah.end_s - ah.start_s
        };

        let stressed_mono = measure_first_ah(0.85, DiphthongKind::None);
        let stressed_diph = measure_first_ah(0.85, DiphthongKind::Ai);
        assert!(
            ((stressed_diph / stressed_mono) - 1.42).abs() < 0.02,
            "stressed native diphthong should scale ~1.42x: mono={stressed_mono:.4}, diph={stressed_diph:.4}"
        );

        let unstr_mono = measure_first_ah(0.25, DiphthongKind::None);
        let unstr_diph = measure_first_ah(0.25, DiphthongKind::Ou);
        assert!(
            ((unstr_diph / unstr_mono) - 1.22).abs() < 0.02,
            "unstressed native diphthong should scale ~1.22x: mono={unstr_mono:.4}, diph={unstr_diph:.4}"
        );
    }

    #[test]
    fn schedules_lenited_voiced_obstruents_and_syllabic_sonorants() {
        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Intervocalic weak voiced stop `/b/` ("maybe" /m eh b ee(0.25)/) lenites to
        //    brief 0.76x closure + softened 7 ms burst without aspiration gap.
        let weak_b = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::B, 0.25),
                PhonemeEvent::new(Phoneme::Ee, 0.25),
            ],
            is_question: false,
        };
        let b_sched = schedule_utterance(&weak_b, &habits);
        let b_spans: Vec<_> = b_sched.iter().filter(|s| s.phoneme == Phoneme::B).collect();
        assert_eq!(
            b_spans.len(),
            2,
            "lenited /b/ emits brief closure + soft burst"
        );
        assert_eq!(b_spans[0].allophone, Allophone::Lenited);
        assert_eq!(b_spans[0].phase, ArticulationPhase::Closure);
        assert!((b_spans[0].end_s - b_spans[0].start_s - 0.048 * 0.76).abs() < 1e-5);
        assert_eq!(b_spans[1].allophone, Allophone::Lenited);
        assert_eq!(b_spans[1].phase, ArticulationPhase::Burst);
        assert!((b_spans[1].end_s - b_spans[1].start_s - 0.007).abs() < 1e-5);

        // 2. Intervocalic weak voiced fricative `/v/` ("over") lenites to 0.76x duration,
        //    while `/v/` before a stressed vowel remains canonical `Allophone::Default`.
        let weak_v = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Oh, 0.85),
                PhonemeEvent::new(Phoneme::V, 0.25),
                PhonemeEvent::new(Phoneme::Er, 0.25),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let strong_v = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Oh, 0.25),
                PhonemeEvent::new(Phoneme::V, 0.25),
                PhonemeEvent::new(Phoneme::Er, 0.85),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ],
            is_question: false,
        };
        let v_len = schedule_utterance(&weak_v, &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::V)
            .expect("weak V");
        let v_def = schedule_utterance(&strong_v, &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::V)
            .expect("strong V");
        assert_eq!(v_len.allophone, Allophone::Lenited);
        assert_eq!(v_def.allophone, Allophone::Default);
        let v_ratio = (v_len.end_s - v_len.start_s) / (v_def.end_s - v_def.start_s);
        assert!(
            (v_ratio - 0.76).abs() < 0.02,
            "lenited /v/ should scale ~0.76x: ratio={v_ratio:.3}"
        );

        // 3. Syllabic sonorant (`is_syllabic = true`) gets ~1.35x duration with >= 72 ms floor.
        let mut syl_dir = EventDirectorMod::neutral();
        syl_dir.is_syllabic = true;
        let utt_syl = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::L, 0.25),
                PhonemeEvent::new(Phoneme::Ih, 0.85),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::L, 0.25).with_director(syl_dir),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
            ],
            is_question: false,
        };
        let syl_sched = schedule_utterance(&utt_syl, &habits);
        let syl_l = syl_sched
            .iter()
            .find(|s| s.phoneme == Phoneme::L && s.allophone == Allophone::Syllabic)
            .expect("syllabic /l/");
        let syllabic_len = syl_l.end_s - syl_l.start_s;
        assert!(
            syllabic_len >= 0.072 - 1e-5,
            "syllabic /l/ must meet 72 ms floor: {syllabic_len:.4}"
        );
        let plain_l_dur = syl_sched[0].end_s - syl_sched[0].start_s;
        assert!(
            (syllabic_len / plain_l_dur - 1.35).abs() < 0.03,
            "syllabic /l/ should stretch ~1.35x over plain onset /l/: syl={syllabic_len:.4}, plain={plain_l_dur:.4}"
        );
    }

    #[test]
    fn prominence_coupled_subglottal_pressure_arc_widens_expressive_contrast() {
        let make_vowel =
            |stress: f32, nuclear: bool, director: EventDirectorMod| ScheduledPhoneme {
                phoneme: Phoneme::Ah,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s: 0.0,
                end_s: 0.12,
                stress,
                is_nuclear_accent: nuclear,
                whisper: false,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s: 0.0,
                clause_end_s: 1.0,
                clause_kind: ClauseKind::Statement,
                director,
            };

        // Focused / prominent content word swells +18..+28%.
        let mut focus_dir = EventDirectorMod::neutral();
        focus_dir.prominence = 1.25;
        focus_dir.discourse_melody = DiscourseMelody::ContrastTarget;
        let focused = make_vowel(0.92, true, focus_dir);
        let focus_scale = subglottal_pressure_arc_scale(&focused, 0.5, 0.0, 1.0);
        assert!(
            (1.18..=1.28).contains(&focus_scale),
            "focused prominent vowel should swell +18..+28%, got {focus_scale:.3}"
        );

        // Unstressed function word relaxes -14..-22%.
        let mut fn_dir = EventDirectorMod::neutral();
        fn_dir.is_function_word = true;
        fn_dir.prominence = 0.22;
        let func = make_vowel(0.20, false, fn_dir);
        let func_scale = subglottal_pressure_arc_scale(&func, 0.5, 0.0, 1.0);
        assert!(
            (0.78..=0.86).contains(&func_scale),
            "unstressed function word should drop -14..-22%, got {func_scale:.3}"
        );

        // Parenthetical aside relaxes -14..-22% even with lexical stress.
        let mut paren_dir = EventDirectorMod::neutral();
        paren_dir.discourse_melody = DiscourseMelody::Parenthetical;
        paren_dir.prominence = 0.52;
        let paren = make_vowel(0.80, false, paren_dir);
        let paren_scale = subglottal_pressure_arc_scale(&paren, 0.5, 0.0, 1.0);
        assert!(
            (0.78..=0.86).contains(&paren_scale),
            "parenthetical aside should drop -14..-22%, got {paren_scale:.3}"
        );
        assert!(focus_scale > paren_scale + 0.35 && focus_scale > func_scale + 0.35);
    }

    #[test]
    fn unhurried_stressed_list_dwell_and_clause_final_fricative_air_lengthen_cleanly() {
        let habits = SpeakerProfile::neutral_male().habits;

        // 1. ListItem and ListFinal stressed vowels receive +14% and +18% dramatic dwell over Normal.
        let measure_vowel = |melody: DiscourseMelody| -> f32 {
            let mut dir = EventDirectorMod::neutral();
            dir.discourse_melody = melody;
            let utt = Utterance {
                events: vec![
                    PhonemeEvent::new(Phoneme::W, 0.25).with_director(dir),
                    PhonemeEvent::new(Phoneme::Aw, 0.85).with_director(dir),
                    PhonemeEvent::new(Phoneme::R, 0.25).with_director(dir),
                    PhonemeEvent::new(Phoneme::M, 0.25).with_director(dir),
                    PhonemeEvent::new(Phoneme::Ah, 0.85),
                ],
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &habits);
            let aw = sched.iter().find(|s| s.phoneme == Phoneme::Aw).expect("Aw");
            aw.end_s - aw.start_s
        };
        let dur_norm = measure_vowel(DiscourseMelody::Normal);
        let dur_item = measure_vowel(DiscourseMelody::ListItem);
        let dur_final = measure_vowel(DiscourseMelody::ListFinal);
        assert!(
            ((dur_item / dur_norm) - 1.14).abs() < 0.02,
            "ListItem dwell should add ~+14%: item={dur_item:.4}, norm={dur_norm:.4}"
        );
        assert!(
            ((dur_final / dur_norm) - 1.18).abs() < 0.02,
            "ListFinal dwell should add ~+18%: final={dur_final:.4}, norm={dur_norm:.4}"
        );

        // 2. Clause-final voiceless fricative `/θ/` ("breath.") keeps +15% trailing air duration
        //    on top of terminal coda lengthening (`1.36 * 1.15 ≈ 1.564×` vs medial).
        let make_fric_phrase = |terminal: bool| {
            let mut evs = vec![
                PhonemeEvent::new(Phoneme::R, 0.25),
                PhonemeEvent::new(Phoneme::Eh, 0.85),
                PhonemeEvent::new(Phoneme::Th, 0.25),
            ];
            if terminal {
                evs.push(
                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.28)
                        .with_clause_kind(ClauseKind::Statement),
                );
            }
            evs.push(PhonemeEvent::new(Phoneme::Ah, 0.85));
            evs.push(PhonemeEvent::new(Phoneme::M, 0.25));
            evs.push(PhonemeEvent::new(Phoneme::Oo, 0.85));
            Utterance {
                events: evs,
                is_question: false,
            }
        };
        let th_med = schedule_utterance(&make_fric_phrase(false), &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::Th)
            .expect("medial Th");
        let th_term = schedule_utterance(&make_fric_phrase(true), &habits)
            .into_iter()
            .find(|s| s.phoneme == Phoneme::Th)
            .expect("terminal Th");
        let th_ratio = (th_term.end_s - th_term.start_s) / (th_med.end_s - th_med.start_s);
        assert!(
            th_ratio > 1.50,
            "clause-final /th/ must include +15% trailing air (> 1.50x medial), got {th_ratio:.3}x"
        );
    }

    #[test]
    fn elastic_prehead_function_word_compression_respects_floor_and_invariance() {
        let mut fn_init = EventDirectorMod::neutral();
        fn_init.is_function_word = true;
        fn_init.word_initial = true;

        let mut fn_cont = EventDirectorMod::neutral();
        fn_cont.is_function_word = true;

        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;

        // 2-word ("to the") vs 3-word ("of the in") function-word runs compress by -13% and -18%
        // at `tempo_elasticity = 1.0`, remain exact `1.0` at `0.0`, and respect the 36 ms floor.
        let two_fn = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::T, 0.20).with_director(fn_init),
                PhonemeEvent::new(Phoneme::Oo, 0.20).with_director(fn_cont),
                PhonemeEvent::new(Phoneme::Dh, 0.20).with_director(fn_init),
                PhonemeEvent::new(Phoneme::Schwa, 0.20).with_director(fn_cont),
                PhonemeEvent::new(Phoneme::K, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            ],
            is_question: false,
        };
        let three_fn = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Uh, 0.20).with_director(fn_init),
                PhonemeEvent::new(Phoneme::V, 0.20).with_director(fn_cont),
                PhonemeEvent::new(Phoneme::Dh, 0.20).with_director(fn_init),
                PhonemeEvent::new(Phoneme::Schwa, 0.20).with_director(fn_cont),
                PhonemeEvent::new(Phoneme::Ih, 0.20).with_director(fn_init),
                PhonemeEvent::new(Phoneme::N, 0.20).with_director(fn_cont),
                PhonemeEvent::new(Phoneme::K, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            ],
            is_question: false,
        };

        for &s in &compute_elastic_tempo_scales(&three_fn.events, 0.0) {
            assert!(
                (s - 1.0).abs() < 1e-6,
                "tempo_elasticity=0.0 must stay exact 1.0, got {s}"
            );
        }
        let scales_two = compute_elastic_tempo_scales(&two_fn.events, 1.0);
        let scales_three = compute_elastic_tempo_scales(&three_fn.events, 1.0);
        assert!(
            (scales_two[1] - 0.87).abs() < 1e-5 && (scales_two[3] - 0.87).abs() < 1e-5,
            "2-function-word run vowels must compress by -13% at elasticity=1.0: got {:.4}, {:.4}",
            scales_two[1],
            scales_two[3]
        );
        assert!(
            (scales_three[0] - 0.82).abs() < 1e-5
                && (scales_three[3] - 0.82).abs() < 1e-5
                && (scales_three[4] - 0.82).abs() < 1e-5,
            "3-function-word run vowels must compress by -18% at elasticity=1.0: got {:.4}, {:.4}, {:.4}",
            scales_three[0],
            scales_three[3],
            scales_three[4]
        );

        let mut max_elastic = SpeakerProfile::neutral_male().habits;
        max_elastic.tempo_elasticity = 1.0;
        for seg in &schedule_utterance(&three_fn, &max_elastic) {
            if seg.phoneme.is_vowel() {
                let dur = seg.end_s - seg.start_s;
                assert!(
                    dur >= 0.036 - 1e-5,
                    "elastic function-word compression must respect the 36 ms vowel floor, got {dur:.4}"
                );
            }
        }
    }

    #[test]
    fn elastic_nuclear_focus_and_contrast_anchors_get_expressive_dwell() {
        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;

        let make_pair = |first_dir: EventDirectorMod| {
            vec![
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85).with_director(first_dir),
                PhonemeEvent::new(Phoneme::N, 0.25),
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
            ]
        };
        let plain_scales =
            compute_elastic_tempo_scales(&make_pair(EventDirectorMod::neutral()), 1.0);
        let nuclear_lean_ratio = plain_scales[4] / plain_scales[1];
        assert!(
            (1.055..=1.105).contains(&nuclear_lean_ratio),
            "clause-nuclear vowel must get +6..10% anchor lean over non-nuclear stressed vowel: ratio={nuclear_lean_ratio:.4}"
        );

        let mut contrast_dir = EventDirectorMod::neutral();
        contrast_dir.discourse_melody = DiscourseMelody::ContrastTarget;
        let contrast_scales = compute_elastic_tempo_scales(&make_pair(contrast_dir), 1.0);
        let contrast_ratio = contrast_scales[1] / plain_scales[1];
        assert!(
            (1.06..=1.105).contains(&contrast_ratio),
            "ContrastTarget vowel must get +6..10% anchor lean: ratio={contrast_ratio:.4}"
        );

        let mut focus_dir = EventDirectorMod::neutral();
        focus_dir.focus_boost = 0.80;
        let focus_scales = compute_elastic_tempo_scales(&make_pair(focus_dir), 1.0);
        let focus_base = 1.0 + (0.10 + 0.04 * 0.80);
        let focus_lean_ratio = focus_scales[1] / focus_base;
        assert!(
            (1.06..=1.105).contains(&focus_lean_ratio),
            "strongly focused vowel must get +6..10% anchor lean: ratio={focus_lean_ratio:.4}"
        );
    }

    #[test]
    fn stressed_word_initial_voiceless_stops_follow_lisker_abramson_vot_and_unstressed_final_tails_stay_brisk()
     {
        use crate::text::text_to_utterance;

        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Lisker & Abramson (1964) place-ordered VOT (/k/ > /t/ > /p/) on stressed word-initial
        //    voiceless stops, including onset clusters ("closely", "quiet").
        let measure_initial_vot = |text: &str, stop: Phoneme| -> (f32, f32) {
            let utt = text_to_utterance(text);
            let sched = schedule_utterance(&utt, &habits);
            let burst = sched
                .iter()
                .find(|s| s.phoneme == stop && s.phase == ArticulationPhase::Burst)
                .expect("initial stop burst");
            let asp = sched
                .iter()
                .find(|s| s.phoneme == stop && s.phase == ArticulationPhase::Aspiration)
                .expect("initial stop aspiration");
            (burst.end_s - burst.start_s, asp.end_s - asp.start_s)
        };

        let (p_burst, p_asp) = measure_initial_vot("People talk.", Phoneme::P);
        let (t_burst, t_asp) = measure_initial_vot("Talk softly.", Phoneme::T);
        let (k_burst, k_asp) = measure_initial_vot("Closely quiet.", Phoneme::K);

        assert!(
            (0.011..=0.014).contains(&p_burst) && (0.030..=0.044).contains(&p_asp),
            "initial /p/ VOT out of Lisker & Abramson range: burst={p_burst:.4}, asp={p_asp:.4}"
        );
        assert!(
            (0.013..=0.016).contains(&t_burst) && (0.038..=0.054).contains(&t_asp),
            "initial /t/ VOT out of Lisker & Abramson range: burst={t_burst:.4}, asp={t_asp:.4}"
        );
        assert!(
            (0.015..=0.019).contains(&k_burst) && (0.044..=0.064).contains(&k_asp),
            "initial /k/ VOT out of Lisker & Abramson range: burst={k_burst:.4}, asp={k_asp:.4}"
        );
        assert!(
            k_burst + k_asp > t_burst + t_asp && t_burst + t_asp > p_burst + p_asp,
            "English stressed VOT must order /k/ > /t/ > /p/: k={:.4}, t={:.4}, p={:.4}",
            k_burst + k_asp,
            t_burst + t_asp,
            p_burst + p_asp
        );

        // 2. Unstressed clause-final suffix ("-ing" in "Good morning.") stays brisk instead of
        //    stretching like a stressed clause-final nucleus ("wakes.").
        let elena = SpeakerProfile::by_name("elena").expect("elena");
        let gm = text_to_utterance("Good morning.");
        let gm_sched = schedule_utterance(&gm, &elena.habits);
        let speech_start = gm_sched
            .iter()
            .find(|s| !matches!(s.phoneme, Phoneme::Silence | Phoneme::Breath))
            .expect("speech start")
            .start_s;
        let speech_end = gm_sched
            .iter()
            .rfind(|s| !matches!(s.phoneme, Phoneme::Silence | Phoneme::Breath))
            .expect("speech end")
            .end_s;
        let gm_dur = speech_end - speech_start;
        let ing_ih = gm_sched
            .iter()
            .rfind(|s| s.phoneme == Phoneme::Ih)
            .expect("-ing vowel");
        let ing_ng = gm_sched
            .iter()
            .rfind(|s| s.phoneme == Phoneme::Ng)
            .expect("-ing coda");
        let ing_rime_dur = ing_ng.end_s - ing_ih.start_s;
        assert!(
            ing_rime_dur < 0.195 && gm_dur < 0.78,
            "unstressed '-ing' tail in 'Good morning.' should finish briskly: rime={ing_rime_dur:.3}s, total={gm_dur:.3}s"
        );
    }

    #[test]
    fn clause_final_voiceless_stops_emit_release_puffs_while_mid_phrase_stops_stay_unreleased() {
        use crate::text::text_to_utterance;

        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Clause-final `/p, t, k/` before Silence (`Continuation` / `Statement`) and bare end
        //    schedule full Closure + Burst + Aspiration (28..=42 ms puff), never Unreleased.
        for (stop, trailing) in [
            (Phoneme::P, Some(ClauseKind::Continuation)),
            (Phoneme::T, Some(ClauseKind::Continuation)),
            (Phoneme::K, Some(ClauseKind::Statement)),
            (Phoneme::K, None),
        ] {
            let mut events = vec![
                PhonemeEvent::new(Phoneme::M, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(stop, 0.25),
            ];
            if let Some(kind) = trailing {
                events.push(
                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.20).with_clause_kind(kind),
                );
            }
            let sched = schedule_utterance(
                &Utterance {
                    events,
                    is_question: false,
                },
                &habits,
            );
            let spans: Vec<_> = sched.iter().filter(|s| s.phoneme == stop).collect();
            assert_eq!(
                spans.len(),
                3,
                "clause-final {stop:?} must schedule 3 phases"
            );
            assert_eq!(spans[0].phase, ArticulationPhase::Closure);
            assert_eq!(spans[1].phase, ArticulationPhase::Burst);
            assert_eq!(spans[2].phase, ArticulationPhase::Aspiration);
            assert_eq!(spans[1].allophone, Allophone::Default);
            assert_eq!(spans[2].allophone, Allophone::Default);
            let asp_dur = spans[2].end_s - spans[2].start_s;
            assert!(
                (0.028..=0.043).contains(&asp_dur),
                "clause-final {stop:?} aspiration puff should sit in 28..42 ms, got {asp_dur:.4} s"
            );
        }

        // 2. Clause-final `/p, t, k/` before `Breath` and in coda `-st` ("fast.") also release.
        let before_breath = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::S, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::S, 0.25),
                PhonemeEvent::new(Phoneme::T, 0.25),
                PhonemeEvent::new(Phoneme::Breath, 0.0),
            ],
            is_question: false,
        };
        let br_sched = schedule_utterance(&before_breath, &habits);
        let br_t: Vec<_> = br_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::T)
            .collect();
        assert_eq!(br_t.len(), 3, "clause-final -st before Breath must release");
        let br_t_asp = br_t[2].end_s - br_t[2].start_s;
        assert!(
            (0.028..=0.043).contains(&br_t_asp),
            "clause-final -st aspiration should not be clipped to 12 ms, got {br_t_asp:.4} s"
        );

        // 3. Connected speech: "that spark" & "you never hold back." keep mid-phrase stops
        //    (`T` before `S`, `D` before `B`) smoothly unreleased while releasing clause-final `K`.
        let spark_sched = schedule_utterance(&text_to_utterance("that spark"), &habits);
        let that_t: Vec<_> = spark_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::T)
            .collect();
        assert_eq!(
            that_t.len(),
            2,
            "mid-phrase /t/ in `that spark` stays unreleased"
        );
        assert!(that_t.iter().all(|s| s.allophone == Allophone::Unreleased));

        let hold_back_sched =
            schedule_utterance(&text_to_utterance("you never hold back."), &habits);
        let hold_d: Vec<_> = hold_back_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::D)
            .collect();
        assert!(
            !hold_d.is_empty() && hold_d.iter().all(|s| s.allophone == Allophone::Unreleased),
            "mid-phrase /d/ in `hold back.` must stay coarticulated/unreleased"
        );
        let back_k: Vec<_> = hold_back_sched
            .iter()
            .filter(|s| s.phoneme == Phoneme::K)
            .collect();
        assert_eq!(
            back_k.len(),
            3,
            "phrase-final /k/ in `hold back.` must emit release puff"
        );
        assert_eq!(back_k[1].phase, ArticulationPhase::Burst);
        assert_eq!(back_k[2].phase, ArticulationPhase::Aspiration);
    }

    #[test]
    fn pcenter_compensation_nonlinear_foot_compression_cognitive_pauses_and_cluster_td_smoothing() {
        use crate::text::text_to_utterance;

        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Morton–Marcus–Frankish P-center onset compensation tightens heavy onset clusters
        //    (/sp/, /bl/) and trims preceding unstressed boundary by ~8-12%.
        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;
        let single_onset = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Schwa, 0.20).with_director(word_init),
                PhonemeEvent::new(Phoneme::P, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
            ],
            is_question: false,
        };
        let cluster_onset = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Schwa, 0.20).with_director(word_init),
                PhonemeEvent::new(Phoneme::S, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::P, 0.25),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
                PhonemeEvent::new(Phoneme::N, 0.25),
            ],
            is_question: false,
        };
        let s_single = schedule_utterance(&single_onset, &habits);
        let s_cluster = schedule_utterance(&cluster_onset, &habits);
        let schwa_single = s_single[0].end_s - s_single[0].start_s;
        let schwa_cluster = s_cluster[0].end_s - s_cluster[0].start_s;
        assert!(
            schwa_cluster < schwa_single * 0.93 && schwa_cluster >= 0.036 - 1e-5,
            "P-center compensation must trim unstressed boundary before /sp/ cluster: single={schwa_single:.4}, cluster={schwa_cluster:.4}"
        );

        // 2. Lehiste–Klatt non-linear unstressed foot compression tightens 4-unstressed chains
        //    more than 3-unstressed chains in multi-word phrases while respecting vowel floors.
        let make_chain = |n_unstr: usize| {
            let mut evs = vec![
                PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init),
                PhonemeEvent::new(Phoneme::Ah, 0.85),
            ];
            for _ in 0..n_unstr {
                evs.push(PhonemeEvent::new(Phoneme::N, 0.20).with_director(word_init));
                evs.push(PhonemeEvent::new(Phoneme::Ih, 0.20));
            }
            evs.push(PhonemeEvent::new(Phoneme::M, 0.25).with_director(word_init));
            evs.push(PhonemeEvent::new(Phoneme::Ah, 0.85));
            Utterance {
                events: evs,
                is_question: false,
            }
        };
        let first_ih_dur = |n_unstr: usize| -> f32 {
            let sc = schedule_utterance(&make_chain(n_unstr), &habits);
            let seg = sc.iter().find(|s| s.phoneme == Phoneme::Ih).expect("Ih");
            seg.end_s - seg.start_s
        };
        let d2 = first_ih_dur(2);
        let d3 = first_ih_dur(3);
        let d4 = first_ih_dur(4);
        assert!(
            d2 > d3 && d3 > d4 && d4 >= 0.036 - 1e-5,
            "Lehiste–Klatt compression must tighten monotonically above 36 ms floor: d2={d2:.4}, d3={d3:.4}, d4={d4:.4}"
        );

        // 3. Cognitive micro-pause (55-85 ms) at contrastive discourse turn inside longer sentence.
        let turn_utt =
            text_to_utterance("She walked slowly across the meadow but winter arrived early.");
        let turn_sched = schedule_utterance(&turn_utt, &habits);
        let has_cog_pause = turn_sched.iter().any(|s| {
            let d = s.end_s - s.start_s;
            s.phoneme == Phoneme::Silence && (0.055..=0.090).contains(&d)
        });
        assert!(
            has_cog_pause,
            "expected 55-90 ms cognitive micro-pause before contrastive `but` turn"
        );

        // 4. Heavy-cluster cross-word C+{t,d}+C smoothing (`world wakes`, `hold back`) yields
        //    a smooth ~32 ms unreleased coarticulated transition without mid-cluster double burst.
        for phrase in ["world wakes", "hold back"] {
            let sc = schedule_utterance(&text_to_utterance(phrase), &habits);
            let d_spans: Vec<_> = sc.iter().filter(|s| s.phoneme == Phoneme::D).collect();
            assert_eq!(
                d_spans.len(),
                2,
                "heavy-cluster /d/ in `{phrase}` must emit 2 unreleased spans"
            );
            assert!(d_spans.iter().all(|s| s.allophone == Allophone::Unreleased));
            let total_d = d_spans.iter().map(|s| s.end_s - s.start_s).sum::<f32>();
            assert!(
                (0.025..=0.038).contains(&total_d),
                "heavy-cluster /d/ in `{phrase}` should transition smoothly in ~32 ms, got {total_d:.4} s"
            );
        }
    }

    #[test]
    fn klatt_diphthong_and_tautosyllabic_sonorant_coda_voicing() {
        use Phoneme::{Ah, B, D, Ee, Eh, Er, Ih, N, S, T, W};

        let habits = SpeakerProfile::neutral_male().habits;
        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;
        let mk_word = |segs: &[(Phoneme, f32)]| Utterance {
            events: segs
                .iter()
                .enumerate()
                .map(|(i, &(ph, st))| {
                    let ev = PhonemeEvent::new(ph, st);
                    if i == 0 {
                        ev.with_director(word_init)
                    } else {
                        ev
                    }
                })
                .collect(),
            is_question: false,
        };
        let sum_dur = |sc: &[ScheduledPhoneme], keep: fn(Phoneme) -> bool| -> f32 {
            sc.iter()
                .filter(|s| keep(s.phoneme))
                .map(|s| s.end_s - s.start_s)
                .sum()
        };

        let fortis_diph = schedule_utterance(
            &mk_word(&[(B, 0.25), (Ah, 0.85), (Ee, 0.30), (T, 0.25)]),
            &habits,
        );
        let lenis_diph = schedule_utterance(
            &mk_word(&[(B, 0.25), (Ah, 0.85), (Ee, 0.30), (D, 0.25)]),
            &habits,
        );
        let ratio_diph =
            sum_dur(&lenis_diph, Phoneme::is_vowel) / sum_dur(&fortis_diph, Phoneme::is_vowel);
        assert!(ratio_diph > 1.45, "bide/bite ratio={ratio_diph:.3}");

        let fortis_son = schedule_utterance(
            &mk_word(&[(S, 0.25), (Eh, 0.85), (N, 0.30), (T, 0.25)]),
            &habits,
        );
        let lenis_son = schedule_utterance(
            &mk_word(&[(S, 0.25), (Eh, 0.85), (N, 0.30), (D, 0.25)]),
            &habits,
        );
        assert!(
            sum_dur(&lenis_son, |p| matches!(p, Eh | N))
                > sum_dur(&fortis_son, |p| matches!(p, Eh | N)) * 1.25
        );

        let medial_fortis = schedule_utterance(
            &mk_word(&[(W, 0.25), (Ih, 0.85), (N, 0.30), (T, 0.25), (Er, 0.25)]),
            &habits,
        );
        let medial_lenis = schedule_utterance(
            &mk_word(&[(W, 0.25), (Ih, 0.85), (N, 0.30), (D, 0.25), (Er, 0.25)]),
            &habits,
        );
        let medial_ratio = sum_dur(&medial_lenis, |p| matches!(p, Ih | N))
            / sum_dur(&medial_fortis, |p| matches!(p, Ih | N));
        assert!(
            (medial_ratio - 1.0).abs() < 0.08,
            "heterosyllabic medial onset must stay neutral: ratio={medial_ratio:.3}"
        );
    }

    #[test]
    fn klatt_four_syllable_word_compresses_further_than_three_syllable() {
        use Phoneme::{Ae, Ah, D, Ee, L, M, N, Schwa};

        let habits = SpeakerProfile::neutral_male().habits;
        let mut word_init = EventDirectorMod::neutral();
        word_init.word_initial = true;
        let mk_poly = |segs: &[(Phoneme, f32)]| {
            let mut events: Vec<PhonemeEvent> = segs
                .iter()
                .enumerate()
                .map(|(i, &(ph, st))| {
                    let ev = PhonemeEvent::new(ph, st);
                    if i == 0 {
                        ev.with_director(word_init)
                    } else {
                        ev
                    }
                })
                .collect();
            events.push(PhonemeEvent::new(M, 0.25).with_director(word_init));
            events.push(PhonemeEvent::new(Ah, 0.85));
            Utterance {
                events,
                is_question: false,
            }
        };
        let three_syl = mk_poly(&[
            (M, 0.25),
            (Ae, 0.85),
            (N, 0.25),
            (Schwa, 0.25),
            (L, 0.25),
            (Ee, 0.30),
        ]);
        let four_syl = mk_poly(&[
            (M, 0.25),
            (Ae, 0.85),
            (N, 0.25),
            (Schwa, 0.25),
            (D, 0.25),
            (Schwa, 0.25),
            (L, 0.25),
            (Ee, 0.30),
        ]);
        let ae_dur = |utt: &Utterance| -> f32 {
            let ae = schedule_utterance(utt, &habits)
                .into_iter()
                .find(|s| s.phoneme == Ae)
                .expect("Ae");
            ae.end_s - ae.start_s
        };
        let ae_3 = ae_dur(&three_syl);
        let ae_4 = ae_dur(&four_syl);
        assert!(ae_4 < ae_3 * 0.95, "4-syl ({ae_4:.4}) vs 3-syl ({ae_3:.4})");
    }
}
