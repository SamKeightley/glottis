//! Phoneme inventory, Klatt-style duration scaling, Fujisaki-inspired `F0` intonation,
//! and automatic pre-phrase inhalation breath scheduling.

use crate::articulator::ArticulatorTarget;
use crate::profile::SpeakingHabits;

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

    /// Base intrinsic duration in seconds (before Klatt stress & speaking-rate scaling).
    #[must_use]
    pub const fn intrinsic_duration_s(self) -> f32 {
        match self {
            Self::Breath => 0.16,
            Self::Ah | Self::Ae | Self::Oh | Self::Aw | Self::Er => 0.145,
            Self::Silence | Self::Ee | Self::Oo | Self::Eh => 0.125,
            Self::S | Self::Sh | Self::F | Self::Th => 0.105,
            Self::Ih | Self::Uh | Self::Uu | Self::M | Self::N | Self::Ng => 0.092,
            Self::Z | Self::Zh | Self::V | Self::Dh | Self::L | Self::R => 0.082,
            Self::Schwa | Self::H | Self::W | Self::Y => 0.072,
            Self::P | Self::B | Self::T | Self::D | Self::K | Self::G => 0.062,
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
                lung_pressure_pa: 450.0,
                voicing: 0.0,
            },
            // Vowels
            Self::Ah => ArticulatorTarget {
                tongue_index: 0.28,
                tongue_diameter_cm: 0.85,
                tip_index: 0.82,
                tip_diameter_cm: 3.0,
                lip_diameter_cm: 3.0,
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
                tongue_diameter_cm: 0.65,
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
                tongue_index: 0.52,
                tongue_diameter_cm: 0.70,
                tip_index: 0.82,
                tip_diameter_cm: 2.8,
                lip_diameter_cm: 0.68,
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

/// A single timed phoneme event with prosodic stress weight and optional whisper flag.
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
        }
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
    /// Start time in seconds.
    pub start_s: f32,
    /// End time in seconds.
    pub end_s: f32,
    /// Stress weight (`0.0`..`1.0`).
    pub stress: f32,
    /// Whether this phoneme should be whispered.
    pub whisper: bool,
}

/// Resolves an [`Utterance`] into concrete Klatt-scaled timestamps.
#[must_use]
pub fn schedule_utterance(utterance: &Utterance, habits: &SpeakingHabits) -> Vec<ScheduledPhoneme> {
    let rate = habits.speaking_rate.clamp(0.4, 2.5);
    let total_events = utterance.events.len();
    let mut cursor = 0.0_f32;
    let mut out = Vec::with_capacity(total_events);

    for (idx, ev) in utterance.events.iter().enumerate() {
        let base = ev.duration_s.unwrap_or_else(|| ev.phoneme.intrinsic_duration_s());
        // Klatt-style lengthening: stressed syllables and phrase-final syllables lengthen naturally.
        let stress_scale = 0.82 + 0.36 * ev.stress.clamp(0.0, 1.0);
        let final_scale = if idx + 2 >= total_events && ev.phoneme != Phoneme::Silence {
            1.22
        } else {
            1.0
        };
        let dur = (base * stress_scale * final_scale) / rate;
        out.push(ScheduledPhoneme {
            phoneme: ev.phoneme,
            start_s: cursor,
            end_s: cursor + dur,
            stress: ev.stress.clamp(0.0, 1.0),
            whisper: ev.whisper,
        });
        cursor += dur;
    }

    out
}

/// Evaluates a Fujisaki-inspired `F0` pitch contour (in Hz) at time `t_s` across the utterance.
#[must_use]
pub fn evaluate_f0_hz(
    t_s: f32,
    total_dur_s: f32,
    active: &ScheduledPhoneme,
    is_question: bool,
    habits: &SpeakingHabits,
) -> f32 {
    let progress = if total_dur_s > 1e-4 {
        (t_s / total_dur_s).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Phrase-level declination: gentle downward drift across a statement, rising tail for questions.
    let phrase_semitones = if is_question {
        if progress > 0.78 {
            let tail = (progress - 0.78) / 0.22;
            -1.2 + tail * habits.f0_range_semitones * 0.65
        } else {
            -1.2 * progress
        }
    } else {
        // Slight initial arch followed by natural statement declination.
        let arch = (progress * std::f32::consts::PI).sin() * 0.8;
        arch - 2.6 * progress
    };

    // Accent bump on stressed phonemes (smooth raised-cosine arch within the phoneme).
    let local_dur = (active.end_s - active.start_s).max(1e-4);
    let local_u = ((t_s - active.start_s) / local_dur).clamp(0.0, 1.0);
    let accent_shape = (local_u * std::f32::consts::PI).sin();
    let accent_semitones = active.stress * habits.f0_range_semitones * 0.35 * accent_shape;

    let total_semitones = phrase_semitones + accent_semitones;
    habits.base_f0_hz * 2.0_f32.powf(total_semitones / 12.0)
}
