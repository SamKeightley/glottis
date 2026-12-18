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
            (Self::P | Self::B, ArticulationPhase::Burst) => Some((900.0, 1.4, 0.55)),
            (Self::T | Self::D, ArticulationPhase::Burst) => Some((3600.0, 2.2, 0.65)),
            (Self::K | Self::G, ArticulationPhase::Burst) => Some((2100.0, 1.8, 0.60)),
            // Plosive aspiration (VOT)
            (Self::P | Self::T | Self::K, ArticulationPhase::Aspiration) => {
                Some((1800.0, 0.9, 0.28))
            }
            (Self::B | Self::D | Self::G, ArticulationPhase::Aspiration) => {
                Some((1400.0, 0.9, 0.10))
            }
            // Fricatives
            (Self::S, ArticulationPhase::Normal) => Some((6200.0, 3.2, 0.52)),
            (Self::Z, ArticulationPhase::Normal) => Some((6000.0, 3.0, 0.32)),
            (Self::Sh, ArticulationPhase::Normal) => Some((3400.0, 2.2, 0.52)),
            (Self::Zh, ArticulationPhase::Normal) => Some((3200.0, 2.0, 0.30)),
            (Self::F, ArticulationPhase::Normal) => Some((4500.0, 0.75, 0.28)),
            (Self::V, ArticulationPhase::Normal) => Some((4200.0, 0.75, 0.18)),
            (Self::Th, ArticulationPhase::Normal) => Some((4800.0, 0.7, 0.26)),
            (Self::Dh, ArticulationPhase::Normal) => Some((4400.0, 0.7, 0.16)),
            (Self::H, ArticulationPhase::Normal) => Some((1600.0, 0.85, 0.24)),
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
            Self::Schwa | Self::H | Self::W | Self::Y => 0.062,
            Self::P | Self::B | Self::T | Self::D | Self::K | Self::G => 0.060,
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
    /// Sub-phonemic articulation phase (for 3-phase plosives).
    pub phase: ArticulationPhase,
    /// Start time in seconds.
    pub start_s: f32,
    /// End time in seconds.
    pub end_s: f32,
    /// Stress weight (`0.0`..`1.0`).
    pub stress: f32,
    /// Whether this phoneme should be whispered.
    pub whisper: bool,
    /// Anticipatory or carryover nasalization weight (`0.0..=1.0`) for early velum opening.
    pub nasal_anticipate: f32,
    /// Extra vocal-fold gravel/creak boost (`0.0..=1.0`) on stressed and phrase-final vowels.
    pub gravel_boost: f32,
}

const fn is_nasal(phoneme: Phoneme) -> bool {
    matches!(phoneme, Phoneme::M | Phoneme::N | Phoneme::Ng)
}

fn is_phrase_break(event: &PhonemeEvent) -> bool {
    event.phoneme == Phoneme::Breath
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

/// Resolves an [`Utterance`] into concrete Klatt-scaled timestamps, automatically
/// expanding plosive consonants into 3-phase closure, burst, and aspiration (VOT) spans.
#[must_use]
pub fn schedule_utterance(utterance: &Utterance, habits: &SpeakingHabits) -> Vec<ScheduledPhoneme> {
    let rate = habits.speaking_rate.clamp(0.4, 2.5);
    let total_events = utterance.events.len();
    let mut cursor = 0.0_f32;
    let mut out = Vec::with_capacity(total_events + total_events / 2);

    for (idx, ev) in utterance.events.iter().enumerate() {
        let stress = ev.stress.clamp(0.0, 1.0);
        if ev.phoneme.is_plosive() {
            let voiceless = ev.phoneme.is_voiceless();
            let preceded_by_s_or_n = idx
                .checked_sub(1)
                .is_some_and(|i| matches!(utterance.events[i].phoneme, Phoneme::S | Phoneme::N));
            let closure_scale = if preceded_by_s_or_n { 0.75 } else { 1.0 };
            let closure_dur = if voiceless { 0.052 } else { 0.048 } * closure_scale / rate;
            let burst_dur = 0.011 / rate;
            let aspiration_dur = if voiceless { 0.042 } else { 0.008 } / rate;

            for (phase, dur) in [
                (ArticulationPhase::Closure, closure_dur),
                (ArticulationPhase::Burst, burst_dur),
                (ArticulationPhase::Aspiration, aspiration_dur),
            ] {
                out.push(ScheduledPhoneme {
                    phoneme: ev.phoneme,
                    phase,
                    start_s: cursor,
                    end_s: cursor + dur,
                    stress,
                    whisper: ev.whisper,
                    nasal_anticipate: 0.0,
                    gravel_boost: 0.0,
                });
                cursor += dur;
            }
            continue;
        }

        let base = ev
            .duration_s
            .unwrap_or_else(|| ev.phoneme.intrinsic_duration_s());
        // Klatt-style lengthening: stronger contrast between crisp unstressed syllables and
        // expressive stressed/phrase-final syllables.
        let stress_scale = if ev.phoneme.is_vowel() {
            0.66 + 0.60 * stress
        } else {
            0.84 + 0.28 * stress
        };
        let final_scale = if idx + 2 >= total_events && ev.phoneme != Phoneme::Silence {
            1.22
        } else {
            1.0
        };
        let dur = (base * stress_scale * final_scale) / rate;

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
            if is_in_phrase_final_syllable(&utterance.events, idx) && stress >= 0.5 {
                0.35
            } else if stress >= 0.85 {
                0.25
            } else {
                0.0
            }
        } else {
            0.0
        };

        out.push(ScheduledPhoneme {
            phoneme: ev.phoneme,
            phase: ArticulationPhase::Normal,
            start_s: cursor,
            end_s: cursor + dur,
            stress,
            whisper: ev.whisper,
            nasal_anticipate,
            gravel_boost,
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

    // Phrase-level declination: expressive downward arc across statements, rising tail for questions.
    let phrase_semitones = if is_question {
        if progress > 0.76 {
            let tail = (progress - 0.76) / 0.24;
            -0.76 + tail * habits.f0_range_semitones * 0.85
        } else {
            -progress
        }
    } else {
        // Onset +1.6 st arching to -3.8 st at phrase end (~5.4 st natural fall).
        let arch = (progress * std::f32::consts::PI).sin() * 0.9;
        1.6 + arch - 5.4 * progress
    };

    // Steady stress-level accent (smoothed across syllable/word boundaries by synth's 90 ms LPF
    // instead of a bouncy per-phoneme sine wave that causes robotic pitch warble).
    let accent_semitones = if active.phoneme.is_vowel() {
        active.stress * habits.f0_range_semitones * 0.24
    } else {
        0.0
    };

    let total_semitones = phrase_semitones + accent_semitones;
    habits.base_f0_hz * 2.0_f32.powf(total_semitones / 12.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;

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
            Some((900.0, 1.4, 0.55))
        );
        assert_eq!(
            Phoneme::T.noise_spec(ArticulationPhase::Aspiration),
            Some((1800.0, 0.9, 0.28))
        );
        assert_eq!(
            Phoneme::D.noise_spec(ArticulationPhase::Aspiration),
            Some((1400.0, 0.9, 0.10))
        );
        assert_eq!(
            Phoneme::S.noise_spec(ArticulationPhase::Normal),
            Some((6200.0, 3.2, 0.52))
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
            start_s: 0.0,
            end_s: 1.0,
            stress: 0.0,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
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

        let d_closure = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::D && s.phase == ArticulationPhase::Closure)
            .expect("missing /d/ closure");
        assert!((d_closure.end_s - d_closure.start_s - 0.048 * 0.75).abs() < 1e-5);

        let ah = sched.iter().find(|s| s.phoneme == Phoneme::Ah).expect("missing /a/");
        assert!((ah.nasal_anticipate - 0.38).abs() < 1e-5);
        assert!((ah.gravel_boost - 0.25).abs() < 1e-5);

        let oh = sched.iter().find(|s| s.phoneme == Phoneme::Oh).expect("missing /o/");
        assert!((oh.gravel_boost - 0.35).abs() < 1e-5);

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
}
