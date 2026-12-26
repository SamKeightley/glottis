//! Speaker vowel formants stored in a profile and applied while speaking.
//!
//! The table is measured once from reference audio. Speaking uses the stored
//! frequencies and bandwidths, and does not read the recordings again.

use crate::prosody::Phoneme;

/// Vowels whose steady formants identify a speaker.
pub const SPEAKER_VOWELS: [Phoneme; 12] = [
    Phoneme::Ah,
    Phoneme::Ae,
    Phoneme::Ee,
    Phoneme::Ih,
    Phoneme::Eh,
    Phoneme::Uh,
    Phoneme::Oo,
    Phoneme::Uu,
    Phoneme::Oh,
    Phoneme::Aw,
    Phoneme::Er,
    Phoneme::Schwa,
];

/// Steady `[F1..F4]` and `[B1..B4]` measured for one vowel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerVowel {
    /// Formant frequencies in Hz.
    pub f_hz: [f32; 4],
    /// Formant bandwidths in Hz. Zero means the renderer keeps its own bandwidth.
    pub b_hz: [f32; 4],
    /// Voiced frames that contributed to this vowel.
    pub frames: u16,
}

/// Per-vowel formant table for one speaker.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SpeakerVowelTable {
    slots: [Option<SpeakerVowel>; 12],
}

impl SpeakerVowelTable {
    /// Empty table. Older profiles and presets speak with the generic vowel targets.
    #[must_use]
    pub const fn empty() -> Self {
        Self { slots: [None; 12] }
    }

    /// True when at least one vowel was measured.
    #[must_use]
    pub fn is_present(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    /// Number of vowels stored in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    /// True when no vowels are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.is_present()
    }

    /// Returns the stored target for `phoneme`, if that vowel was measured.
    #[must_use]
    pub fn get(&self, phoneme: Phoneme) -> Option<SpeakerVowel> {
        vowel_index(phoneme).and_then(|index| self.slots[index])
    }

    /// Stores one vowel target.
    pub fn set(&mut self, phoneme: Phoneme, vowel: SpeakerVowel) {
        if let Some(index) = vowel_index(phoneme) {
            self.slots[index] = Some(vowel);
        }
    }

    /// Profile key for a stored vowel, such as `vowel_ah`.
    #[must_use]
    pub fn key(phoneme: Phoneme) -> Option<&'static str> {
        Some(match phoneme {
            Phoneme::Ah => "vowel_ah",
            Phoneme::Ae => "vowel_ae",
            Phoneme::Ee => "vowel_ee",
            Phoneme::Ih => "vowel_ih",
            Phoneme::Eh => "vowel_eh",
            Phoneme::Uh => "vowel_uh",
            Phoneme::Oo => "vowel_oo",
            Phoneme::Uu => "vowel_uu",
            Phoneme::Oh => "vowel_oh",
            Phoneme::Aw => "vowel_aw",
            Phoneme::Er => "vowel_er",
            Phoneme::Schwa => "vowel_schwa",
            _ => return None,
        })
    }

    /// Parses a vowel key written by [`Self::key`].
    #[must_use]
    pub fn phoneme_for_key(key: &str) -> Option<Phoneme> {
        SPEAKER_VOWELS
            .iter()
            .copied()
            .find(|phoneme| Self::key(*phoneme) == Some(key))
    }
}

fn vowel_index(phoneme: Phoneme) -> Option<usize> {
    SPEAKER_VOWELS
        .iter()
        .position(|candidate| *candidate == phoneme)
}
