//! Speaker fricative spectra stored in a profile and applied while speaking.

use crate::prosody::Phoneme;

/// Fricatives whose noise spectrum identifies a speaker.
pub const SPEAKER_CONSONANTS: [Phoneme; 4] = [Phoneme::S, Phoneme::Sh, Phoneme::F, Phoneme::Th];

/// Measured noise peak and centroid for one fricative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerConsonant {
    /// Strongest noise peak in Hz.
    pub peak_hz: f32,
    /// Spectral centroid of the fricative noise in Hz.
    pub centroid_hz: f32,
    /// Unvoiced frames that contributed to this consonant.
    pub frames: u16,
}

/// Per-fricative spectrum table for one speaker.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SpeakerConsonantTable {
    slots: [Option<SpeakerConsonant>; 4],
}

impl SpeakerConsonantTable {
    /// Empty table. Generic fricative spectra stay in place.
    #[must_use]
    pub const fn empty() -> Self {
        Self { slots: [None; 4] }
    }

    /// True when at least one fricative was measured.
    #[must_use]
    pub fn is_present(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    /// Number of stored fricatives.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    /// True when no fricatives are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.is_present()
    }

    /// Spectrum stored for this phoneme, including its voiced partner.
    #[must_use]
    pub fn get(&self, phoneme: Phoneme) -> Option<SpeakerConsonant> {
        consonant_index(phoneme).and_then(|index| self.slots[index])
    }

    /// Stores one fricative spectrum.
    pub fn set(&mut self, phoneme: Phoneme, consonant: SpeakerConsonant) {
        if let Some(index) = consonant_index(phoneme) {
            self.slots[index] = Some(consonant);
        }
    }

    /// Profile key for a stored fricative.
    #[must_use]
    pub fn key(phoneme: Phoneme) -> Option<&'static str> {
        Some(match phoneme {
            Phoneme::S => "cons_s",
            Phoneme::Sh => "cons_sh",
            Phoneme::F => "cons_f",
            Phoneme::Th => "cons_th",
            _ => return None,
        })
    }

    /// Parses a consonant key written by [`Self::key`].
    #[must_use]
    pub fn phoneme_for_key(key: &str) -> Option<Phoneme> {
        SPEAKER_CONSONANTS
            .iter()
            .copied()
            .find(|phoneme| Self::key(*phoneme) == Some(key))
    }
}

fn consonant_index(phoneme: Phoneme) -> Option<usize> {
    let key = match phoneme {
        Phoneme::S | Phoneme::Z => Phoneme::S,
        Phoneme::Sh | Phoneme::Zh => Phoneme::Sh,
        Phoneme::F | Phoneme::V => Phoneme::F,
        Phoneme::Th | Phoneme::Dh => Phoneme::Th,
        _ => return None,
    };
    SPEAKER_CONSONANTS
        .iter()
        .position(|candidate| *candidate == key)
}
