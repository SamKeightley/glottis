//! Speaker fricative spectra stored in a profile and applied while speaking.

use crate::formant::FormantFrame;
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

    /// Moves a fricative frame's noise peaks toward the stored speaker spectrum.
    pub fn apply_to_frame(&self, frame: &mut FormantFrame) {
        let Some(target) = self.get(frame.phoneme) else {
            return;
        };
        let anchor = match frame.phoneme {
            Phoneme::S | Phoneme::Z => frame.parallel_f[4],
            Phoneme::Sh | Phoneme::Zh => frame.parallel_f[2],
            Phoneme::F | Phoneme::V | Phoneme::Th | Phoneme::Dh => frame.parallel_f[3],
            _ => return,
        };
        if anchor < 200.0 || target.peak_hz < 800.0 {
            return;
        }
        let scale = (target.peak_hz / anchor).clamp(0.72, 1.55);
        let constriction_index = match frame.phoneme {
            Phoneme::S | Phoneme::Z => 4,
            Phoneme::Sh | Phoneme::Zh => 2,
            Phoneme::F | Phoneme::V | Phoneme::Th | Phoneme::Dh => 3,
            _ => return,
        };
        frame.parallel_f[constriction_index] =
            (frame.parallel_f[constriction_index] * scale).clamp(400.0, 12_000.0);
        if frame.fric_zero_hz > 1.0 {
            frame.fric_zero_hz = (frame.fric_zero_hz * scale).clamp(400.0, 11_000.0);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_sibilant_peak_moves_the_noise_resonators() {
        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let before = frame.parallel_f[4];
        let mut table = SpeakerConsonantTable::empty();
        table.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: before * 1.12,
                centroid_hz: before,
                frames: 9,
            },
        );
        table.apply_to_frame(&mut frame);
        assert!(frame.parallel_f[4] > before + 200.0);
    }

    #[test]
    fn a_high_band_sibilant_can_move_past_the_old_scale_cap() {
        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let before = frame.parallel_f[4];
        let mut table = SpeakerConsonantTable::empty();
        table.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: 9_000.0,
                centroid_hz: 8_600.0,
                frames: 12,
            },
        );
        table.apply_to_frame(&mut frame);
        assert!(
            frame.parallel_f[4] > before * 1.30,
            "high /s/ stayed capped at {}",
            frame.parallel_f[4]
        );
    }

    #[test]
    fn shifting_a_sibilant_preserves_lower_cavity_resonators() {
        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let lower_cavity = frame.parallel_f[..4].to_vec();
        let mut table = SpeakerConsonantTable::empty();
        table.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: frame.parallel_f[4] * 1.12,
                centroid_hz: frame.parallel_f[4],
                frames: 9,
            },
        );
        table.apply_to_frame(&mut frame);
        assert_eq!(&frame.parallel_f[..4], lower_cavity.as_slice());
    }
}
