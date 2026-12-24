//! Speaker vowel formants stored in a profile and applied while speaking.
//!
//! The table is measured once from reference audio. Speaking uses the stored
//! frequencies and bandwidths, and does not read the recordings again.

use crate::biometrics::{ArticulatorySetting, BiometricState};
use crate::formant::{FormantFrame, FormantTract};
use crate::profile::Anatomy;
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

    /// Shifts resolved formants so a steady vowel lands on the stored speaker target.
    ///
    /// Coarticulation is preserved: the difference between the live frame and the
    /// canonical vowel is kept, and only the speaker offset is added.
    pub fn apply_to_resolved(
        &self,
        phoneme: Phoneme,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        formants_hz: &mut [f32],
        bandwidths_hz: &mut [f32],
    ) {
        if formants_hz.len() < 4 || bandwidths_hz.len() < 4 {
            return;
        }
        if self.get(phoneme).is_none() || !phoneme.is_vowel() {
            return;
        }
        let (formant_delta, bandwidth_delta) = self.resolved_deltas(
            phoneme,
            anatomy,
            bio,
            accent,
            sample_rate_hz,
        );
        Self::apply_deltas(formants_hz, bandwidths_hz, &formant_delta, &bandwidth_delta);
    }

    pub(crate) fn resolved_deltas(
        &self,
        phoneme: Phoneme,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
    ) -> ([f32; 4], [f32; 4]) {
        let mut formant_delta = [0.0; 4];
        let mut bandwidth_delta = [0.0; 4];
        let Some(target) = self.get(phoneme) else {
            return (formant_delta, bandwidth_delta);
        };
        if !phoneme.is_vowel() {
            return (formant_delta, bandwidth_delta);
        }
        let canonical = FormantFrame::canonical_for_phoneme(phoneme, false);
        let (resolved, resolved_bw, _) =
            FormantTract::resolve_formants(&canonical, anatomy, bio, accent, sample_rate_hz);
        for index in 0..4 {
            if target.f_hz[index] < 80.0 {
                continue;
            }
            let canon = resolved[index].max(80.0);
            formant_delta[index] =
                (target.f_hz[index] - canon).clamp(-0.24 * canon, 0.24 * canon);
            if target.b_hz[index] > 20.0 {
                bandwidth_delta[index] =
                    (target.b_hz[index] - resolved_bw[index]).clamp(-80.0, 80.0);
            }
        }
        (formant_delta, bandwidth_delta)
    }

    pub(crate) fn apply_deltas(
        formants_hz: &mut [f32],
        bandwidths_hz: &mut [f32],
        formant_delta: &[f32; 4],
        bandwidth_delta: &[f32; 4],
    ) {
        for index in 0..4 {
            formants_hz[index] =
                (formants_hz[index] + formant_delta[index]).clamp(80.0, 8_500.0);
            if bandwidth_delta[index] != 0.0 {
                bandwidths_hz[index] =
                    (bandwidths_hz[index] + bandwidth_delta[index]).clamp(30.0, 700.0);
            }
        }
        for index in 1..4 {
            if formants_hz[index] < formants_hz[index - 1] + 120.0 {
                formants_hz[index] = formants_hz[index - 1] + 120.0;
            }
        }
    }
}

fn vowel_index(phoneme: Phoneme) -> Option<usize> {
    SPEAKER_VOWELS.iter().position(|candidate| *candidate == phoneme)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;

    #[test]
    fn stored_vowel_moves_resolved_formants_toward_the_speaker() {
        let profile = SpeakerProfile::neutral_male();
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let frame = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let (mut plain, mut plain_bw, _) =
            FormantTract::resolve_formants(&frame, &profile.anatomy, &bio, &accent, 48_000.0);
        let mut table = SpeakerVowelTable::empty();
        table.set(
            Phoneme::Ah,
            SpeakerVowel {
                f_hz: [plain[0] + 40.0, plain[1] - 70.0, plain[2], plain[3]],
                b_hz: [0.0; 4],
                frames: 12,
            },
        );
        table.apply_to_resolved(
            Phoneme::Ah,
            &profile.anatomy,
            &bio,
            &accent,
            48_000.0,
            &mut plain,
            &mut plain_bw,
        );
        let (again, _, _) =
            FormantTract::resolve_formants(&frame, &profile.anatomy, &bio, &accent, 48_000.0);
        assert!((plain[0] - (again[0] + 40.0)).abs() < 1.5);
        assert!((plain[1] - (again[1] - 70.0)).abs() < 1.5);
    }
}
