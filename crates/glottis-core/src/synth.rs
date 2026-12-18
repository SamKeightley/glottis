//! High-level physical speech synthesizer orchestrating prosody, articulator springs,
//! two-mass vocal folds, and the 1D branched Kelly–Lochbaum waveguide.

use crate::articulator::{ArticulatorBank, ArticulatorTarget, build_tract_areas};
use crate::glottis::{GlottalControl, TwoMassGlottis};
use crate::profile::SpeakerProfile;
use crate::prosody::{Utterance, evaluate_f0_hz, schedule_utterance};
use crate::rng::Rng;
use crate::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, VocalTract};

/// Configuration for [`Synthesizer`].
#[derive(Debug, Clone, Copy)]
pub struct SynthConfig {
    /// Output sample rate in Hz (e.g., `44_100` or `48_000`).
    pub sample_rate: u32,
    /// Deterministic RNG seed for reproducible aeroacoustic noise and micro-jitter.
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            seed: 0x676C_6F74_7469_7301,
        }
    }
}

/// Complete CPU reference physical vocal-tract synthesizer.
#[derive(Debug, Clone)]
pub struct Synthesizer {
    config: SynthConfig,
    profile: SpeakerProfile,
}

impl Synthesizer {
    /// Creates a new synthesizer for the given [`SpeakerProfile`] and [`SynthConfig`].
    #[must_use]
    pub const fn new(profile: SpeakerProfile, config: SynthConfig) -> Self {
        Self { config, profile }
    }

    /// Returns the active [`SpeakerProfile`].
    #[must_use]
    pub const fn profile(&self) -> &SpeakerProfile {
        &self.profile
    }

    /// Returns the active [`SynthConfig`].
    #[must_use]
    pub const fn config(&self) -> SynthConfig {
        self.config
    }

    /// Synthesizes an [`Utterance`] into normalized mono floating-point audio in `[-1.0, 1.0]`.
    #[must_use]
    pub fn synthesize(&self, utterance: &Utterance) -> Vec<f32> {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        let Some(last) = scheduled.last() else {
            return Vec::new();
        };

        let total_dur_s = last.end_s;
        let sample_rate = self.config.sample_rate.max(8_000);
        let dt = 1.0 / (sample_rate as f32);
        let total_samples = (total_dur_s * (sample_rate as f32)).ceil() as usize;

        // Scale segment count proportionally to speaker's vocal tract length so
        // physical wave transit time (and thus formant spacing) matches anatomy.
        let tract_segments = ((self.profile.anatomy.tract_length_cm / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .round()
            .clamp(24.0, 64.0) as usize;
        let nasal_segments = ((self.profile.anatomy.nasal_length_cm / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(16.0, 44.0) as usize;

        let mut rng = Rng::new(self.config.seed);
        let mut articulators = ArticulatorBank::new(ArticulatorTarget::neutral());
        let mut glottis = TwoMassGlottis::new();
        let mut tract = VocalTract::new(tract_segments, nasal_segments);

        let mut output = Vec::with_capacity(total_samples);
        let mut event_idx = 0usize;
        let control_stride = (sample_rate / 1000).max(1) as usize; // ~1 kHz articulator update
        let mut current_state = ArticulatorTarget::neutral();
        build_tract_areas(&current_state, &self.profile.anatomy, tract.areas_mut());

        for sample_idx in 0..total_samples {
            let t_s = (sample_idx as f32) * dt;
            while event_idx + 1 < scheduled.len() && t_s >= scheduled[event_idx].end_s {
                event_idx += 1;
            }
            let active = &scheduled[event_idx];

            // Update articulator springs & tract geometry at ~1 kHz.
            if sample_idx % control_stride == 0 {
                let mut target = active.phoneme.target();
                if active.whisper {
                    target.voicing = 0.0;
                    target.lung_pressure_pa = target.lung_pressure_pa.max(650.0);
                }
                current_state = articulators.step(
                    target,
                    self.profile.habits.articulator_stiffness_hz,
                    dt * (control_stride as f32),
                );
                build_tract_areas(&current_state, &self.profile.anatomy, tract.areas_mut());
            }

            let target_f0 = evaluate_f0_hz(
                t_s,
                total_dur_s,
                active,
                utterance.is_question,
                &self.profile.habits,
            );
            let phrase_end_factor = ((t_s / total_dur_s.max(1e-4)) - 0.80).clamp(0.0, 0.20) * 5.0;

            let glottal = glottis.step(
                GlottalControl {
                    target_f0_hz: target_f0,
                    lung_pressure_pa: current_state.lung_pressure_pa,
                    voicing: current_state.voicing,
                    phrase_end_factor,
                },
                &self.profile.anatomy,
                &self.profile.habits,
                &mut rng,
                dt,
            );

            let radiated = tract.step(
                glottal.excitation,
                glottal.volume_velocity_cm3_s,
                current_state.velum_open,
                self.profile.anatomy.wall_damping,
                &mut rng,
            );
            output.push(radiated);
        }

        // Peak-normalize gently to -1 dBFS so output is immediately audible without clipping.
        let peak = output
            .iter()
            .fold(0.0_f32, |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc });
        if peak > 1e-6 {
            let gain = 0.89 / peak;
            for sample in &mut output {
                *sample = (*sample * gain).clamp(-1.0, 1.0);
            }
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_demo_utterance_cleanly() {
        let synth = Synthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default());
        let audio = synth.synthesize(&Utterance::demo_phrase());
        assert!(audio.len() > 20_000);
        assert!(audio.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(rms > 0.01, "expected audible RMS energy, got {rms}");
    }

    #[test]
    fn different_anatomies_produce_distinct_waveforms() {
        let utterance = Utterance::demo_phrase();
        let male = Synthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default())
            .synthesize(&utterance);
        let female = Synthesizer::new(SpeakerProfile::neutral_female(), SynthConfig::default())
            .synthesize(&utterance);
        assert_ne!(male.len(), female.len()); // Different speaking rates
    }
}
