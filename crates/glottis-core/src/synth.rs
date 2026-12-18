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

            let radiated = tract.step_audio(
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

    #[test]
    fn ten_second_utterance_and_extreme_profiles_stay_stable() {
        use crate::prosody::{Phoneme, PhonemeEvent};

        let cycle = [
            Phoneme::Ah,
            Phoneme::M,
            Phoneme::Ee,
            Phoneme::S,
            Phoneme::P,
            Phoneme::Oo,
            Phoneme::N,
            Phoneme::T,
            Phoneme::Sh,
            Phoneme::K,
            Phoneme::Eh,
            Phoneme::F,
        ];
        // ~12 phonemes * ~0.10 s * 10 cycles > 10 seconds at 1.0x speaking rate.
        let mut events = Vec::with_capacity(cycle.len() * 10 + 1);
        events.push(PhonemeEvent::new(Phoneme::Breath, 0.0));
        for _ in 0..10 {
            for &ph in &cycle {
                events.push(PhonemeEvent::new(ph, 0.6));
            }
        }
        let long_utterance = Utterance {
            events,
            is_question: false,
        };

        let config = SynthConfig::default();
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&long_utterance);
        assert!(
            audio.len() >= (config.sample_rate as usize) * 10,
            "expected >= 10 seconds of audio, got {} samples",
            audio.len()
        );
        assert!(
            audio.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "10-second utterance produced non-finite or unbounded output"
        );
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(rms > 0.01, "expected audible RMS in 10s utterance, got {rms}");

        // Extreme short high-F0 tract (13.0 cm).
        let mut short_high = SpeakerProfile::neutral_female();
        short_high.anatomy.tract_length_cm = 13.0;
        short_high.anatomy.nasal_length_cm = 9.5;
        short_high.anatomy.fold_mass_scale = 0.55;
        short_high.anatomy.fold_stiffness_scale = 1.35;
        short_high.habits.base_f0_hz = 310.0;

        // Extreme long low-F0 tract (19.5 cm).
        let mut long_low = SpeakerProfile::crisp_narrator();
        long_low.anatomy.tract_length_cm = 19.5;
        long_low.anatomy.nasal_length_cm = 13.8;
        long_low.anatomy.fold_mass_scale = 1.65;
        long_low.anatomy.fold_stiffness_scale = 0.78;
        long_low.habits.base_f0_hz = 72.0;

        let short_utterance = Utterance::demo_phrase();
        for profile in [short_high, long_low] {
            let out = Synthesizer::new(profile.clone(), config).synthesize(&short_utterance);
            assert!(
                !out.is_empty()
                    && out.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                "extreme profile `{}` produced unstable output",
                profile.name
            );
            let p_rms = (out.iter().map(|s| s * s).sum::<f32>() / (out.len() as f32)).sqrt();
            assert!(
                p_rms > 0.01,
                "extreme profile `{}` produced silent output: {p_rms}",
                profile.name
            );
        }
    }

    #[test]
    fn cardinal_vowels_have_distinct_formant_profiles() {
        use crate::clone::{LPC_TARGET_SR, downsample_linear, estimate_formants_lpc};
        use crate::prosody::{Phoneme, PhonemeEvent};

        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();
        let synth = Synthesizer::new(profile, config);

        let measure_vowel = |phoneme: Phoneme| -> [f32; 3] {
            let utterance = Utterance {
                events: vec![PhonemeEvent::with_duration(phoneme, 0.5, 0.45)],
                is_question: false,
            };
            let audio = synth.synthesize(&utterance);
            let (down, sr) = downsample_linear(&audio, config.sample_rate as f32, LPC_TARGET_SR);

            // Analyze steady-state middle region (skip initial articulator settling).
            let start = (down.len() * 35) / 100;
            let end = (down.len() * 85) / 100;
            let frame_len = ((sr * 0.040).round() as usize).clamp(256, 1024);
            let hop = ((sr * 0.010).round() as usize).max(32);

            let mut f1s = Vec::new();
            let mut f2s = Vec::new();
            let mut f3s = Vec::new();
            let mut pos = start;
            while pos + frame_len <= end {
                if let Some([f1, f2, f3]) = estimate_formants_lpc(&down[pos..pos + frame_len], sr) {
                    f1s.push(f1);
                    f2s.push(f2);
                    f3s.push(f3);
                }
                pos += hop;
            }
            assert!(
                !f1s.is_empty(),
                "failed to extract LPC formants for vowel {phoneme:?}"
            );
            f1s.sort_by(f32::total_cmp);
            f2s.sort_by(f32::total_cmp);
            f3s.sort_by(f32::total_cmp);
            [f1s[f1s.len() / 2], f2s[f2s.len() / 2], f3s[f3s.len() / 2]]
        };

        let [a_f1, a_f2, a_f3] = measure_vowel(Phoneme::Ah);
        let [i_f1, i_f2, i_f3] = measure_vowel(Phoneme::Ee);
        let [u_f1, u_f2, u_f3] = measure_vowel(Phoneme::Oo);
        let summary = format!(
            "[/a/: F1={a_f1:.1}, F2={a_f2:.1}, F3={a_f3:.1}; /i/: F1={i_f1:.1}, F2={i_f2:.1}, F3={i_f3:.1}; /u/: F1={u_f1:.1}, F2={u_f2:.1}, F3={u_f3:.1}]"
        );

        assert!(
            (450.0..=1100.0).contains(&a_f1),
            "expected /a/ F1 ({a_f1:.1} Hz) in 450..=1100 Hz {summary}"
        );
        assert!(
            (200.0..=600.0).contains(&i_f1),
            "expected /i/ F1 ({i_f1:.1} Hz) in 200..=600 Hz {summary}"
        );
        assert!(
            (200.0..=650.0).contains(&u_f1),
            "expected /u/ F1 ({u_f1:.1} Hz) in 200..=650 Hz {summary}"
        );
        assert!(
            (600.0..=1600.0).contains(&u_f2),
            "expected /u/ F2 ({u_f2:.1} Hz) in 600..=1600 Hz {summary}"
        );
        assert!(
            i_f2 > u_f2 + 300.0,
            "expected /i/ F2 ({i_f2:.1} Hz) to be > /u/ F2 + 300 Hz ({:.1} Hz) {summary}",
            u_f2 + 300.0
        );
        assert!(
            a_f1 > i_f1 + 50.0,
            "expected /a/ F1 ({a_f1:.1} Hz) to be above /i/ F1 ({i_f1:.1} Hz) {summary}"
        );
        assert!(
            a_f1 > u_f1 + 50.0,
            "expected /a/ F1 ({a_f1:.1} Hz) to be above /u/ F1 ({u_f1:.1} Hz) {summary}"
        );
    }
}
