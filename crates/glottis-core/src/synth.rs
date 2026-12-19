//! High-level physical speech synthesizer orchestrating prosody, articulator springs,
//! two-mass vocal folds, and the 1D branched Kelly–Lochbaum waveguide.

use crate::area_tables::{AreaSpringBank, resample_mri_area};
use crate::articulator::{ArticulatorBank, ArticulatorTarget};
use crate::glottis::{GlottalControl, GlottalOutput, TwoMassGlottis};
use crate::lf_glottis::{GlottalWavetable, LfGlottis};
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{ArticulationPhase, Phoneme, Utterance, evaluate_f0_hz, schedule_utterance};
use crate::rng::Rng;
use crate::timbre::TimbreEq;
use crate::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, NoiseSpec, VocalTract};

/// Selects which vocal-fold excitation model drives the vocal tract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlottisKind {
    /// Fant's `Rd`-parameterized Liljencrants–Fant glottal pulse (exact `F0`, crisp upper harmonics).
    #[default]
    Lf,
    /// Self-oscillating Ishizaka–Flanagan coupled two-mass spring-mass vocal folds.
    TwoMass,
}

/// Internal runtime glottal source dispatching to [`LfGlottis`] or [`TwoMassGlottis`].
#[derive(Debug, Clone)]
pub(crate) enum GlottisSource {
    Lf(LfGlottis),
    TwoMass(TwoMassGlottis),
}

impl GlottisSource {
    #[must_use]
    pub(crate) const fn new(kind: GlottisKind) -> Self {
        match kind {
            GlottisKind::Lf => Self::Lf(LfGlottis::new()),
            GlottisKind::TwoMass => Self::TwoMass(TwoMassGlottis::new()),
        }
    }

    #[inline]
    pub(crate) fn step(
        &mut self,
        control: GlottalControl,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        rng: &mut Rng,
        dt: f32,
    ) -> GlottalOutput {
        match self {
            Self::Lf(g) => g.step(control, anatomy, habits, rng, dt),
            Self::TwoMass(g) => g.step(control, anatomy, habits, rng, dt),
        }
    }
}

/// Configuration for [`Synthesizer`].
#[derive(Debug, Clone, Copy)]
pub struct SynthConfig {
    /// Output sample rate in Hz (e.g., `44_100` or `48_000`).
    pub sample_rate: u32,
    /// Deterministic RNG seed for reproducible aeroacoustic noise and micro-jitter.
    pub seed: u64,
    /// Glottal excitation model (`Lf` by default for crisp intelligibility & exact `F0`).
    pub glottis: GlottisKind,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            seed: 0x676C_6F74_7469_7301,
            glottis: GlottisKind::Lf,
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
        self.synthesize_with_wavetable(utterance, None)
    }

    /// Synthesizes an [`Utterance`] using an optional LPC inverse-filtered [`GlottalWavetable`]
    /// harvested from a reference voice recording (applied when `config.glottis == GlottisKind::Lf`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn synthesize_with_wavetable(
        &self,
        utterance: &Utterance,
        wavetable: Option<GlottalWavetable>,
    ) -> Vec<f32> {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        let Some(last) = scheduled.last() else {
            return Vec::new();
        };

        let total_dur_s = last.end_s;
        let sample_rate = self.config.sample_rate.max(8_000);
        let sample_rate_hz = sample_rate as f32;
        let dt = 1.0 / sample_rate_hz;
        let total_samples = (total_dur_s * sample_rate_hz).ceil() as usize;

        // Scale segment count with fractional delay so physical tract length is continuous.
        let exact_segments = ((self.profile.anatomy.tract_length_cm / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .clamp(24.0, 64.0);
        let tract_segments = exact_segments.floor() as usize;
        let frac = exact_segments - (tract_segments as f32);
        let nasal_segments = ((self.profile.anatomy.nasal_length_cm / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(16.0, 44.0) as usize;

        let mut rng = Rng::new(self.config.seed);
        let mut articulators = ArticulatorBank::new(ArticulatorTarget::neutral());
        let mut glottis = GlottisSource::new(self.config.glottis);
        if let (GlottisSource::Lf(lf), Some(table)) = (&mut glottis, wavetable) {
            lf.set_wavetable(table);
        }
        let mut tract = VocalTract::new(tract_segments, nasal_segments);
        tract.set_fractional_delay(frac);
        tract.set_acoustic_env(
            self.profile.anatomy.piriform_length_cm,
            self.profile.anatomy.chest_resonance,
            self.profile.anatomy.room_mix,
        );
        let mut timbre_eq =
            TimbreEq::from_gains_db(self.profile.anatomy.timbre_eq_db, sample_rate_hz);

        let mut output = Vec::with_capacity(total_samples);
        let mut event_idx = 0usize;
        let mut target_areas = vec![2.0_f32; tract_segments];
        resample_mri_area(
            Phoneme::Schwa,
            self.profile.anatomy.pharynx_ratio,
            &mut target_areas,
        );
        tract.areas_mut().copy_from_slice(&target_areas);
        let mut area_springs = AreaSpringBank::new(tract_segments);
        area_springs.reset(&target_areas);
        let mut last_area_phoneme = Phoneme::Schwa;
        // 55 ms low-pass F0 smoother preserves responsive syllable pitch accents without 10 Hz FM warble.
        let mut smooth_f0 = self.profile.habits.base_f0_hz;
        let f0_smooth_alpha = 1.0 - (-dt / 0.055).exp();

        for sample_idx in 0..total_samples {
            let t_s = (sample_idx as f32) * dt;
            while event_idx + 1 < scheduled.len() && t_s >= scheduled[event_idx].end_s {
                event_idx += 1;
            }
            let active = &scheduled[event_idx];

            // Update articulator springs & MRI log-area tract geometry at full audio rate
            // (eliminates 1 kHz control-rate zipper crackle across waveguide junctions & lips).
            let mut target = active.phoneme.target();
            let mut area_phoneme = active.phoneme;
            let mut stiffness = self.profile.habits.articulator_stiffness_hz;
            if !active.phoneme.is_vowel() && active.phoneme != Phoneme::Silence {
                // Consonants move moderately faster (~18 ms) for crisp yet natural articulation.
                stiffness *= 1.45;
            }

            match active.phase {
                ArticulationPhase::Closure => {
                    if active.phoneme.is_voiceless() {
                        target.voicing = 0.0;
                        target.lung_pressure_pa = 0.0;
                    } else {
                        // Subtle voiced pre-voicing / voice bar during b, d, g closure.
                        target.voicing = 0.35;
                        target.lung_pressure_pa = 320.0;
                    }
                    stiffness *= 1.5;
                }
                ArticulationPhase::Burst => {
                    // Rapidly open closure toward upcoming phoneme for a crisp release transient.
                    area_phoneme = scheduled
                        .get(event_idx + 2)
                        .map_or(Phoneme::Schwa, |s| s.phoneme);
                    target.voicing = 0.0;
                    target.lung_pressure_pa = 880.0;
                    stiffness *= 2.0;
                }
                ArticulationPhase::Aspiration => {
                    area_phoneme = scheduled
                        .get(event_idx + 1)
                        .map_or(Phoneme::Schwa, |s| s.phoneme);
                    if active.phoneme.is_voiceless() {
                        target.voicing = 0.0;
                        target.lung_pressure_pa = 780.0;
                    } else {
                        target.voicing = 0.70;
                        target.lung_pressure_pa = 850.0;
                    }
                    stiffness *= 1.5;
                }
                ArticulationPhase::Normal => {
                    // Anticipatory `/h/` coarticulation: shape the tract for the upcoming vowel
                    // so glottal aspiration resonates through the vowel's F1/F2/F3 formants.
                    if active.phoneme == Phoneme::H
                        && let Some(next_v) = scheduled.get(event_idx + 1)
                        && next_v.phoneme.is_vowel()
                    {
                        area_phoneme = next_v.phoneme;
                    }
                }
            }

            // Overlapping anticipatory/carryover nasalization opens the velum smoothly before nasals.
            target.velum_open = target.velum_open.max(active.nasal_anticipate);

            // Dynamic stress-linked lung pressure: stressed syllables pop forward naturally while
            // unstressed syllables sit softer, greatly improving word intelligibility.
            if active.phoneme.is_vowel() {
                target.lung_pressure_pa *= 0.68 + 0.56 * active.stress;
            } else if active.phase == ArticulationPhase::Normal
                && active.phoneme != Phoneme::Silence
                && active.phoneme != Phoneme::Breath
            {
                target.lung_pressure_pa *= 0.78 + 0.30 * active.stress;
            }

            if active.whisper {
                target.voicing = 0.0;
                target.lung_pressure_pa = target.lung_pressure_pa.max(650.0);
            } else if active.phoneme == Phoneme::Breath {
                // Soft raised-sine inhalation swell prevents an abrupt breath gasp at phrase start.
                let dur = (active.end_s - active.start_s).max(1e-4);
                let u = ((t_s - active.start_s) / dur).clamp(0.0, 1.0);
                let env = (u * std::f32::consts::PI).sin();
                target.lung_pressure_pa = 18.0 * env * env;
            }

            if area_phoneme != last_area_phoneme {
                resample_mri_area(
                    area_phoneme,
                    self.profile.anatomy.pharynx_ratio,
                    &mut target_areas,
                );
                last_area_phoneme = area_phoneme;
            }
            let current_state = articulators.step(target, stiffness, dt);
            area_springs.step_toward(&target_areas, stiffness, dt, tract.areas_mut());

            let mut raw_f0 = evaluate_f0_hz(
                t_s,
                total_dur_s,
                active,
                utterance.is_question,
                &self.profile.habits,
            );
            // Intrinsic micro-prosody: vowels start ~1.2 st higher right after voiceless consonants
            // (p, t, k, s, f, sh, h), sharpening voiced/voiceless contrast for listeners.
            if active.phoneme.is_vowel()
                && event_idx > 0
                && scheduled[event_idx - 1].phoneme.is_voiceless()
            {
                let since_onset = (t_s - active.start_s).max(0.0);
                if since_onset < 0.045 {
                    let boost_st = 1.25 * (1.0 - since_onset / 0.045);
                    raw_f0 *= 2.0_f32.powf(boost_st / 12.0);
                }
            }
            smooth_f0 += (raw_f0 - smooth_f0) * f0_smooth_alpha;
            let target_f0 = smooth_f0;
            let clause_span = (active.clause_end_s - active.clause_start_s).max(1e-4);
            let clause_progress = ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0);
            let phrase_end_factor = (clause_progress - 0.78).clamp(0.0, 0.22) / 0.22;

            let mut sample_habits = self.profile.habits;
            if active.gravel_boost > 0.0 && sample_habits.gravel > 0.05 {
                sample_habits.gravel =
                    (sample_habits.gravel + active.gravel_boost * sample_habits.gravel * 0.45)
                        .clamp(0.0, 1.0);
            }

            let glottal = glottis.step(
                GlottalControl {
                    target_f0_hz: target_f0,
                    lung_pressure_pa: current_state.lung_pressure_pa,
                    voicing: current_state.voicing,
                    phrase_end_factor,
                },
                &self.profile.anatomy,
                &sample_habits,
                &mut rng,
                dt,
            );

            let next_vowel = scheduled
                .get(event_idx + 1..)
                .and_then(|rest| rest.iter().take(3).find(|s| s.phoneme.is_vowel()))
                .map(|s| s.phoneme);
            let noise = active
                .phoneme
                .noise_spec(active.phase)
                .map(|(mut center_hz, q, mut gain)| {
                    // Coarticulate place-of-articulation burst & sibilant spectra with upcoming vowel.
                    if matches!(active.phoneme, Phoneme::K | Phoneme::G)
                        && active.phase == ArticulationPhase::Burst
                    {
                        center_hz = match next_vowel {
                            Some(Phoneme::Ee | Phoneme::Ih | Phoneme::Eh | Phoneme::Ae) => 2950.0,
                            Some(Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw) => 1350.0,
                            _ => center_hz,
                        };
                    } else if matches!(
                        active.phoneme,
                        Phoneme::S | Phoneme::Z | Phoneme::Sh | Phoneme::Zh
                    ) && matches!(
                        next_vowel,
                        Some(Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw)
                    ) {
                        center_hz *= 0.88;
                    }

                    // Exponential decay envelope on plosive bursts; voiced stops (b/d/g) have
                    // much gentler bursts than voiceless (p/t/k). Let tract-filtered glottal
                    // aspiration carry most of `/h/` and VOT so vowel formants ring naturally.
                    if active.phase == ArticulationPhase::Burst {
                        let dur = (active.end_s - active.start_s).max(1e-4);
                        let u = ((t_s - active.start_s) / dur).clamp(0.0, 1.0);
                        let voiced_scale = if active.phoneme.is_voiceless() {
                            0.72
                        } else {
                            0.32
                        };
                        gain *= voiced_scale * (-3.0 * u).exp();
                    } else if active.phase == ArticulationPhase::Aspiration {
                        gain *= 0.28;
                    } else if active.phoneme == Phoneme::H {
                        gain *= 0.25;
                    } else if matches!(
                        active.phoneme,
                        Phoneme::Z | Phoneme::V | Phoneme::Dh | Phoneme::Zh
                    ) {
                        // Pitch-synchronous aerodynamic modulation fuses voiced fricatives with voicing.
                        let flow_mod = (glottal.volume_velocity_cm3_s / 320.0).clamp(0.0, 1.3);
                        gain *= 0.48 + 0.52 * flow_mod;
                    }
                    NoiseSpec { center_hz, q, gain }
                });
            let radiated = tract.step_audio_shaped(
                glottal.excitation,
                glottal.volume_velocity_cm3_s,
                current_state.velum_open,
                self.profile.anatomy.wall_damping,
                noise,
                sample_rate_hz,
                &mut rng,
            );
            output.push(timbre_eq.process_sample(radiated));
        }

        // RMS-aware loudness leveling with gentle soft-knee limiting so speech stays warm and
        // consistent without letting a single plosive transient crush the vowels.
        let mut active_sq_sum = 0.0_f64;
        let mut active_count = 0u64;
        let peak = output.iter().fold(0.0_f32, |acc, &s| {
            if s.is_finite() {
                acc.max(s.abs())
            } else {
                acc
            }
        });
        let gate = peak * 0.05;
        for &s in &output {
            if s.is_finite() && s.abs() >= gate {
                active_sq_sum += f64::from(s) * f64::from(s);
                active_count += 1;
            }
        }
        if active_count > 0 && peak > 1e-6 {
            let active_rms = (active_sq_sum / (active_count as f64)).sqrt() as f32;
            let rms_gain = (0.20 / active_rms.max(1e-5)).min(1.6 / peak);
            for sample in &mut output {
                let scaled = if sample.is_finite() {
                    *sample * rms_gain
                } else {
                    0.0
                };
                *sample = scaled.tanh() * 0.89;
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
            (900.0..=1600.0).contains(&a_f2),
            "expected /a/ F2 ({a_f2:.1} Hz) in 900..=1600 Hz {summary}"
        );
        assert!(
            (200.0..=550.0).contains(&i_f1),
            "expected /i/ F1 ({i_f1:.1} Hz) in 200..=550 Hz {summary}"
        );
        assert!(
            (200.0..=650.0).contains(&u_f1),
            "expected /u/ F1 ({u_f1:.1} Hz) in 200..=650 Hz {summary}"
        );
        assert!(
            a_f1 > i_f1 + 200.0,
            "expected /a/ F1 ({a_f1:.1} Hz) well above /i/ F1 ({i_f1:.1} Hz) {summary}"
        );
        assert!(
            a_f1 > u_f1 + 100.0,
            "expected /a/ F1 ({a_f1:.1} Hz) well above /u/ F1 ({u_f1:.1} Hz) {summary}"
        );
    }
}
