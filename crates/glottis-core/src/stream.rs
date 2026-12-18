//! Real-time chunked streaming speech synthesizer with live speaker-profile morphing.
//!
//! [`StreamingSynthesizer`] exposes a zero-allocation [`StreamingSynthesizer::render_chunk`]
//! callback suitable for live audio output, interactive formant/pitch control, and smooth
//! mid-utterance voice morphing via [`StreamingSynthesizer::set_profile`].

use crate::area_tables::{AreaSpringBank, resample_mri_area};
use crate::articulator::{ArticulatorBank, ArticulatorTarget};
use crate::glottis::GlottalControl;
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{ArticulationPhase, Phoneme};
use crate::rng::Rng;
use crate::synth::{GlottisSource, SynthConfig};
use crate::timbre::TimbreEq;
use crate::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, NoiseSpec, VocalTract};

/// Real-time stateful physical vocal-tract synthesizer with zero-allocation chunk rendering
/// and continuous live anatomy/habit morphing.
#[derive(Debug, Clone)]
pub struct StreamingSynthesizer {
    config: SynthConfig,
    profile: SpeakerProfile,
    target_profile: SpeakerProfile,
    articulators: ArticulatorBank,
    area_springs: AreaSpringBank,
    target_areas: Vec<f32>,
    glottis: GlottisSource,
    tract: VocalTract,
    timbre_eq: TimbreEq,
    rng: Rng,
    current_state: ArticulatorTarget,
    target_phoneme: Phoneme,
    target_f0_hz: f32,
    current_f0_hz: f32,
    whisper: bool,
    sample_counter: u64,
    control_stride: usize,
    sample_rate_hz: f32,
    dt: f32,
}

impl StreamingSynthesizer {
    /// Creates a new real-time [`StreamingSynthesizer`] initialized at `profile` and `config`.
    #[must_use]
    pub fn new(profile: SpeakerProfile, config: SynthConfig) -> Self {
        let sample_rate = config.sample_rate.max(8_000);
        let sample_rate_hz = sample_rate as f32;
        let dt = 1.0 / sample_rate_hz;
        let control_stride = (sample_rate / 1000).max(1) as usize;

        let exact_segments = ((profile.anatomy.tract_length_cm / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .clamp(24.0, 64.0);
        let tract_segments = exact_segments.floor() as usize;
        let frac = exact_segments - (tract_segments as f32);
        let nasal_segments = ((profile.anatomy.nasal_length_cm / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(16.0, 44.0) as usize;

        let initial_state = ArticulatorTarget::neutral();
        let mut tract = VocalTract::new(tract_segments, nasal_segments);
        tract.set_fractional_delay(frac);
        tract.set_acoustic_env(
            profile.anatomy.piriform_length_cm,
            profile.anatomy.chest_resonance,
            profile.anatomy.room_mix,
        );
        let mut target_areas = vec![2.0_f32; tract_segments];
        resample_mri_area(
            Phoneme::Schwa,
            profile.anatomy.pharynx_ratio,
            &mut target_areas,
        );
        tract.areas_mut().copy_from_slice(&target_areas);
        let mut area_springs = AreaSpringBank::new(tract_segments);
        area_springs.reset(&target_areas);

        let timbre_eq = TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, sample_rate_hz);
        let base_f0 = profile.habits.base_f0_hz.clamp(45.0, 600.0);

        Self {
            config,
            target_profile: profile.clone(),
            profile,
            articulators: ArticulatorBank::new(initial_state),
            area_springs,
            target_areas,
            glottis: GlottisSource::new(config.glottis),
            tract,
            timbre_eq,
            rng: Rng::new(config.seed),
            current_state: initial_state,
            target_phoneme: Phoneme::Schwa,
            target_f0_hz: base_f0,
            current_f0_hz: base_f0,
            whisper: false,
            sample_counter: 0,
            control_stride,
            sample_rate_hz,
            dt,
        }
    }

    /// Returns the currently active (live-morphed) [`SpeakerProfile`].
    #[must_use]
    pub const fn profile(&self) -> &SpeakerProfile {
        &self.profile
    }

    /// Returns the active [`SynthConfig`].
    #[must_use]
    pub const fn config(&self) -> SynthConfig {
        self.config
    }

    /// Updates the target [`SpeakerProfile`], smoothly morphing anatomy and speaking habits
    /// live during subsequent [`Self::render_chunk`] calls without resetting waveguide state.
    pub fn set_profile(&mut self, profile: SpeakerProfile) {
        self.timbre_eq =
            TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, self.sample_rate_hz);
        self.target_profile = profile;
    }

    /// Updates the live articulatory target phoneme, fundamental frequency (`F0` in Hz),
    /// and whisper delivery mode.
    pub fn set_target(&mut self, phoneme: Phoneme, target_f0_hz: f32, whisper: bool) {
        self.target_phoneme = phoneme;
        self.target_f0_hz = target_f0_hz.clamp(45.0, 600.0);
        self.whisper = whisper;
    }

    /// Renders mono floating-point audio in `[-1.0, 1.0]` directly into `out` without allocating.
    pub fn render_chunk(&mut self, out: &mut [f32]) {
        let control_dt = self.dt * (self.control_stride as f32);
        let profile_alpha = 1.0 - (-control_dt / 0.040).exp();
        let f0_alpha = 1.0 - (-self.dt / 0.015).exp();
        let stride_u64 = self.control_stride as u64;

        for slot in out.iter_mut() {
            if self.sample_counter.is_multiple_of(stride_u64) {
                morph_anatomy(
                    &mut self.profile.anatomy,
                    &self.target_profile.anatomy,
                    profile_alpha,
                );
                morph_habits(
                    &mut self.profile.habits,
                    &self.target_profile.habits,
                    profile_alpha,
                );
                self.tract.set_acoustic_env(
                    self.profile.anatomy.piriform_length_cm,
                    self.profile.anatomy.chest_resonance,
                    self.profile.anatomy.room_mix,
                );
                resample_mri_area(
                    self.target_phoneme,
                    self.profile.anatomy.pharynx_ratio,
                    &mut self.target_areas,
                );
            }

            // Step pitch, articulators, and MRI log-area springs at full audio rate (zero zipper noise).
            self.current_f0_hz += (self.target_f0_hz - self.current_f0_hz) * f0_alpha;
            let mut target = self.target_phoneme.target();
            if self.whisper {
                target.voicing = 0.0;
                target.lung_pressure_pa = target.lung_pressure_pa.max(650.0);
            }
            self.current_state = self.articulators.step(
                target,
                self.profile.habits.articulator_stiffness_hz,
                self.dt,
            );
            self.area_springs.step_toward(
                &self.target_areas,
                self.profile.habits.articulator_stiffness_hz,
                self.dt,
                self.tract.areas_mut(),
            );

            let glottal = self.glottis.step(
                GlottalControl {
                    target_f0_hz: self.current_f0_hz,
                    lung_pressure_pa: self.current_state.lung_pressure_pa,
                    voicing: self.current_state.voicing,
                    phrase_end_factor: 0.0,
                },
                &self.profile.anatomy,
                &self.profile.habits,
                &mut self.rng,
                self.dt,
            );

            let noise = self
                .target_phoneme
                .noise_spec(ArticulationPhase::Normal)
                .map(|(center_hz, q, gain)| NoiseSpec { center_hz, q, gain });
            let radiated = self.tract.step_audio_shaped(
                glottal.excitation,
                glottal.volume_velocity_cm3_s,
                self.current_state.velum_open,
                self.profile.anatomy.wall_damping,
                noise,
                self.sample_rate_hz,
                &mut self.rng,
            );
            let shaped = self.timbre_eq.process_sample(radiated);

            *slot = if shaped.is_finite() {
                (shaped * 26.0).tanh()
            } else {
                0.0
            };
            self.sample_counter = self.sample_counter.wrapping_add(1);
        }
    }
}

/// Smoothly interpolates [`Anatomy`] fields in place without heap allocation.
#[inline]
pub(crate) fn morph_anatomy(cur: &mut Anatomy, target: &Anatomy, alpha: f32) {
    cur.tract_length_cm += (target.tract_length_cm - cur.tract_length_cm) * alpha;
    cur.pharynx_ratio += (target.pharynx_ratio - cur.pharynx_ratio) * alpha;
    cur.nasal_length_cm += (target.nasal_length_cm - cur.nasal_length_cm) * alpha;
    cur.fold_mass_scale += (target.fold_mass_scale - cur.fold_mass_scale) * alpha;
    cur.fold_stiffness_scale += (target.fold_stiffness_scale - cur.fold_stiffness_scale) * alpha;
    cur.glottal_rest_area_cm2 += (target.glottal_rest_area_cm2 - cur.glottal_rest_area_cm2) * alpha;
    cur.wall_damping += (target.wall_damping - cur.wall_damping) * alpha;
    cur.piriform_length_cm += (target.piriform_length_cm - cur.piriform_length_cm) * alpha;
    cur.chest_resonance += (target.chest_resonance - cur.chest_resonance) * alpha;
    cur.room_mix += (target.room_mix - cur.room_mix) * alpha;
    for (c, &t) in cur.timbre_eq_db.iter_mut().zip(target.timbre_eq_db.iter()) {
        *c += (t - *c) * alpha;
    }
}

/// Smoothly interpolates [`SpeakingHabits`] fields in place without heap allocation.
#[inline]
pub(crate) fn morph_habits(cur: &mut SpeakingHabits, target: &SpeakingHabits, alpha: f32) {
    cur.base_f0_hz += (target.base_f0_hz - cur.base_f0_hz) * alpha;
    cur.f0_range_semitones += (target.f0_range_semitones - cur.f0_range_semitones) * alpha;
    cur.speaking_rate += (target.speaking_rate - cur.speaking_rate) * alpha;
    cur.articulator_stiffness_hz +=
        (target.articulator_stiffness_hz - cur.articulator_stiffness_hz) * alpha;
    cur.jitter_amount += (target.jitter_amount - cur.jitter_amount) * alpha;
    cur.shimmer_amount += (target.shimmer_amount - cur.shimmer_amount) * alpha;
    cur.breathiness += (target.breathiness - cur.breathiness) * alpha;
    cur.fry_tendency += (target.fry_tendency - cur.fry_tendency) * alpha;
    cur.glottal_rd += (target.glottal_rd - cur.glottal_rd) * alpha;
    cur.gravel += (target.gravel - cur.gravel) * alpha;
    cur.subharmonic += (target.subharmonic - cur.subharmonic) * alpha;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_multi_chunk_with_live_morphing_is_smooth_and_audible() {
        let male = SpeakerProfile::neutral_male();
        let female = SpeakerProfile::neutral_female();
        let mut synth = StreamingSynthesizer::new(male, SynthConfig::default());

        let chunk_size = 256usize;
        let num_chunks = 120usize; // ~0.7 s at 44.1 kHz
        let mut all_samples = Vec::with_capacity(chunk_size * num_chunks);
        let mut chunk = [0.0_f32; 256];

        for idx in 0..num_chunks {
            match idx {
                0 => synth.set_target(Phoneme::Ah, 120.0, false),
                35 => {
                    // Morph speaker profile live mid-utterance without resetting wave state.
                    synth.set_profile(female.clone());
                    synth.set_target(Phoneme::Ee, 205.0, false);
                }
                75 => synth.set_target(Phoneme::Oo, 185.0, false),
                100 => synth.set_target(Phoneme::S, 185.0, true),
                _ => {}
            }
            synth.render_chunk(&mut chunk);
            all_samples.extend_from_slice(&chunk);
        }

        assert!(
            all_samples
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "streamed audio contained non-finite or out-of-range samples"
        );

        let rms = (all_samples.iter().map(|s| s * s).sum::<f32>() / (all_samples.len() as f32))
            .sqrt();
        assert!(rms > 0.01, "expected audible streamed RMS, got {rms}");

        // Verify no hard step-discontinuity click at chunk boundaries, especially at chunk 35.
        let boundary = 35 * chunk_size;
        let jump = (all_samples[boundary] - all_samples[boundary - 1]).abs();
        assert!(
            jump < 0.35,
            "unexpected discontinuity click at live profile morph boundary: {jump}"
        );

        // Verify the active profile actually morphed toward the target female profile.
        assert!(
            (synth.profile().anatomy.pharynx_ratio - female.anatomy.pharynx_ratio).abs() < 0.02,
            "expected live profile anatomy to morph toward target"
        );
    }

    #[test]
    fn streaming_chunk_sizes_produce_identical_waveform() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();

        let mut synth_a = StreamingSynthesizer::new(profile.clone(), config);
        synth_a.set_target(Phoneme::Ah, 125.0, false);
        let mut buf_a = vec![0.0_f32; 1024];
        synth_a.render_chunk(&mut buf_a);

        let mut synth_b = StreamingSynthesizer::new(profile, config);
        synth_b.set_target(Phoneme::Ah, 125.0, false);
        let mut buf_b = vec![0.0_f32; 1024];
        for chunk in buf_b.chunks_mut(128) {
            synth_b.render_chunk(chunk);
        }

        for (a, b) in buf_a.iter().zip(buf_b.iter()) {
            assert!((a - b).abs() < 1e-6, "chunk boundary divergence: {a} vs {b}");
        }
    }
}
