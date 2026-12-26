//! Physical speech-to-speech (voice-to-voice) conversion.
//!
//! Analyzes a source voice recording in ~10 ms frames using YIN pitch tracking, Quasi-Closed-Phase
//! Weighted Linear Prediction (`QCP-WLP`) formant extraction, and full-band spectral features,
//! inverts vocalic `(F1, F2, F3)` into smooth 44-segment MRI vocal-tract cross-sectional area
//! trajectories via speaker-normalized Bark-space inverse-distance weighting, passes unvoiced and
//! mixed fricative/plosive turbulence through physical in-tract dipole injection, and re-synthesizes
//! the speech through the target [`SpeakerProfile`]'s [`VocalTract`], [`AreaSpringBank`],
//! [`SpatialRadiator`], and [`TimbreEq`].

use std::f32::consts::{PI, TAU};

use crate::area_tables::{
    AreaSpringBank, MIN_VOWEL_AREA_CM2, MRI_SEGMENTS, NOMINAL_PHARYNX_RATIO, mri_area_table,
};
use crate::clone::{
    LPC_TARGET_SR, compute_rms, downsample_linear, estimate_formants_qcp, estimate_pitch_yin,
    median,
};
use crate::glottis::GlottalControl;
use crate::profile::{Anatomy, SpeakerProfile};
use crate::prosody::Phoneme;
use crate::rng::Rng;
use crate::spatial::{SpatialConfig, SpatialRadiator};
use crate::stream::{morph_anatomy, morph_habits};
use crate::synth::{GlottisSource, SynthConfig};
use crate::timbre::TimbreEq;
use crate::tract::{
    DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, TractNoiseInjection, VocalTract,
};

/// Minimum cross-sectional area floor (cm²) for safe log-area interpolation.
pub(crate) const MIN_AREA_CM2: f32 = 1e-4;
/// Canonical neutral male median `F3` (Hz) used as the anatomical vocal-tract length pivot.
pub(crate) const CANONICAL_F3_HZ: f32 = 2520.0;
/// Capacity of the running voiced-`F0` / `F3` history ring buffers in [`StreamingConverter`].
const HISTORY_RING_CAPACITY: usize = 64;

/// 12 calibrated adult-male MRI vowel prototypes and their canonical `(F1, F2, F3)` targets (Hz).
const VOWEL_PROTOTYPES: [(Phoneme, [f32; 3]); 12] = [
    (Phoneme::Ah, [730.0, 1090.0, 2440.0]),
    (Phoneme::Ae, [660.0, 1720.0, 2410.0]),
    (Phoneme::Ee, [270.0, 2290.0, 3010.0]),
    (Phoneme::Ih, [390.0, 1990.0, 2550.0]),
    (Phoneme::Eh, [530.0, 1840.0, 2480.0]),
    (Phoneme::Uh, [640.0, 1190.0, 2390.0]),
    (Phoneme::Oo, [300.0, 870.0, 2240.0]),
    (Phoneme::Uu, [440.0, 1020.0, 2240.0]),
    (Phoneme::Oh, [480.0, 900.0, 2400.0]),
    (Phoneme::Aw, [570.0, 840.0, 2410.0]),
    (Phoneme::Er, [490.0, 1350.0, 1690.0]),
    (Phoneme::Schwa, [500.0, 1500.0, 2500.0]),
];

/// Log-spaced Goertzel spectral probe frequencies (Hz) for unvoiced frication & nasal analysis.
const SPECTRAL_PROBES_HZ: [f32; 14] = [
    250.0, 400.0, 630.0, 950.0, 1400.0, 2000.0, 2600.0, 3300.0, 4100.0, 5000.0, 6000.0, 7000.0,
    8200.0, 9200.0,
];

/// Analyzed acoustic-to-articulatory control frame sampled at ~10 ms intervals.
#[derive(Debug, Clone)]
struct ControlFrame {
    target_f0_hz: f32,
    lung_pressure_pa: f32,
    voicing: f32,
    velum_open: f32,
    frication_gain: f32,
    frication_hz: f32,
    frication_q: f32,
    frication_place: f32,
    areas: [f32; MRI_SEGMENTS],
}

/// Summary of full-band spectral features for a single analysis frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpectralSummary {
    pub(crate) centroid_hz: f32,
    pub(crate) spread_q: f32,
    pub(crate) hf_lf_ratio: f32,
    pub(crate) hf_peak_hz: f32,
    pub(crate) nasal_low_ratio: f32,
    pub(crate) zcr_hz: f32,
}

/// Converts a mono source voice recording into the physical anatomy and vocal habits of
/// `target_profile`, preserving speech timing, energy dynamics, relative intonation contour,
/// MRI-calibrated vowel articulation, and unvoiced consonant frication.
///
/// Returns studio-normalized mono audio at `config.sample_rate` bounded strictly in `[-1.0, 1.0]`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn convert_voice(
    source_samples: &[f32],
    source_sr: u32,
    target_profile: &SpeakerProfile,
    config: SynthConfig,
) -> Vec<f32> {
    if source_samples.is_empty() {
        return Vec::new();
    }

    let src_sr = source_sr.max(8_000);
    let src_sr_f = src_sr as f32;
    let out_sr = config.sample_rate.max(8_000);
    let out_sr_f = out_sr as f32;
    let total_samples =
        (((source_samples.len() as u64) * u64::from(out_sr)) / u64::from(src_sr)).max(1) as usize;

    let frames = analyze_source_frames(source_samples, src_sr_f, target_profile);
    if frames.is_empty() {
        return vec![0.0; total_samples];
    }

    let hop_s = 0.010_f32;
    let dt = 1.0 / out_sr_f;
    let total_dur_s = (total_samples as f32) * dt;

    // Scale waveguide segment counts with both tract length and gas sound speed.
    let gas_c = target_profile
        .anatomy
        .gas_sound_speed_cm_s
        .clamp(8_000.0, 150_000.0);
    let gas_len_scale = 35_000.0 / gas_c;
    let exact_segments = ((target_profile.anatomy.tract_length_cm * gas_len_scale / 17.5)
        * (DEFAULT_TRACT_SEGMENTS as f32))
        .clamp(16.0, 120.0);
    let tract_segments = exact_segments.floor() as usize;
    let tract_frac = exact_segments - (tract_segments as f32);
    let nasal_segments = ((target_profile.anatomy.nasal_length_cm * gas_len_scale / 12.2)
        * (DEFAULT_NASAL_SEGMENTS as f32))
        .round()
        .clamp(12.0, 72.0) as usize;

    let mut rng = Rng::new(config.seed);
    let mut glottis = GlottisSource::new(config.glottis);
    let mut tract = VocalTract::new(tract_segments, nasal_segments);
    tract.set_fractional_delay(tract_frac);
    tract.set_gas_sound_speed(gas_c);
    tract.set_wall_material(target_profile.anatomy.wall_material);
    tract.set_acoustic_env(
        target_profile.anatomy.piriform_length_cm,
        target_profile.anatomy.chest_resonance,
        target_profile.anatomy.room_mix,
    );
    let mut spatial_radiator = SpatialRadiator::new();
    let mut timbre_eq = TimbreEq::from_gains_db(target_profile.anatomy.timbre_eq_db, out_sr_f);

    let mut target_areas_seg = vec![2.0_f32; tract_segments];
    resample_areas_with_anatomy(
        &frames[0].areas,
        &target_profile.anatomy,
        0.0,
        &mut target_areas_seg,
    );
    tract.areas_mut().copy_from_slice(&target_areas_seg);
    let mut area_springs = AreaSpringBank::new(tract_segments);
    area_springs.reset(&target_areas_seg);

    let effort_scale = 0.78 + 0.44 * target_profile.habits.vocal_effort.clamp(0.0, 1.0);
    let f0_alpha = 1.0 - (-dt / 0.018).exp();
    let env_alpha = 1.0 - (-dt / 0.006).exp();
    let velum_alpha = 1.0 - (-dt / 0.015).exp();

    let mut smooth_f0 = frames[0].target_f0_hz;
    let mut smooth_pressure = frames[0].lung_pressure_pa;
    let mut smooth_voicing = frames[0].voicing;
    let mut smooth_velum = frames[0].velum_open;
    let mut last_supraglottal_bwd = 0.0_f32;
    let mut blended_mri = [2.0_f32; MRI_SEGMENTS];

    let mut output = Vec::with_capacity(total_samples);
    let max_frame_idx = frames.len().saturating_sub(1);
    let spatial_cfg = SpatialConfig {
        oral_micro_transients: false,
        ..SpatialConfig::default()
    };

    for sample_idx in 0..total_samples {
        let t_s = (sample_idx as f32) * dt;
        let frame_pos = (t_s / hop_s).max(0.0);
        let idx0 = (frame_pos.floor() as usize).min(max_frame_idx);
        let idx1 = (idx0 + 1).min(max_frame_idx);
        let frac = (frame_pos - (idx0 as f32)).clamp(0.0, 1.0);

        let f_a = &frames[idx0];
        let f_b = &frames[idx1];

        let raw_f0 = (f_a.target_f0_hz.max(40.0).ln() * (1.0 - frac)
            + f_b.target_f0_hz.max(40.0).ln() * frac)
            .exp();
        let raw_pressure = (f_a.lung_pressure_pa
            + (f_b.lung_pressure_pa - f_a.lung_pressure_pa) * frac)
            * effort_scale;
        let raw_voicing = (f_a.voicing + (f_b.voicing - f_a.voicing) * frac).clamp(0.0, 1.0);
        let raw_velum = (f_a.velum_open + (f_b.velum_open - f_a.velum_open) * frac).clamp(0.0, 0.5);

        smooth_f0 += (raw_f0 - smooth_f0) * f0_alpha;
        smooth_pressure += (raw_pressure - smooth_pressure) * env_alpha;
        smooth_voicing += (raw_voicing - smooth_voicing) * env_alpha;
        smooth_velum += (raw_velum - smooth_velum) * velum_alpha;

        lerp_log_areas(&f_a.areas, &f_b.areas, frac, &mut blended_mri);
        resample_areas_with_anatomy(
            &blended_mri,
            &target_profile.anatomy,
            0.0,
            &mut target_areas_seg,
        );
        let stiffness = if raw_voicing < 0.35 {
            target_profile.habits.articulator_stiffness_hz * 1.45
        } else {
            target_profile.habits.articulator_stiffness_hz
        };
        area_springs.step_toward_gestural(&target_areas_seg, stiffness, dt, tract.areas_mut());

        let phrase_end_factor = ((t_s / total_dur_s.max(1e-4)) - 0.80).clamp(0.0, 0.20) * 5.0;

        let glottal = glottis.step(
            GlottalControl {
                target_f0_hz: smooth_f0,
                lung_pressure_pa: smooth_pressure.clamp(0.0, 2200.0),
                voicing: smooth_voicing,
                phrase_end_factor,
                supraglottal_pressure_pa: (last_supraglottal_bwd * 380.0).clamp(-450.0, 450.0),
            },
            &target_profile.anatomy,
            &target_profile.habits,
            &mut rng,
            dt,
        );

        let fric_gain = f_a.frication_gain + (f_b.frication_gain - f_a.frication_gain) * frac;
        let fric_hz = f_a.frication_hz + (f_b.frication_hz - f_a.frication_hz) * frac;
        let fric_q = f_a.frication_q + (f_b.frication_q - f_a.frication_q) * frac;
        let fric_place = f_a.frication_place + (f_b.frication_place - f_a.frication_place) * frac;

        let noise = (fric_gain > 0.02).then_some(TractNoiseInjection {
            center_hz: fric_hz.clamp(800.0, 9000.0),
            q: fric_q.clamp(1.0, 6.0),
            gain: (fric_gain * 0.65).clamp(0.0, 1.25),
            segment_norm: fric_place.clamp(0.40, 0.98),
            in_tract_mix: if fric_hz > 4500.0 { 0.40 } else { 0.65 },
        });

        tract.set_glottal_area_cm2((glottal.volume_velocity_cm3_s / 1800.0).clamp(0.0, 0.45));
        let rad = tract.step_audio_coupled(
            glottal.excitation,
            glottal.volume_velocity_cm3_s,
            smooth_velum,
            target_profile.anatomy.wall_damping,
            noise,
            out_sr_f,
            &mut rng,
        );
        last_supraglottal_bwd = rad.supraglottal_bwd;

        let spatial_sample = spatial_radiator.process(rad, spatial_cfg, out_sr_f);
        output.push(timbre_eq.process_sample(spatial_sample));
    }

    normalize_studio_loudness(&mut output);
    output
}

/// Real-time stateful chunked voice converter for low-latency microphone speech-to-speech.
///
/// Tracks a rolling peak RMS envelope, running source median `F0` and `F3` tract-length scale,
/// voicing, unvoiced frication cues, and `QCP-WLP` formants over a ~40 ms internal ring buffer,
/// smoothly driving [`AreaSpringBank`], [`VocalTract::step_audio_coupled`], [`SpatialRadiator`],
/// and [`TimbreEq`] into the target [`SpeakerProfile`] (which can also be updated live via
/// [`Self::set_target_profile`]).
#[derive(Debug, Clone)]
pub struct StreamingConverter {
    sample_rate_f: f32,
    dt: f32,
    control_stride: usize,
    analysis_hop: usize,
    profile: SpeakerProfile,
    target_profile: SpeakerProfile,
    glottis: GlottisSource,
    tract: VocalTract,
    spatial_radiator: SpatialRadiator,
    timbre_eq: TimbreEq,
    area_springs: AreaSpringBank,
    rng: Rng,
    target_mri_areas: [f32; MRI_SEGMENTS],
    target_seg_areas: Vec<f32>,
    current_f0_hz: f32,
    target_f0_hz: f32,
    current_pressure_pa: f32,
    target_pressure_pa: f32,
    current_voicing: f32,
    target_voicing: f32,
    current_velum: f32,
    target_velum: f32,
    current_noise: Option<TractNoiseInjection>,
    last_supraglottal_bwd: f32,
    history: Vec<f32>,
    history_pos: usize,
    history_filled: usize,
    analysis_buf: Vec<f32>,
    samples_since_analysis: usize,
    rolling_peak_rms: f32,
    f0_history: Vec<f32>,
    f0_history_pos: usize,
    f3_history: Vec<f32>,
    f3_history_pos: usize,
    scratch: Vec<f32>,
    sample_counter: u64,
}

impl StreamingConverter {
    /// Creates a new real-time [`StreamingConverter`] targeting `target_profile` at `config`.
    #[must_use]
    pub fn new(target_profile: SpeakerProfile, config: SynthConfig) -> Self {
        let sample_rate = config.sample_rate.max(8_000);
        let sample_rate_f = sample_rate as f32;
        let dt = 1.0 / sample_rate_f;
        let control_stride = (sample_rate / 1000).max(1) as usize;
        let history_len = ((sample_rate_f * 0.040).round() as usize).clamp(320, 4096);
        let analysis_hop = ((sample_rate_f * 0.010).round() as usize).max(64);

        let gas_c = target_profile
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0);
        let gas_len_scale = 35_000.0 / gas_c;
        let exact_segments = ((target_profile.anatomy.tract_length_cm * gas_len_scale / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .clamp(16.0, 120.0);
        let tract_segments = exact_segments.floor() as usize;
        let tract_frac = exact_segments - (tract_segments as f32);
        let nasal_segments = ((target_profile.anatomy.nasal_length_cm * gas_len_scale / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(12.0, 72.0) as usize;

        let neutral_mri = *mri_area_table(Phoneme::Schwa);
        let mut target_seg_areas = vec![2.0_f32; tract_segments];
        resample_areas_with_anatomy(
            &neutral_mri,
            &target_profile.anatomy,
            0.0,
            &mut target_seg_areas,
        );

        let mut tract = VocalTract::new(tract_segments, nasal_segments);
        tract.set_fractional_delay(tract_frac);
        tract.set_gas_sound_speed(gas_c);
        tract.set_wall_material(target_profile.anatomy.wall_material);
        tract.set_acoustic_env(
            target_profile.anatomy.piriform_length_cm,
            target_profile.anatomy.chest_resonance,
            target_profile.anatomy.room_mix,
        );
        tract.areas_mut().copy_from_slice(&target_seg_areas);

        let mut area_springs = AreaSpringBank::new(tract_segments);
        area_springs.reset(&target_seg_areas);

        let timbre_eq = TimbreEq::from_gains_db(target_profile.anatomy.timbre_eq_db, sample_rate_f);
        let base_f0 = target_profile.habits.base_f0_hz.clamp(60.0, 400.0);

        Self {
            sample_rate_f,
            dt,
            control_stride,
            analysis_hop,
            profile: target_profile.clone(),
            target_profile,
            glottis: GlottisSource::new(config.glottis),
            tract,
            spatial_radiator: SpatialRadiator::new(),
            timbre_eq,
            area_springs,
            rng: Rng::new(config.seed),
            target_mri_areas: neutral_mri,
            target_seg_areas,
            current_f0_hz: base_f0,
            target_f0_hz: base_f0,
            current_pressure_pa: 0.0,
            target_pressure_pa: 0.0,
            current_voicing: 0.0,
            target_voicing: 0.0,
            current_velum: 0.0,
            target_velum: 0.0,
            current_noise: None,
            last_supraglottal_bwd: 0.0,
            history: vec![0.0; history_len],
            history_pos: 0,
            history_filled: 0,
            analysis_buf: vec![0.0; history_len],
            samples_since_analysis: 0,
            rolling_peak_rms: 1e-3,
            f0_history: Vec::with_capacity(HISTORY_RING_CAPACITY),
            f0_history_pos: 0,
            f3_history: Vec::with_capacity(HISTORY_RING_CAPACITY),
            f3_history_pos: 0,
            scratch: Vec::with_capacity(HISTORY_RING_CAPACITY),
            sample_counter: 0,
        }
    }

    /// Updates the target [`SpeakerProfile`], smoothly morphing anatomy and habits during
    /// subsequent [`Self::process_chunk`] calls without resetting waveguide state.
    pub fn set_target_profile(&mut self, profile: SpeakerProfile) {
        self.timbre_eq = TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, self.sample_rate_f);
        self.target_profile = profile;
    }

    /// Processes `input.len().min(output.len())` mono audio samples in real time, writing
    /// converted mono audio bounded in `[-1.0, 1.0]` into `output`.
    pub fn process_chunk(&mut self, input: &[f32], output: &mut [f32]) {
        let count = input.len().min(output.len());
        if count == 0 {
            return;
        }

        let control_dt = self.dt * (self.control_stride as f32);
        let profile_alpha = 1.0 - (-control_dt / 0.040).exp();
        let f0_alpha = 1.0 - (-control_dt / 0.015).exp();
        let env_alpha = 1.0 - (-control_dt / 0.008).exp();
        let stride_u64 = self.control_stride as u64;
        let history_len = self.history.len();
        let spatial_cfg = SpatialConfig {
            oral_micro_transients: false,
            ..SpatialConfig::default()
        };

        for (&sample, slot) in input[..count].iter().zip(output[..count].iter_mut()) {
            let clean = if sample.is_finite() { sample } else { 0.0 };
            self.history[self.history_pos] = clean;
            self.history_pos = (self.history_pos + 1) % history_len;
            if self.history_filled < history_len {
                self.history_filled += 1;
            }
            self.samples_since_analysis += 1;

            if self.history_filled >= history_len
                && self.samples_since_analysis >= self.analysis_hop
            {
                self.samples_since_analysis = 0;
                self.analyze_history();
            }

            if self.sample_counter.is_multiple_of(stride_u64) {
                self.step_control_rate(control_dt, profile_alpha, f0_alpha, env_alpha);
            }

            let glottal = self.glottis.step(
                GlottalControl {
                    target_f0_hz: self.current_f0_hz,
                    lung_pressure_pa: self.current_pressure_pa,
                    voicing: self.current_voicing,
                    phrase_end_factor: 0.0,
                    supraglottal_pressure_pa: (self.last_supraglottal_bwd * 380.0)
                        .clamp(-450.0, 450.0),
                },
                &self.profile.anatomy,
                &self.profile.habits,
                &mut self.rng,
                self.dt,
            );

            self.tract
                .set_wall_material(self.profile.anatomy.wall_material);
            self.tract
                .set_glottal_area_cm2((glottal.volume_velocity_cm3_s / 1800.0).clamp(0.0, 0.45));
            let rad = self.tract.step_audio_coupled(
                glottal.excitation,
                glottal.volume_velocity_cm3_s,
                self.current_velum,
                self.profile.anatomy.wall_damping,
                self.current_noise,
                self.sample_rate_f,
                &mut self.rng,
            );
            self.last_supraglottal_bwd = rad.supraglottal_bwd;

            let spatial_sample =
                self.spatial_radiator
                    .process(rad, spatial_cfg, self.sample_rate_f);
            let eq_sample = self.timbre_eq.process_sample(spatial_sample);

            *slot = if eq_sample.is_finite() {
                (eq_sample * 2.2).tanh() * 0.90
            } else {
                0.0
            };
            self.sample_counter = self.sample_counter.wrapping_add(1);
        }
    }

    /// Advances smooth profile morphing, envelopes, and vocal-tract area springs at control rate.
    fn step_control_rate(
        &mut self,
        control_dt: f32,
        profile_alpha: f32,
        f0_alpha: f32,
        env_alpha: f32,
    ) {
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
        self.tract
            .set_gas_sound_speed(self.profile.anatomy.gas_sound_speed_cm_s);
        self.tract.set_acoustic_env(
            self.profile.anatomy.piriform_length_cm,
            self.profile.anatomy.chest_resonance,
            self.profile.anatomy.room_mix,
        );

        self.current_f0_hz += (self.target_f0_hz - self.current_f0_hz) * f0_alpha;
        self.current_pressure_pa +=
            (self.target_pressure_pa - self.current_pressure_pa) * env_alpha;
        self.current_voicing += (self.target_voicing - self.current_voicing) * env_alpha;
        self.current_velum += (self.target_velum - self.current_velum) * env_alpha;

        resample_areas_with_anatomy(
            &self.target_mri_areas,
            &self.profile.anatomy,
            0.0,
            &mut self.target_seg_areas,
        );
        self.area_springs.step_toward_gestural(
            &self.target_seg_areas,
            self.profile.habits.articulator_stiffness_hz,
            control_dt,
            self.tract.areas_mut(),
        );
    }

    /// Runs YIN pitch tracking, spectral frication analysis, and Bark-MRI formant inversion on
    /// the ~40 ms ring buffer.
    fn analyze_history(&mut self) {
        let len = self.history.len();
        let split = len - self.history_pos;
        self.analysis_buf[..split].copy_from_slice(&self.history[self.history_pos..]);
        self.analysis_buf[split..].copy_from_slice(&self.history[..self.history_pos]);

        let rms = compute_rms(&self.analysis_buf);
        let hop_s = (self.analysis_hop as f32) * self.dt;
        let peak_decay = (-hop_s / 2.0).exp();
        self.rolling_peak_rms = rms.max(self.rolling_peak_rms * peak_decay).max(1e-3);

        let active_threshold = (self.rolling_peak_rms * 0.05).max(5e-4);
        let norm_rms = (rms / self.rolling_peak_rms).clamp(0.0, 1.0);
        let target_base_f0 = self.profile.habits.base_f0_hz.clamp(55.0, 420.0);

        if rms < active_threshold || norm_rms < 0.05 {
            self.target_pressure_pa = 0.0;
            self.target_voicing = 0.0;
            self.target_velum = 0.0;
            self.current_noise = None;
            self.target_f0_hz = self.target_f0_hz * 0.88 + target_base_f0 * 0.12;
            return;
        }

        let spec = analyze_frame_spectrum(&self.analysis_buf, self.sample_rate_f);
        let is_clear_sibilant = spec.hf_lf_ratio > 2.2 && spec.zcr_hz > 2200.0;

        let (lpc_audio, lpc_sr) =
            downsample_linear(&self.analysis_buf, self.sample_rate_f, LPC_TARGET_SR);

        let (raw_f0, raw_voicing) = if is_clear_sibilant {
            (None, 0.0)
        } else if let Some((f0, aperiodicity)) = estimate_pitch_yin(&lpc_audio, lpc_sr, 55.0, 440.0)
        {
            push_ring(&mut self.f0_history, &mut self.f0_history_pos, f0);
            (Some(f0), (1.0 - aperiodicity * 1.45).clamp(0.20, 1.0))
        } else {
            (None, 0.0)
        };

        self.scratch.clear();
        self.scratch.extend_from_slice(&self.f0_history);
        let source_median_f0 = median(&mut self.scratch).unwrap_or(target_base_f0);

        self.target_f0_hz = if let Some(src_f0) = raw_f0 {
            let rel_st = (12.0 * (src_f0 / source_median_f0.max(40.0)).log2()).clamp(-12.0, 12.0);
            let transposed = (target_base_f0 * 2.0_f32.powf(rel_st / 12.0)).clamp(48.0, 560.0);
            self.target_f0_hz * 0.25 + transposed * 0.75
        } else {
            self.target_f0_hz * 0.85 + target_base_f0 * 0.15
        };

        self.target_voicing = raw_voicing;
        self.target_pressure_pa = if raw_voicing >= 0.25 {
            (520.0 + norm_rms.powf(0.58) * 760.0).clamp(0.0, 1800.0)
        } else {
            (420.0 + norm_rms.powf(0.60) * 540.0).clamp(0.0, 1400.0)
        };

        let (fric_gain, fric_hz, fric_q, fric_place) =
            classify_frication(spec, raw_voicing, norm_rms);
        self.current_noise = (fric_gain > 0.02).then_some(TractNoiseInjection {
            center_hz: fric_hz.clamp(800.0, 9000.0),
            q: fric_q.clamp(1.0, 6.0),
            gain: (fric_gain * 0.65).clamp(0.0, 1.25),
            segment_norm: fric_place.clamp(0.40, 0.98),
            in_tract_mix: if fric_hz > 4500.0 { 0.40 } else { 0.65 },
        });

        let mut next_mri = self.target_mri_areas;
        if let Some(src_f0) = raw_f0 {
            let lpc_order = if src_f0 > 190.0 { 12 } else { 14 };
            let min_f1 = (src_f0 * 1.15).clamp(210.0, 320.0);
            if let Some([f1, f2, f3]) =
                estimate_formants_qcp(&lpc_audio, lpc_sr, Some(src_f0), lpc_order, min_f1)
            {
                push_ring(&mut self.f3_history, &mut self.f3_history_pos, f3);
                self.scratch.clear();
                self.scratch.extend_from_slice(&self.f3_history);
                let med_f3 = median(&mut self.scratch).unwrap_or(CANONICAL_F3_HZ);
                let vtln = (CANONICAL_F3_HZ / med_f3.clamp(1750.0, 3600.0)).clamp(0.72, 1.32);
                let inv = invert_formants_to_mri_areas([f1 * vtln, f2 * vtln, f3 * vtln]);
                lerp_log_areas(&self.target_mri_areas, &inv, 0.72, &mut next_mri);
                self.target_velum = estimate_nasal_velum(f1 * vtln, spec.nasal_low_ratio);
            }
        } else if fric_gain > 0.05 {
            let fric_areas = fricative_mri_template(fric_hz, fric_place);
            lerp_log_areas(&self.target_mri_areas, fric_areas, 0.68, &mut next_mri);
            self.target_velum = 0.0;
        } else {
            lerp_log_areas(
                &self.target_mri_areas,
                mri_area_table(Phoneme::Schwa),
                0.20,
                &mut next_mri,
            );
            self.target_velum = 0.0;
        }
        self.target_mri_areas = next_mri;
    }
}

/// Pushes a scalar value into a fixed-capacity ring buffer.
fn push_ring(buf: &mut Vec<f32>, pos: &mut usize, val: f32) {
    if buf.len() < HISTORY_RING_CAPACITY {
        buf.push(val);
    } else {
        buf[*pos] = val;
        *pos = (*pos + 1) % HISTORY_RING_CAPACITY;
    }
}

/// Analyzes source audio in 10 ms hops into transposed `F0`, MRI 44-segment area trajectories,
/// nasalization, and unvoiced/mixed frication dipole control frames.
#[allow(clippy::too_many_lines)]
fn analyze_source_frames(
    source_samples: &[f32],
    src_sr: f32,
    target_profile: &SpeakerProfile,
) -> Vec<ControlFrame> {
    let hop_s = 0.010_f32;
    let win_len = ((src_sr * 0.025).round() as usize).clamp(160, 2048);
    let hop_len = ((src_sr * hop_s).round() as usize).max(64);

    let mut frame_starts = Vec::new();
    if source_samples.len() <= win_len {
        frame_starts.push(0_usize);
    } else {
        let mut pos = 0_usize;
        while pos + win_len <= source_samples.len() {
            frame_starts.push(pos);
            pos += hop_len;
        }
    }
    let num_frames = frame_starts.len();
    if num_frames == 0 {
        return Vec::new();
    }

    // Downsample copy to ~11.025 kHz for YIN pitch tracking and QCP-WLP LPC formants.
    let (lpc_audio, lpc_sr) = downsample_linear(source_samples, src_sr, LPC_TARGET_SR);
    let lpc_frame_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let lpc_hop_len = ((lpc_sr * hop_s).round() as usize).max(32);

    // Downsample copy to <= 22.05 kHz for fast full-band spectral probes (Nyquist >= 11 kHz).
    let (spec_audio, spec_sr) = if src_sr > 24_000.0 {
        downsample_linear(source_samples, src_sr, 22_050.0)
    } else {
        (source_samples.to_vec(), src_sr)
    };
    let spec_win_len = ((spec_sr * 0.025).round() as usize).clamp(128, 1024);
    let spec_hop_len = ((spec_sr * hop_s).round() as usize).max(32);

    // Pass 1: RMS envelope and noise floor estimation.
    let mut frame_rms = Vec::with_capacity(num_frames);
    for &start in &frame_starts {
        let end = (start + win_len).min(source_samples.len());
        frame_rms.push(compute_rms(&source_samples[start..end]));
    }
    let max_rms = frame_rms.iter().copied().fold(0.0_f32, f32::max).max(1e-6);
    let mut sorted_rms = frame_rms.clone();
    sorted_rms.sort_by(f32::total_cmp);
    let noise_floor = sorted_rms[sorted_rms.len() / 10];
    let vad_gate = (max_rms * 0.025)
        .max((noise_floor * 1.2).min(max_rms * 0.045))
        .max(1e-4);

    // Pass 2: Pitch, voicing, full-band spectral cues, and raw QCP-WLP formants.
    let mut raw_f0: Vec<Option<f32>> = vec![None; num_frames];
    let mut raw_voicing = vec![0.0_f32; num_frames];
    let mut raw_formants: Vec<Option<[f32; 3]>> = vec![None; num_frames];
    let mut spectra: Vec<SpectralSummary> = Vec::with_capacity(num_frames);
    let mut voiced_f0s = Vec::new();
    let mut voiced_f3s = Vec::new();

    for idx in 0..num_frames {
        let rms = frame_rms[idx];
        let spec_start = (idx * spec_hop_len).min(spec_audio.len().saturating_sub(1));
        let spec_end = (spec_start + spec_win_len).min(spec_audio.len());
        let spec = if rms >= vad_gate && spec_end > spec_start + 8 {
            analyze_frame_spectrum(&spec_audio[spec_start..spec_end], spec_sr)
        } else {
            SpectralSummary {
                centroid_hz: 1500.0,
                spread_q: 2.0,
                hf_lf_ratio: 0.0,
                hf_peak_hz: 3500.0,
                nasal_low_ratio: 0.0,
                zcr_hz: 0.0,
            }
        };
        spectra.push(spec);

        if !rms.is_finite() || rms < vad_gate {
            continue;
        }

        // Reject periodic false alarms on strong unvoiced sibilants (/s, sh/).
        let is_clear_sibilant = spec.hf_lf_ratio > 2.2 && spec.zcr_hz > 2200.0;
        let lpc_start = idx * lpc_hop_len;
        if !is_clear_sibilant && lpc_start + lpc_frame_len <= lpc_audio.len() {
            let lpc_frame = &lpc_audio[lpc_start..lpc_start + lpc_frame_len];
            if let Some((f0, aperiodicity)) = estimate_pitch_yin(lpc_frame, lpc_sr, 55.0, 460.0) {
                let voic = (1.0 - aperiodicity * 1.45).clamp(0.25, 1.0);
                raw_f0[idx] = Some(f0);
                raw_voicing[idx] = voic;
                if voic >= 0.40 {
                    voiced_f0s.push(f0);
                }
                let lpc_order = if f0 > 190.0 { 12 } else { 14 };
                let min_f1 = (f0 * 1.15).clamp(210.0, 320.0);
                if let Some(formants) =
                    estimate_formants_qcp(lpc_frame, lpc_sr, Some(f0), lpc_order, min_f1)
                {
                    raw_formants[idx] = Some(formants);
                    if voic >= 0.45 {
                        voiced_f3s.push(formants[2]);
                    }
                }
            } else if spec.hf_lf_ratio < 0.55 && spec.centroid_hz < 1950.0 && spec.zcr_hz < 1750.0 {
                // Strongly gravelly / diplophonic voiced frame: keep voiced & recover formants.
                raw_voicing[idx] = 0.68;
                if let Some(formants) = estimate_formants_qcp(lpc_frame, lpc_sr, None, 14, 210.0) {
                    raw_formants[idx] = Some(formants);
                    voiced_f3s.push(formants[2]);
                }
            }
        }
    }

    // 3-tap median de-glitch on voiced F0 and (F1, F2, F3) tracks.
    let smooth_f0_track = median_filter_option_f32(&raw_f0);
    let smooth_formants = median_filter_formants(&raw_formants);

    let source_median_f0 = median(&mut voiced_f0s).unwrap_or(target_profile.habits.base_f0_hz);
    let target_base_f0 = target_profile.habits.base_f0_hz.clamp(48.0, 440.0);
    let source_median_f3 = median(&mut voiced_f3s).unwrap_or(CANONICAL_F3_HZ);
    let vtln_scale = (CANONICAL_F3_HZ / source_median_f3.clamp(1750.0, 3600.0)).clamp(0.72, 1.32);

    // Pass 3: Construct control frames with Bark-MRI 44-segment area inversion & frication.
    let schwa_mri = *mri_area_table(Phoneme::Schwa);
    let mut frames = Vec::with_capacity(num_frames);
    let mut prev_f0 = target_base_f0;
    let mut prev_areas = schwa_mri;

    for idx in 0..num_frames {
        let rms = frame_rms[idx];
        let spec = spectra[idx];

        let target_f0 = if let Some(src_f0) = smooth_f0_track[idx] {
            let rel_st = (12.0 * (src_f0 / source_median_f0.max(40.0)).log2()).clamp(-14.0, 14.0);
            let transposed = (target_base_f0 * 2.0_f32.powf(rel_st / 12.0)).clamp(45.0, 580.0);
            prev_f0 * 0.20 + transposed * 0.80
        } else {
            prev_f0 * 0.88 + target_base_f0 * 0.12
        };
        prev_f0 = target_f0;

        let voicing = raw_voicing[idx];
        let (lung_pressure_pa, fric_gain, fric_hz, fric_q, fric_place, velum_open, areas) =
            if !rms.is_finite() || rms < vad_gate {
                let mut relaxed = [2.0_f32; MRI_SEGMENTS];
                lerp_log_areas(&prev_areas, &schwa_mri, 0.18, &mut relaxed);
                (0.0, 0.0, 3500.0, 2.0, 0.84, 0.0, relaxed)
            } else {
                let norm = ((rms - vad_gate) / (max_rms - vad_gate).max(1e-5)).clamp(0.0, 1.0);
                let pressure = if voicing >= 0.25 {
                    (520.0 + norm.powf(0.58) * 780.0).clamp(0.0, 2200.0)
                } else {
                    (420.0 + norm.powf(0.60) * 560.0).clamp(0.0, 1600.0)
                };
                let (fg, fhz, fq, fpl) = classify_frication(spec, voicing, norm);

                let (velum, frame_areas) = if let Some([f1, f2, f3]) = smooth_formants[idx] {
                    let norm_f = [f1 * vtln_scale, f2 * vtln_scale, f3 * vtln_scale];
                    let inv = invert_formants_to_mri_areas(norm_f);
                    let vel = estimate_nasal_velum(norm_f[0], spec.nasal_low_ratio);
                    (vel, inv)
                } else if voicing < 0.25 && fg > 0.05 {
                    (*fricative_mri_template(fhz, fpl), 0.0).swap_pair()
                } else {
                    let mut held = [2.0_f32; MRI_SEGMENTS];
                    lerp_log_areas(&prev_areas, &schwa_mri, 0.12, &mut held);
                    (0.0, held)
                };
                (pressure, fg, fhz, fq, fpl, velum, frame_areas)
            };

        prev_areas = areas;
        frames.push(ControlFrame {
            target_f0_hz: target_f0,
            lung_pressure_pa,
            voicing,
            velum_open,
            frication_gain: fric_gain,
            frication_hz: fric_hz,
            frication_q: fric_q,
            frication_place: fric_place,
            areas,
        });
    }

    // Pass 4: Zero-phase 3-tap `[0.22, 0.56, 0.22]` log-area temporal smoothing across matching
    // voicing spans to eliminate residual formant warble while keeping stop/fricative edges crisp.
    smooth_frame_areas_log(&mut frames);
    frames
}

/// Small internal tuple-order helper so match arms stay concise.
trait SwapPair<A, B> {
    fn swap_pair(self) -> (B, A);
}

impl<A, B> SwapPair<A, B> for (A, B) {
    fn swap_pair(self) -> (B, A) {
        (self.1, self.0)
    }
}

/// Converts frequency in Hz to Zwicker (1961) Bark critical-band units.
#[inline]
fn hz_to_bark(hz: f32) -> f32 {
    let f = if hz.is_finite() { hz.max(0.0) } else { 0.0 };
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0).powi(2)).atan()
}

/// Maps normalized adult-male-scale `[F1, F2, F3]` (Hz) to a 44-segment MRI vocal-tract area
/// profile via smooth Bark-space inverse-distance weighting over the 12 calibrated MRI vowels in
/// log-area space.
pub(crate) fn invert_formants_to_mri_areas(formants_hz: [f32; 3]) -> [f32; MRI_SEGMENTS] {
    let b1 = hz_to_bark(formants_hz[0].clamp(200.0, 1200.0));
    let b2 = hz_to_bark(formants_hz[1].clamp(600.0, 3100.0));
    let b3 = hz_to_bark(formants_hz[2].clamp(1400.0, 4200.0));

    let mut log_accum = [0.0_f32; MRI_SEGMENTS];
    let mut weight_sum = 0.0_f32;

    for &(phoneme, [pf1, pf2, pf3]) in &VOWEL_PROTOTYPES {
        let db1 = b1 - hz_to_bark(pf1);
        let db2 = b2 - hz_to_bark(pf2);
        let db3 = b3 - hz_to_bark(pf3);
        let dist_sq = 1.25 * db1 * db1 + 1.35 * db2 * db2 + 0.55 * db3 * db3;
        let denom = dist_sq + 0.22;
        let weight = 1.0 / (denom * denom);
        weight_sum += weight;

        let table = mri_area_table(phoneme);
        for (acc, &area) in log_accum.iter_mut().zip(table.iter()) {
            *acc += weight * area.max(MIN_AREA_CM2).ln();
        }
    }

    if weight_sum <= 1e-9 {
        return *mri_area_table(Phoneme::Schwa);
    }

    let inv_w = 1.0 / weight_sum;
    let mut out = [2.0_f32; MRI_SEGMENTS];
    for (dst, &log_v) in out.iter_mut().zip(log_accum.iter()) {
        *dst = (log_v * inv_w).exp().clamp(MIN_VOWEL_AREA_CM2, 12.0);
    }
    out
}

/// Selects a canonical 44-segment MRI consonant area template matching detected frication cues.
pub(crate) const fn fricative_mri_template(
    frication_hz: f32,
    frication_place: f32,
) -> &'static [f32; MRI_SEGMENTS] {
    if frication_place >= 0.90 {
        mri_area_table(Phoneme::F)
    } else if frication_hz >= 4400.0 {
        mri_area_table(Phoneme::S)
    } else if frication_hz >= 2300.0 {
        mri_area_table(Phoneme::Sh)
    } else {
        mri_area_table(Phoneme::H)
    }
}

/// Evaluates single-frequency Goertzel power on a pre-windowed frame.
#[inline]
fn goertzel_probe_power(windowed: &[f64], coeff: f64) -> f64 {
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    for &x in windowed {
        let s0 = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0)
}

/// Computes zero-crossing rate in Hz on a DC-removed frame.
fn compute_zcr_hz(frame: &[f32], mean: f64, sr_hz: f32) -> f32 {
    let mut crossings = 0_usize;
    let mut prev = f64::from(frame[0]) - mean;
    for &s in &frame[1..] {
        let cur = f64::from(s) - mean;
        if (cur >= 0.0 && prev < 0.0) || (cur < 0.0 && prev >= 0.0) {
            crossings += 1;
        }
        prev = cur;
    }
    (crossings as f32) * sr_hz / (2.0 * ((frame.len() - 1).max(1) as f32))
}

/// Computes full-band spectral centroid, spread `Q`, high-to-low energy ratio, dominant HF peak,
/// low-frequency nasal ratio, and zero-crossing frequency on a windowed audio frame.
pub(crate) fn analyze_frame_spectrum(frame: &[f32], sr_hz: f32) -> SpectralSummary {
    let neutral = SpectralSummary {
        centroid_hz: 1500.0,
        spread_q: 2.0,
        hf_lf_ratio: 0.0,
        hf_peak_hz: 3500.0,
        nasal_low_ratio: 0.0,
        zcr_hz: 0.0,
    };
    let n = frame.len();
    if n < 16 || sr_hz <= 0.0 {
        return neutral;
    }

    let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / (n as f64);
    let zcr_hz = compute_zcr_hz(frame, mean, sr_hz);
    let denom = ((n - 1).max(1)) as f64;
    let tau_f64 = std::f64::consts::TAU;
    let windowed: Vec<f64> = frame
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let hann = f64::midpoint(1.0, -(tau_f64 * (i as f64) / denom).cos());
            (f64::from(s) - mean) * hann
        })
        .collect();

    let sr_f64 = f64::from(sr_hz);
    let mut powers = [0.0_f64; 14];
    let mut total_power = 0.0_f64;
    let mut lf_power = 0.0_f64;
    let mut hf_power = 0.0_f64;
    let mut nasal_low_power = 0.0_f64;
    let mut oral_mid_power = 0.0_f64;
    let mut hf_peak_hz = 4000.0_f32;
    let mut hf_peak_p = 0.0_f64;

    for (idx, &freq) in SPECTRAL_PROBES_HZ.iter().enumerate() {
        let f64_hz = f64::from(freq);
        if f64_hz >= 0.46 * sr_f64 {
            continue;
        }
        let coeff = 2.0 * (tau_f64 * f64_hz / sr_f64).cos();
        let p = goertzel_probe_power(&windowed, coeff);
        powers[idx] = p;
        total_power += p;
        if freq <= 1450.0 {
            lf_power += p;
        }
        if freq >= 2100.0 {
            hf_power += p;
        }
        if freq <= 420.0 {
            nasal_low_power += p;
        } else if (600.0..=2100.0).contains(&freq) {
            oral_mid_power += p;
        }
        if freq >= 1400.0 && p > hf_peak_p {
            hf_peak_p = p;
            hf_peak_hz = freq;
        }
    }

    if total_power <= 1e-18 {
        return SpectralSummary { zcr_hz, ..neutral };
    }

    let cent_num: f64 = powers
        .iter()
        .zip(SPECTRAL_PROBES_HZ.iter())
        .map(|(&p, &freq)| p * f64::from(freq))
        .sum();
    let centroid = cent_num / total_power;
    let var_num: f64 = powers
        .iter()
        .zip(SPECTRAL_PROBES_HZ.iter())
        .map(|(&p, &freq)| {
            let diff = f64::from(freq) - centroid;
            p * diff * diff
        })
        .sum();
    let spread = (var_num / total_power).sqrt().max(250.0);

    SpectralSummary {
        centroid_hz: (centroid as f32).clamp(250.0, 9200.0),
        spread_q: (centroid / (2.0 * spread)).clamp(1.1, 5.5) as f32,
        hf_lf_ratio: (hf_power / lf_power.max(1e-18)).min(50.0) as f32,
        hf_peak_hz,
        nasal_low_ratio: (nasal_low_power / oral_mid_power.max(1e-18)).min(20.0) as f32,
        zcr_hz,
    }
}

/// Maps spectral features, voicing confidence, and normalized frame RMS into
/// `(frication_gain, frication_hz, frication_q, frication_place)`.
pub(crate) fn classify_frication(
    spec: SpectralSummary,
    voicing: f32,
    norm_rms: f32,
) -> (f32, f32, f32, f32) {
    if voicing < 0.25 {
        let base_level = (norm_rms.powf(0.55) * 0.95).clamp(0.08, 1.35);
        if spec.centroid_hz >= 4600.0 || spec.hf_peak_hz >= 5200.0 {
            // Alveolar sibilant /s/ or sharp /t/ release.
            (
                base_level.clamp(0.15, 1.25),
                spec.hf_peak_hz.clamp(4500.0, 8400.0),
                spec.spread_q.clamp(2.2, 5.0),
                0.84,
            )
        } else if spec.centroid_hz >= 2300.0 && spec.spread_q >= 1.6 {
            // Postalveolar /sh/ or alveolar/velar burst.
            (
                (base_level * 0.90).clamp(0.12, 1.15),
                spec.centroid_hz.clamp(2200.0, 4800.0),
                spec.spread_q.clamp(1.8, 4.2),
                0.78,
            )
        } else if spec.hf_lf_ratio >= 0.75 {
            // Broad labiodental / dental fricative /f, th/.
            (
                (base_level * 0.72).clamp(0.08, 0.95),
                spec.centroid_hz.clamp(2500.0, 6800.0),
                1.35,
                0.93,
            )
        } else {
            // Glottal /h/ or soft voiceless aspiration.
            (
                (base_level * 0.50).clamp(0.06, 0.75),
                spec.centroid_hz.clamp(1100.0, 2800.0),
                1.45,
                0.52,
            )
        }
    } else if spec.hf_lf_ratio > 0.85 && spec.centroid_hz > 2200.0 {
        // Mixed voiced fricative (/z, zh, v, dh/).
        let gain = ((spec.hf_lf_ratio - 0.85) * 0.42 * norm_rms.sqrt()).clamp(0.0, 0.72);
        let place = if spec.hf_peak_hz > 4500.0 {
            0.84
        } else if spec.hf_peak_hz > 2700.0 {
            0.78
        } else {
            0.92
        };
        (
            gain,
            spec.hf_peak_hz.clamp(2200.0, 7600.0),
            spec.spread_q.clamp(1.6, 4.0),
            place,
        )
    } else {
        (0.0, 3500.0, 2.0, 0.84)
    }
}

/// Estimates subtle velopharyngeal nasalization (`0.0..=0.42`) from low normalized `F1` and
/// elevated `250–400 Hz` murmur-to-midband energy ratio.
pub(crate) fn estimate_nasal_velum(norm_f1_hz: f32, nasal_low_ratio: f32) -> f32 {
    if norm_f1_hz > 460.0 || nasal_low_ratio < 1.8 {
        return 0.0;
    }
    let f1_cue = ((460.0 - norm_f1_hz) / 200.0).clamp(0.0, 1.0);
    let energy_cue = ((nasal_low_ratio - 1.8) / 4.5).clamp(0.0, 1.0);
    (0.42 * f1_cue * energy_cue).clamp(0.0, 0.42)
}

/// Applies a 3-tap median filter over an optional scalar trajectory, ignoring missing neighbors.
pub(crate) fn median_filter_option_f32(track: &[Option<f32>]) -> Vec<Option<f32>> {
    let n = track.len();
    let mut out = track.to_vec();
    for i in 0..n {
        let Some(cur) = track[i] else {
            continue;
        };
        let mut vals = [cur; 3];
        let mut count = 1_usize;
        if i > 0
            && let Some(prev) = track[i - 1]
        {
            vals[count] = prev;
            count += 1;
        }
        if i + 1 < n
            && let Some(next) = track[i + 1]
        {
            vals[count] = next;
            count += 1;
        }
        if count == 3 {
            vals.sort_by(f32::total_cmp);
            out[i] = Some(vals[1]);
        }
    }
    out
}

/// Applies a 3-tap component-wise median filter to `[F1, F2, F3]` formant trajectories.
pub(crate) fn median_filter_formants(track: &[Option<[f32; 3]>]) -> Vec<Option<[f32; 3]>> {
    let n = track.len();
    let mut out = track.to_vec();
    for i in 0..n {
        let Some(cur) = track[i] else {
            continue;
        };
        let prev = if i > 0 { track[i - 1] } else { None };
        let next = if i + 1 < n { track[i + 1] } else { None };
        if let (Some(p), Some(nx)) = (prev, next) {
            let mut filtered = [0.0_f32; 3];
            for k in 0..3 {
                let mut triple = [p[k], cur[k], nx[k]];
                triple.sort_by(f32::total_cmp);
                filtered[k] = triple[1];
            }
            out[i] = Some(filtered);
        }
    }
    out
}

/// Smooths adjacent frames' 44-segment area trajectories in log-area space (`[0.22, 0.56, 0.22]`)
/// when neighboring frames share compatible voicing state.
pub(crate) fn smooth_areas_log<T>(
    frames: &mut [T],
    voicing: impl Fn(&T) -> f32,
    areas: impl Fn(&T) -> &[f32; MRI_SEGMENTS],
    areas_mut: impl Fn(&mut T) -> &mut [f32; MRI_SEGMENTS],
) {
    let n = frames.len();
    if n < 3 {
        return;
    }
    let orig: Vec<[f32; MRI_SEGMENTS]> = frames.iter().map(&areas).copied().collect();
    for i in 1..(n - 1) {
        let cur_v = voicing(&frames[i]);
        let same_prev = (cur_v - voicing(&frames[i - 1])).abs() < 0.35;
        let same_next = (cur_v - voicing(&frames[i + 1])).abs() < 0.35;
        let w_prev = if same_prev { 0.22_f32 } else { 0.0 };
        let w_next = if same_next { 0.22_f32 } else { 0.0 };
        let w_cur = 1.0 - w_prev - w_next;

        let dst = areas_mut(&mut frames[i]);
        for s in 0..MRI_SEGMENTS {
            let log_v = w_prev * orig[i - 1][s].max(MIN_AREA_CM2).ln()
                + w_cur * orig[i][s].max(MIN_AREA_CM2).ln()
                + w_next * orig[i + 1][s].max(MIN_AREA_CM2).ln();
            dst[s] = log_v.exp().clamp(MIN_AREA_CM2, 14.0);
        }
    }
}

fn smooth_frame_areas_log(frames: &mut [ControlFrame]) {
    smooth_areas_log(frames, |f| f.voicing, |f| &f.areas, |f| &mut f.areas);
}

/// Interpolates two 44-segment cross-sectional area arrays in log-area space.
pub(crate) fn lerp_log_areas(
    a: &[f32; MRI_SEGMENTS],
    b: &[f32; MRI_SEGMENTS],
    t: f32,
    out: &mut [f32; MRI_SEGMENTS],
) {
    let w = t.clamp(0.0, 1.0);
    for i in 0..MRI_SEGMENTS {
        let la = a[i].max(MIN_AREA_CM2).ln();
        let lb = b[i].max(MIN_AREA_CM2).ln();
        out[i] = (la + (lb - la) * w).exp().clamp(MIN_AREA_CM2, 14.0);
    }
}

/// Resamples a 44-segment canonical cross-sectional area profile into `out` with full
/// speaker-specific [`Anatomy`] shaping (`pharynx_ratio`, `larynx_height`, `epilarynx_twang`,
/// and 4-mode `tract_eigenmodes`) in log-area space.
pub(crate) fn resample_areas_with_anatomy(
    src_areas: &[f32; MRI_SEGMENTS],
    anatomy: &Anatomy,
    larynx_offset: f32,
    out: &mut [f32],
) {
    let len = out.len();
    if len == 0 {
        return;
    }

    let base_larynx = if anatomy.larynx_height.is_finite() {
        anatomy.larynx_height
    } else {
        0.0
    };
    let larynx_h = (base_larynx + larynx_offset).clamp(-1.0, 1.0);
    let eff_pharynx = (anatomy.pharynx_ratio - 0.045 * larynx_h).clamp(0.30, 0.70);

    if len == 1 {
        out[0] = src_areas[0].max(MIN_AREA_CM2);
        return;
    }

    let last_src = (MRI_SEGMENTS - 1) as f32;
    let last_dst = (len - 1) as f32;
    let inv_oral_dst = 1.0 / (1.0 - eff_pharynx);
    let oral_src = 1.0 - NOMINAL_PHARYNX_RATIO;

    let twang = if anatomy.epilarynx_twang.is_finite() {
        anatomy.epilarynx_twang.clamp(0.0, 1.0)
    } else {
        0.20
    };
    let twang_drive = ((twang - 0.18) / 0.82).clamp(-0.22, 1.0);
    let eig = std::array::from_fn::<f32, 4, _>(|k| {
        if anatomy.tract_eigenmodes[k].is_finite() {
            anatomy.tract_eigenmodes[k].clamp(-0.5, 0.5)
        } else {
            0.0
        }
    });

    for (i, slot) in out.iter_mut().enumerate() {
        let u = (i as f32) / last_dst;
        let s = if u <= eff_pharynx {
            (u / eff_pharynx) * NOMINAL_PHARYNX_RATIO
        } else {
            NOMINAL_PHARYNX_RATIO + (u - eff_pharynx) * inv_oral_dst * oral_src
        };
        let pos = (s * last_src).clamp(0.0, last_src);
        let idx0 = (pos as usize).min(MRI_SEGMENTS - 2);
        let frac = pos - (idx0 as f32);

        let log0 = src_areas[idx0].max(MIN_AREA_CM2).ln();
        let log1 = src_areas[idx0 + 1].max(MIN_AREA_CM2).ln();
        let mut log_a = log0 + (log1 - log0) * frac;
        let base_area = log_a.exp();
        let open_mask = ((base_area - 0.05) / 0.25).clamp(0.0, 1.0);

        if u < 0.17 {
            let w_epi = if u <= 0.11 {
                1.0_f32
            } else {
                f32::midpoint(1.0, (PI * (u - 0.11) / 0.06).cos())
            };
            if twang_drive >= 0.0 {
                let target_horn = (0.48_f32 + 0.14 * (u / 0.17)).ln();
                let blend = (twang_drive * w_epi * 0.92 * open_mask).clamp(0.0, 0.95);
                log_a = log_a * (1.0 - blend) + target_horn * blend;
            } else {
                log_a += -0.65 * twang_drive * w_epi * open_mask;
            }
        } else if twang_drive > 0.0 && u < 0.32 {
            let dist = ((u - 0.24) / 0.08).abs();
            if dist < 1.0 {
                let w_exp = f32::midpoint(1.0, (PI * dist).cos());
                log_a += 0.42 * twang_drive * w_exp * open_mask;
            }
        }

        if u < 0.46 {
            let t = 1.0 - (u / 0.46);
            log_a += -0.20 * larynx_h * t * t * open_mask;
        }

        let phi0 = (PI * u).cos();
        let phi1 = -(TAU * u).cos();
        let phi2 = (3.0 * PI * u).cos();
        let phi3 = if u > 0.72 {
            f32::midpoint(1.0, -(PI * (u - 0.72) / 0.28).cos())
        } else {
            0.0
        };
        let eig_delta =
            0.42 * (eig[0] * phi0 + eig[1] * phi1 + eig[2] * phi2) + 0.55 * eig[3] * phi3;
        log_a += eig_delta * open_mask;

        *slot = log_a.exp().clamp(MIN_AREA_CM2, 14.0);
    }
}

/// Applies studio RMS-aware loudness leveling (~`0.18` active RMS) with smooth soft-knee `tanh`
/// limiting (peak strictly `< 0.95`, zero NaN/Inf).
pub(crate) fn normalize_studio_loudness(samples: &mut [f32]) {
    let peak = samples.iter().fold(
        0.0_f32,
        |acc, &s| {
            if s.is_finite() { acc.max(s.abs()) } else { acc }
        },
    );
    if peak <= 1e-6 {
        for s in samples {
            *s = 0.0;
        }
        return;
    }

    let gate = peak * 0.04;
    let mut sq_sum = 0.0_f64;
    let mut count = 0_u64;
    for &s in samples.iter() {
        if s.is_finite() && s.abs() >= gate {
            sq_sum += f64::from(s) * f64::from(s);
            count += 1;
        }
    }
    if count == 0 {
        return;
    }

    let active_rms = (sq_sum / (count as f64)).sqrt() as f32;
    let rms_gain = (0.21 / active_rms.max(1e-5)).min(2.6 / peak);
    for s in samples {
        let scaled = if s.is_finite() { *s * rms_gain } else { 0.0 };
        *s = scaled.tanh() * 0.90;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clone::clone_voice_from_samples;
    use crate::prosody::{PhonemeEvent, Utterance};
    use crate::synth::Synthesizer;

    #[test]
    fn converts_voice_preserving_duration_and_target_identity() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let source = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);

        let male_out = convert_voice(
            &source,
            config.sample_rate,
            &SpeakerProfile::neutral_male(),
            config,
        );
        let female_out = convert_voice(
            &source,
            config.sample_rate,
            &SpeakerProfile::neutral_female(),
            config,
        );

        assert_eq!(male_out.len(), source.len());
        assert_eq!(female_out.len(), source.len());

        assert!(
            male_out
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        assert!(
            female_out
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        let male_rms = compute_rms(&male_out);
        let female_rms = compute_rms(&female_out);
        assert!(
            male_rms > 0.01,
            "expected audible male output, got RMS {male_rms}"
        );
        assert!(
            female_rms > 0.01,
            "expected audible female output, got RMS {female_rms}"
        );

        let male_analysis = clone_voice_from_samples(&male_out, config.sample_rate, "conv-male");
        let female_analysis =
            clone_voice_from_samples(&female_out, config.sample_rate, "conv-female");

        assert!(
            female_analysis.median_f0_hz > male_analysis.median_f0_hz + 30.0,
            "expected higher pitch for female target ({}) vs male target ({})",
            female_analysis.median_f0_hz,
            male_analysis.median_f0_hz
        );

        let male_formant_mean = male_analysis.formants_hz.iter().sum::<f32>() / 3.0;
        let female_formant_mean = female_analysis.formants_hz.iter().sum::<f32>() / 3.0;
        assert!(
            (female_formant_mean - male_formant_mean).abs() > 25.0,
            "expected distinct spectral character: male={male_formant_mean:.1} Hz, female={female_formant_mean:.1} Hz"
        );
    }

    #[test]
    fn bark_mri_inversion_separates_cardinal_vowels_and_passes_unvoiced_frication() {
        let ah_areas = invert_formants_to_mri_areas([730.0, 1090.0, 2440.0]);
        let ee_areas = invert_formants_to_mri_areas([270.0, 2290.0, 3010.0]);
        let oo_areas = invert_formants_to_mri_areas([300.0, 870.0, 2240.0]);

        // /i/ has wide pharynx (seg 12) & narrow palatal constriction (seg 30) vs open /a/.
        assert!(
            ee_areas[12] > ah_areas[12] * 2.0,
            "expected wide pharynx for /i/ ({}) vs /a/ ({})",
            ee_areas[12],
            ah_areas[12]
        );
        assert!(
            ee_areas[30] < ah_areas[30] * 0.35,
            "expected narrow palate for /i/ ({}) vs /a/ ({})",
            ee_areas[30],
            ah_areas[30]
        );
        // /u/ has rounded narrow lips (seg 42) compared to flared /a/.
        assert!(
            oo_areas[42] < ah_areas[42] * 0.40,
            "expected rounded lips for /u/ ({}) vs /a/ ({})",
            oo_areas[42],
            ah_areas[42]
        );

        // Synthesize `/s/ - /a/ - /s/` and confirm unvoiced sibilant frames stay unvoiced with
        // active high-frequency frication injection rather than false voicing.
        let config = SynthConfig::default();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::S, 0.5, 0.14),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.8, 0.20),
                PhonemeEvent::with_duration(Phoneme::S, 0.5, 0.14),
            ],
            is_question: false,
        };
        let src = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);
        let frames = analyze_source_frames(
            &src,
            config.sample_rate as f32,
            &SpeakerProfile::neutral_female(),
        );
        let fric_frames = frames
            .iter()
            .filter(|f| f.voicing < 0.25 && f.frication_gain > 0.08 && f.frication_hz > 3000.0)
            .count();
        let voiced_frames = frames
            .iter()
            .filter(|f| f.voicing > 0.50 && f.lung_pressure_pa > 400.0)
            .count();
        assert!(
            fric_frames >= 3,
            "expected unvoiced sibilant frames with HF frication pass-through, got {fric_frames}"
        );
        assert!(
            voiced_frames >= 5,
            "expected voiced vowel frames, got {voiced_frames}"
        );

        let converted = convert_voice(
            &src,
            config.sample_rate,
            &SpeakerProfile::neutral_female(),
            config,
        );
        assert_eq!(converted.len(), src.len());
        assert!(
            converted
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
    }

    #[test]
    fn streaming_converter_processes_multi_chunk_signal_cleanly() {
        let config = SynthConfig::default();
        let source = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&Utterance::demo_phrase());

        let mut converter = StreamingConverter::new(SpeakerProfile::neutral_male(), config);
        let chunk_size = 512usize;
        let mut output = vec![0.0_f32; source.len()];

        for (idx, (in_chunk, out_chunk)) in source
            .chunks(chunk_size)
            .zip(output.chunks_mut(chunk_size))
            .enumerate()
        {
            if idx == 30 {
                converter.set_target_profile(SpeakerProfile::neutral_female());
            }
            converter.process_chunk(in_chunk, out_chunk);
        }

        assert!(
            output
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "streaming converter produced non-finite or out-of-range samples"
        );
        let rms = compute_rms(&output);
        assert!(
            rms > 0.01,
            "expected audible streaming converter output, got RMS {rms}"
        );
    }
}
