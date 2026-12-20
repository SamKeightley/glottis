//! Real-time chunked streaming speech synthesizer with live speaker-profile morphing,
//! `ARKit` facial-rig puppeteering, director acting controls, gas-medium acoustics, and
//! 4-radiator spatial rendering.
//!
//! [`StreamingSynthesizer`] exposes a zero-allocation [`StreamingSynthesizer::render_chunk`]
//! callback suitable for live audio output, interactive formant/pitch control, facial mocap
//! rigging, and smooth mid-utterance voice morphing via [`StreamingSynthesizer::set_profile`].

use crate::area_tables::{
    AreaSpringBank, mri_area_table, resample_custom_mri_area_with_anatomy,
    resample_mri_area_with_anatomy,
};
use crate::articulator::{ArticulatorBank, ArticulatorTarget, FacialRig, apply_facial_rig_to_areas};
use crate::biometrics::{
    AccentPreset, ArticulatorySetting, BiometricState, accent_velum_bias,
    apply_articulatory_setting, apply_jaw_clench, cardiac_modulation, hydration_effects,
};
use crate::director::DirectorState;
use crate::formant::{FormantFrame, FormantTract, IntraCycleCoupling};
use crate::glottis::GlottalControl;
use crate::profile::{Anatomy, GasMedium, SpeakerProfile, SpeakingHabits, WallMaterial};
use crate::prosody::{ArticulationPhase, Phoneme};
use crate::rng::Rng;
use crate::spatial::{
    BinauralConfig, BinauralSpatializer, MicProfileFilter, SpatialConfig, SpatialRadiator,
};
use crate::synth::{GlottisSource, SynthConfig, TractModel};
use crate::timbre::TimbreEq;
use crate::tract::{
    DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, TractNoiseInjection, VocalTract,
};

/// Real-time stateful physical vocal-tract synthesizer with zero-allocation chunk rendering,
/// live anatomy/habit morphing, `ARKit` [`FacialRig`] control, and 4-radiator spatial physics.
#[derive(Debug, Clone)]
pub struct StreamingSynthesizer {
    config: SynthConfig,
    profile: SpeakerProfile,
    target_profile: SpeakerProfile,
    director: DirectorState,
    biometrics: BiometricState,
    accent: ArticulatorySetting,
    self_voice_mix: f32,
    spatial_cfg: SpatialConfig,
    binaural_cfg: BinauralConfig,
    spatial_radiator: SpatialRadiator,
    binaural_spatializer: BinauralSpatializer,
    facial_rig: Option<FacialRig>,
    articulators: ArticulatorBank,
    area_springs: AreaSpringBank,
    target_areas: Vec<f32>,
    glottis: GlottisSource,
    tract: VocalTract,
    formant_tract: FormantTract,
    timbre_eq: TimbreEq,
    timbre_eq_r: TimbreEq,
    mic_filter_l: MicProfileFilter,
    mic_filter_r: MicProfileFilter,
    rng: Rng,
    current_state: ArticulatorTarget,
    target_phoneme: Phoneme,
    target_f0_hz: f32,
    current_f0_hz: f32,
    whisper: bool,
    last_supraglottal_bwd: f32,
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

        let gas_c = profile
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0);
        let gas_scale = 35_000.0 / gas_c;
        let exact_segments = ((profile.anatomy.tract_length_cm * gas_scale / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .clamp(16.0, 120.0);
        let tract_segments = exact_segments.floor() as usize;
        let frac = exact_segments - (tract_segments as f32);
        let nasal_segments = ((profile.anatomy.nasal_length_cm * gas_scale / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(12.0, 72.0) as usize;

        let initial_state = ArticulatorTarget::neutral();
        let mut tract = VocalTract::new(tract_segments, nasal_segments);
        tract.set_fractional_delay(frac);
        tract.set_gas_sound_speed(gas_c);
        tract.set_wall_material(profile.anatomy.wall_material);
        tract.set_acoustic_env(
            profile.anatomy.piriform_length_cm,
            profile.anatomy.chest_resonance,
            profile.anatomy.room_mix,
        );
        let mut target_areas = vec![2.0_f32; tract_segments];
        resample_mri_area_with_anatomy(Phoneme::Schwa, &profile.anatomy, false, &mut target_areas);
        tract.areas_mut().copy_from_slice(&target_areas);
        let mut area_springs = AreaSpringBank::new(tract_segments);
        area_springs.reset(&target_areas);

        let timbre_eq = TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, sample_rate_hz);
        let timbre_eq_r = TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, sample_rate_hz);
        let base_f0 = profile.habits.base_f0_hz.clamp(45.0, 600.0);

        Self {
            config,
            target_profile: profile.clone(),
            profile,
            director: DirectorState::neutral(),
            biometrics: BiometricState::healthy(),
            accent: ArticulatorySetting::neutral(),
            self_voice_mix: 0.0,
            spatial_cfg: SpatialConfig::default(),
            binaural_cfg: BinauralConfig::default(),
            spatial_radiator: SpatialRadiator::new(),
            binaural_spatializer: BinauralSpatializer::new(),
            facial_rig: None,
            articulators: ArticulatorBank::new(initial_state),
            area_springs,
            target_areas,
            glottis: GlottisSource::new(config.glottis),
            tract,
            formant_tract: FormantTract::new(),
            timbre_eq,
            timbre_eq_r,
            mic_filter_l: MicProfileFilter::new(),
            mic_filter_r: MicProfileFilter::new(),
            rng: Rng::new(config.seed),
            current_state: initial_state,
            target_phoneme: Phoneme::Schwa,
            target_f0_hz: base_f0,
            current_f0_hz: base_f0,
            whisper: false,
            last_supraglottal_bwd: 0.0,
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
        self.timbre_eq_r =
            TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, self.sample_rate_hz);
        self.target_profile = profile;
    }

    /// Updates the physical vocal-tract [`WallMaterial`] (mucosa, cello, brass, stone, glass,
    /// chitin) live without resetting waveguide state.
    pub fn set_wall_material(&mut self, material: WallMaterial) {
        self.target_profile.anatomy.wall_material = material;
        self.profile.anatomy.wall_material = material;
        self.tract.set_wall_material(material);
    }

    /// Updates live physiological [`BiometricState`] (sinus congestion, jaw clench, hydration,
    /// heart rate, adrenaline, shiver).
    pub fn set_biometrics(&mut self, biometrics: BiometricState) {
        self.biometrics = biometrics.clamped();
        self.tract.set_nasal_congestion(self.biometrics.sinus_congestion);
    }

    /// Updates the live biomechanical [`ArticulatorySetting`] accent posture.
    pub fn set_accent(&mut self, accent: ArticulatorySetting) {
        self.accent = accent.clamped();
    }

    /// Updates the live biomechanical accent posture from an [`AccentPreset`].
    pub fn set_accent_preset(&mut self, preset: AccentPreset) {
        self.accent = preset.setting();
    }

    /// Updates the cranial bone-conduction self-voice blend (`0.0..=1.0`).
    pub fn set_self_voice(&mut self, mix: f32) {
        let clamped = if mix.is_finite() {
            mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.self_voice_mix = clamped;
        self.binaural_cfg.self_voice_mix = clamped;
    }

    /// Updates live 3D [`BinauralConfig`] (azimuth, elevation, distance, speaker head turn,
    /// self-voice mix).
    pub fn set_binaural(&mut self, config: BinauralConfig) {
        self.binaural_cfg = config;
        self.self_voice_mix = config.self_voice_mix.clamp(0.0, 1.0);
    }

    /// Updates the live `ARKit`-compatible [`FacialRig`] `BlendShape` overlay (`None` disables).
    pub fn set_facial_rig(&mut self, rig: Option<FacialRig>) {
        self.facial_rig = rig;
    }

    /// Updates live physical [`DirectorState`] acting controls (larynx height, twang, effort,
    /// tremor, vibrato, smile, singing pitch lock).
    pub fn set_director(&mut self, state: DirectorState) {
        self.director = state.clamped();
    }

    /// Updates live 4-radiator [`SpatialConfig`] (head-turn angle, microphone distance, proximity).
    pub fn set_spatial(&mut self, config: SpatialConfig) {
        self.spatial_cfg = config;
    }

    /// Updates the vocal-tract atmospheric [`GasMedium`] live.
    pub fn set_gas(&mut self, gas: GasMedium) {
        let (c, rho) = gas.physical_constants();
        self.target_profile.anatomy.gas_sound_speed_cm_s = c;
        self.target_profile.anatomy.gas_density_g_cm3 = rho;
        self.tract.set_gas_sound_speed(c);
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
        let drive = match self.config.tract_model {
            TractModel::Formant => 2.6_f32,
            TractModel::Waveguide => 14.0_f32,
        };
        for slot in out.iter_mut() {
            let rad = self.step_sample_radiation();
            let spatial_out = self.spatial_radiator.process_with_self_voice(
                rad,
                self.spatial_cfg,
                self.self_voice_mix,
                self.sample_rate_hz,
            );
            let shaped = self.timbre_eq.process_sample(spatial_out);
            let voiced = self.mic_filter_l.process(
                shaped,
                self.profile.anatomy.mic_profile,
                self.sample_rate_hz,
            );
            *slot = if voiced.is_finite() {
                (voiced * drive).tanh() * 0.90
            } else {
                0.0
            };
        }
    }

    /// Renders stereo 3D binaural `[left, right]` floating-point frames in `[-1.0, 1.0]` directly
    /// into `out` without allocating.
    pub fn render_chunk_binaural(&mut self, out: &mut [[f32; 2]]) {
        let drive = match self.config.tract_model {
            TractModel::Formant => 2.6_f32,
            TractModel::Waveguide => 14.0_f32,
        };
        for slot in out.iter_mut() {
            let rad = self.step_sample_radiation();
            let [l, r] = self.binaural_spatializer.process(
                rad,
                self.binaural_cfg,
                self.sample_rate_hz,
            );
            let sl = self.timbre_eq.process_sample(l);
            let sr = self.timbre_eq_r.process_sample(r);
            let mic = self.profile.anatomy.mic_profile;
            let vl = self.mic_filter_l.process(sl, mic, self.sample_rate_hz);
            let vr = self.mic_filter_r.process(sr, mic, self.sample_rate_hz);
            *slot = [
                if vl.is_finite() { (vl * drive).tanh() * 0.90 } else { 0.0 },
                if vr.is_finite() { (vr * drive).tanh() * 0.90 } else { 0.0 },
            ];
        }
    }

    /// Advances the physical streaming vocal-tract engine by one sample, returning its 4-radiator
    /// acoustic output.
    #[allow(clippy::too_many_lines)]
    fn step_sample_radiation(&mut self) -> crate::tract::TractRadiation {
        let control_dt = self.dt * (self.control_stride as f32);
        let profile_alpha = 1.0 - (-control_dt / 0.040).exp();
        let f0_alpha = 1.0 - (-self.dt / 0.015).exp();
        let stride_u64 = self.control_stride as u64;
        let t_s = (self.sample_counter as f32) * self.dt;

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
            let mut active_profile = self.director.apply_to_profile(&self.profile);
            active_profile.anatomy.larynx_height =
                (active_profile.anatomy.larynx_height + self.accent.larynx_bias * 0.45)
                    .clamp(-1.0, 1.0);
            self.tract
                .set_gas_sound_speed(active_profile.anatomy.gas_sound_speed_cm_s);
            self.tract
                .set_wall_material(active_profile.anatomy.wall_material);
            self.tract
                .set_nasal_congestion(self.biometrics.sinus_congestion);
            self.tract.set_acoustic_env(
                active_profile.anatomy.piriform_length_cm,
                active_profile.anatomy.chest_resonance,
                active_profile.anatomy.room_mix,
            );
            let mut mri_areas = *mri_area_table(self.target_phoneme);
            apply_articulatory_setting(&mut mri_areas, self.target_phoneme, &self.accent);
            apply_jaw_clench(&mut mri_areas, self.biometrics.jaw_clench);
            resample_custom_mri_area_with_anatomy(
                &mri_areas,
                self.target_phoneme,
                &active_profile.anatomy,
                false,
                &mut self.target_areas,
            );
            if let Some(ref rig) = self.facial_rig {
                let length_factor = apply_facial_rig_to_areas(rig, &mut self.target_areas);
                // Apply continuous fractional delay shift from live smiling / lip rounding.
                let base_frac = ((active_profile.anatomy.tract_length_cm * length_factor / 17.5)
                    * (DEFAULT_TRACT_SEGMENTS as f32))
                    .fract();
                self.tract.set_fractional_delay(base_frac);
            }
        }

        let mut active_profile = self.director.apply_to_profile(&self.profile);
        let hyd_fx = hydration_effects(self.biometrics.hydration);
        let cardiac_fx = cardiac_modulation(
            t_s,
            self.biometrics.heart_rate_bpm,
            self.biometrics.adrenaline,
            self.biometrics.shiver,
        );
        active_profile.habits.breathiness =
            (active_profile.habits.breathiness + hyd_fx.aspiration_boost).clamp(0.0, 0.75);
        active_profile.habits.tremor_amount = active_profile
            .habits
            .tremor_amount
            .max(cardiac_fx.tremor_depth)
            .clamp(0.0, 1.0);

        let desired_f0 = (self.director.sing_f0_hz.unwrap_or(self.target_f0_hz)
            * cardiac_fx.f0_ratio)
            .clamp(30.0, 1100.0);
        self.current_f0_hz += (desired_f0 - self.current_f0_hz) * f0_alpha;
        let mut target = self.target_phoneme.target();
        target.velum_open = accent_velum_bias(target.velum_open, &self.accent);
        target.lung_pressure_pa = (target.lung_pressure_pa * cardiac_fx.pressure_ratio).clamp(0.0, 2400.0);
        if self.whisper {
            target.voicing = 0.0;
            target.lung_pressure_pa = target.lung_pressure_pa.max(620.0);
        }
        self.current_state = self.articulators.step(
            target,
            active_profile.habits.articulator_stiffness_hz,
            self.dt,
        );
        self.area_springs.step_toward_gestural(
            &self.target_areas,
            active_profile.habits.articulator_stiffness_hz,
            self.dt,
            self.tract.areas_mut(),
        );

        self.glottis.set_epilarynx_inertance(
            (1.0 + 1.4 * active_profile.anatomy.epilarynx_twang).clamp(0.5, 3.0),
        );
        let glottal = self.glottis.step(
            GlottalControl {
                target_f0_hz: self.current_f0_hz,
                lung_pressure_pa: self.current_state.lung_pressure_pa,
                voicing: self.current_state.voicing,
                phrase_end_factor: 0.0,
                supraglottal_pressure_pa: (self.last_supraglottal_bwd * 380.0)
                    .clamp(-450.0, 450.0),
            },
            &active_profile.anatomy,
            &active_profile.habits,
            &mut self.rng,
            self.dt,
        );
        let rad = if self.config.tract_model == TractModel::Formant {
            let mut f_frame = FormantFrame::canonical_for_phoneme(self.target_phoneme, false);
            if self.whisper && self.target_phoneme != Phoneme::Silence {
                if f_frame.av > 0.0 {
                    f_frame.ah = f_frame.ah.max(0.75 * f_frame.av);
                    f_frame.av = 0.0;
                }
                f_frame.voice_mod_fric = 0.0;
            }
            if let Some(ref rig) = self.facial_rig {
                let jaw_delta = (rig.jaw_open.clamp(0.0, 1.0) - 0.35) * 0.45;
                f_frame.f[0] = (f_frame.f[0] * (1.0 + jaw_delta)).clamp(160.0, 1050.0);
                let len_mod = (1.0 - 0.08 * rig.mouth_smile.clamp(0.0, 1.0)
                    + 0.10 * rig.lip_pucker.clamp(0.0, 1.0))
                .clamp(0.84, 1.18);
                active_profile.anatomy.tract_length_cm =
                    (active_profile.anatomy.tract_length_cm * len_mod).clamp(8.0, 45.0);
            }
            let cyc = self.glottis.last_cycle_state();
            self.formant_tract.step_streaming_hires(
                &f_frame,
                active_profile.habits.articulator_stiffness_hz,
                cyc.flow_derivative,
                glottal.volume_velocity_cm3_s,
                IntraCycleCoupling {
                    open_phase_norm: cyc.open_phase_norm,
                    aspiration_mod: cyc.aspiration_mod,
                    breathiness: active_profile.habits.breathiness,
                },
                &active_profile.anatomy,
                &self.biometrics,
                &self.accent,
                self.sample_rate_hz,
                &mut self.rng,
            )
        } else {
            self.tract
                .set_glottal_area_cm2((glottal.volume_velocity_cm3_s / 1800.0).clamp(0.0, 0.45));

            let noise = self
                .target_phoneme
                .noise_spec(ArticulationPhase::Normal)
                .map(|(center_hz, q, gain)| {
                    let (seg_norm, in_tract_mix) = self
                        .target_phoneme
                        .constriction_segment_norm()
                        .unwrap_or((0.84, 0.55));
                    TractNoiseInjection {
                        center_hz,
                        q,
                        gain,
                        segment_norm: seg_norm,
                        in_tract_mix,
                    }
                });
            self.tract.step_audio_coupled(
                glottal.excitation,
                glottal.volume_velocity_cm3_s,
                self.current_state.velum_open,
                active_profile.anatomy.wall_damping,
                noise,
                self.sample_rate_hz,
                &mut self.rng,
            )
        };
        self.last_supraglottal_bwd = rad.supraglottal_bwd;
        self.sample_counter = self.sample_counter.wrapping_add(1);
        rad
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
    cur.epilarynx_twang += (target.epilarynx_twang - cur.epilarynx_twang) * alpha;
    cur.larynx_height += (target.larynx_height - cur.larynx_height) * alpha;
    cur.asymmetry += (target.asymmetry - cur.asymmetry) * alpha;
    cur.age_years += (target.age_years - cur.age_years) * alpha;
    cur.gas_sound_speed_cm_s += (target.gas_sound_speed_cm_s - cur.gas_sound_speed_cm_s) * alpha;
    cur.gas_density_g_cm3 += (target.gas_density_g_cm3 - cur.gas_density_g_cm3) * alpha;
    cur.syrinx_ratio += (target.syrinx_ratio - cur.syrinx_ratio) * alpha;
    cur.wall_material = target.wall_material;
    cur.trachea_length_cm += (target.trachea_length_cm - cur.trachea_length_cm) * alpha;
    cur.subglottal_coupling += (target.subglottal_coupling - cur.subglottal_coupling) * alpha;
    cur.maxillary_sinus_hz += (target.maxillary_sinus_hz - cur.maxillary_sinus_hz) * alpha;
    cur.nasal_tract_damping += (target.nasal_tract_damping - cur.nasal_tract_damping) * alpha;
    cur.vowel_space_expansion += (target.vowel_space_expansion - cur.vowel_space_expansion) * alpha;
    cur.tongue_fronting_bias += (target.tongue_fronting_bias - cur.tongue_fronting_bias) * alpha;
    cur.incisor_gap_mm += (target.incisor_gap_mm - cur.incisor_gap_mm) * alpha;
    cur.mucosal_ripple += (target.mucosal_ripple - cur.mucosal_ripple) * alpha;
    cur.glottal_skew_bias += (target.glottal_skew_bias - cur.glottal_skew_bias) * alpha;
    cur.mic_profile = target.mic_profile;
    for (c, &t) in cur
        .tract_eigenmodes
        .iter_mut()
        .zip(target.tract_eigenmodes.iter())
    {
        *c += (t - *c) * alpha;
    }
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
    cur.vocal_effort += (target.vocal_effort - cur.vocal_effort) * alpha;
    cur.tremor_amount += (target.tremor_amount - cur.tremor_amount) * alpha;
    cur.vibrato_depth += (target.vibrato_depth - cur.vibrato_depth) * alpha;
    cur.fatigue_rate += (target.fatigue_rate - cur.fatigue_rate) * alpha;
    cur.phonation_tension += (target.phonation_tension - cur.phonation_tension) * alpha;
    cur.prosodic_dynamics += (target.prosodic_dynamics - cur.prosodic_dynamics) * alpha;
    cur.neuromuscular_drift += (target.neuromuscular_drift - cur.neuromuscular_drift) * alpha;
    cur.voicing_onset_softness +=
        (target.voicing_onset_softness - cur.voicing_onset_softness) * alpha;
    cur.phrase_final_creak_onset +=
        (target.phrase_final_creak_onset - cur.phrase_final_creak_onset) * alpha;
    cur.abduction_anticipation +=
        (target.abduction_anticipation - cur.abduction_anticipation) * alpha;
    cur.aspiration_softness += (target.aspiration_softness - cur.aspiration_softness) * alpha;
    cur.breath_intake_level += (target.breath_intake_level - cur.breath_intake_level) * alpha;
    cur.declination_slope += (target.declination_slope - cur.declination_slope) * alpha;
    cur.accent_peak_alignment += (target.accent_peak_alignment - cur.accent_peak_alignment) * alpha;
    cur.tempo_elasticity += (target.tempo_elasticity - cur.tempo_elasticity) * alpha;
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

    #[test]
    fn streaming_facial_rig_and_spatial_modulate_live_output() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();

        let mut neutral = StreamingSynthesizer::new(profile.clone(), config);
        neutral.set_target(Phoneme::Ah, 120.0, false);
        let mut out_a = vec![0.0_f32; 4_410];
        neutral.render_chunk(&mut out_a);

        let mut rigged = StreamingSynthesizer::new(profile, config);
        rigged.set_target(Phoneme::Ah, 120.0, false);
        rigged.set_facial_rig(Some(FacialRig {
            jaw_open: 0.9,
            mouth_smile: 0.85,
            lip_pucker: 0.0,
            ..FacialRig::default()
        }));
        rigged.set_spatial(SpatialConfig {
            head_angle_deg: 90.0,
            mic_distance_m: 0.08,
            ..SpatialConfig::default()
        });
        let mut out_b = vec![0.0_f32; 4_410];
        rigged.render_chunk(&mut out_b);

        assert!(out_b.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        let diff_rms = (out_a
            .iter()
            .zip(&out_b)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (out_a.len() as f32))
            .sqrt();
        assert!(
            diff_rms > 0.01,
            "expected facial rig & spatial angle to audibly alter live stream, diff_rms={diff_rms}"
        );
    }

    #[test]
    fn streaming_binaural_wall_material_and_biometrics_render_cleanly() {
        let mut synth = StreamingSynthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default());
        synth.set_target(Phoneme::Ah, 125.0, false);
        synth.set_wall_material(WallMaterial::SpruceCello);
        synth.set_biometrics(BiometricState::head_cold());
        synth.set_accent_preset(AccentPreset::ReceivedPronunciation);
        synth.set_binaural(BinauralConfig {
            azimuth_deg: 75.0,
            self_voice_mix: 0.25,
            ..BinauralConfig::default()
        });
        let mut stereo = vec![[0.0_f32; 2]; 4_410];
        synth.render_chunk_binaural(&mut stereo);
        assert!(stereo
            .iter()
            .all(|&[l, r]| l.is_finite() && r.is_finite() && (-1.0..=1.0).contains(&l) && (-1.0..=1.0).contains(&r)));
        let rms_l = (stereo.iter().map(|&[l, _]| l * l).sum::<f32>() / (stereo.len() as f32)).sqrt();
        let rms_r = (stereo.iter().map(|&[_, r]| r * r).sum::<f32>() / (stereo.len() as f32)).sqrt();
        assert!(
            rms_r > rms_l * 1.10,
            "streaming binaural +75 deg should favor right ear: L={rms_l:.4}, R={rms_r:.4}"
        );
    }
}
