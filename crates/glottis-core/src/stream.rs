//! Real-time chunked streaming speech synthesizer with live speaker-profile morphing,
//! `ARKit` facial-rig puppeteering, director acting controls, gas-medium acoustics, and
//! 4-radiator spatial rendering.
//!
//! [`StreamingSynthesizer`] exposes a zero-allocation [`StreamingSynthesizer::render_chunk`]
//! callback suitable for live audio output, interactive formant/pitch control, facial mocap
//! rigging, and smooth mid-utterance voice morphing via [`StreamingSynthesizer::set_profile`].

use std::f32::consts::PI;

use crate::area_tables::{
    AreaSpringBank, mri_area_table, resample_custom_mri_area_with_anatomy,
    resample_mri_area_with_anatomy,
};
use crate::articulator::{
    ArkitFaceFrame, ArticulatorBank, ArticulatorTarget, FacialRig, apply_arkit_to_areas,
    apply_facial_rig_to_areas,
};
use crate::biometrics::{
    AccentPreset, ArticulatorySetting, BiometricEnvelope, BiometricState, accent_velum_bias,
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
    DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, TractNoiseInjection, TractRadiation, VocalTract,
};

/// Expressive `MIDI` / `MPE` (MIDI Polyphonic Expression) per-voice controller state for playing
/// [`StreamingSynthesizer`] as a live sub-10 ms physical vocal instrument.
///
/// [`MpeVoiceState::default`] is an exact neutral no-op identity (`note_hz: None`,
/// `pitch_bend_semitones: 0.0`, `pressure: 0.5`, `slide_cc74: 0.5`, `vibrato_mod: 0.0`,
/// `gate: true`) that preserves standard streaming speech synthesis identically.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MpeVoiceState {
    /// Optional live `MIDI` note pitch in Hz (`None` follows streaming target `F0`;
    /// `Some(hz)` locks vocal-fold pitch to `hz` clamped to `30.0..=1100.0`).
    pub note_hz: Option<f32>,
    /// Pitch-bend offset in semitones (`-24.0..=24.0`, default `0.0`).
    pub pitch_bend_semitones: f32,
    /// Channel / polyphonic aftertouch pressure (`0.0..=1.0`, default `0.5` = neutral)
    /// scaling subglottal lung pressure and vocal effort.
    pub pressure: f32,
    /// `MPE` Y-axis timbre slide (`CC74`, `0.0..=1.0`, default `0.5` = neutral) modulating
    /// epilaryngeal twang projection and Fant `Rd` brightness/darkness.
    pub slide_cc74: f32,
    /// Modulation wheel depth (`0.0..=1.0`, default `0.0`) driving cricothyroid vibrato up
    /// to `1.2` semitones.
    pub vibrato_mod: f32,
    /// Phonation gate (`true` = phonating, `false` = smooth vocal-fold abduction release,
    /// default `true`).
    pub gate: bool,
}

impl Default for MpeVoiceState {
    fn default() -> Self {
        Self {
            note_hz: None,
            pitch_bend_semitones: 0.0,
            pressure: 0.5,
            slide_cc74: 0.5,
            vibrato_mod: 0.0,
            gate: true,
        }
    }
}

impl MpeVoiceState {
    /// Creates an [`MpeVoiceState`] tuned to equal-temperament `MIDI` note number `midi_note`
    /// (`A4 = 69 -> 440.0 Hz`) with neutral expression controllers and `gate: true`.
    #[must_use]
    pub fn from_midi_note(midi_note: u8) -> Self {
        let hz = (440.0 * 2.0_f32.powf((f32::from(midi_note) - 69.0) / 12.0)).clamp(30.0, 1100.0);
        Self {
            note_hz: Some(hz),
            ..Self::default()
        }
    }

    /// Clamps every controller field to its valid physical range, replacing non-finite values
    /// with neutral defaults.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp_or = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            note_hz: self
                .note_hz
                .filter(|hz| hz.is_finite() && *hz > 0.0)
                .map(|hz| hz.clamp(30.0, 1100.0)),
            pitch_bend_semitones: clamp_or(self.pitch_bend_semitones, -24.0, 24.0, 0.0),
            pressure: clamp_or(self.pressure, 0.0, 1.0, 0.5),
            slide_cc74: clamp_or(self.slide_cc74, 0.0, 1.0, 0.5),
            vibrato_mod: clamp_or(self.vibrato_mod, 0.0, 1.0, 0.0),
            gate: self.gate,
        }
    }

    /// Returns `true` when every field equals the neutral no-op [`MpeVoiceState::default`].
    #[must_use]
    pub fn is_neutral(&self) -> bool {
        self.note_hz.is_none()
            && self.pitch_bend_semitones.abs() < 1e-6
            && (self.pressure - 0.5).abs() < 1e-6
            && (self.slide_cc74 - 0.5).abs() < 1e-6
            && self.vibrato_mod.abs() < 1e-6
            && self.gate
    }
}

/// Zero-allocation per-sample smoother for live [`MpeVoiceState`] controllers.
#[derive(Debug, Clone, Copy)]
struct MpeSmoother {
    target: MpeVoiceState,
    bend_st: f32,
    pressure: f32,
    slide: f32,
    vibrato: f32,
    gate_env: f32,
    engaged: bool,
}

impl MpeSmoother {
    const fn neutral() -> Self {
        Self {
            target: MpeVoiceState {
                note_hz: None,
                pitch_bend_semitones: 0.0,
                pressure: 0.5,
                slide_cc74: 0.5,
                vibrato_mod: 0.0,
                gate: true,
            },
            bend_st: 0.0,
            pressure: 0.5,
            slide: 0.5,
            vibrato: 0.0,
            gate_env: 1.0,
            engaged: false,
        }
    }

    fn set_target(&mut self, state: MpeVoiceState) {
        let clean = state.sanitized();
        if !self.engaged && clean.is_neutral() {
            return;
        }
        self.target = clean;
        self.engaged = true;
    }

    #[inline]
    fn step(&mut self, dt: f32) {
        if !self.engaged {
            return;
        }
        // Sub-10 ms (5 ms time constant) click-free continuous controller slew.
        let alpha = 1.0 - (-dt / 0.005).exp();
        self.bend_st += (self.target.pitch_bend_semitones - self.bend_st) * alpha;
        self.pressure += (self.target.pressure - self.pressure) * alpha;
        self.slide += (self.target.slide_cc74 - self.slide) * alpha;
        self.vibrato += (self.target.vibrato_mod - self.vibrato) * alpha;

        // Crisp 6 ms vocal-fold adduction onset and smooth 18 ms abduction release.
        let (gate_target, gate_tau) = if self.target.gate {
            (1.0_f32, 0.006_f32)
        } else {
            (0.0_f32, 0.018_f32)
        };
        let gate_alpha = 1.0 - (-dt / gate_tau).exp();
        self.gate_env += (gate_target - self.gate_env) * gate_alpha;
        if !self.target.gate && self.gate_env < 1e-5 {
            self.gate_env = 0.0;
        } else if self.target.gate && (1.0 - self.gate_env).abs() < 1e-5 {
            self.gate_env = 1.0;
        }
    }
}

/// Zero-allocation continuous speaker-metamorphosis trajectory driven inside `render_chunk`.
#[derive(Debug, Clone, Copy)]
struct ProfileMorphState {
    elapsed_s: f32,
    duration_s: f32,
    start_anatomy: Anatomy,
    start_habits: SpeakingHabits,
    start_f0_hz: f32,
    target_f0_hz: f32,
    follow_f0: bool,
}

/// Output of one internal streaming physics sample step.
#[derive(Debug, Clone, Copy)]
struct StepRadiation {
    rad: TractRadiation,
    morph_mix: Option<f32>,
    morph_finished: bool,
}

/// Real-time stateful physical vocal-tract synthesizer with zero-allocation chunk rendering,
/// live anatomy/habit morphing, `ARKit` [`FacialRig`] / [`ArkitFaceFrame`] puppeteering,
/// `MPE` expressive instrument controls, biometric slewing, and 4-radiator spatial physics.
#[derive(Debug, Clone)]
pub struct StreamingSynthesizer {
    config: SynthConfig,
    profile: SpeakerProfile,
    target_profile: SpeakerProfile,
    profile_morph: Option<ProfileMorphState>,
    director: DirectorState,
    biometric_env: BiometricEnvelope,
    accent: ArticulatorySetting,
    self_voice_mix: f32,
    spatial_cfg: SpatialConfig,
    binaural_cfg: BinauralConfig,
    spatial_radiator: SpatialRadiator,
    binaural_spatializer: BinauralSpatializer,
    facial_rig: Option<FacialRig>,
    arkit_target: Option<ArkitFaceFrame>,
    arkit_current: ArkitFaceFrame,
    mpe: MpeSmoother,
    articulators: ArticulatorBank,
    area_springs: AreaSpringBank,
    target_areas: Vec<f32>,
    glottis: GlottisSource,
    tract: VocalTract,
    formant_tract: FormantTract,
    timbre_eq: TimbreEq,
    timbre_eq_r: TimbreEq,
    timbre_eq_target: TimbreEq,
    timbre_eq_r_target: TimbreEq,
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
        let timbre_eq_target = timbre_eq.clone();
        let timbre_eq_r_target = timbre_eq_r.clone();
        let base_f0 = profile.habits.base_f0_hz.clamp(45.0, 600.0);

        Self {
            config,
            target_profile: profile.clone(),
            profile,
            profile_morph: None,
            director: DirectorState::neutral(),
            biometric_env: BiometricEnvelope::new(BiometricState::healthy()),
            accent: ArticulatorySetting::neutral(),
            self_voice_mix: 0.0,
            spatial_cfg: SpatialConfig::default(),
            binaural_cfg: BinauralConfig::default(),
            spatial_radiator: SpatialRadiator::new(),
            binaural_spatializer: BinauralSpatializer::new(),
            facial_rig: None,
            arkit_target: None,
            arkit_current: ArkitFaceFrame::default(),
            mpe: MpeSmoother::neutral(),
            articulators: ArticulatorBank::new(initial_state),
            area_springs,
            target_areas,
            glottis: GlottisSource::new(config.glottis),
            tract,
            formant_tract: FormantTract::new(),
            timbre_eq,
            timbre_eq_r,
            timbre_eq_target,
            timbre_eq_r_target,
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
        self.profile_morph = None;
        self.timbre_eq = TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, self.sample_rate_hz);
        self.timbre_eq_r =
            TimbreEq::from_gains_db(profile.anatomy.timbre_eq_db, self.sample_rate_hz);
        self.timbre_eq_target = self.timbre_eq.clone();
        self.timbre_eq_r_target = self.timbre_eq_r.clone();
        self.target_profile = profile;
    }

    /// Starts a seamless, zero-seam timed metamorphosis from the current live speaker anatomy
    /// and habits to `target` over `duration_s` seconds inside subsequent [`Self::render_chunk`]
    /// calls with zero heap allocations per chunk.
    ///
    /// Non-positive or non-finite `duration_s` delegates immediately to [`Self::set_profile`].
    pub fn start_profile_morph(&mut self, target: SpeakerProfile, duration_s: f32) {
        let dur = if duration_s.is_finite() {
            duration_s.max(0.0)
        } else {
            0.0
        };
        if dur <= 1e-4 {
            self.set_profile(target);
            return;
        }
        let target_f0 = target.habits.base_f0_hz.clamp(45.0, 600.0);
        self.timbre_eq_target =
            TimbreEq::from_gains_db(target.anatomy.timbre_eq_db, self.sample_rate_hz);
        self.timbre_eq_r_target =
            TimbreEq::from_gains_db(target.anatomy.timbre_eq_db, self.sample_rate_hz);
        self.profile_morph = Some(ProfileMorphState {
            elapsed_s: 0.0,
            duration_s: dur,
            start_anatomy: self.profile.anatomy,
            start_habits: self.profile.habits,
            start_f0_hz: self.current_f0_hz.clamp(45.0, 600.0),
            target_f0_hz: target_f0,
            follow_f0: true,
        });
        self.target_profile = target;
    }

    /// Returns `true` while a timed [`Self::start_profile_morph`] transition is in progress.
    #[must_use]
    pub const fn is_morphing(&self) -> bool {
        self.profile_morph.is_some()
    }

    /// Returns the normalized progress (`0.0..=1.0`) of an active [`Self::start_profile_morph`],
    /// or `1.0` when idle.
    #[must_use]
    pub fn morph_progress(&self) -> f32 {
        match self.profile_morph {
            Some(m) => (m.elapsed_s / m.duration_s.max(1e-5)).clamp(0.0, 1.0),
            None => 1.0,
        }
    }

    /// Returns the remaining duration in seconds of an active [`Self::start_profile_morph`],
    /// or `None` when idle.
    #[must_use]
    pub fn morph_remaining_s(&self) -> Option<f32> {
        self.profile_morph
            .map(|m| (m.duration_s - m.elapsed_s).max(0.0))
    }

    /// Configures Tuvan `Kargyraa` period-2 ventricular subharmonic depth (`0.0..=1.0`) live.
    pub fn set_kargyraa_depth(&mut self, depth: f32) {
        self.glottis.set_kargyraa_depth(depth);
    }

    /// Configures Tuvan `Sygyt` whistle-overtone target frequency and strength live.
    pub fn set_overtone_lock(&mut self, target_hz: Option<f32>, strength: f32) {
        self.formant_tract.set_overtone_lock(target_hz, strength);
    }

    /// Configures the optional third tri-syrinx vocal-source ratio (`0.0..=4.0`) live.
    pub fn set_syrinx_second_ratio(&mut self, ratio: f32) {
        self.glottis.set_syrinx_second_ratio(ratio);
    }

    /// Sets natural `6-DOF` head-sway micro-motion depth (`0.0..=1.0`) on the live radiator.
    pub fn set_head_motion_depth(&mut self, depth: f32) {
        self.spatial_radiator.set_head_motion_depth(depth);
    }

    /// Attaches or clears a cloned [`crate::lf_glottis::GlottalManifold`] on the live glottis.
    pub fn set_glottal_manifold(&mut self, manifold: Option<&crate::lf_glottis::GlottalManifold>) {
        if let Some(m) = manifold {
            self.glottis.set_wavetable_manifold(m);
        } else {
            self.glottis.clear_wavetable_manifold();
        }
    }

    /// Updates the physical vocal-tract [`WallMaterial`] (mucosa, cello, brass, stone, glass,
    /// chitin) live without resetting waveguide state.
    pub fn set_wall_material(&mut self, material: WallMaterial) {
        self.target_profile.anatomy.wall_material = material;
        self.profile.anatomy.wall_material = material;
        if let Some(ref mut morph) = self.profile_morph {
            morph.start_anatomy.wall_material = material;
        }
        self.tract.set_wall_material(material);
    }

    /// Updates live physiological [`BiometricState`] immediately (sinus congestion, jaw clench,
    /// hydration, heart rate, adrenaline, shiver).
    pub fn set_biometrics(&mut self, biometrics: BiometricState) {
        self.biometric_env.set_immediate(biometrics);
        self.tract
            .set_nasal_congestion(self.biometric_env.current().sinus_congestion);
    }

    /// Smoothly slews the live physiological [`BiometricState`] toward `bio` over `~35 ms`
    /// inside subsequent [`Self::render_chunk`] calls without step clicks.
    pub fn set_target_biometrics(&mut self, bio: BiometricState) {
        self.biometric_env.set_target(bio);
    }

    /// Returns the current instantaneous (slewed) physiological [`BiometricState`].
    #[must_use]
    pub const fn biometrics(&self) -> BiometricState {
        self.biometric_env.current()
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
        self.arkit_target = None;
        self.facial_rig = rig;
    }

    /// Updates the full `ARKit` facial-mocap [`ArkitFaceFrame`], smoothly slewing the derived
    /// [`FacialRig`] plus oral cheek-wall compliance, velar sneer nasality, and anterior tongue
    /// fronting inside subsequent [`Self::render_chunk`] calls.
    pub fn set_arkit_frame(&mut self, frame: ArkitFaceFrame) {
        let clean = frame.clamped();
        self.arkit_target = Some(clean);
        self.facial_rig = Some(self.arkit_current.to_facial_rig());
    }

    /// Returns the currently targeted `ARKit` [`ArkitFaceFrame`], if active.
    #[must_use]
    pub const fn arkit_frame(&self) -> Option<ArkitFaceFrame> {
        self.arkit_target
    }

    /// Updates the live `MIDI` / `MPE` expressive instrument controller state ([`MpeVoiceState`]).
    ///
    /// Modulates vocal-fold pitch & pitch bend, subglottal pressure & effort, epilaryngeal twang
    /// & `Rd` brightness/darkness (`CC74`), cricothyroid vibrato, and smooth vocal-fold gating
    /// with sub-10 ms responsiveness. Passing [`MpeVoiceState::default`] leaves standard synthesis
    /// behavior unchanged.
    pub fn set_mpe_state(&mut self, mpe: MpeVoiceState) {
        self.mpe.set_target(mpe);
    }

    /// Returns the currently targeted [`MpeVoiceState`].
    #[must_use]
    pub const fn mpe_state(&self) -> MpeVoiceState {
        self.mpe.target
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
        if let Some(ref mut morph) = self.profile_morph {
            morph.follow_f0 = false;
        }
    }

    /// Updates only the live articulatory target [`Phoneme`] without altering active pitch or
    /// whisper mode (ergonomic for live `MPE` instrument play).
    pub fn set_target_phoneme(&mut self, phoneme: Phoneme) {
        self.target_phoneme = phoneme;
    }

    /// Renders mono floating-point audio in `[-1.0, 1.0]` directly into `out` without allocating.
    pub fn render_chunk(&mut self, out: &mut [f32]) {
        let drive = match self.config.tract_model {
            TractModel::Formant => 2.6_f32,
            TractModel::Waveguide | TractModel::HybridWaveguide => 14.0_f32,
        };
        for slot in out.iter_mut() {
            let step = self.step_sample_radiation();
            let spatial_out = self.spatial_radiator.process_with_self_voice(
                step.rad,
                self.spatial_cfg,
                self.self_voice_mix,
                self.sample_rate_hz,
            );
            let shaped = self.process_timbre_mono(spatial_out, step.morph_mix, step.morph_finished);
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
            TractModel::Waveguide | TractModel::HybridWaveguide => 14.0_f32,
        };
        for slot in out.iter_mut() {
            let step = self.step_sample_radiation();
            let [l, r] =
                self.binaural_spatializer
                    .process(step.rad, self.binaural_cfg, self.sample_rate_hz);
            let [sl, sr] = self.process_timbre_stereo(l, r, step.morph_mix, step.morph_finished);
            let mic = self.profile.anatomy.mic_profile;
            let vl = self.mic_filter_l.process(sl, mic, self.sample_rate_hz);
            let vr = self.mic_filter_r.process(sr, mic, self.sample_rate_hz);
            *slot = [
                if vl.is_finite() {
                    (vl * drive).tanh() * 0.90
                } else {
                    0.0
                },
                if vr.is_finite() {
                    (vr * drive).tanh() * 0.90
                } else {
                    0.0
                },
            ];
        }
    }

    /// Evaluates [`DirectorState::apply_to_profile`] with an empty label string so zero heap
    /// bytes are allocated inside real-time rendering loops.
    #[inline]
    fn directed_profile(&self) -> SpeakerProfile {
        let stack_base = SpeakerProfile {
            name: String::new(),
            anatomy: self.profile.anatomy,
            habits: self.profile.habits,
        };
        self.director.apply_to_profile(&stack_base)
    }

    /// Processes mono [`TimbreEq`] with zero-click crossfading during active timed profile morphs.
    #[inline]
    fn process_timbre_mono(&mut self, input: f32, morph_mix: Option<f32>, finished: bool) -> f32 {
        let out = if let Some(u) = morph_mix {
            let a = self.timbre_eq.process_sample(input);
            let b = self.timbre_eq_target.process_sample(input);
            a + (b - a) * u
        } else {
            self.timbre_eq.process_sample(input)
        };
        if finished {
            self.timbre_eq = self.timbre_eq_target.clone();
            self.timbre_eq_r = self.timbre_eq_r_target.clone();
        }
        out
    }

    /// Processes stereo [`TimbreEq`] with zero-click crossfading during active timed profile morphs.
    #[inline]
    fn process_timbre_stereo(
        &mut self,
        l: f32,
        r: f32,
        morph_mix: Option<f32>,
        finished: bool,
    ) -> [f32; 2] {
        let out = if let Some(u) = morph_mix {
            let left_a = self.timbre_eq.process_sample(l);
            let left_b = self.timbre_eq_target.process_sample(l);
            let right_a = self.timbre_eq_r.process_sample(r);
            let right_b = self.timbre_eq_r_target.process_sample(r);
            [
                left_a + (left_b - left_a) * u,
                right_a + (right_b - right_a) * u,
            ]
        } else {
            [
                self.timbre_eq.process_sample(l),
                self.timbre_eq_r.process_sample(r),
            ]
        };
        if finished {
            self.timbre_eq = self.timbre_eq_target.clone();
            self.timbre_eq_r = self.timbre_eq_r_target.clone();
        }
        out
    }

    /// Advances an active timed [`ProfileMorphState`] by one sample, returning `(morph_mix, finished)`.
    #[inline]
    fn advance_profile_morph(&mut self, on_control_tick: bool) -> (Option<f32>, bool) {
        let Some(mut morph) = self.profile_morph else {
            return (None, false);
        };
        morph.elapsed_s += self.dt;
        let raw_t = (morph.elapsed_s / morph.duration_s.max(1e-5)).clamp(0.0, 1.0);
        // Smooth raised-cosine S-curve with zero endpoint slopes (`C¹` continuous metamorphosis).
        let u = 0.5 - 0.5 * (PI * raw_t).cos();
        let finished = raw_t >= 1.0;

        if finished {
            self.profile.anatomy = self.target_profile.anatomy;
            self.profile.habits = self.target_profile.habits;
            if morph.follow_f0 {
                self.target_f0_hz = morph.target_f0_hz;
            }
            self.profile_morph = None;
        } else {
            if on_control_tick {
                self.profile.anatomy =
                    lerp_anatomy(&morph.start_anatomy, &self.target_profile.anatomy, u);
                self.profile.habits =
                    lerp_habits(&morph.start_habits, &self.target_profile.habits, u);
                if morph.follow_f0 {
                    let start_f0 = morph.start_f0_hz.max(30.0);
                    let end_f0 = morph.target_f0_hz.max(30.0);
                    self.target_f0_hz = (start_f0 * (end_f0 / start_f0).powf(u)).clamp(45.0, 600.0);
                }
            }
            self.profile_morph = Some(morph);
        }
        (Some(u), finished)
    }

    /// Advances the physical streaming vocal-tract engine by one sample, returning its 4-radiator
    /// acoustic output alongside timed profile-morph crossfade metadata.
    #[allow(clippy::too_many_lines)]
    fn step_sample_radiation(&mut self) -> StepRadiation {
        let control_dt = self.dt * (self.control_stride as f32);
        let profile_alpha = 1.0 - (-control_dt / 0.040).exp();
        let stride_u64 = self.control_stride as u64;
        let on_control_tick = self.sample_counter.is_multiple_of(stride_u64);
        let t_s = (self.sample_counter as f32) * self.dt;

        let (morph_mix, morph_finished) = self.advance_profile_morph(on_control_tick);
        let biometrics = self.biometric_env.step(self.dt);
        self.mpe.step(self.dt);

        if on_control_tick {
            if morph_mix.is_none() {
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
            }
            if let Some(arkit_target) = self.arkit_target {
                let arkit_alpha = 1.0 - (-control_dt / 0.006).exp();
                self.arkit_current = self.arkit_current.lerp(&arkit_target, arkit_alpha);
                self.facial_rig = Some(self.arkit_current.to_facial_rig());
            }
            let mut active_profile = self.directed_profile();
            active_profile.anatomy.larynx_height = (active_profile.anatomy.larynx_height
                + self.accent.larynx_bias * 0.45)
                .clamp(-1.0, 1.0);
            self.tract
                .set_gas_sound_speed(active_profile.anatomy.gas_sound_speed_cm_s);
            self.tract
                .set_wall_material(active_profile.anatomy.wall_material);
            self.tract.set_nasal_congestion(biometrics.sinus_congestion);
            self.tract.set_acoustic_env(
                active_profile.anatomy.piriform_length_cm,
                active_profile.anatomy.chest_resonance,
                active_profile.anatomy.room_mix,
            );
            let mut mri_areas = *mri_area_table(self.target_phoneme);
            apply_articulatory_setting(&mut mri_areas, self.target_phoneme, &self.accent);
            apply_jaw_clench(&mut mri_areas, biometrics.jaw_clench);
            resample_custom_mri_area_with_anatomy(
                &mri_areas,
                self.target_phoneme,
                &active_profile.anatomy,
                self.target_phoneme == Phoneme::L && self.accent.lateral_velarization >= 0.5,
                &mut self.target_areas,
            );
            if self.arkit_target.is_some() {
                let length_factor =
                    apply_arkit_to_areas(&mut self.target_areas, self.arkit_current);
                if (length_factor - 1.0).abs() > 1e-6 {
                    let base_frac = ((active_profile.anatomy.tract_length_cm * length_factor
                        / 17.5)
                        * (DEFAULT_TRACT_SEGMENTS as f32))
                        .fract();
                    self.tract.set_fractional_delay(base_frac);
                }
            } else if let Some(ref rig) = self.facial_rig {
                let length_factor = apply_facial_rig_to_areas(rig, &mut self.target_areas);
                // Apply continuous fractional delay shift from live smiling / lip rounding.
                let base_frac = ((active_profile.anatomy.tract_length_cm * length_factor / 17.5)
                    * (DEFAULT_TRACT_SEGMENTS as f32))
                    .fract();
                self.tract.set_fractional_delay(base_frac);
            }
        }

        let mut active_profile = self.directed_profile();
        let hyd_fx = hydration_effects(biometrics.hydration);
        let cardiac_fx = cardiac_modulation(
            t_s,
            biometrics.heart_rate_bpm,
            biometrics.adrenaline,
            biometrics.shiver,
        );
        active_profile.habits.breathiness =
            (active_profile.habits.breathiness + hyd_fx.aspiration_boost).clamp(0.0, 0.75);
        active_profile.habits.tremor_amount = active_profile
            .habits
            .tremor_amount
            .max(cardiac_fx.tremor_depth)
            .clamp(0.0, 1.0);

        let mut arkit_cheek_boost = 0.0_f32;
        let mut arkit_velum_bias = 0.0_f32;
        let mut arkit_tongue_shift = 0.0_f32;
        if self.arkit_target.is_some() {
            let frame = self.arkit_current;
            arkit_cheek_boost = frame.cheek_compliance_boost();
            arkit_velum_bias = frame.velum_sneer_bias();
            arkit_tongue_shift = frame.tongue_front_shift();
            let rig = frame.to_facial_rig();

            if arkit_cheek_boost > 0.0 {
                active_profile.anatomy.wall_damping = (active_profile.anatomy.wall_damping
                    * (1.0 + 0.55 * arkit_cheek_boost))
                    .clamp(0.004, 0.08);
            }
            if arkit_velum_bias > 0.0 {
                active_profile.anatomy.nasal_coupling_bias =
                    (active_profile.anatomy.nasal_coupling_bias + arkit_velum_bias)
                        .clamp(-0.5, 0.5);
            }
            if arkit_tongue_shift > 0.0 {
                active_profile.anatomy.tongue_fronting_bias =
                    (active_profile.anatomy.tongue_fronting_bias + 0.65 * arkit_tongue_shift)
                        .clamp(-1.0, 1.0);
            }
            if rig.larynx_height.abs() > 1e-6 {
                active_profile.anatomy.larynx_height = (active_profile.anatomy.larynx_height
                    + rig.larynx_height * 0.55)
                    .clamp(-1.0, 1.0);
            }
        }

        let mut mpe_pressure_scale = 1.0_f32;
        let mut mpe_pressure_delta = 0.0_f32;
        let mut mpe_gate_env = 1.0_f32;
        if self.mpe.engaged {
            mpe_pressure_delta = self.mpe.pressure - 0.5;
            let slide_delta = self.mpe.slide - 0.5;
            mpe_gate_env = self.mpe.gate_env;
            mpe_pressure_scale = (1.0
                + 1.30 * mpe_pressure_delta
                + 0.40 * mpe_pressure_delta * mpe_pressure_delta.abs())
            .clamp(0.25, 2.0);

            active_profile.habits.vocal_effort =
                (active_profile.habits.vocal_effort + mpe_pressure_delta * 0.90).clamp(0.0, 1.0);
            active_profile.anatomy.epilarynx_twang =
                (active_profile.anatomy.epilarynx_twang + slide_delta * 1.10).clamp(0.0, 1.0);
            active_profile.habits.glottal_rd =
                (active_profile.habits.glottal_rd - mpe_pressure_delta * 0.45 - slide_delta * 0.90)
                    .clamp(0.32, 2.6);
            active_profile.anatomy.larynx_height =
                (active_profile.anatomy.larynx_height + slide_delta * 0.30).clamp(-1.0, 1.0);
            active_profile.habits.vibrato_depth =
                (active_profile.habits.vibrato_depth + self.mpe.vibrato * 1.2).clamp(0.0, 1.5);
        }

        let base_f0 = self
            .mpe
            .target
            .note_hz
            .or(self.director.sing_f0_hz)
            .unwrap_or(self.target_f0_hz);
        let bend_mult = if self.mpe.engaged && self.mpe.bend_st.abs() > 1e-5 {
            2.0_f32.powf(self.mpe.bend_st / 12.0)
        } else {
            1.0
        };
        let desired_f0 = (base_f0 * bend_mult * cardiac_fx.f0_ratio).clamp(30.0, 1100.0);
        let f0_tau = if self.mpe.engaged
            && (self.mpe.target.note_hz.is_some() || self.mpe.bend_st.abs() > 1e-4)
        {
            0.005_f32
        } else {
            0.015_f32
        };
        let f0_alpha = 1.0 - (-self.dt / f0_tau).exp();
        self.current_f0_hz += (desired_f0 - self.current_f0_hz) * f0_alpha;

        let mut target = self.target_phoneme.target();
        if self.target_phoneme == Phoneme::H {
            target.voicing = target.voicing.max(self.accent.h_voicing);
        }
        target.velum_open =
            (accent_velum_bias(target.velum_open, &self.accent) + arkit_velum_bias).clamp(0.0, 1.0);
        target.lung_pressure_pa = (target.lung_pressure_pa
            * cardiac_fx.pressure_ratio
            * mpe_pressure_scale
            * mpe_gate_env)
            .clamp(0.0, 2400.0);
        target.voicing = (target.voicing * mpe_gate_env).clamp(0.0, 1.0);
        if self.whisper {
            target.voicing = 0.0;
            target.lung_pressure_pa = target.lung_pressure_pa.max(620.0 * mpe_gate_env);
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
                supraglottal_pressure_pa: (self.last_supraglottal_bwd * 380.0).clamp(-450.0, 450.0),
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
            if self.arkit_target.is_some() {
                let rig = self.arkit_current.to_facial_rig();
                let jaw_scale = 1.0 + 0.32 * rig.jaw_open.clamp(0.0, 1.0);
                let close_scale = 1.0 - 0.28 * rig.lip_close.clamp(0.0, 1.0);
                f_frame.f[0] = (f_frame.f[0]
                    * jaw_scale
                    * close_scale
                    * (1.0 - 0.14 * arkit_cheek_boost)
                    * (1.0 - 0.10 * arkit_tongue_shift))
                    .clamp(160.0, 1050.0);
                f_frame.f[1] = (f_frame.f[1]
                    * (1.0 - 0.10 * arkit_cheek_boost)
                    * (1.0 + 0.12 * arkit_tongue_shift))
                    .clamp(550.0, 3200.0);
                if arkit_cheek_boost > 0.0 {
                    f_frame.b[0] =
                        (f_frame.b[0] * (1.0 + 0.25 * arkit_cheek_boost)).clamp(30.0, 450.0);
                    f_frame.b[1] =
                        (f_frame.b[1] * (1.0 + 0.20 * arkit_cheek_boost)).clamp(40.0, 550.0);
                }
                if arkit_velum_bias > 0.0 {
                    f_frame.velum_open = (f_frame.velum_open + arkit_velum_bias).clamp(0.0, 1.0);
                }
                if rig.lip_close > 0.0 {
                    f_frame.av *= (1.0 - 0.45 * rig.lip_close.clamp(0.0, 1.0)).clamp(0.2, 1.0);
                }
                let len_mod = (1.0 - 0.08 * rig.mouth_smile.clamp(0.0, 1.0)
                    + 0.10 * rig.lip_pucker.clamp(0.0, 1.0)
                    + 0.05 * rig.lip_funnel.clamp(0.0, 1.0)
                    - 0.05 * rig.larynx_height.clamp(-1.0, 1.0))
                .clamp(0.84, 1.18);
                active_profile.anatomy.tract_length_cm =
                    (active_profile.anatomy.tract_length_cm * len_mod).clamp(8.0, 45.0);
            } else if let Some(ref rig) = self.facial_rig {
                let jaw_delta = (rig.jaw_open.clamp(0.0, 1.0) - 0.35) * 0.45;
                f_frame.f[0] = (f_frame.f[0] * (1.0 + jaw_delta)).clamp(160.0, 1050.0);
                let len_mod = (1.0 - 0.08 * rig.mouth_smile.clamp(0.0, 1.0)
                    + 0.10 * rig.lip_pucker.clamp(0.0, 1.0))
                .clamp(0.84, 1.18);
                active_profile.anatomy.tract_length_cm =
                    (active_profile.anatomy.tract_length_cm * len_mod).clamp(8.0, 45.0);
            }
            if self.mpe.engaged {
                let av_scale = (1.0 + 0.35 * mpe_pressure_delta) * mpe_gate_env;
                f_frame.av = (f_frame.av * av_scale).clamp(0.0, 1.5);
                f_frame.ah = (f_frame.ah * mpe_gate_env).clamp(0.0, 1.0);
                f_frame.af = (f_frame.af * mpe_gate_env).clamp(0.0, 1.5);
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
                &biometrics,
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
                        gain: gain * mpe_gate_env,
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
        StepRadiation {
            rad,
            morph_mix,
            morph_finished,
        }
    }
}

/// Linearly interpolates between two [`Anatomy`] snapshots without heap allocation.
#[inline]
fn lerp_anatomy(start: &Anatomy, target: &Anatomy, t: f32) -> Anatomy {
    let mut out = *start;
    morph_anatomy(&mut out, target, t);
    if t < 0.5 {
        out.wall_material = start.wall_material;
        out.mic_profile = start.mic_profile;
    }
    out
}

/// Linearly interpolates between two [`SpeakingHabits`] snapshots without heap allocation.
#[inline]
fn lerp_habits(start: &SpeakingHabits, target: &SpeakingHabits, t: f32) -> SpeakingHabits {
    let mut out = *start;
    morph_habits(&mut out, target, t);
    out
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
    cur.piriform_asymmetry_cm += (target.piriform_asymmetry_cm - cur.piriform_asymmetry_cm) * alpha;
    cur.vallecula_depth_cm += (target.vallecula_depth_cm - cur.vallecula_depth_cm) * alpha;
    cur.palatal_vault += (target.palatal_vault - cur.palatal_vault) * alpha;
    cur.sibilant_sharpness += (target.sibilant_sharpness - cur.sibilant_sharpness) * alpha;
    cur.nasal_coupling_bias += (target.nasal_coupling_bias - cur.nasal_coupling_bias) * alpha;
    cur.lip_protrusion_bias += (target.lip_protrusion_bias - cur.lip_protrusion_bias) * alpha;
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

        let rms =
            (all_samples.iter().map(|s| s * s).sum::<f32>() / (all_samples.len() as f32)).sqrt();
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
            assert!(
                (a - b).abs() < 1e-6,
                "chunk boundary divergence: {a} vs {b}"
            );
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

        assert!(
            out_b
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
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
        let mut synth =
            StreamingSynthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default());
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
        assert!(stereo.iter().all(|&[l, r]| l.is_finite()
            && r.is_finite()
            && (-1.0..=1.0).contains(&l)
            && (-1.0..=1.0).contains(&r)));
        let rms_l =
            (stereo.iter().map(|&[l, _]| l * l).sum::<f32>() / (stereo.len() as f32)).sqrt();
        let rms_r =
            (stereo.iter().map(|&[_, r]| r * r).sum::<f32>() / (stereo.len() as f32)).sqrt();
        assert!(
            rms_r > rms_l * 1.10,
            "streaming binaural +75 deg should favor right ear: L={rms_l:.4}, R={rms_r:.4}"
        );
    }

    /// Computes normalized autocorrelation at `lag` samples over `signal`.
    fn normalized_autocorr(signal: &[f32], lag: usize) -> f32 {
        if lag == 0 || signal.len() <= lag {
            return 0.0;
        }
        let n = signal.len() - lag;
        let mut num = 0.0_f64;
        let mut den_a = 0.0_f64;
        let mut den_b = 0.0_f64;
        for (&x, &y) in signal[..n].iter().zip(&signal[lag..]) {
            let a = f64::from(x);
            let b = f64::from(y);
            num += a * b;
            den_a += a * a;
            den_b += b * b;
        }
        let denom = (den_a * den_b).sqrt();
        if denom > 1e-12 {
            (num / denom) as f32
        } else {
            0.0
        }
    }

    /// Computes root-mean-square amplitude of `samples`.
    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        (samples.iter().map(|s| s * s).sum::<f32>() / (samples.len() as f32)).sqrt()
    }

    /// Computes high-frequency spectral brightness proxy `rms(Δx) / rms(x)`.
    fn hf_brightness(samples: &[f32]) -> f32 {
        let base_rms = rms(samples);
        if samples.len() < 2 || base_rms < 1e-6 {
            return 0.0;
        }
        let diff_rms = (samples
            .windows(2)
            .map(|w| {
                let d = w[1] - w[0];
                d * d
            })
            .sum::<f32>()
            / ((samples.len() - 1) as f32))
            .sqrt();
        diff_rms / base_rms
    }

    #[test]
    fn mpe_default_is_exact_noop_and_sanitizes_bounds() {
        let def = MpeVoiceState::default();
        assert!(def.is_neutral());
        assert_eq!(def, def.sanitized());

        let a4 = MpeVoiceState::from_midi_note(69);
        assert!(a4.note_hz.is_some_and(|hz| (hz - 440.0).abs() < 1e-3));
        assert!(a4.gate);

        let dirty = MpeVoiceState {
            note_hz: Some(f32::NAN),
            pitch_bend_semitones: 60.0,
            pressure: -1.0,
            slide_cc74: f32::INFINITY,
            vibrato_mod: 3.0,
            gate: false,
        }
        .sanitized();
        assert!(dirty.note_hz.is_none());
        assert!((dirty.pitch_bend_semitones - 24.0).abs() < 1e-6);
        assert!(dirty.pressure.abs() < 1e-6);
        assert!((dirty.slide_cc74 - 0.5).abs() < 1e-6);
        assert!((dirty.vibrato_mod - 1.0).abs() < 1e-6);
        assert!(!dirty.gate);

        // Passing MpeVoiceState::default() produces bit-exact identical output to an untouched synth.
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();
        let mut baseline = StreamingSynthesizer::new(profile.clone(), config);
        baseline.set_target(Phoneme::Ah, 130.0, false);
        let mut mpe_neutral = StreamingSynthesizer::new(profile, config);
        mpe_neutral.set_target(Phoneme::Ah, 130.0, false);
        mpe_neutral.set_mpe_state(MpeVoiceState::default());

        let mut out_a = vec![0.0_f32; 2_048];
        let mut out_b = vec![0.0_f32; 2_048];
        baseline.render_chunk(&mut out_a);
        mpe_neutral.render_chunk(&mut out_b);
        for (a, b) in out_a.iter().zip(&out_b) {
            assert_eq!(a.to_bits(), b.to_bits(), "MpeVoiceState::default diverged");
        }
    }

    #[test]
    fn mpe_live_pitch_bend_and_vibrato_track_targets() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();
        let sr = config.sample_rate as f32;

        // 1. Pitch lock & pitch bend responsiveness (`130 Hz` vs `210 Hz` vs `130 Hz + 7 st`).
        let mut synth_low = StreamingSynthesizer::new(profile.clone(), config);
        synth_low.set_target_phoneme(Phoneme::Ah);
        synth_low.set_mpe_state(MpeVoiceState {
            note_hz: Some(130.0),
            ..MpeVoiceState::default()
        });
        let mut buf_low = vec![0.0_f32; 6_144];
        synth_low.render_chunk(&mut buf_low);

        let mut synth_high = StreamingSynthesizer::new(profile.clone(), config);
        synth_high.set_target_phoneme(Phoneme::Ah);
        synth_high.set_mpe_state(MpeVoiceState {
            note_hz: Some(210.0),
            ..MpeVoiceState::default()
        });
        let mut buf_high = vec![0.0_f32; 6_144];
        synth_high.render_chunk(&mut buf_high);

        let mut synth_bent = StreamingSynthesizer::new(profile.clone(), config);
        synth_bent.set_target_phoneme(Phoneme::Ah);
        synth_bent.set_mpe_state(MpeVoiceState {
            note_hz: Some(130.0),
            pitch_bend_semitones: 7.0, // ~194.78 Hz
            ..MpeVoiceState::default()
        });
        let mut buf_bent = vec![0.0_f32; 6_144];
        synth_bent.render_chunk(&mut buf_bent);

        let tail_low = &buf_low[2_048..];
        let tail_high = &buf_high[2_048..];
        let tail_bent = &buf_bent[2_048..];
        let lag_130 = (sr / 130.0).round() as usize;
        let lag_210 = (sr / 210.0).round() as usize;
        let lag_195 = (sr / (130.0 * 2.0_f32.powf(7.0 / 12.0))).round() as usize;

        assert!(
            normalized_autocorr(tail_low, lag_130) > 0.55,
            "expected strong 130 Hz periodicity"
        );
        assert!(
            normalized_autocorr(tail_high, lag_210) > 0.55
                && normalized_autocorr(tail_high, lag_210)
                    > normalized_autocorr(tail_low, lag_210) + 0.25,
            "expected MPE note_hz=210 Hz to track 210 Hz period"
        );
        assert!(
            normalized_autocorr(tail_bent, lag_195) > 0.55
                && normalized_autocorr(tail_bent, lag_195)
                    > normalized_autocorr(tail_low, lag_195) + 0.25,
            "expected MPE +7 st pitch bend to lock near 195 Hz"
        );

        // 2. Vibrato mod wheel audibly modulates sustained phonation.
        let mut straight = StreamingSynthesizer::new(profile.clone(), config);
        straight.set_target_phoneme(Phoneme::Ah);
        straight.set_mpe_state(MpeVoiceState {
            note_hz: Some(200.0),
            vibrato_mod: 0.0,
            ..MpeVoiceState::default()
        });
        let mut buf_straight = vec![0.0_f32; 12_288];
        straight.render_chunk(&mut buf_straight);

        let mut vib = StreamingSynthesizer::new(profile, config);
        vib.set_target_phoneme(Phoneme::Ah);
        vib.set_mpe_state(MpeVoiceState {
            note_hz: Some(200.0),
            vibrato_mod: 0.9,
            ..MpeVoiceState::default()
        });
        let mut buf_vib = vec![0.0_f32; 12_288];
        vib.render_chunk(&mut buf_vib);
        let vib_diff = (buf_straight
            .iter()
            .zip(&buf_vib)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (buf_straight.len() as f32))
            .sqrt();
        assert!(
            vib_diff > 0.02,
            "expected MPE vibrato to modulate waveform: {vib_diff}"
        );
    }

    #[test]
    fn mpe_live_pressure_and_slide_cc74_modulate_cleanly() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();

        // 1. Pressure modulates loudness & vocal effort clearly.
        let mut soft = StreamingSynthesizer::new(profile.clone(), config);
        soft.set_target_phoneme(Phoneme::Ah);
        soft.set_mpe_state(MpeVoiceState {
            note_hz: Some(140.0),
            pressure: 0.10,
            ..MpeVoiceState::default()
        });
        let mut buf_soft = vec![0.0_f32; 4_096];
        soft.render_chunk(&mut buf_soft);

        let mut loud = StreamingSynthesizer::new(profile.clone(), config);
        loud.set_target_phoneme(Phoneme::Ah);
        loud.set_mpe_state(MpeVoiceState {
            note_hz: Some(140.0),
            pressure: 0.95,
            ..MpeVoiceState::default()
        });
        let mut buf_loud = vec![0.0_f32; 4_096];
        loud.render_chunk(&mut buf_loud);

        let rms_soft = rms(&buf_soft[1_024..]);
        let rms_loud = rms(&buf_loud[1_024..]);
        assert!(
            rms_loud > rms_soft * 1.25,
            "expected high MPE pressure louder than low pressure: loud={rms_loud:.4}, soft={rms_soft:.4}"
        );

        // 2. Slide CC74 brightens upper harmonics & twang from dark (0.0) to bright (1.0).
        let mut dark = StreamingSynthesizer::new(profile.clone(), config);
        dark.set_target_phoneme(Phoneme::Ah);
        dark.set_mpe_state(MpeVoiceState {
            note_hz: Some(150.0),
            slide_cc74: 0.0,
            ..MpeVoiceState::default()
        });
        let mut buf_dark = vec![0.0_f32; 6_144];
        dark.render_chunk(&mut buf_dark);

        let mut bright = StreamingSynthesizer::new(profile, config);
        bright.set_target_phoneme(Phoneme::Ah);
        bright.set_mpe_state(MpeVoiceState {
            note_hz: Some(150.0),
            slide_cc74: 1.0,
            ..MpeVoiceState::default()
        });
        let mut buf_bright = vec![0.0_f32; 6_144];
        bright.render_chunk(&mut buf_bright);

        let hf_dark = hf_brightness(&buf_dark[2_048..]);
        let hf_bright = hf_brightness(&buf_bright[2_048..]);
        assert!(
            hf_bright > hf_dark * 1.08,
            "expected CC74=1.0 brighter than CC74=0.0: bright={hf_bright:.4}, dark={hf_dark:.4}"
        );
    }

    #[test]
    fn mpe_live_gate_releases_and_resumes_smoothly() {
        let mut gated =
            StreamingSynthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default());
        gated.set_target_phoneme(Phoneme::Ah);
        gated.set_mpe_state(MpeVoiceState {
            note_hz: Some(165.0),
            gate: true,
            ..MpeVoiceState::default()
        });
        let mut on_buf = vec![0.0_f32; 4_096];
        gated.render_chunk(&mut on_buf);
        let on_rms = rms(&on_buf[1_024..]);
        assert!(
            on_rms > 0.02,
            "expected audible gated phonation, got {on_rms}"
        );

        gated.set_mpe_state(MpeVoiceState {
            note_hz: Some(165.0),
            gate: false,
            ..MpeVoiceState::default()
        });
        let mut release_buf = vec![0.0_f32; 8_192];
        for chunk in release_buf.chunks_mut(512) {
            gated.render_chunk(chunk);
        }
        let release_jump = (release_buf[0] - on_buf.last().copied().unwrap_or(0.0)).abs();
        assert!(
            release_jump < 0.25,
            "discontinuity click on MPE gate release: {release_jump}"
        );
        let tail_rms = rms(&release_buf[7_168..]);
        assert!(
            tail_rms < 0.005,
            "expected smooth release to near-silence, got tail_rms={tail_rms}"
        );

        gated.set_mpe_state(MpeVoiceState {
            note_hz: Some(165.0),
            gate: true,
            ..MpeVoiceState::default()
        });
        let mut resume_buf = vec![0.0_f32; 4_096];
        gated.render_chunk(&mut resume_buf);
        assert!(rms(&resume_buf[1_024..]) > 0.02);
        assert!(
            release_buf
                .iter()
                .chain(&resume_buf)
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
    }

    #[test]
    fn streaming_arkit_frame_and_slewed_biometrics_modulate_smoothly() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();

        // Default ArkitFaceFrame leaves neutral synthesis bit-exact unchanged.
        let mut baseline = StreamingSynthesizer::new(profile.clone(), config);
        baseline.set_target(Phoneme::Ah, 125.0, false);
        let mut arkit_zero = StreamingSynthesizer::new(profile.clone(), config);
        arkit_zero.set_target(Phoneme::Ah, 125.0, false);
        arkit_zero.set_arkit_frame(ArkitFaceFrame::default());
        let mut out_base = vec![0.0_f32; 2_048];
        let mut out_zero = vec![0.0_f32; 2_048];
        baseline.render_chunk(&mut out_base);
        arkit_zero.render_chunk(&mut out_zero);
        for (a, b) in out_base.iter().zip(&out_zero) {
            assert_eq!(a.to_bits(), b.to_bits(), "ArkitFaceFrame::default diverged");
        }

        // Expressive ARKit frame (cheek puff + smile + nose sneer + tongue out) alters audio smoothly.
        let mut phase_ref = StreamingSynthesizer::new(profile.clone(), config);
        phase_ref.set_target(Phoneme::Ah, 125.0, false);
        let mut expressive = StreamingSynthesizer::new(profile.clone(), config);
        expressive.set_target(Phoneme::Ah, 125.0, false);
        let mut warm_ref = vec![0.0_f32; 1_024];
        let mut warm_expr = vec![0.0_f32; 1_024];
        phase_ref.render_chunk(&mut warm_ref);
        expressive.render_chunk(&mut warm_expr);
        expressive.set_arkit_frame(ArkitFaceFrame {
            jaw_open: 0.75,
            mouth_smile_left: 0.85,
            mouth_smile_right: 0.85,
            cheek_puff: 0.80,
            tongue_out: 0.50,
            nose_sneer_left: 0.70,
            nose_sneer_right: 0.70,
            brow_inner_up: 0.60,
            ..ArkitFaceFrame::default()
        });
        let mut out_ref = vec![0.0_f32; 4_096];
        let mut out_expr = vec![0.0_f32; 4_096];
        phase_ref.render_chunk(&mut out_ref);
        for chunk in out_expr.chunks_mut(512) {
            expressive.render_chunk(chunk);
        }
        assert!(
            out_expr
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        let arkit_jump = (out_expr[0] - warm_expr.last().copied().unwrap_or(0.0)).abs();
        assert!(arkit_jump < 0.25, "click at ARKit transition: {arkit_jump}");
        let diff_rms = (out_expr
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (out_expr.len() as f32))
            .sqrt();
        assert!(
            diff_rms > 0.01,
            "expected ARKit frame to audibly shape output: {diff_rms}"
        );

        // Slewed target biometrics converge over ~35 ms without audio clicks.
        let mut bio_synth = StreamingSynthesizer::new(profile, config);
        bio_synth.set_target(Phoneme::Ah, 125.0, false);
        let mut pre = vec![0.0_f32; 1_024];
        bio_synth.render_chunk(&mut pre);
        let exertion = BiometricState::exertion_preset(1.0);
        bio_synth.set_target_biometrics(exertion);
        let mut slewed = vec![0.0_f32; 12_288]; // ~278 ms (~8 tau)
        for chunk in slewed.chunks_mut(512) {
            bio_synth.render_chunk(chunk);
        }
        let bio_jump = (slewed[0] - pre.last().copied().unwrap_or(0.0)).abs();
        assert!(
            bio_jump < 0.25,
            "click at slewed biometric onset: {bio_jump}"
        );
        assert!(
            slewed
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        assert!(
            (bio_synth.biometrics().heart_rate_bpm - exertion.heart_rate_bpm).abs() < 1.0,
            "expected biometrics to slew to 168 BPM, got {}",
            bio_synth.biometrics().heart_rate_bpm
        );
    }

    #[test]
    fn start_profile_morph_is_zero_seam_and_chunk_invariant_over_512_chunks() {
        let male = SpeakerProfile::neutral_male();
        let female = SpeakerProfile::neutral_female();
        let config = SynthConfig::default();
        let morph_dur_s = 0.25_f32;

        let mut synth = StreamingSynthesizer::new(male.clone(), config);
        synth.set_target(Phoneme::Ah, 120.0, false);

        // Warm up steady male vowel for 4 chunks of 512 samples.
        let mut all = Vec::with_capacity(34 * 512);
        let mut chunk = [0.0_f32; 512];
        for _ in 0..4 {
            synth.render_chunk(&mut chunk);
            all.extend_from_slice(&chunk);
        }

        // Start continuous mid-vowel metamorphosis over 250 ms.
        synth.start_profile_morph(female.clone(), morph_dur_s);
        assert!(synth.is_morphing());

        let mut mid_tract_len = 0.0_f32;
        let mut mid_progress = 0.0_f32;
        for step in 0..30 {
            synth.render_chunk(&mut chunk);
            all.extend_from_slice(&chunk);
            if step == 10 {
                // ~128 ms into 250 ms morph: strictly mid-transition.
                assert!(synth.is_morphing());
                mid_progress = synth.morph_progress();
                mid_tract_len = synth.profile().anatomy.tract_length_cm;
            }
        }

        assert!(
            (0.25..0.75).contains(&mid_progress),
            "expected mid-morph progress near 0.5, got {mid_progress}"
        );
        let lo_len = male
            .anatomy
            .tract_length_cm
            .min(female.anatomy.tract_length_cm);
        let hi_len = male
            .anatomy
            .tract_length_cm
            .max(female.anatomy.tract_length_cm);
        assert!(
            mid_tract_len > lo_len + 0.2 && mid_tract_len < hi_len - 0.2,
            "expected mid-morph tract length strictly between {lo_len} and {hi_len}, got {mid_tract_len}"
        );
        assert!(!synth.is_morphing());
        assert!(
            (synth.profile().anatomy.tract_length_cm - female.anatomy.tract_length_cm).abs() < 1e-4,
            "expected morph to reach exact female tract length"
        );
        assert!(
            (synth.profile().anatomy.pharynx_ratio - female.anatomy.pharynx_ratio).abs() < 1e-4,
            "expected morph to reach exact female pharynx ratio"
        );
        assert!(
            all.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        assert!(rms(&all) > 0.01);

        // Verify zero seam/click discontinuity at every 512-sample chunk boundary across the morph.
        for boundary in (512..all.len()).step_by(512) {
            let jump = (all[boundary] - all[boundary - 1]).abs();
            assert!(
                jump < 0.30,
                "unexpected discontinuity click at boundary {boundary}: {jump}"
            );
        }

        // Verify chunk-size invariance during timed morphing (one big render == 512-sample chunks).
        let mut one_shot = StreamingSynthesizer::new(male, config);
        one_shot.set_target(Phoneme::Ah, 120.0, false);
        let mut warm_one = vec![0.0_f32; 4 * 512];
        one_shot.render_chunk(&mut warm_one);
        one_shot.start_profile_morph(female, morph_dur_s);
        let mut morph_one = vec![0.0_f32; 30 * 512];
        one_shot.render_chunk(&mut morph_one);
        for (a, b) in all[4 * 512..].iter().zip(&morph_one) {
            assert!(
                (a - b).abs() < 1e-6,
                "timed morph chunk-size divergence: {a} vs {b}"
            );
        }
    }

    fn streaming_heap_snapshot(synth: &StreamingSynthesizer) -> [(usize, usize); 16] {
        let tract_fps = synth.tract.heap_fingerprints();
        let mut all = [(0usize, 0usize); 16];
        all[0] = (
            synth.profile.name.as_ptr() as usize,
            synth.profile.name.capacity(),
        );
        all[1] = (
            synth.target_profile.name.as_ptr() as usize,
            synth.target_profile.name.capacity(),
        );
        all[2] = (
            synth.target_areas.as_ptr() as usize,
            synth.target_areas.capacity(),
        );
        all[3..16].copy_from_slice(&tract_fps);
        all
    }

    #[test]
    fn webaudio_128_quantum_preserves_heap_pointers_and_realtime_budget() {
        use crate::synth::GlottisKind;

        const QUANTUM: usize = 128;
        const QUANTA: usize = 300; // 38,400 samples = 0.80 s @ 48 kHz
        const SR_HZ: u32 = 48_000;
        let phonemes = [
            Phoneme::Ah,
            Phoneme::Ee,
            Phoneme::S,
            Phoneme::M,
            Phoneme::Oh,
            Phoneme::Er,
        ];

        for (tract_model, glottis) in [
            (TractModel::Formant, GlottisKind::Lf),
            (TractModel::Waveguide, GlottisKind::TwoMass),
        ] {
            let cfg = SynthConfig {
                sample_rate: SR_HZ,
                tract_model,
                glottis,
                ..SynthConfig::default()
            };
            let mut synth = StreamingSynthesizer::new(SpeakerProfile::neutral_male(), cfg);
            synth.set_target(Phoneme::Ah, 125.0, false);
            synth.start_profile_morph(SpeakerProfile::neutral_female(), 0.35);

            // Snapshot every internal heap pointer & capacity BEFORE entering the audio callback loop.
            let baseline_heap = streaming_heap_snapshot(&synth);
            let mut mono_quantum = [0.0_f32; QUANTUM];
            let mut stereo_quantum = [[0.0_f32; 2]; QUANTUM];

            let t0 = std::time::Instant::now();
            for q in 0..QUANTA {
                // Exercise zero-alloc live controller mutations mid-stream across morph start -> end.
                if q % 25 == 0 {
                    synth.set_target_phoneme(phonemes[(q / 25) % phonemes.len()]);
                }
                if q == 40 {
                    synth.set_mpe_state(MpeVoiceState {
                        note_hz: Some(165.0),
                        pitch_bend_semitones: 1.5,
                        pressure: 0.72,
                        slide_cc74: 0.68,
                        vibrato_mod: 0.35,
                        gate: true,
                    });
                }
                if q == 90 {
                    synth.set_arkit_frame(ArkitFaceFrame {
                        jaw_open: 0.65,
                        mouth_smile_left: 0.5,
                        mouth_smile_right: 0.5,
                        cheek_puff: 0.3,
                        ..ArkitFaceFrame::default()
                    });
                    synth.set_target_biometrics(BiometricState::exertion_preset(0.6));
                }
                if q % 2 == 0 {
                    synth.render_chunk(&mut mono_quantum);
                    assert!(
                        mono_quantum
                            .iter()
                            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
                    );
                } else {
                    synth.render_chunk_binaural(&mut stereo_quantum);
                    assert!(
                        stereo_quantum
                            .iter()
                            .flatten()
                            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
                    );
                }
                assert_eq!(
                    streaming_heap_snapshot(&synth),
                    baseline_heap,
                    "heap buffer reallocation detected at quantum {q} ({tract_model:?}/{glottis:?})"
                );
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            let audio_s = (QUANTUM * QUANTA) as f64 / f64::from(SR_HZ);
            let rtf = audio_s / elapsed_s.max(1e-9);
            eprintln!(
                "[webaudio 128-sample quantum {tract_model:?}+{glottis:?}] {:.1} us/quantum ({:.1}x real-time)",
                (elapsed_s * 1e6) / (QUANTA as f64),
                rtf
            );
            // Hard WebAudio real-time budget: < 50% of the 2.67 ms 128-sample quantum in release
            // (>= 2.0x real-time across shared CI runners), relaxed for unoptimized `-O0` debug builds.
            let min_rtf = if cfg!(debug_assertions) { 0.2 } else { 2.0 };
            assert!(
                rtf >= min_rtf,
                "streaming audio loop fell below real-time budget ({tract_model:?}+{glottis:?}): {rtf:.2}x < {min_rtf:.2}x"
            );
        }
    }
}
