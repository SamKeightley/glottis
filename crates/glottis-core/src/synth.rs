//! High-level physical speech synthesizer orchestrating prosody, director acting curves,
//! respiratory lung biomechanics, multi-speed gestural articulators, two-way coupled
//! vocal folds, in-tract aeroacoustics, and 4-radiator spatial physics.

use std::collections::VecDeque;

use crate::acoustic_frame::{AcousticFrame, FRAME_HOP_S};
use crate::aero::{JetIncisorAero, OralPressureChamber};
use crate::area_tables::{
    AreaSpringBank, MRI_SEGMENTS, VowelSubstrate, blend_anticipatory_closure, consonant_gesture,
    mri_area_table, resample_custom_mri_area_with_anatomy, resample_mri_area_with_anatomy,
};
use crate::articulator::{ArticulatorBank, ArticulatorTarget};
use crate::biometrics::{
    AccentPreset, ArticulatorySetting, BiometricState, accent_velum_bias,
    apply_articulatory_setting, apply_jaw_clench, cardiac_modulation, hydration_effects,
};
use crate::diphone::{DiphoneBank, utterance_to_diphone_targets};
use crate::director::{DirectorState, DirectorTrack};
use crate::formant::{FormantFrame, FormantTract, IntraCycleCoupling, OversampleDecimator};
use crate::glottis::{
    ContinuumGlottis, GlottalControl, GlottalCycleState, GlottalOutput, GlottalVoiceQuality,
    TwoMassGlottis,
};
use crate::gtrack::{DEFAULT_TRACK_HOP_S, GlottisTrack};
use crate::lf_glottis::{GlottalManifold, GlottalWavetable, GlottalWavetableBank, LfGlottis};
use crate::lungs::{LungModel, NonSpeechKind, evaluate_non_speech};
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{
    Allophone, ArticulationPhase, Phoneme, Utterance, VocalEventKind, schedule_utterance,
};
use crate::qta::build_qta_targets_from_scheduled;
use crate::rng::Rng;
use crate::spatial::{
    BinauralConfig, BinauralSpatializer, MicProfileFilter, OralMicroAcoustics, SpatialConfig,
    SpatialRadiator, lombard_effort_offsets,
};
use crate::timbre::TimbreEq;
use crate::tract::{
    DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, TractNoiseInjection, VocalTract,
};
use crate::vocoder::{VocoderSynthOptions, synthesize_world_frames};

/// Selects which vocal-tract acoustic solver renders the output speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TractModel {
    /// Klatt (1980 / KLSYN88) + Holmes–Mattingly–Shearme cascade–parallel physical formant
    /// synthesizer driven by exact analytical Fant LF / two-mass / continuum glottal flow
    /// derivatives (default for maximum human speech clarity and zero waveguide burst ringing).
    #[default]
    Formant,
    /// 1D branched Kelly–Lochbaum transmission-line waveguide with Sondhi–Schroeter yielding
    /// metamaterial walls and 42-segment subglottal trachea (exact parity with `glottis-gpu`).
    Waveguide,
    /// Story–Titze sensitivity-locked physical 44-segment Kelly–Lochbaum waveguide continuously
    /// locking cross-sectional areas onto exact `F1/F2/F3` formant targets with bidirectional
    /// subglottal–supraglottal acoustic feedback.
    HybridWaveguide,
}

/// Selects which vocal-fold excitation model drives the vocal tract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlottisKind {
    /// Fant's `Rd`-parameterized Liljencrants–Fant glottal pulse (exact `F0`, crisp upper harmonics).
    #[default]
    Lf,
    /// Self-oscillating Ishizaka–Flanagan / Story–Titze 3-mass asymmetric coupled vocal-fold solver.
    TwoMass,
    /// 2D 12-strip anterior-to-posterior Titze–Hunter elastic vocal-fold continuum ribbon solver
    /// with longitudinal mucosal-wave zippering and Strouhal vortex-shedding dipole jet.
    Continuum,
}

/// Internal runtime glottal source dispatching to [`LfGlottis`], [`TwoMassGlottis`], or
/// [`ContinuumGlottis`].
#[derive(Debug, Clone)]
pub(crate) enum GlottisSource {
    Lf(LfGlottis),
    TwoMass(TwoMassGlottis),
    Continuum(Box<ContinuumGlottis>),
}

impl GlottisSource {
    #[must_use]
    pub(crate) fn new(kind: GlottisKind) -> Self {
        match kind {
            GlottisKind::Lf => Self::Lf(LfGlottis::new()),
            GlottisKind::TwoMass => Self::TwoMass(TwoMassGlottis::new()),
            GlottisKind::Continuum => Self::Continuum(Box::default()),
        }
    }

    #[inline]
    pub(crate) fn set_tract_f1_hz(&mut self, f1_hz: f32) {
        match self {
            Self::Lf(g) => g.set_tract_f1_hz(f1_hz),
            Self::TwoMass(g) => g.set_tract_f1_hz(f1_hz),
            Self::Continuum(g) => g.set_tract_f1_hz(f1_hz),
        }
    }

    #[inline]
    pub(crate) fn set_epilarynx_inertance(&mut self, inertance_scale: f32) {
        match self {
            Self::Lf(g) => g.set_epilarynx_inertance(inertance_scale),
            Self::TwoMass(g) => g.set_epilarynx_inertance(inertance_scale),
            Self::Continuum(g) => g.set_epilarynx_inertance(inertance_scale),
        }
    }

    #[inline]
    pub(crate) fn set_voice_quality(&mut self, quality: GlottalVoiceQuality) {
        match self {
            Self::Lf(g) => g.set_voice_quality(quality),
            Self::TwoMass(g) => g.set_voice_quality(quality),
            Self::Continuum(g) => g.set_voice_quality(quality),
        }
    }

    #[inline]
    pub(crate) fn set_subglottal_bwd_pa(&mut self, pressure_pa: f32) {
        match self {
            Self::Lf(g) => g.set_subglottal_bwd_pa(pressure_pa),
            Self::TwoMass(g) => g.set_subglottal_bwd_pa(pressure_pa),
            Self::Continuum(g) => g.set_subglottal_bwd_pa(pressure_pa),
        }
    }

    #[inline]
    pub(crate) fn set_kargyraa_depth(&mut self, depth: f32) {
        if let Self::Lf(g) = self {
            g.set_kargyraa_depth(depth);
        }
    }

    #[inline]
    pub(crate) fn set_syrinx_second_ratio(&mut self, ratio: f32) {
        if let Self::Lf(g) = self {
            g.set_syrinx_second_ratio(ratio);
        }
    }

    #[inline]
    pub(crate) fn set_wavetable_manifold(&mut self, manifold: &GlottalManifold) {
        if let Self::Lf(g) = self {
            g.set_wavetable_manifold(manifold);
        }
    }

    #[inline]
    pub(crate) fn clear_wavetable_manifold(&mut self) {
        if let Self::Lf(g) = self {
            g.clear_wavetable_manifold();
        }
    }

    #[inline]
    pub(crate) fn last_cycle_state(&self) -> GlottalCycleState {
        match self {
            Self::Lf(g) => g.last_cycle_state(),
            Self::TwoMass(g) => g.last_cycle_state(),
            Self::Continuum(g) => g.last_cycle_state(),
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
            Self::Continuum(g) => g.step(control, anatomy, habits, rng, dt),
        }
    }
}

/// Configuration for [`Synthesizer`].
#[derive(Debug, Clone, Copy)]
pub struct SynthConfig {
    /// Output sample rate in Hz (e.g., `44_100`, `48_000`, or `96_000`).
    pub sample_rate: u32,
    /// Deterministic RNG seed for reproducible aeroacoustic noise and micro-jitter.
    pub seed: u64,
    /// Glottal excitation model (`Lf` by default for crisp intelligibility & exact `F0`).
    pub glottis: GlottisKind,
    /// Physical vocal-tract solver (`Formant` by default for crisp human speech intelligibility;
    /// `Waveguide` for 1D Kelly–Lochbaum transmission-line acoustics).
    pub tract_model: TractModel,
    /// Internal physics oversampling factor for the high-resolution formant engine (`1`, `2`, or
    /// `4`; default `2` = `88.2 / 96 / 192 kHz` internal glottal + 8-formant physics with
    /// 4th-order Butterworth anti-aliasing decimation).
    pub oversample: u32,
    /// Global Klatt & Klatt (1990) glottal voice-quality overrides (`OQ`, `SQ`, `TL` spectral
    /// tilt in dB at 3 kHz, and creaky glottalization).
    pub voice_quality: GlottalVoiceQuality,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            seed: 0x676C_6F74_7469_7301,
            glottis: GlottisKind::Lf,
            tract_model: TractModel::Formant,
            oversample: 2,
            voice_quality: GlottalVoiceQuality::default(),
        }
    }
}

/// Complete CPU reference physical vocal-tract synthesizer.
#[derive(Debug, Clone)]
pub struct Synthesizer {
    config: SynthConfig,
    profile: SpeakerProfile,
    head_motion_depth: f32,
    kargyraa_depth: f32,
    overtone_lock_hz: Option<f32>,
    overtone_lock_strength: f32,
    syrinx_ratio_2: f32,
    morph_target: Option<SpeakerProfile>,
    glottal_manifold: Option<GlottalManifold>,
    vowel_table: crate::vowel_table::SpeakerVowelTable,
    consonant_table: crate::consonant_table::SpeakerConsonantTable,
}

impl Synthesizer {
    /// Creates a new synthesizer for the given [`SpeakerProfile`] and [`SynthConfig`].
    #[must_use]
    pub const fn new(profile: SpeakerProfile, config: SynthConfig) -> Self {
        Self {
            config,
            profile,
            head_motion_depth: 0.0,
            kargyraa_depth: 0.0,
            overtone_lock_hz: None,
            overtone_lock_strength: 0.0,
            syrinx_ratio_2: 0.0,
            morph_target: None,
            glottal_manifold: None,
            vowel_table: crate::vowel_table::SpeakerVowelTable::empty(),
            consonant_table: crate::consonant_table::SpeakerConsonantTable::empty(),
        }
    }

    /// Speaks vowels from the formant table stored in the loaded profile.
    #[must_use]
    pub fn with_vowel_table(mut self, table: crate::vowel_table::SpeakerVowelTable) -> Self {
        self.vowel_table = table;
        self
    }

    /// Speaks fricatives from the spectrum table stored in the loaded profile.
    #[must_use]
    pub fn with_consonant_table(
        mut self,
        table: crate::consonant_table::SpeakerConsonantTable,
    ) -> Self {
        self.consonant_table = table;
        self
    }

    /// Enables opt-in 6-DOF dynamic studio head-motion sway, emphasis nods, and moving near-field
    /// micro-reflection physics (`depth` clamped to `0.0..=1.0`, default `0.0`).
    #[must_use]
    pub fn with_head_motion_depth(mut self, depth: f32) -> Self {
        self.head_motion_depth = if depth.is_finite() {
            depth.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets Tuvan `Kargyraa` ventricular false-fold period-2 (`F0/2`) subharmonic throat-singing
    /// depth (`depth` clamped to `0.0..=1.0`, default `0.0`).
    #[must_use]
    pub fn with_kargyraa_depth(mut self, depth: f32) -> Self {
        self.kargyraa_depth = if depth.is_finite() {
            depth.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Configures Tuvan `Sygit` / `Khoomei` whistle-overtone locking (`target_hz` in
    /// `400.0..=6_000.0`, `strength` in `0.0..=1.0`; `None` or `0.0` disables).
    #[must_use]
    pub fn with_overtone_lock(mut self, target_hz: Option<f32>, strength: f32) -> Self {
        self.overtone_lock_hz = target_hz
            .filter(|hz| hz.is_finite() && *hz >= 400.0)
            .map(|hz| hz.clamp(400.0, 6_000.0));
        self.overtone_lock_strength = if self.overtone_lock_hz.is_some() && strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Configures a third independent avian syrinx harmonic ratio (`> 0.05` runs a 3-voice
    /// polyphonic vocal chord; `<= 0.05` disables).
    #[must_use]
    pub fn with_syrinx_second_ratio(mut self, ratio: f32) -> Self {
        self.syrinx_ratio_2 = if ratio.is_finite() && ratio > 0.05 {
            ratio.clamp(0.05, 4.0)
        } else {
            0.0
        };
        self
    }

    /// Enables continuous perceptually uniform voice metamorphosis from [`Self::profile`] into
    /// `target` across the full utterance duration via [`SpeakerProfile::morph_perceptual`].
    #[must_use]
    pub fn with_morph_target(mut self, target: SpeakerProfile) -> Self {
        self.morph_target = Some(target);
        self
    }

    /// Attaches an explicit living multi-cycle [`GlottalManifold`] overriding both wavetable
    /// banks and the default profile manifold.
    #[must_use]
    pub fn with_glottal_manifold(mut self, manifold: GlottalManifold) -> Self {
        self.glottal_manifold = Some(manifold);
        self
    }

    /// Configures living multi-cycle glottal manifold / wavetable bank precedence, `Kargyraa`
    /// subharmonic depth, and third avian syrinx chord ratio on `glottis`.
    fn configure_glottis(
        &self,
        glottis: &mut GlottisSource,
        wavetable_bank: Option<&GlottalWavetableBank>,
    ) {
        if matches!(glottis, GlottisSource::Lf(_)) {
            if let Some(ref manifold) = self.glottal_manifold {
                glottis.set_wavetable_manifold(manifold);
            } else if let Some(bank) = wavetable_bank
                && let GlottisSource::Lf(lf) = glottis
            {
                lf.set_wavetable_bank(*bank);
            } else if let Some(manifold) = GlottalManifold::for_profile(&self.profile) {
                glottis.set_wavetable_manifold(&manifold);
            }
        }
        glottis.set_kargyraa_depth(self.kargyraa_depth);
        glottis.set_syrinx_second_ratio(self.syrinx_ratio_2);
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
        self.synthesize_directed(utterance, None, SpatialConfig::default(), None)
    }

    /// Synthesizes an [`Utterance`] using an optional single-cycle LPC inverse-filtered
    /// [`GlottalWavetable`] harvested from a reference voice recording.
    #[must_use]
    pub fn synthesize_with_wavetable(
        &self,
        utterance: &Utterance,
        wavetable: Option<GlottalWavetable>,
    ) -> Vec<f32> {
        let bank = wavetable.map(|wt| GlottalWavetableBank {
            soft: wt,
            modal: wt,
            pressed: wt,
        });
        self.synthesize_directed(utterance, None, SpatialConfig::default(), bank)
    }

    /// Synthesizes an [`Utterance`] using an effort-indexed [`GlottalWavetableBank`]
    /// (`soft` / `modal` / `pressed`) crossfaded smoothly with instantaneous vocal effort.
    #[must_use]
    pub fn synthesize_with_wavetable_bank(
        &self,
        utterance: &Utterance,
        bank: Option<GlottalWavetableBank>,
    ) -> Vec<f32> {
        self.synthesize_directed(utterance, None, SpatialConfig::default(), bank)
    }

    /// Full Phase A + Phase B synthesis entrypoint with optional continuous [`DirectorTrack`],
    /// 4-radiator [`SpatialConfig`], and effort-indexed [`GlottalWavetableBank`].
    #[must_use]
    pub fn synthesize_directed(
        &self,
        utterance: &Utterance,
        director: Option<&DirectorTrack>,
        spatial_cfg: SpatialConfig,
        wavetable_bank: Option<GlottalWavetableBank>,
    ) -> Vec<f32> {
        self.synthesize_full(
            utterance,
            director,
            spatial_cfg,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            0.0,
            wavetable_bank,
        )
    }

    /// Full Phase A–D mono synthesis entrypoint with continuous [`DirectorTrack`], 4-radiator
    /// [`SpatialConfig`], physiological [`BiometricState`] (sinus congestion, jaw clench,
    /// hydration, cardiac BPM, adrenaline, shiver), biomechanical [`ArticulatorySetting`] accent
    /// posture, cranial bone-conduction `self_voice_mix`, and effort-indexed
    /// [`GlottalWavetableBank`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_full(
        &self,
        utterance: &Utterance,
        director: Option<&DirectorTrack>,
        spatial_cfg: SpatialConfig,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        self_voice_mix: f32,
        wavetable_bank: Option<GlottalWavetableBank>,
    ) -> Vec<f32> {
        let mut mono = Vec::new();
        self.synthesize_pipeline(
            utterance,
            director,
            spatial_cfg,
            None,
            biometrics,
            accent,
            self_voice_mix,
            wavetable_bank.as_ref(),
            Some(&mut mono),
            None,
        );
        normalize_mono_loudness(&mut mono, self.config.sample_rate.max(8_000) as f32);
        mono
    }

    /// Synthesizes mono speech from an [`Utterance`] by playing back the speaker's own recorded
    /// waveforms from a [`crate::psola::WaveformPool`] (`.gwav`) synchronized with `bank`, using
    /// unbroken contiguous multi-phone runs, GCI-synchronous `TD-PSOLA` pitch/duration control,
    /// and phase-aligned `WSOLA` splices instead of a parametric vocoder.
    #[must_use]
    pub fn synthesize_with_diphone_bank_psola(
        &self,
        utterance: &Utterance,
        bank: &DiphoneBank,
        pool: &crate::psola::WaveformPool,
    ) -> Vec<f32> {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        if scheduled.is_empty() {
            return Vec::new();
        }
        let sample_rate = self.config.sample_rate.max(8_000);
        let mut working_profile = self.profile.clone();
        working_profile.habits.speaking_rate =
            (working_profile.habits.speaking_rate * 0.78).clamp(0.45, 2.2);
        let qta_contour = build_qta_targets_from_scheduled(&scheduled, &working_profile.habits);
        let targets = utterance_to_diphone_targets(utterance, &scheduled);
        let mut mono = crate::psola::synthesize_diphone_psola(
            bank,
            pool,
            &targets,
            &qta_contour,
            &working_profile,
            sample_rate,
            self.config.seed,
        );
        normalize_mono_loudness(&mut mono, sample_rate as f32);
        mono
    }

    /// Full Phase A–D 3D binaural stereo synthesis rendering `[left, right]` frames via
    /// Woodworth spherical-head ITD, near-field-modulated frequency-dependent head-shadow ILD,
    /// pinna elevation cues, speaker directivity, and diotic cranial bone-conduction self-voice.
    #[must_use]
    pub fn synthesize_binaural(
        &self,
        utterance: &Utterance,
        director: Option<&DirectorTrack>,
        binaural_cfg: BinauralConfig,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        wavetable_bank: Option<GlottalWavetableBank>,
    ) -> Vec<[f32; 2]> {
        let spatial_cfg = SpatialConfig {
            head_angle_deg: binaural_cfg.head_turn_deg,
            mic_distance_m: binaural_cfg.distance_m,
            proximity_enable: binaural_cfg.proximity_enable,
            oral_micro_transients: true,
        };
        let mut stereo = Vec::new();
        self.synthesize_pipeline(
            utterance,
            director,
            spatial_cfg,
            Some(binaural_cfg),
            biometrics,
            accent,
            binaural_cfg.self_voice_mix,
            wavetable_bank.as_ref(),
            None,
            Some(&mut stereo),
        );
        normalize_stereo_loudness(&mut stereo, self.config.sample_rate.max(8_000) as f32);
        stereo
    }

    /// Synthesizes mono speech from an [`Utterance`] using a strictly non-AI multi-variant
    /// [`DiphoneBank`] (`.gbank`), Viterbi unit selection, pure-DSP WORLD spectral resynthesis
    /// with non-uniform Fant VTLN anatomical sculpting, 4-radiator spatial physics, microphone
    /// capsule voicing, and look-ahead studio loudness mastering.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_with_diphone_bank(
        &self,
        utterance: &Utterance,
        bank: &DiphoneBank,
        director: Option<&DirectorTrack>,
        spatial_cfg: SpatialConfig,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        self_voice_mix: f32,
    ) -> Vec<f32> {
        let mut mono = Vec::new();
        self.synthesize_diphone_pipeline(
            utterance,
            bank,
            director,
            spatial_cfg,
            None,
            biometrics,
            accent,
            self_voice_mix,
            Some(&mut mono),
            None,
        );
        normalize_mono_loudness(&mut mono, self.config.sample_rate.max(8_000) as f32);
        mono
    }

    /// Synthesizes 3D binaural stereo speech (`[left, right]`) from an [`Utterance`] using a
    /// strictly non-AI multi-variant [`DiphoneBank`] (`.gbank`) and WORLD Fant VTLN resynthesis
    /// followed by Woodworth spherical-head ITD, head-shadow ILD, pinna elevation cues,
    /// cranial self-voice bone conduction, and stereo-linked loudness mastering.
    #[must_use]
    pub fn synthesize_binaural_with_diphone_bank(
        &self,
        utterance: &Utterance,
        bank: &DiphoneBank,
        director: Option<&DirectorTrack>,
        binaural_cfg: BinauralConfig,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
    ) -> Vec<[f32; 2]> {
        let spatial_cfg = SpatialConfig {
            head_angle_deg: binaural_cfg.head_turn_deg,
            mic_distance_m: binaural_cfg.distance_m,
            proximity_enable: binaural_cfg.proximity_enable,
            oral_micro_transients: true,
        };
        let mut stereo = Vec::new();
        self.synthesize_diphone_pipeline(
            utterance,
            bank,
            director,
            spatial_cfg,
            Some(binaural_cfg),
            biometrics,
            accent,
            binaural_cfg.self_voice_mix,
            None,
            Some(&mut stereo),
        );
        normalize_stereo_loudness(&mut stereo, self.config.sample_rate.max(8_000) as f32);
        stereo
    }

    /// Shared mono/binaural diphone-bank synthesis pipeline connecting scheduled prosody, Xu qTA
    /// intonation, Viterbi unit selection, WORLD Fant VTLN vocoding, and spatial/mic mastering.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn synthesize_diphone_pipeline(
        &self,
        utterance: &Utterance,
        bank: &DiphoneBank,
        director: Option<&DirectorTrack>,
        spatial_cfg: SpatialConfig,
        binaural_cfg: Option<BinauralConfig>,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        self_voice_mix: f32,
        mut mono_out: Option<&mut Vec<f32>>,
        mut stereo_out: Option<&mut Vec<[f32; 2]>>,
    ) {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        if scheduled.is_empty() {
            return;
        }
        let sample_rate = self.config.sample_rate.max(8_000);
        let sample_rate_hz = sample_rate as f32;
        let base_bio = biometrics.clamped();
        let base_accent = accent.clamped();
        let active_self_voice = if self_voice_mix.is_finite() {
            self_voice_mix.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Resolve utterance-level acting / Lombard vocal-effort modifications cleanly onto a
        // working SpeakerProfile so VTLN larynx height, twang, gravel, and F0 respond physically.
        let (lombard_effort, lombard_f0_st, lombard_twang) =
            lombard_effort_offsets(spatial_cfg.mic_distance_m);
        let mut dir_summary = director.map_or_else(DirectorState::neutral, |tr| tr.evaluate(0.0));
        dir_summary.effort = (dir_summary.effort + lombard_effort).clamp(0.0, 1.0);
        dir_summary.epilarynx_twang_offset =
            (dir_summary.epilarynx_twang_offset + lombard_twang).clamp(-0.5, 1.0);
        let mut working_profile = dir_summary.apply_to_profile(&self.profile);
        // Natural conversational narration tempo calibration for diphone synthesis (~3.8–4.2
        // syllables/sec matching real human ground-truth recordings instead of rushed 5.8+ syl/s).
        working_profile.habits.speaking_rate =
            (working_profile.habits.speaking_rate * 0.78).clamp(0.45, 2.2);
        if lombard_f0_st > 1e-3 {
            working_profile.habits.base_f0_hz = (working_profile.habits.base_f0_hz
                * 2.0_f32.powf(lombard_f0_st / 12.0))
            .clamp(35.0, 680.0);
        }

        // Apply optional Klatt spectral-tilt / open-quotient overrides onto Rd & breathiness.
        if self.config.voice_quality.tilt_db > 0.05 {
            working_profile.habits.glottal_rd = (working_profile.habits.glottal_rd
                + self.config.voice_quality.tilt_db * 0.03)
                .clamp(0.3, 2.7);
        }
        if let Some(oq) = self.config.voice_quality.oq_override {
            working_profile.habits.glottal_rd =
                (working_profile.habits.glottal_rd + (oq - 0.55) * 1.4).clamp(0.3, 2.7);
        }

        let qta_contour = build_qta_targets_from_scheduled(&scheduled, &working_profile.habits);
        let targets = utterance_to_diphone_targets(utterance, &scheduled);
        let mut frames: Vec<AcousticFrame> =
            bank.synthesize_diphone_track(&targets, &qta_contour, &working_profile);
        if frames.is_empty() {
            return;
        }

        // Apply per-frame continuous director curves (effort, whisper, sing pitch) and inline
        // `[whisper]` spans directly onto the 5 ms AcousticFrame stream.
        let mut sched_idx = 0usize;
        for (f_idx, frame) in frames.iter_mut().enumerate() {
            let t_s = (f_idx as f32 + 0.5) * FRAME_HOP_S;
            while sched_idx + 1 < scheduled.len() && scheduled[sched_idx].end_s <= t_s {
                sched_idx += 1;
            }
            let active_sched = &scheduled[sched_idx];
            let dir_t = director.map(|tr| tr.evaluate(t_s));

            let is_whisper = active_sched.whisper
                || dir_t.is_some_and(|st| st.effort < 0.22 && st.register_tension < -0.35);
            if is_whisper {
                frame.voiced = false;
                frame.f0_hz = 0.0;
                frame.ap = [1.0; crate::acoustic_frame::AP_BANDS];
                frame.log_energy = (frame.log_energy - 0.55).max(-13.8);
                continue;
            }

            if let Some(st) = dir_t {
                if let Some(sing_hz) = st.sing_f0_hz
                    && frame.voiced
                {
                    frame.f0_hz = sing_hz.clamp(40.0, 950.0);
                }
                let eff_gain = (st.effort - 0.50) * 0.45;
                if frame.log_energy > -12.5 {
                    frame.log_energy = (frame.log_energy + eff_gain).clamp(-13.8, 0.2);
                }
            }
        }

        let vocoder_opts = VocoderSynthOptions {
            sample_rate,
            seed: self.config.seed,
            kargyraa_depth: self.kargyraa_depth,
            syrinx_ratio: working_profile.anatomy.syrinx_ratio,
            syrinx_second_ratio: self.syrinx_ratio_2,
            overtone_lock_hz: self.overtone_lock_hz,
            overtone_lock_strength: self.overtone_lock_strength,
        };
        let raw_mono = synthesize_world_frames(
            &frames,
            &bank.meta,
            &working_profile,
            base_bio,
            base_accent,
            vocoder_opts,
        );
        if raw_mono.is_empty() {
            return;
        }

        // Split the resynthesized speech transparently into lip/throat/chest radiators
        // (`lip + throat + chest == sample` identically on-axis, while off-axis head turns,
        // cranial bone conduction, and 3D binaural spatialization behave physically).
        let a_chest = 1.0 - (-std::f32::consts::TAU * 220.0 / sample_rate_hz).exp();
        let a_throat = 1.0 - (-std::f32::consts::TAU * 650.0 / sample_rate_hz).exp();
        let mut lp_chest = 0.0_f32;
        let mut lp_throat = 0.0_f32;

        let mut spatial_radiator = SpatialRadiator::new();
        spatial_radiator.set_head_motion_depth(self.head_motion_depth);
        let mut binaural_spatializer = BinauralSpatializer::new();
        let mut mic_filter_l = MicProfileFilter::new();
        let mut mic_filter_r = MicProfileFilter::new();

        if let Some(ref mut buf) = mono_out {
            buf.reserve(raw_mono.len());
        }
        if let Some(ref mut buf) = stereo_out {
            buf.reserve(raw_mono.len());
        }

        for &sample in &raw_mono {
            lp_chest += (sample - lp_chest) * a_chest;
            lp_throat += (sample - lp_throat) * a_throat;
            let chest = lp_chest * 0.10;
            let throat = lp_throat * 0.08;
            let lip = sample - chest - throat;
            let rad = crate::tract::TractRadiation {
                mono: sample,
                lip,
                nostril: 0.0,
                throat,
                chest,
                supraglottal_bwd: 0.0,
            };

            if let (Some(buf), Some(b_cfg)) = (stereo_out.as_deref_mut(), binaural_cfg) {
                let [l, r] = binaural_spatializer.process(rad, b_cfg, sample_rate_hz);
                buf.push([
                    mic_filter_l.process(l, working_profile.anatomy.mic_profile, sample_rate_hz),
                    mic_filter_r.process(r, working_profile.anatomy.mic_profile, sample_rate_hz),
                ]);
            } else if let Some(buf) = mono_out.as_deref_mut() {
                let spatial_sample = spatial_radiator.process_with_self_voice(
                    rad,
                    spatial_cfg,
                    active_self_voice,
                    sample_rate_hz,
                );
                buf.push(mic_filter_l.process(
                    spatial_sample,
                    working_profile.anatomy.mic_profile,
                    sample_rate_hz,
                ));
            }
        }
    }

    /// Compiles an [`Utterance`] into a dense `2 ms` editable [`GlottisTrack`] (`.gtrack`)
    /// containing exact `F0`, 8-formant/bandwidth trajectories, Klatt `OQ`/`SQ`/`TL`, VISC vowel
    /// motion, coarticulated clusters, and glottalization curves.
    #[must_use]
    pub fn compile_track(
        &self,
        utterance: &Utterance,
        director: Option<&DirectorTrack>,
    ) -> GlottisTrack {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        let qta_contour = build_qta_targets_from_scheduled(&scheduled, &self.profile.habits);
        GlottisTrack::compile(
            &scheduled,
            &qta_contour,
            &self.profile,
            director,
            DEFAULT_TRACK_HOP_S,
        )
    }

    /// Synthesizes mono audio directly from an edited `2 ms` [`GlottisTrack`] (`.gtrack`) using
    /// the active speaker anatomy, oversampling factor, biometrics, accent, and spatial rig.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_from_track(
        &self,
        track: &GlottisTrack,
        spatial_cfg: SpatialConfig,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        self_voice_mix: f32,
        wavetable_bank: Option<GlottalWavetableBank>,
    ) -> Vec<f32> {
        let mut mono = Vec::new();
        self.synthesize_track_pipeline(
            track,
            spatial_cfg,
            None,
            biometrics,
            accent,
            self_voice_mix,
            wavetable_bank.as_ref(),
            Some(&mut mono),
            None,
        );
        normalize_mono_loudness(&mut mono, self.config.sample_rate.max(8_000) as f32);
        mono
    }

    /// Synthesizes 3D stereo binaural audio directly from an edited `2 ms` [`GlottisTrack`].
    #[must_use]
    pub fn synthesize_from_track_binaural(
        &self,
        track: &GlottisTrack,
        binaural_cfg: BinauralConfig,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        wavetable_bank: Option<GlottalWavetableBank>,
    ) -> Vec<[f32; 2]> {
        let spatial_cfg = SpatialConfig {
            head_angle_deg: binaural_cfg.head_turn_deg,
            mic_distance_m: binaural_cfg.distance_m,
            proximity_enable: binaural_cfg.proximity_enable,
            oral_micro_transients: true,
        };
        let mut stereo = Vec::new();
        self.synthesize_track_pipeline(
            track,
            spatial_cfg,
            Some(binaural_cfg),
            biometrics,
            accent,
            binaural_cfg.self_voice_mix,
            wavetable_bank.as_ref(),
            None,
            Some(&mut stereo),
        );
        normalize_stereo_loudness(&mut stereo, self.config.sample_rate.max(8_000) as f32);
        stereo
    }

    /// Core high-resolution pipeline rendering a [`GlottisTrack`] with `1×/2×/4×` oversampling,
    /// intra-cycle `ΔB1(φ)/ΔB2(φ)` & subglottal coupling, biometrics, accents, and spatial audio.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn synthesize_track_pipeline(
        &self,
        track: &GlottisTrack,
        spatial_cfg: SpatialConfig,
        binaural_cfg: Option<BinauralConfig>,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        self_voice_mix: f32,
        wavetable_bank: Option<&GlottalWavetableBank>,
        mut mono_out: Option<&mut Vec<f32>>,
        mut stereo_out: Option<&mut Vec<[f32; 2]>>,
    ) {
        if track.frames.is_empty()
            || !track.duration_s.is_finite()
            || track.duration_s <= 0.0
            || track.duration_s > 3600.0
        {
            return;
        }
        let sample_rate = self.config.sample_rate.clamp(8_000, 192_000);
        let sample_rate_hz = sample_rate as f32;
        let dt = 1.0 / sample_rate_hz;
        let oversample = resolve_oversample(self.config.oversample);
        let sub_sr = sample_rate_hz * (oversample as f32);
        let sub_dt = 1.0 / sub_sr;
        let max_samples = (sample_rate as usize).saturating_mul(3600);
        let total_samples = ((track.duration_s * sample_rate_hz).ceil() as usize).min(max_samples);

        if let Some(ref mut buf) = mono_out {
            buf.reserve(total_samples);
        }
        if let Some(ref mut buf) = stereo_out {
            buf.reserve(total_samples);
        }

        let base_bio = biometrics.clamped();
        let base_accent = accent.clamped();
        let active_self_voice = if self_voice_mix.is_finite() {
            self_voice_mix.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut rng = Rng::new(self.config.seed);
        let mut glottis = GlottisSource::new(self.config.glottis);
        self.configure_glottis(&mut glottis, wavetable_bank);
        let mut lungs = LungModel::new();
        let mut formant_engine = FormantTract::new();
        formant_engine.set_overtone_lock(self.overtone_lock_hz, self.overtone_lock_strength);
        formant_engine.set_vowel_table(self.vowel_table);
        formant_engine.set_consonant_table(self.consonant_table);
        let mut dec_lip = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut dec_nostril = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut dec_throat = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut dec_chest = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut spatial_radiator = SpatialRadiator::new();
        spatial_radiator.set_head_motion_depth(self.head_motion_depth);
        let mut binaural_spatializer = BinauralSpatializer::new();
        let mut timbre_eq_l =
            TimbreEq::from_gains_db(self.profile.anatomy.timbre_eq_db, sample_rate_hz);
        let mut timbre_eq_r =
            TimbreEq::from_gains_db(self.profile.anatomy.timbre_eq_db, sample_rate_hz);
        let mut timbre_eq_target_l = self
            .morph_target
            .as_ref()
            .map(|t| TimbreEq::from_gains_db(t.anatomy.timbre_eq_db, sample_rate_hz));
        let mut timbre_eq_target_r = self
            .morph_target
            .as_ref()
            .map(|t| TimbreEq::from_gains_db(t.anatomy.timbre_eq_db, sample_rate_hz));
        let mut mic_filter_l = MicProfileFilter::new();
        let mut mic_filter_r = MicProfileFilter::new();

        let hyd_fx = hydration_effects(base_bio.hydration);
        let mut last_supraglottal_bwd = 0.0_f32;
        let mut last_glottal_flow = 0.0_f32;

        for sample_idx in 0..total_samples {
            let t_s = (sample_idx as f32) * dt;
            let tf = track.sample_at(t_s);
            let cardiac_fx = cardiac_modulation(
                t_s,
                base_bio.heart_rate_bpm,
                base_bio.adrenaline,
                base_bio.shiver,
            );
            let morph_u = (t_s / track.duration_s.max(1e-4)).clamp(0.0, 1.0);
            let mut sample_profile = if let Some(ref target) = self.morph_target {
                self.profile.morph_perceptual(target, morph_u)
            } else {
                self.profile.clone()
            };
            sample_profile.anatomy.larynx_height = (sample_profile.anatomy.larynx_height
                + tf.larynx_offset
                + base_accent.larynx_bias * 0.45)
                .clamp(-1.0, 1.0);
            sample_profile.anatomy.epilarynx_twang =
                (sample_profile.anatomy.epilarynx_twang + tf.twang_offset).clamp(0.0, 1.0);
            sample_profile.habits.breathiness =
                (sample_profile.habits.breathiness + hyd_fx.aspiration_boost).clamp(0.0, 0.75);
            sample_profile.habits.tremor_amount = sample_profile
                .habits
                .tremor_amount
                .max(cardiac_fx.tremor_depth)
                .clamp(0.0, 1.0);

            let is_breathing = tf.formant.phoneme == Phoneme::Breath;
            let lung_out = lungs.step(
                (tf.lung_pressure_pa * cardiac_fx.pressure_ratio).clamp(0.0, 2400.0),
                last_glottal_flow,
                tf.formant.stress,
                is_breathing,
                dt,
            );
            sample_profile.habits.breathiness = (sample_profile.habits.breathiness
                + lung_out.breathiness_boost * 0.45)
                .clamp(0.0, 0.75);
            sample_profile.habits.fry_tendency =
                (sample_profile.habits.fry_tendency + lung_out.fry_boost * 0.35).clamp(0.0, 0.85);

            let mut f_frame = tf.formant;
            let accent_velum = accent_velum_bias(f_frame.velum_open, &base_accent);
            if accent_velum > f_frame.velum_open + 0.02 && f_frame.phoneme.is_vowel() {
                let extra = (accent_velum - f_frame.velum_open).clamp(0.0, 0.5);
                f_frame.velum_open = accent_velum;
                f_frame.fnz = (f_frame.fnz + 240.0 * extra).clamp(f_frame.fnp, 1200.0);
                f_frame.bnz = (f_frame.bnz + 55.0 * extra).clamp(f_frame.bnp, 260.0);
            }
            let (mut resolved_f, mut resolved_b, _) = FormantTract::resolve_formants(
                &f_frame,
                &sample_profile.anatomy,
                &base_bio,
                &base_accent,
                sub_sr,
            );
            self.vowel_table.apply_to_resolved(
                f_frame.phoneme,
                &sample_profile.anatomy,
                &base_bio,
                &base_accent,
                sub_sr,
                &mut resolved_f,
                &mut resolved_b,
            );
            glottis.set_tract_f1_hz(resolved_f[0]);
            glottis.set_epilarynx_inertance(
                (1.0 + 1.4 * sample_profile.anatomy.epilarynx_twang).clamp(0.5, 3.0),
            );
            glottis.set_voice_quality(GlottalVoiceQuality {
                oq_override: if tf.oq > 0.0 {
                    Some(tf.oq)
                } else {
                    self.config.voice_quality.oq_override
                },
                sq_override: if tf.sq > 0.0 {
                    Some(tf.sq)
                } else {
                    self.config.voice_quality.sq_override
                },
                tilt_db: if self.config.voice_quality.tilt_db > 0.05 {
                    self.config.voice_quality.tilt_db
                } else {
                    tf.tilt_db
                },
                glottalization: tf
                    .glottalization
                    .max(self.config.voice_quality.glottalization),
            });

            let formant_voicing = (f_frame.av * 2.5).clamp(0.0, 1.0);
            let formant_lung_pa = if formant_voicing > 0.01 {
                lung_out.subglottal_pressure_pa.max(380.0)
            } else {
                0.0
            };
            let f0_morph_ratio = if self.morph_target.is_some() {
                (sample_profile.habits.base_f0_hz / self.profile.habits.base_f0_hz.max(30.0))
                    .clamp(0.25, 4.0)
            } else {
                1.0
            };
            let target_f0 = (tf.f0_hz * f0_morph_ratio * cardiac_fx.f0_ratio).clamp(28.0, 1100.0);

            let mut lip_out = 0.0_f32;
            let mut nostril_out = 0.0_f32;
            let mut throat_out = 0.0_f32;
            let mut chest_out = 0.0_f32;
            for _ in 0..oversample {
                let glottal = glottis.step(
                    GlottalControl {
                        target_f0_hz: target_f0,
                        lung_pressure_pa: formant_lung_pa,
                        voicing: formant_voicing,
                        phrase_end_factor: tf.phrase_end_factor,
                        supraglottal_pressure_pa: (last_supraglottal_bwd * 340.0)
                            .clamp(-420.0, 420.0),
                    },
                    &sample_profile.anatomy,
                    &sample_profile.habits,
                    &mut rng,
                    sub_dt,
                );
                last_glottal_flow = glottal.volume_velocity_cm3_s;
                let cyc = glottis.last_cycle_state();
                let sub_rad = formant_engine.step_hires(
                    &f_frame,
                    cyc.flow_derivative,
                    glottal.volume_velocity_cm3_s,
                    IntraCycleCoupling {
                        open_phase_norm: cyc.open_phase_norm,
                        aspiration_mod: cyc.aspiration_mod,
                        breathiness: sample_profile.habits.breathiness,
                    },
                    &sample_profile.anatomy,
                    &base_bio,
                    &base_accent,
                    sub_sr,
                    &mut rng,
                );
                last_supraglottal_bwd = sub_rad.supraglottal_bwd;
                lip_out = dec_lip.push(sub_rad.lip);
                nostril_out = dec_nostril.push(sub_rad.nostril);
                throat_out = dec_throat.push(sub_rad.throat);
                chest_out = dec_chest.push(sub_rad.chest);
            }
            let rad = crate::tract::TractRadiation {
                mono: (lip_out + nostril_out + throat_out + chest_out).clamp(-4.0, 4.0),
                lip: lip_out,
                nostril: nostril_out,
                throat: throat_out,
                chest: chest_out,
                supraglottal_bwd: last_supraglottal_bwd,
            };

            if let (Some(buf), Some(b_cfg)) = (stereo_out.as_deref_mut(), binaural_cfg) {
                let [l, r] = binaural_spatializer.process(rad, b_cfg, sample_rate_hz);
                let eq_l = process_morphed_timbre(
                    &mut timbre_eq_l,
                    timbre_eq_target_l.as_mut(),
                    l,
                    morph_u,
                );
                let eq_r = process_morphed_timbre(
                    &mut timbre_eq_r,
                    timbre_eq_target_r.as_mut(),
                    r,
                    morph_u,
                );
                buf.push([
                    mic_filter_l.process(eq_l, sample_profile.anatomy.mic_profile, sample_rate_hz),
                    mic_filter_r.process(eq_r, sample_profile.anatomy.mic_profile, sample_rate_hz),
                ]);
            } else if let Some(buf) = mono_out.as_deref_mut() {
                let spatial_sample = spatial_radiator.process_with_self_voice(
                    rad,
                    spatial_cfg,
                    active_self_voice,
                    sample_rate_hz,
                );
                let eq_mono = process_morphed_timbre(
                    &mut timbre_eq_l,
                    timbre_eq_target_l.as_mut(),
                    spatial_sample,
                    morph_u,
                );
                buf.push(mic_filter_l.process(
                    eq_mono,
                    sample_profile.anatomy.mic_profile,
                    sample_rate_hz,
                ));
            }
        }
    }

    /// Core sample-by-sample physical vocal-tract synthesis pipeline shared by mono and binaural
    /// entrypoints: Story (2005) vowel-substrate + multiplicative consonantal superposition,
    /// Xu (2009/2022) exact `C²` 3rd-order qTA pitch targets, Titze (2008) epilarynx inertance
    /// & `F0`–`F1` register coupling, Sondhi–Schroeter yielding metamaterial walls, 42-segment
    /// subglottal trachea, physical oral air-pressure chamber & Howe–McGowan jet-incisor sibilants,
    /// biometric micro-states, and articulatory-setting accent sculpting.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn synthesize_pipeline(
        &self,
        utterance: &Utterance,
        director: Option<&DirectorTrack>,
        spatial_cfg: SpatialConfig,
        binaural_cfg: Option<BinauralConfig>,
        biometrics: BiometricState,
        accent: ArticulatorySetting,
        self_voice_mix: f32,
        wavetable_bank: Option<&GlottalWavetableBank>,
        mut mono_out: Option<&mut Vec<f32>>,
        mut stereo_out: Option<&mut Vec<[f32; 2]>>,
    ) {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        let Some(last) = scheduled.last() else {
            return;
        };

        let qta_contour = build_qta_targets_from_scheduled(&scheduled, &self.profile.habits);
        let base_bio = biometrics.clamped();
        let base_accent = accent.clamped();
        let base_self_voice = if self_voice_mix.is_finite() {
            self_voice_mix.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let total_dur_s = last.end_s;
        let sample_rate = self.config.sample_rate.max(8_000);
        let sample_rate_hz = sample_rate as f32;
        let dt = 1.0 / sample_rate_hz;
        let total_samples = (total_dur_s * sample_rate_hz).ceil() as usize;

        if let Some(ref mut buf) = mono_out {
            buf.reserve(total_samples);
        }
        if let Some(ref mut buf) = stereo_out {
            buf.reserve(total_samples);
        }

        // Scale segment count with both physical tract length and gas speed of sound so
        // helium, SF₆, trimix, giant, and human vocal tracts all preserve physical resonances.
        let initial_gas_c = self
            .profile
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0);
        let gas_len_scale = 35_000.0 / initial_gas_c;
        let exact_segments = ((self.profile.anatomy.tract_length_cm * gas_len_scale / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .clamp(16.0, 120.0);
        let tract_segments = exact_segments.floor() as usize;
        let frac = exact_segments - (tract_segments as f32);
        let nasal_segments = ((self.profile.anatomy.nasal_length_cm * gas_len_scale / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(12.0, 72.0) as usize;

        let mut rng = Rng::new(self.config.seed);
        let mut articulators = ArticulatorBank::new(ArticulatorTarget::neutral());
        let mut glottis = GlottisSource::new(self.config.glottis);
        self.configure_glottis(&mut glottis, wavetable_bank);
        let mut lungs = LungModel::new();
        let mut oral_chamber = OralPressureChamber::new();
        let mut jet_incisor = JetIncisorAero::new();
        let mut spatial_radiator = SpatialRadiator::new();
        spatial_radiator.set_head_motion_depth(self.head_motion_depth);
        let mut binaural_spatializer = BinauralSpatializer::new();
        let mut oral_micro = OralMicroAcoustics::new();
        let mut tract = VocalTract::new(tract_segments, nasal_segments);
        let use_formant_tract = self.config.tract_model == TractModel::Formant;
        let use_hybrid_waveguide = self.config.tract_model == TractModel::HybridWaveguide;
        let oversample = resolve_oversample(self.config.oversample);
        let sub_sr = sample_rate_hz * (oversample as f32);
        let sub_dt = 1.0 / sub_sr;
        let dense_track = if use_formant_tract || use_hybrid_waveguide {
            Some(GlottisTrack::compile(
                &scheduled,
                &qta_contour,
                &self.profile,
                director,
                DEFAULT_TRACK_HOP_S,
            ))
        } else {
            None
        };
        let mut formant_engine = FormantTract::new();
        formant_engine.set_overtone_lock(self.overtone_lock_hz, self.overtone_lock_strength);
        formant_engine.set_vowel_table(self.vowel_table);
        formant_engine.set_consonant_table(self.consonant_table);
        let mut dec_lip = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut dec_nostril = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut dec_throat = OversampleDecimator::new(sample_rate_hz, oversample);
        let mut dec_chest = OversampleDecimator::new(sample_rate_hz, oversample);
        tract.set_fractional_delay(frac);
        tract.set_gas_sound_speed(initial_gas_c);
        tract.set_wall_material(self.profile.anatomy.wall_material);
        tract.set_nasal_congestion(base_bio.sinus_congestion);
        tract.set_acoustic_env(
            self.profile.anatomy.piriform_length_cm,
            self.profile.anatomy.chest_resonance,
            self.profile.anatomy.room_mix,
        );
        let mut timbre_eq_l =
            TimbreEq::from_gains_db(self.profile.anatomy.timbre_eq_db, sample_rate_hz);
        let mut timbre_eq_r =
            TimbreEq::from_gains_db(self.profile.anatomy.timbre_eq_db, sample_rate_hz);
        let mut timbre_eq_target_l = self
            .morph_target
            .as_ref()
            .map(|t| TimbreEq::from_gains_db(t.anatomy.timbre_eq_db, sample_rate_hz));
        let mut timbre_eq_target_r = self
            .morph_target
            .as_ref()
            .map(|t| TimbreEq::from_gains_db(t.anatomy.timbre_eq_db, sample_rate_hz));
        let mut mic_filter_l = MicProfileFilter::new();
        let mut mic_filter_r = MicProfileFilter::new();

        let mut event_idx = 0usize;
        let mut prev_event_idx = usize::MAX;
        let mut target_areas = vec![2.0_f32; tract_segments];
        let mut spring_areas = vec![2.0_f32; tract_segments];
        let mut hybrid_unlock_samples = 0u32;
        let mut was_hybrid_locked = false;
        let mut closure_areas = vec![2.0_f32; tract_segments];
        let mut vowel_preview_areas = vec![2.0_f32; tract_segments];
        let mut vowel_substrate = VowelSubstrate::new(*mri_area_table(Phoneme::Schwa));
        let mut story_areas = [2.0_f32; MRI_SEGMENTS];
        let mut mri_areas = *mri_area_table(Phoneme::Schwa);
        resample_mri_area_with_anatomy(
            Phoneme::Schwa,
            &self.profile.anatomy,
            false,
            &mut target_areas,
        );
        tract.areas_mut().copy_from_slice(&target_areas);
        let mut area_springs = AreaSpringBank::new(tract_segments);
        area_springs.reset(&target_areas);

        // Mild 18 ms smoothing only for step overrides (singing/non-speech/onset boosts);
        // spoken intonation itself is already exact C²-continuous from `QtaContour`.
        let mut smooth_f0 = qta_contour.f0_hz_at(0.0, self.profile.habits.base_f0_hz);
        let f0_smooth_alpha = 1.0 - (-dt / 0.018).exp();
        let mut last_supraglottal_bwd = 0.0_f32;
        let mut last_glottal_flow = 0.0_f32;
        let mut prev_jet_sibilance = 0.0_f32;

        for sample_idx in 0..total_samples {
            let t_s = (sample_idx as f32) * dt;
            while event_idx + 1 < scheduled.len() && t_s >= scheduled[event_idx].end_s {
                event_idx += 1;
            }
            let active = &scheduled[event_idx];

            // Event-boundary physiological triggers: inhalations & close-mic oral micro-transients.
            if event_idx != prev_event_idx {
                let prev_silent = prev_event_idx == usize::MAX
                    || scheduled
                        .get(prev_event_idx)
                        .is_some_and(|p| matches!(p.phoneme, Phoneme::Silence | Phoneme::Breath));
                if active.phoneme == Phoneme::Breath
                    || active.director.vocal_kind == VocalEventKind::Gasp
                {
                    lungs.inhale(0.95);
                    if active.phoneme == Phoneme::Breath {
                        let breath_dur = (active.end_s - active.start_s).max(1e-4);
                        oral_micro.trigger_inhalation(breath_dur);
                    }
                } else if spatial_cfg.oral_micro_transients {
                    let trigger_lip = (prev_silent && active.phoneme != Phoneme::Silence)
                        || (active.phase == ArticulationPhase::Burst
                            && matches!(active.phoneme, Phoneme::P | Phoneme::B));
                    if trigger_lip {
                        oral_micro.trigger_lip_part();
                    } else if (active.phase == ArticulationPhase::Burst
                        || active.allophone == Allophone::Flapped)
                        && matches!(active.phoneme, Phoneme::T | Phoneme::D)
                    {
                        oral_micro.trigger_tongue_release();
                    }
                }
                prev_event_idx = event_idx;
            }

            // Resolve active biometric micro-states (combining caller config + inline tags).
            let active_bio = BiometricState {
                sinus_congestion: base_bio.sinus_congestion.max(active.director.congestion),
                jaw_clench: base_bio.jaw_clench.max(active.director.jaw_clench),
                hydration: if (active.director.hydration - 0.8).abs() > 1e-3 {
                    active.director.hydration
                } else {
                    base_bio.hydration
                },
                heart_rate_bpm: if (active.director.heart_rate_bpm - 72.0).abs() > 0.5 {
                    active.director.heart_rate_bpm
                } else {
                    base_bio.heart_rate_bpm
                },
                adrenaline: base_bio.adrenaline.max(active.director.adrenaline),
                shiver: base_bio.shiver,
            }
            .clamped();
            let hyd_fx = hydration_effects(active_bio.hydration);
            oral_micro.set_hydration(active_bio.hydration);
            let cardiac_fx = cardiac_modulation(
                t_s,
                active_bio.heart_rate_bpm,
                active_bio.adrenaline,
                active_bio.shiver,
            );
            let active_accent = active
                .director
                .accent_code
                .and_then(|code| AccentPreset::all().get(code as usize).copied())
                .map_or(base_accent, AccentPreset::setting);
            let active_self_voice = base_self_voice
                .max(active.director.self_voice_mix)
                .clamp(0.0, 1.0);

            // Combine continuous DirectorTrack + per-event inline director modifiers.
            let mut dir_state = DirectorState::from_event_mod(active.director);
            if let Some(track) = director {
                let track_state = track.evaluate(t_s);
                dir_state.larynx_height_offset = (dir_state.larynx_height_offset
                    + track_state.larynx_height_offset)
                    .clamp(-1.0, 1.0);
                dir_state.epilarynx_twang_offset = (dir_state.epilarynx_twang_offset
                    + track_state.epilarynx_twang_offset)
                    .clamp(-0.5, 1.0);
                dir_state.false_fold_engagement = dir_state
                    .false_fold_engagement
                    .max(track_state.false_fold_engagement);
                dir_state.effort =
                    f32::midpoint(dir_state.effort, track_state.effort).clamp(0.0, 1.0);
                dir_state.smile = (dir_state.smile + track_state.smile).clamp(-1.0, 1.0);
                dir_state.tremor = dir_state.tremor.max(track_state.tremor);
                dir_state.vibrato_depth = dir_state.vibrato_depth.max(track_state.vibrato_depth);
                dir_state.precision = (dir_state.precision * track_state.precision).clamp(0.4, 1.6);
                dir_state.exertion = dir_state.exertion.max(track_state.exertion);
                dir_state.register_tension =
                    (dir_state.register_tension + track_state.register_tension).clamp(-1.0, 1.0);
                dir_state.nasality = (dir_state.nasality + track_state.nasality).clamp(-0.5, 0.5);
                if (dir_state.mic_distance_m - crate::prosody::NEUTRAL_MIC_DISTANCE_M).abs() < 1e-3
                {
                    dir_state.mic_distance_m = track_state.mic_distance_m;
                }
                if dir_state.head_angle_deg.abs() < 1e-3 {
                    dir_state.head_angle_deg = track_state.head_angle_deg;
                }
                if dir_state.sing_f0_hz.is_none() {
                    dir_state.sing_f0_hz = track_state.sing_f0_hz;
                }
            }

            // Apply cardiac/adrenaline/shiver physiological tremor & accent larynx bias.
            dir_state.tremor = dir_state
                .tremor
                .max(cardiac_fx.tremor_depth)
                .clamp(0.0, 1.0);
            dir_state.larynx_height_offset = (dir_state.larynx_height_offset
                + active_accent.larynx_bias * 0.45)
                .clamp(-1.0, 1.0);

            // Resolve active spatial configuration (combining caller config with inline tags).
            let effective_mic_dist =
                if (dir_state.mic_distance_m - crate::prosody::NEUTRAL_MIC_DISTANCE_M).abs() > 1e-3
                {
                    dir_state.mic_distance_m
                } else {
                    spatial_cfg.mic_distance_m
                };
            let effective_head_angle = if dir_state.head_angle_deg.abs() > 1e-3 {
                dir_state.head_angle_deg
            } else {
                spatial_cfg.head_angle_deg
            };
            let effective_spatial = SpatialConfig {
                head_angle_deg: effective_head_angle,
                mic_distance_m: effective_mic_dist,
                proximity_enable: spatial_cfg.proximity_enable,
                oral_micro_transients: spatial_cfg.oral_micro_transients,
            };

            let (lombard_effort, lombard_f0_st, lombard_twang) =
                lombard_effort_offsets(effective_mic_dist);
            dir_state.effort = (dir_state.effort + lombard_effort).clamp(0.0, 1.0);
            dir_state.epilarynx_twang_offset =
                (dir_state.epilarynx_twang_offset + lombard_twang).clamp(-0.5, 1.0);

            let morph_u = (t_s / total_dur_s.max(1e-4)).clamp(0.0, 1.0);
            let mut sample_profile = if let Some(ref target) = self.morph_target {
                let base_profile = self.profile.morph_perceptual(target, morph_u);
                dir_state.apply_to_profile(&base_profile)
            } else {
                dir_state.apply_to_profile(&self.profile)
            };
            if let Some(gas) = active.director.gas_override {
                let (c, rho) = gas.physical_constants();
                sample_profile.anatomy.gas_sound_speed_cm_s = c;
                sample_profile.anatomy.gas_density_g_cm3 = rho;
                tract.set_gas_sound_speed(c);
            } else if self.morph_target.is_some() {
                tract.set_gas_sound_speed(sample_profile.anatomy.gas_sound_speed_cm_s);
            }
            let active_wall = active
                .director
                .wall_material
                .unwrap_or(sample_profile.anatomy.wall_material);
            tract.set_wall_material(active_wall);
            tract.set_nasal_congestion(active_bio.sinus_congestion);
            tract.set_acoustic_env(
                sample_profile.anatomy.piriform_length_cm,
                sample_profile.anatomy.chest_resonance,
                sample_profile.anatomy.room_mix,
            );
            lungs.set_exertion(
                (dir_state.exertion + (cardiac_fx.breath_rate_mult - 1.0).max(0.0) * 0.45)
                    .clamp(0.0, 1.0),
            );

            // Dry/parched hydration subtly raises glottal press, aspiration, and onset gravel.
            sample_profile.habits.breathiness =
                (sample_profile.habits.breathiness + hyd_fx.aspiration_boost).clamp(0.0, 0.75);
            if hyd_fx.onset_stickiness > 0.01 {
                sample_profile.habits.gravel =
                    (sample_profile.habits.gravel + hyd_fx.onset_stickiness * 0.25).clamp(0.0, 1.0);
            }

            let event_dur = (active.end_s - active.start_s).max(1e-4);
            let event_u = ((t_s - active.start_s) / event_dur).clamp(0.0, 1.0);

            // Articulatory targets & allophonic physics.
            let mut target = active.phoneme.target();
            let mut area_phoneme = active.phoneme;
            let mut stiffness = sample_profile.habits.articulator_stiffness_hz;
            let mut dark_l = active.allophone == Allophone::DarkL;

            // Non-speech respiratory vocalization override (sigh, laugh, grunt, throat clear, gasp).
            let non_speech_frame = match active.director.vocal_kind {
                VocalEventKind::Speech => None,
                VocalEventKind::Sigh => Some(evaluate_non_speech(
                    NonSpeechKind::Sigh,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::Laugh => Some(evaluate_non_speech(
                    NonSpeechKind::Laugh,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::Grunt => Some(evaluate_non_speech(
                    NonSpeechKind::Grunt,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::ThroatClear => Some(evaluate_non_speech(
                    NonSpeechKind::ThroatClear,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::Gasp => Some(evaluate_non_speech(
                    NonSpeechKind::Gasp,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
            };

            if let Some(ns) = non_speech_frame {
                area_phoneme = if ns.jaw_open > 0.45 {
                    Phoneme::Ah
                } else {
                    Phoneme::Schwa
                };
                target.lung_pressure_pa = ns.lung_pressure_pa;
                target.voicing = ns.voicing;
                sample_profile.habits.breathiness =
                    (sample_profile.habits.breathiness + ns.breathiness_boost).clamp(0.0, 0.75);
                sample_profile.habits.gravel =
                    (sample_profile.habits.gravel + ns.gravel_boost).clamp(0.0, 1.0);
                dark_l = false;
            } else {
                if !active.phoneme.is_vowel() && active.phoneme != Phoneme::Silence {
                    stiffness *= 1.45;
                }
                match active.phase {
                    ArticulationPhase::Closure => {
                        if active.phoneme.is_voiceless() {
                            target.voicing = 0.0;
                            target.lung_pressure_pa = 680.0;
                        } else {
                            // Subtle voiced pre-voicing / voice bar during b, d, g closure.
                            target.voicing = 0.25;
                            target.lung_pressure_pa = 240.0;
                        }
                        stiffness *= 1.5;
                    }
                    ArticulationPhase::Burst => {
                        // Hold the releasing stop place constriction superimposed on the upcoming
                        // vowel so the burst resonates in the exact front cavity AND launches crisp
                        // F2/F3 locus transitions into the vowel.
                        area_phoneme = scheduled
                            .get(event_idx + 2)
                            .or_else(|| scheduled.get(event_idx + 1))
                            .map_or(Phoneme::Schwa, |s| s.phoneme);
                        target.voicing = if active.phoneme.is_voiceless() {
                            0.0
                        } else {
                            0.35
                        };
                        target.lung_pressure_pa = 880.0;
                        stiffness *= 2.2;
                    }
                    ArticulationPhase::Aspiration => {
                        area_phoneme = scheduled
                            .get(event_idx + 1)
                            .map_or(Phoneme::Schwa, |s| s.phoneme);
                        if active.phoneme.is_voiceless() {
                            target.voicing = 0.0;
                            target.lung_pressure_pa = 780.0;
                        } else {
                            target.voicing = 0.72;
                            target.lung_pressure_pa = 850.0;
                        }
                        stiffness *= 1.5;
                    }
                    ArticulationPhase::Normal => {
                        if active.allophone == Allophone::Flapped {
                            // Intervocalic alveolar tap [ɾ]: rapid voiced tongue-tip flick.
                            target.voicing = 0.90;
                            target.lung_pressure_pa = 780.0;
                            stiffness *= 2.3;
                        } else if matches!(
                            active.allophone,
                            Allophone::Unreleased | Allophone::Glottalized
                        ) {
                            target.voicing = if active.phoneme.is_voiceless() {
                                0.0
                            } else {
                                0.30
                            };
                            target.lung_pressure_pa = if active.phoneme.is_voiceless() {
                                120.0
                            } else {
                                320.0
                            };
                        } else if active.phoneme == Phoneme::H
                            && let Some(next_v) = scheduled.get(event_idx + 1)
                            && next_v.phoneme.is_vowel()
                        {
                            // Anticipatory `/h/` coarticulation through upcoming vowel's formants.
                            area_phoneme = next_v.phoneme;
                        }
                    }
                }

                // Anticipatory/carryover nasalization + articulatory-setting nasal posture bias.
                target.velum_open = accent_velum_bias(
                    target.velum_open.max(active.nasal_anticipate),
                    &active_accent,
                );

                // Dynamic stress-linked lung pressure + vocal effort scaling.
                let effort_pressure_scale = 0.72 + 0.56 * sample_profile.habits.vocal_effort;
                if active.phoneme.is_vowel() {
                    target.lung_pressure_pa *=
                        (0.72 + 0.48 * active.stress) * effort_pressure_scale;
                } else if active.phase == ArticulationPhase::Normal
                    && active.phoneme != Phoneme::Silence
                    && active.phoneme != Phoneme::Breath
                {
                    target.lung_pressure_pa *=
                        (0.80 + 0.26 * active.stress) * effort_pressure_scale;
                }

                if active.whisper {
                    target.voicing = 0.0;
                    target.lung_pressure_pa = target.lung_pressure_pa.max(1050.0);
                } else if active.phoneme == Phoneme::Breath {
                    // Soft raised-sine inhalation swell prevents an abrupt gasp at phrase start.
                    let env = (event_u * std::f32::consts::PI).sin();
                    target.lung_pressure_pa = 18.0 * env * env;
                } else if active.phoneme.is_vowel() {
                    // Syllable-internal natural glottal & pressure arc: smooth onset after silence
                    // or voiceless consonants, crisp firm stressed core, gentle breathy release
                    // before silence or voiceless consonants (eliminates flat robotic buzz edges).
                    let prev_voiceless_or_sil = event_idx == 0
                        || scheduled.get(event_idx - 1).is_some_and(|p| {
                            p.phoneme.is_voiceless()
                                || matches!(p.phoneme, Phoneme::Silence | Phoneme::Breath)
                        });
                    let next_voiceless_or_sil = scheduled.get(event_idx + 1).is_none_or(|n| {
                        n.phoneme.is_voiceless()
                            || matches!(n.phoneme, Phoneme::Silence | Phoneme::Breath)
                    });
                    let since_start = (t_s - active.start_s).max(0.0);
                    let until_end = (active.end_s - t_s).max(0.0);
                    let mut rd_delta = -0.04 * active.stress;
                    let mut p_env = 1.0_f32;
                    if prev_voiceless_or_sil && since_start < 0.016 {
                        let u_on = (since_start / 0.016).clamp(0.0, 1.0);
                        rd_delta += 0.16 * (1.0 - u_on);
                        p_env *= 0.74 + 0.26 * u_on;
                    }
                    if next_voiceless_or_sil && until_end < 0.018 {
                        let u_off = (until_end / 0.018).clamp(0.0, 1.0);
                        rd_delta += 0.20 * (1.0 - u_off);
                        p_env *= 0.78 + 0.22 * u_off;
                    }
                    sample_profile.habits.glottal_rd =
                        (sample_profile.habits.glottal_rd + rd_delta).clamp(0.32, 2.5);
                    target.lung_pressure_pa *= p_env;
                }
            }

            // Story (2005) continuous vowel substrate flowing vowel-to-vowel in log-area space.
            let upcoming_vowel = scheduled
                .get(event_idx + 1..)
                .and_then(|rest| rest.iter().take(4).find(|s| s.phoneme.is_vowel()))
                .map(|s| s.phoneme);
            let substrate_vowel = if area_phoneme.is_vowel() {
                area_phoneme
            } else {
                upcoming_vowel.unwrap_or(Phoneme::Schwa)
            };
            let vowel_rate = 14.0 * (stiffness / 22.0).clamp(0.55, 2.0);
            vowel_substrate.step_toward_vowel(mri_area_table(substrate_vowel), vowel_rate, dt);

            // Compute target vocal-tract cross-sectional area with Story superposition,
            // articulatory-setting accent posture, jaw clench, anatomy, twang, eigenmodes, and dark /l/.
            if active.phase == ArticulationPhase::Closure
                && active.phoneme.is_plosive()
                && let Some(next_v) = upcoming_vowel
            {
                let place_region = match active.phoneme {
                    Phoneme::P | Phoneme::B => (0.85_f32, 1.00_f32),
                    Phoneme::T | Phoneme::D => (0.74_f32, 0.90_f32),
                    _ => (0.44_f32, 0.64_f32),
                };
                let mut closure_mri = *mri_area_table(area_phoneme);
                let mut next_v_mri = *mri_area_table(next_v);
                apply_articulatory_setting(&mut closure_mri, area_phoneme, &active_accent);
                apply_articulatory_setting(&mut next_v_mri, next_v, &active_accent);
                apply_jaw_clench(&mut next_v_mri, active_bio.jaw_clench);
                resample_custom_mri_area_with_anatomy(
                    &closure_mri,
                    area_phoneme,
                    &sample_profile.anatomy,
                    false,
                    &mut closure_areas,
                );
                resample_custom_mri_area_with_anatomy(
                    &next_v_mri,
                    next_v,
                    &sample_profile.anatomy,
                    false,
                    &mut vowel_preview_areas,
                );
                blend_anticipatory_closure(
                    &closure_areas,
                    &vowel_preview_areas,
                    place_region,
                    &mut target_areas,
                );
            } else if active.phase == ArticulationPhase::Burst
                && active.phoneme.is_plosive()
                && non_speech_frame.is_none()
            {
                // Superimpose the releasing plosive constriction onto the upcoming vowel substrate
                // so the release burst excites the true front cavity and launches unmistakable
                // place-of-articulation F2/F3 formant transitions (/b,p/ vs /d,t/ vs /g,k/).
                let next_v_mri = *mri_area_table(area_phoneme);
                if let Some(burst_gesture) =
                    consonant_gesture(active.phoneme, active.allophone, ArticulationPhase::Burst)
                {
                    crate::area_tables::superimpose_consonant_on_vowel(
                        &next_v_mri,
                        burst_gesture,
                        &mut mri_areas,
                    );
                } else {
                    mri_areas = next_v_mri;
                }
                apply_articulatory_setting(&mut mri_areas, area_phoneme, &active_accent);
                apply_jaw_clench(&mut mri_areas, active_bio.jaw_clench);
                resample_custom_mri_area_with_anatomy(
                    &mri_areas,
                    area_phoneme,
                    &sample_profile.anatomy,
                    false,
                    &mut target_areas,
                );
            } else {
                let canon_mri = mri_area_table(area_phoneme);
                // Apply Story (2005) multiplicative consonantal superposition on stops, nasals,
                // and anterior non-sibilant fricatives so consonants coarticulate organically over
                // the moving vowel river, while preserving calibrated MRI vowels, `/r/`, dark `/l/`,
                // and isolated sibilant front-cavity baffles (`/s, z, sh, zh/`).
                let use_story_superposition = non_speech_frame.is_none()
                    && !matches!(
                        area_phoneme,
                        Phoneme::L
                            | Phoneme::R
                            | Phoneme::W
                            | Phoneme::Y
                            | Phoneme::H
                            | Phoneme::S
                            | Phoneme::Z
                            | Phoneme::Sh
                            | Phoneme::Zh
                    )
                    && active.phase == ArticulationPhase::Normal;
                if use_story_superposition
                    && let Some(gesture) =
                        consonant_gesture(area_phoneme, active.allophone, active.phase)
                {
                    vowel_substrate.blend_consonant(Some(gesture), 1.0, &mut story_areas);
                    for i in 0..MRI_SEGMENTS {
                        let log_c = canon_mri[i].max(0.01).ln();
                        let log_s = story_areas[i].max(0.01).ln();
                        mri_areas[i] = (0.48 * log_c + 0.52 * log_s).exp();
                    }
                } else {
                    mri_areas = *canon_mri;
                }
                apply_articulatory_setting(&mut mri_areas, area_phoneme, &active_accent);
                apply_jaw_clench(&mut mri_areas, active_bio.jaw_clench);
                resample_custom_mri_area_with_anatomy(
                    &mri_areas,
                    area_phoneme,
                    &sample_profile.anatomy,
                    dark_l,
                    &mut target_areas,
                );
            }

            // Engage lateral side-branch anti-resonance (~2150 Hz) during `/l/`.
            let lateral = if active.phoneme == Phoneme::L && non_speech_frame.is_none() {
                if dark_l { 0.75 } else { 0.85 }
            } else {
                0.0
            };
            tract.set_lateral_coupling(lateral);

            // Multi-speed biomechanical gestural coarticulation (fast lips/tip, medium tongue, slow jaw).
            let current_state = articulators.step(target, stiffness, dt);
            let hybrid_lock_active = use_hybrid_waveguide
                && non_speech_frame.is_none()
                && active.phase == ArticulationPhase::Normal
                && (active.phoneme.is_vowel()
                    || matches!(
                        active.phoneme,
                        Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y
                    ));
            if use_hybrid_waveguide {
                area_springs.step_toward_gestural(&target_areas, stiffness, dt, &mut spring_areas);
                if hybrid_lock_active {
                    let anchor_alpha = (dt / (0.060 + dt)).clamp(0.0, 0.05);
                    for (dst, &src) in tract.areas_mut().iter_mut().zip(&spring_areas) {
                        let cur_log = dst.max(1e-4).ln();
                        let ref_log = src.max(1e-4).ln();
                        *dst = (cur_log + (ref_log - cur_log) * anchor_alpha)
                            .exp()
                            .clamp(0.01, 14.0);
                    }
                    was_hybrid_locked = true;
                } else {
                    if was_hybrid_locked {
                        hybrid_unlock_samples = ((sample_rate_hz * 0.012).round() as u32).max(16);
                        was_hybrid_locked = false;
                    }
                    if hybrid_unlock_samples > 0 {
                        let slew_alpha = (dt / (0.0025 + dt)).clamp(0.0, 1.0);
                        for (dst, &src) in tract.areas_mut().iter_mut().zip(&spring_areas) {
                            let cur_log = dst.max(1e-4).ln();
                            let ref_log = src.max(1e-4).ln();
                            *dst = (cur_log + (ref_log - cur_log) * slew_alpha)
                                .exp()
                                .clamp(0.01, 14.0);
                        }
                        hybrid_unlock_samples -= 1;
                    } else {
                        tract.areas_mut().copy_from_slice(&spring_areas);
                    }
                }
            } else {
                area_springs.step_toward_gestural(&target_areas, stiffness, dt, tract.areas_mut());
            }

            // Evaluate exact C²-continuous Xu (2009/2022) 3rd-order QTA pitch contour (or singing/
            // non-speech pitch) + Lombard projection + intrinsic onset micro-prosody + cardiac pulse.
            let mut raw_f0 = if let Some(ns) = non_speech_frame {
                sample_profile.habits.base_f0_hz * ns.f0_scale
            } else if let Some(sing_hz) = dir_state.sing_f0_hz {
                sing_hz.clamp(30.0, 1100.0)
            } else {
                qta_contour.f0_hz_at(t_s, sample_profile.habits.base_f0_hz)
            };
            if lombard_f0_st.abs() > 1e-3 && dir_state.sing_f0_hz.is_none() {
                raw_f0 *= 2.0_f32.powf(lombard_f0_st / 12.0);
            }
            // Intrinsic micro-prosody: vowels start ~1.2 st higher right after voiceless obstruents.
            if non_speech_frame.is_none()
                && dir_state.sing_f0_hz.is_none()
                && active.phoneme.is_vowel()
                && event_idx > 0
                && scheduled[event_idx - 1].phoneme.is_voiceless()
            {
                let since_onset = (t_s - active.start_s).max(0.0);
                if since_onset < 0.045 {
                    let boost_st = 1.25 * (1.0 - since_onset / 0.045);
                    raw_f0 *= 2.0_f32.powf(boost_st / 12.0);
                }
            }
            raw_f0 = (raw_f0 * cardiac_fx.f0_ratio).clamp(28.0, 1100.0);
            smooth_f0 += (raw_f0 - smooth_f0) * f0_smooth_alpha;
            let target_f0 = smooth_f0;

            let clause_span = (active.clause_end_s - active.clause_start_s).max(1e-4);
            let clause_progress = ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0);
            let creak_onset = sample_profile
                .habits
                .phrase_final_creak_onset
                .clamp(0.55, 0.95);
            let creak_span = (1.0 - creak_onset).max(0.05);
            let phrase_end_factor =
                (clause_progress - creak_onset).clamp(0.0, creak_span) / creak_span;

            // Real respiratory lung biomechanics (breath-group recoil, stress push, low-air fry).
            let is_breathing = active.phoneme == Phoneme::Breath
                || active.director.vocal_kind == VocalEventKind::Gasp;
            let lung_out = lungs.step(
                (current_state.lung_pressure_pa * cardiac_fx.pressure_ratio).clamp(0.0, 2400.0),
                last_glottal_flow,
                active.stress,
                is_breathing,
                dt,
            );
            sample_profile.habits.breathiness = (sample_profile.habits.breathiness
                + lung_out.breathiness_boost * 0.45)
                .clamp(0.0, 0.75);
            sample_profile.habits.fry_tendency =
                (sample_profile.habits.fry_tendency + lung_out.fry_boost * 0.35).clamp(0.0, 0.85);
            if active.gravel_boost > 0.0 && sample_profile.habits.gravel > 0.05 {
                sample_profile.habits.gravel = (sample_profile.habits.gravel
                    + active.gravel_boost * sample_profile.habits.gravel * 0.45)
                    .clamp(0.0, 1.0);
            }

            let rad = if use_formant_tract && let Some(ref g_track) = dense_track {
                // High-resolution dense 2 ms GlottisTrack + 8-formant oversampled Klatt–Fant
                // cascade–parallel vocal tract with intra-cycle ΔB1/ΔB2 & subglottal coupling.
                let tf = g_track.sample_at(t_s);
                let mut f_frame = tf.formant;
                let accent_velum = accent_velum_bias(f_frame.velum_open, &active_accent);
                if accent_velum > f_frame.velum_open + 0.02 && active.phoneme.is_vowel() {
                    let extra = (accent_velum - f_frame.velum_open).clamp(0.0, 0.5);
                    f_frame.velum_open = accent_velum;
                    f_frame.fnz = (f_frame.fnz + 240.0 * extra).clamp(f_frame.fnp, 1200.0);
                    f_frame.bnz = (f_frame.bnz + 55.0 * extra).clamp(f_frame.bnp, 260.0);
                }

                let (mut resolved_f, mut resolved_b, _) = FormantTract::resolve_formants(
                    &f_frame,
                    &sample_profile.anatomy,
                    &active_bio,
                    &active_accent,
                    sub_sr,
                );
                self.vowel_table.apply_to_resolved(
                    f_frame.phoneme,
                    &sample_profile.anatomy,
                    &active_bio,
                    &active_accent,
                    sub_sr,
                    &mut resolved_f,
                    &mut resolved_b,
                );
                glottis.set_tract_f1_hz(resolved_f[0]);
                glottis.set_epilarynx_inertance(
                    (1.0 + 1.4 * sample_profile.anatomy.epilarynx_twang).clamp(0.5, 3.0),
                );
                let eff_tilt = if active.director.tilt_db.is_some() {
                    tf.tilt_db
                } else if self.config.voice_quality.tilt_db > 0.05 {
                    self.config.voice_quality.tilt_db
                } else {
                    tf.tilt_db
                };
                glottis.set_voice_quality(GlottalVoiceQuality {
                    oq_override: if tf.oq > 0.0 {
                        Some(tf.oq)
                    } else {
                        self.config.voice_quality.oq_override
                    },
                    sq_override: if tf.sq > 0.0 {
                        Some(tf.sq)
                    } else {
                        self.config.voice_quality.sq_override
                    },
                    tilt_db: eff_tilt,
                    glottalization: tf
                        .glottalization
                        .max(self.config.voice_quality.glottalization),
                });

                // Drive the physical glottis whenever the Klatt frame has voiced excitation (`av > 0`).
                let formant_voicing = (f_frame.av * 2.5).clamp(0.0, 1.0);
                let formant_lung_pa = if formant_voicing > 0.01 {
                    lung_out.subglottal_pressure_pa.max(380.0)
                } else {
                    0.0
                };
                let noise_effort_scale =
                    (0.85 + 0.25 * sample_profile.habits.vocal_effort).clamp(0.65, 1.15);
                f_frame.ah *= noise_effort_scale;
                f_frame.af *= noise_effort_scale;

                let mut lip_out = 0.0_f32;
                let mut nostril_out = 0.0_f32;
                let mut throat_out = 0.0_f32;
                let mut chest_out = 0.0_f32;
                for _ in 0..oversample {
                    let glottal = glottis.step(
                        GlottalControl {
                            target_f0_hz: target_f0,
                            lung_pressure_pa: formant_lung_pa,
                            voicing: formant_voicing,
                            phrase_end_factor,
                            supraglottal_pressure_pa: (last_supraglottal_bwd * 340.0)
                                .clamp(-420.0, 420.0),
                        },
                        &sample_profile.anatomy,
                        &sample_profile.habits,
                        &mut rng,
                        sub_dt,
                    );
                    last_glottal_flow = glottal.volume_velocity_cm3_s;
                    let cyc = glottis.last_cycle_state();
                    let sub_rad = formant_engine.step_hires(
                        &f_frame,
                        cyc.flow_derivative,
                        glottal.volume_velocity_cm3_s,
                        IntraCycleCoupling {
                            open_phase_norm: cyc.open_phase_norm,
                            aspiration_mod: cyc.aspiration_mod,
                            breathiness: sample_profile.habits.breathiness,
                        },
                        &sample_profile.anatomy,
                        &active_bio,
                        &active_accent,
                        sub_sr,
                        &mut rng,
                    );
                    last_supraglottal_bwd = sub_rad.supraglottal_bwd;
                    lip_out = dec_lip.push(sub_rad.lip);
                    nostril_out = dec_nostril.push(sub_rad.nostril);
                    throat_out = dec_throat.push(sub_rad.throat);
                    chest_out = dec_chest.push(sub_rad.chest);
                }
                crate::tract::TractRadiation {
                    mono: (lip_out + nostril_out + throat_out + chest_out).clamp(-4.0, 4.0),
                    lip: lip_out,
                    nostril: nostril_out,
                    throat: throat_out,
                    chest: chest_out,
                    supraglottal_bwd: last_supraglottal_bwd,
                }
            } else {
                // Compute Story–Titze sensitivity-locked `[F1, F2, F3]` formant targets when
                // running `TractModel::HybridWaveguide`.
                let hybrid_target_f = if hybrid_lock_active {
                    let f_frame = dense_track.as_ref().map_or_else(
                        || FormantFrame::canonical_for_phoneme(area_phoneme, dark_l),
                        |g_track| g_track.sample_at(t_s).formant,
                    );
                    let (mut resolved_f, mut resolved_b, _) = FormantTract::resolve_formants(
                        &f_frame,
                        &sample_profile.anatomy,
                        &active_bio,
                        &active_accent,
                        sample_rate_hz,
                    );
                    self.vowel_table.apply_to_resolved(
                        f_frame.phoneme,
                        &sample_profile.anatomy,
                        &active_bio,
                        &active_accent,
                        sample_rate_hz,
                        &mut resolved_f,
                        &mut resolved_b,
                    );
                    Some([resolved_f[0], resolved_f[1], resolved_f[2]])
                } else {
                    None
                };

                // Titze (2008) epilarynx acoustic inertance & dynamic F0-F1 crossing register physics.
                let est_f1 = hybrid_target_f.map_or_else(
                    || {
                        estimate_phoneme_f1_hz(
                            area_phoneme,
                            sample_profile.anatomy.tract_length_cm,
                            sample_profile.anatomy.gas_sound_speed_cm_s,
                        )
                    },
                    |f| f[0],
                );
                glottis.set_tract_f1_hz(est_f1);
                glottis.set_epilarynx_inertance(
                    (1.0 + 1.4 * sample_profile.anatomy.epilarynx_twang).clamp(0.5, 3.0),
                );
                glottis.set_voice_quality(self.config.voice_quality);
                glottis.set_subglottal_bwd_pa(tract.last_subglottal_bwd() * 240.0);

                // Physical oral air-pressure buildup chamber (stop-closure pressure + self-timed burst).
                let oral_start = tract_segments / 2;
                let min_oral_area = tract.areas_mut()[oral_start..]
                    .iter()
                    .copied()
                    .fold(14.0_f32, f32::min);
                let oral_aero = oral_chamber.step(
                    lung_out.subglottal_pressure_pa,
                    last_glottal_flow,
                    min_oral_area,
                    current_state.velum_open,
                    sample_profile.anatomy.gas_density_g_cm3,
                    dt,
                );

                // During voiceless stop closures, stop bursts, and voiceless oral fricatives
                // (/s, sh, f, th/), the abducted glottis is laminar and silent — turbulence comes
                // strictly from the oral constriction rather than broadband glottal roar.
                let suppress_glottal_roar = !active.whisper
                    && non_speech_frame.is_none()
                    && (matches!(
                        active.phoneme,
                        Phoneme::S | Phoneme::Sh | Phoneme::F | Phoneme::Th
                    ) || (active.phoneme.is_voiceless()
                        && matches!(
                            active.phase,
                            ArticulationPhase::Closure | ArticulationPhase::Burst
                        )));
                let glottal_lung_pa = if suppress_glottal_roar {
                    0.0
                } else {
                    lung_out.subglottal_pressure_pa
                };

                // Two-way coupled vocal-fold step with supraglottal acoustic back-pressure feedback.
                let glottal = glottis.step(
                    GlottalControl {
                        target_f0_hz: target_f0,
                        lung_pressure_pa: glottal_lung_pa,
                        voicing: current_state.voicing,
                        phrase_end_factor,
                        supraglottal_pressure_pa: (last_supraglottal_bwd * 340.0)
                            .clamp(-420.0, 420.0),
                    },
                    &sample_profile.anatomy,
                    &sample_profile.habits,
                    &mut rng,
                    dt,
                );
                last_glottal_flow = glottal.volume_velocity_cm3_s;

                // Dynamically couple 42-segment subglottal trachea through instantaneous glottal area.
                let glottal_area_cm2 = (glottal.volume_velocity_cm3_s / 1800.0).clamp(0.0, 0.45);
                tract.set_glottal_area_cm2(glottal_area_cm2);

                // In-tract aeroacoustic dipole noise injection + physical oral burst & jet-incisor sibilance.
                let mut jet_sibilance = 0.0_f32;
                let noise = if non_speech_frame.is_some()
                    || matches!(
                        active.allophone,
                        Allophone::Unreleased | Allophone::Flapped | Allophone::Glottalized
                    ) {
                    None
                } else {
                    active
                        .phoneme
                        .noise_spec(active.phase)
                        .map(|(mut center_hz, q, mut gain)| {
                            let (seg_norm, in_tract_mix) = active
                                .phoneme
                                .constriction_segment_norm()
                                .unwrap_or((0.84, 0.55));
                            // Coarticulate burst & sibilant spectra with upcoming vowel.
                            if matches!(active.phoneme, Phoneme::K | Phoneme::G)
                                && active.phase == ArticulationPhase::Burst
                            {
                                center_hz = match upcoming_vowel {
                                    Some(Phoneme::Ee | Phoneme::Ih | Phoneme::Eh | Phoneme::Ae) => {
                                        2950.0
                                    }
                                    Some(Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw) => {
                                        1350.0
                                    }
                                    _ => center_hz,
                                };
                            } else if matches!(
                                active.phoneme,
                                Phoneme::S | Phoneme::Z | Phoneme::Sh | Phoneme::Zh
                            ) && matches!(
                                upcoming_vowel,
                                Some(Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw)
                            ) {
                                center_hz *= 0.88;
                            }

                            if active.phase == ArticulationPhase::Burst {
                                let voiced_scale = if active.phoneme.is_voiceless() {
                                    0.65
                                } else {
                                    0.32
                                };
                                let phys_burst_boost = (oral_aero.burst_impulse * 0.12).min(0.22);
                                gain =
                                    gain * voiced_scale * (-3.2 * event_u).exp() + phys_burst_boost;
                            } else if active.phase == ArticulationPhase::Aspiration {
                                gain *= 0.25;
                            } else if active.phoneme == Phoneme::H {
                                gain *= 0.22;
                            } else if matches!(
                                active.phoneme,
                                Phoneme::Z | Phoneme::V | Phoneme::Dh | Phoneme::Zh
                            ) {
                                let flow_mod =
                                    (glottal.volume_velocity_cm3_s / 320.0).clamp(0.0, 1.3);
                                gain *= 0.48 + 0.52 * flow_mod;
                            }

                            // Howe & McGowan (2005) jet-impingement-on-incisors sibilant enrichment,
                            // radiated with lip-edge acoustic differentiation (+6 dB/oct) directly
                            // through the directional lip radiator.
                            if matches!(
                                active.phoneme,
                                Phoneme::S
                                    | Phoneme::Z
                                    | Phoneme::Sh
                                    | Phoneme::Zh
                                    | Phoneme::F
                                    | Phoneme::V
                                    | Phoneme::Th
                                    | Phoneme::Dh
                            ) && oral_aero.reynolds_number > 1_200.0
                            {
                                let raw_jet = jet_incisor.step(
                                    oral_aero.reynolds_number,
                                    oral_aero.jet_velocity_cm_s,
                                    seg_norm,
                                    center_hz,
                                    q,
                                    sample_profile.anatomy.gas_sound_speed_cm_s,
                                    sample_rate_hz,
                                    &mut rng,
                                );
                                let hp_jet = raw_jet - 0.88 * prev_jet_sibilance;
                                prev_jet_sibilance = raw_jet;
                                jet_sibilance = hp_jet * 0.0022 * gain.clamp(0.0, 1.5);
                            } else {
                                prev_jet_sibilance *= 0.85;
                            }

                            TractNoiseInjection {
                                center_hz,
                                q,
                                gain,
                                segment_norm: seg_norm,
                                in_tract_mix,
                            }
                        })
                };

                let mut rad_out = if use_hybrid_waveguide {
                    tract.step_sensitivity_locked(
                        glottal.excitation,
                        glottal.volume_velocity_cm3_s,
                        current_state.velum_open,
                        sample_profile.anatomy.wall_damping,
                        noise,
                        hybrid_target_f,
                        sample_profile.anatomy.tract_length_cm,
                        sample_rate_hz,
                        &mut rng,
                    )
                } else {
                    tract.step_audio_coupled(
                        glottal.excitation,
                        glottal.volume_velocity_cm3_s,
                        current_state.velum_open,
                        sample_profile.anatomy.wall_damping,
                        noise,
                        sample_rate_hz,
                        &mut rng,
                    )
                };
                last_supraglottal_bwd = rad_out.supraglottal_bwd;
                rad_out.lip += jet_sibilance;
                rad_out
            };

            // Close-mic oral micro-transients scaled by throat hydration (drier = stickier clicks).
            let is_pause = active.phoneme == Phoneme::Silence;
            let micro_sample = if effective_spatial.oral_micro_transients {
                oral_micro.step(
                    is_pause,
                    effective_spatial.mic_distance_m,
                    &mut rng,
                    sample_rate_hz,
                ) * hyd_fx.click_gain_mult
            } else {
                0.0
            };

            if let (Some(buf), Some(b_cfg)) = (stereo_out.as_deref_mut(), binaural_cfg) {
                let eff_azimuth = if active.director.azimuth_deg.abs() > 1e-3 {
                    active.director.azimuth_deg
                } else {
                    b_cfg.azimuth_deg
                };
                let eff_binaural = BinauralConfig {
                    azimuth_deg: eff_azimuth,
                    elevation_deg: b_cfg.elevation_deg,
                    distance_m: effective_mic_dist,
                    head_turn_deg: effective_head_angle,
                    self_voice_mix: active_self_voice,
                    proximity_enable: b_cfg.proximity_enable,
                };
                let [l, r] = binaural_spatializer.process(rad, eff_binaural, sample_rate_hz);
                let eq_l = process_morphed_timbre(
                    &mut timbre_eq_l,
                    timbre_eq_target_l.as_mut(),
                    l + micro_sample,
                    morph_u,
                );
                let eq_r = process_morphed_timbre(
                    &mut timbre_eq_r,
                    timbre_eq_target_r.as_mut(),
                    r + micro_sample,
                    morph_u,
                );
                let out_l =
                    mic_filter_l.process(eq_l, sample_profile.anatomy.mic_profile, sample_rate_hz);
                let out_r =
                    mic_filter_r.process(eq_r, sample_profile.anatomy.mic_profile, sample_rate_hz);
                buf.push([out_l, out_r]);
            } else if let Some(buf) = mono_out.as_deref_mut() {
                let spatial_sample = spatial_radiator.process_with_self_voice(
                    rad,
                    effective_spatial,
                    active_self_voice,
                    sample_rate_hz,
                );
                let eq_mono = process_morphed_timbre(
                    &mut timbre_eq_l,
                    timbre_eq_target_l.as_mut(),
                    spatial_sample + micro_sample,
                    morph_u,
                );
                buf.push(mic_filter_l.process(
                    eq_mono,
                    sample_profile.anatomy.mic_profile,
                    sample_rate_hz,
                ));
            }
        }
    }
}

/// Processes a sample through `eq_base`, crossfading smoothly into `eq_target` by `morph_u`
/// when continuous perceptual voice metamorphosis is active.
#[inline]
fn process_morphed_timbre(
    eq_base: &mut TimbreEq,
    eq_target: Option<&mut TimbreEq>,
    input: f32,
    morph_u: f32,
) -> f32 {
    if let Some(target_eq) = eq_target {
        let a = eq_base.process_sample(input);
        let b = target_eq.process_sample(input);
        a + (b - a) * morph_u
    } else {
        eq_base.process_sample(input)
    }
}

/// Normalizes oversampling factor into `{1, 2, 4}`.
#[inline]
const fn resolve_oversample(raw: u32) -> u32 {
    match raw {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    }
}

/// Estimates instantaneous tract first formant `F1` (Hz) for Titze (2008) `F0`–`F1` register-break
/// coupling, scaled by physical tract length and atmospheric gas speed of sound.
#[inline]
fn estimate_phoneme_f1_hz(phoneme: Phoneme, tract_length_cm: f32, gas_c_cm_s: f32) -> f32 {
    let base_f1 = match phoneme {
        Phoneme::Ee | Phoneme::Oo => 300.0,
        Phoneme::Ih | Phoneme::Uu => 420.0,
        Phoneme::Eh | Phoneme::Oh => 530.0,
        Phoneme::Ae | Phoneme::Ah | Phoneme::Aw => 710.0,
        Phoneme::Uh | Phoneme::Schwa | Phoneme::Er => 550.0,
        _ => 350.0,
    };
    let len_scale = (17.5 / tract_length_cm.clamp(8.0, 45.0)).clamp(0.35, 2.2);
    let gas_scale = (gas_c_cm_s.clamp(8_000.0, 150_000.0) / 35_000.0).clamp(0.25, 3.5);
    (base_f1 * len_scale * gas_scale).clamp(180.0, 1400.0)
}

/// Strictly linear safety guard below `0.90`; smooth asymptotic soft-knee compression in
/// `[0.90, 0.98)` only if a sample ever exceeds `0.90`.
#[inline]
fn limiter_safety_guard(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 0.90 {
        x
    } else {
        x.signum() * (0.90 + 0.08 * ((ax - 0.90) / 0.08).tanh())
    }
}

/// Applies one causal O(N) moving-average smoothing pass of window length `win` in `f64`
/// precision, padding indices before `0` with `src[0]` so initial peaks stay strictly bounded.
fn causal_boxcar_smooth(src: &[f32], win: usize, dst: &mut [f32]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if win <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let inv_win = 1.0 / (win as f64);
    let head = f64::from(src[0]);
    let mut sum = head * (win as f64);
    for i in 0..n {
        let leaving = if i >= win {
            f64::from(src[i - win])
        } else {
            head
        };
        sum += f64::from(src[i]) - leaving;
        dst[i] = (sum * inv_win).clamp(0.0, 1.0) as f32;
    }
}

/// Computes an O(N) mastering-grade look-ahead peak-riding gain envelope (`ceiling = 0.89`,
/// `2.5 ms` C¹ pre-ducking attack ramp, `55 ms` smooth exponential release).
///
/// Guarantees `gain[i] * abs_scaled[i] <= 0.89` at every sample with zero waveshaper distortion
/// and exact `1.0` unity transparency whenever peaks remain below `0.89`.
fn compute_lookahead_gain_envelope(abs_scaled: &[f32], sample_rate_hz: f32) -> Vec<f32> {
    const CEILING: f32 = 0.89;
    let n = abs_scaled.len();
    if n == 0 {
        return Vec::new();
    }
    let sr = sample_rate_hz.max(8_000.0);
    let lookahead = ((sr * 0.0025).round() as usize).max(2);

    // O(N) forward sliding maximum over `[i, min(n - 1, i + lookahead)]` via monotonic deque.
    let mut peak_ahead = vec![0.0_f32; n];
    let mut deque: VecDeque<usize> = VecDeque::with_capacity(lookahead + 2);
    for i in (0..n).rev() {
        let win_end = i + lookahead;
        while let Some(&front) = deque.front() {
            if front > win_end {
                deque.pop_front();
            } else {
                break;
            }
        }
        let v = abs_scaled[i];
        while let Some(&back) = deque.back() {
            if abs_scaled[back] <= v {
                deque.pop_back();
            } else {
                break;
            }
        }
        deque.push_back(i);
        peak_ahead[i] = abs_scaled[*deque.front().unwrap_or(&i)];
    }

    // Instantaneous required gain + smooth 55 ms exponential release.
    let mut g_env = vec![1.0_f32; n];
    let release_coeff = (-1.0 / (sr * 0.055)).exp();
    let mut cur = 1.0_f32;
    for i in 0..n {
        let g_req = if peak_ahead[i] > CEILING {
            CEILING / peak_ahead[i]
        } else {
            1.0
        };
        if g_req < cur {
            cur = g_req;
        } else {
            cur = g_req + (cur - g_req) * release_coeff;
        }
        g_env[i] = cur;
    }

    // Two cascaded causal boxcar passes of width `m = lookahead / 2` (total kernel support
    // `2*m - 1 <= lookahead`) create a silky C¹ S-curve 2.5 ms pre-ducking attack ramp while
    // mathematically guaranteeing zero peak overshoot above `CEILING`.
    let half_win = (lookahead / 2).max(1);
    let mut tmp = vec![1.0_f32; n];
    causal_boxcar_smooth(&g_env, half_win, &mut tmp);
    causal_boxcar_smooth(&tmp, half_win, &mut g_env);
    g_env
}

/// Look-ahead peak ceiling kept just below the `0.90` safety-guard knee.
const LOUDNESS_PEAK_CEILING: f32 = 0.89;
/// Active-RMS window in which the original within-utterance contour is left alone.
const LOUDNESS_RMS_FLOOR: f32 = 0.12;
const LOUDNESS_RMS_CEILING: f32 = 0.32;
/// Quiet renders are lifted toward this floor, never through the peak ceiling.
const LOUDNESS_QUIET_TARGET: f32 = 0.16;
/// Over-loud renders are reduced toward this level, then peak-limited.
const LOUDNESS_LOUD_TARGET: f32 = 0.28;

/// Gentle contour-preserving gain: unity inside `[0.12, 0.32]` active RMS, lift quiet
/// material toward `0.16`, and ease loud material toward `0.28`. Boosts never drive the
/// pre-limit peak above the `0.89` ceiling.
fn contour_preserving_loudness_gain(active_rms: f32, peak: f32) -> f32 {
    let rms = active_rms.max(1e-5);
    let mut gain = if rms < LOUDNESS_RMS_FLOOR {
        LOUDNESS_QUIET_TARGET / rms
    } else if rms > LOUDNESS_RMS_CEILING {
        LOUDNESS_LOUD_TARGET / rms
    } else {
        1.0
    };
    if peak > 1e-6 && gain > 1.0 {
        gain = gain.min(LOUDNESS_PEAK_CEILING / peak);
    }
    gain
}

fn measure_mono_active_rms_and_peak(output: &[f32]) -> (f32, f32, u64) {
    let peak = output.iter().fold(
        0.0_f32,
        |acc, &s| {
            if s.is_finite() { acc.max(s.abs()) } else { acc }
        },
    );
    let gate = peak * 0.04;
    let mut active_sq_sum = 0.0_f64;
    let mut active_count = 0u64;
    for &s in output {
        if s.is_finite() && s.abs() >= gate {
            active_sq_sum += f64::from(s) * f64::from(s);
            active_count += 1;
        }
    }
    let active_rms = if active_count > 0 {
        (active_sq_sum / (active_count as f64)).sqrt() as f32
    } else {
        0.0
    };
    (active_rms, peak, active_count)
}

fn measure_stereo_active_rms_and_peak(output: &[[f32; 2]]) -> (f32, f32, u64) {
    let peak = output.iter().fold(0.0_f32, |acc, &[l, r]| {
        let ml = if l.is_finite() { l.abs() } else { 0.0 };
        let mr = if r.is_finite() { r.abs() } else { 0.0 };
        acc.max(ml).max(mr)
    });
    let gate = peak * 0.04;
    let mut active_sq_sum = 0.0_f64;
    let mut active_count = 0u64;
    for &[l, r] in output {
        let fl = if l.is_finite() { l } else { 0.0 };
        let fr = if r.is_finite() { r } else { 0.0 };
        if fl.abs().max(fr.abs()) >= gate {
            active_sq_sum +=
                f64::midpoint(f64::from(fl) * f64::from(fl), f64::from(fr) * f64::from(fr));
            active_count += 1;
        }
    }
    let active_rms = if active_count > 0 {
        (active_sq_sum / (active_count as f64)).sqrt() as f32
    } else {
        0.0
    };
    (active_rms, peak, active_count)
}

/// Contour-preserving loudness with a peak safety ceiling: gentle RMS-window gain plus
/// zero-distortion look-ahead limiting (`0.89` ceiling, `[-0.98, 0.98]` guard).
fn normalize_mono_loudness(output: &mut [f32], sample_rate_hz: f32) {
    let (active_rms, peak, active_count) = measure_mono_active_rms_and_peak(output);
    if active_count > 0 && peak > 1e-6 {
        let loudness_gain = contour_preserving_loudness_gain(active_rms, peak);
        let abs_scaled: Vec<f32> = output
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    (s * loudness_gain).abs()
                } else {
                    0.0
                }
            })
            .collect();
        let gain_env = compute_lookahead_gain_envelope(&abs_scaled, sample_rate_hz);
        for (sample, &g) in output.iter_mut().zip(&gain_env) {
            let scaled = if sample.is_finite() {
                *sample * loudness_gain * g
            } else {
                0.0
            };
            *sample = limiter_safety_guard(scaled);
        }
    }
}

/// Stereo-linked contour-preserving loudness with the same peak ceiling, preserving exact
/// binaural ILD balance (`max(|L|, |R|)` linked detector).
fn normalize_stereo_loudness(output: &mut [[f32; 2]], sample_rate_hz: f32) {
    let (active_rms, peak, active_count) = measure_stereo_active_rms_and_peak(output);
    if active_count > 0 && peak > 1e-6 {
        let loudness_gain = contour_preserving_loudness_gain(active_rms, peak);
        let abs_scaled: Vec<f32> = output
            .iter()
            .map(|&[l, r]| {
                let ml = if l.is_finite() {
                    (l * loudness_gain).abs()
                } else {
                    0.0
                };
                let mr = if r.is_finite() {
                    (r * loudness_gain).abs()
                } else {
                    0.0
                };
                ml.max(mr)
            })
            .collect();
        let gain_env = compute_lookahead_gain_envelope(&abs_scaled, sample_rate_hz);
        for ([l, r], &g) in output.iter_mut().zip(&gain_env) {
            let sl = if l.is_finite() {
                *l * loudness_gain * g
            } else {
                0.0
            };
            let sr = if r.is_finite() {
                *r * loudness_gain * g
            } else {
                0.0
            };
            *l = limiter_safety_guard(sl);
            *r = limiter_safety_guard(sr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::GasMedium;

    #[test]
    fn synthesizes_demo_utterance_cleanly() {
        let synth = Synthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default());
        let audio = synth.synthesize(&Utterance::demo_phrase());
        assert!(audio.len() > 20_000);
        assert!(
            audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(rms > 0.01, "expected audible RMS energy, got {rms}");
    }

    fn test_buffer_rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / (samples.len() as f32)).sqrt()
    }

    fn apply_legacy_hard_rms_lock(samples: &mut [f32]) {
        let peak = samples
            .iter()
            .copied()
            .fold(0.0_f32, |acc, s| acc.max(s.abs()));
        let gate = peak * 0.04;
        let mut sq = 0.0_f64;
        let mut n = 0u64;
        for &s in samples.iter() {
            if s.abs() >= gate {
                sq += f64::from(s) * f64::from(s);
                n += 1;
            }
        }
        if n == 0 || peak <= 1e-6 {
            return;
        }
        let active_rms = (sq / (n as f64)).sqrt() as f32;
        let gain = (0.23 / active_rms.max(1e-5)).min(1.65 / peak);
        for s in samples.iter_mut() {
            *s *= gain;
        }
    }

    #[test]
    fn contour_preserving_loudness_keeps_relative_levels_and_peak_ceiling() {
        let sr = 44_100.0_f32;
        let n = 8_820_usize;
        let make_sine = |amp: f32| -> Vec<f32> {
            (0..n)
                .map(|i| amp * (std::f32::consts::TAU * 220.0 * (i as f32) / sr).sin())
                .collect()
        };

        // Two in-window gain regimes: the old hard RMS lock collapsed both to ~0.23.
        let quieter = make_sine(0.20); // active RMS ≈ 0.141
        let louder = make_sine(0.40); // active RMS ≈ 0.283
        let original_ratio = test_buffer_rms(&louder) / test_buffer_rms(&quieter).max(1e-9);

        let mut legacy_quiet = quieter.clone();
        let mut legacy_loud = louder.clone();
        apply_legacy_hard_rms_lock(&mut legacy_quiet);
        apply_legacy_hard_rms_lock(&mut legacy_loud);
        let legacy_ratio = test_buffer_rms(&legacy_loud) / test_buffer_rms(&legacy_quiet).max(1e-9);

        let mut new_quiet = quieter.clone();
        let mut new_loud = louder.clone();
        normalize_mono_loudness(&mut new_quiet, sr);
        normalize_mono_loudness(&mut new_loud, sr);
        let new_ratio = test_buffer_rms(&new_loud) / test_buffer_rms(&new_quiet).max(1e-9);

        assert!(
            new_quiet.iter().all(|s| s.is_finite() && s.abs() <= 1.0)
                && new_loud.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
            "contour-preserving loudness must keep every sample inside [-1, 1]"
        );
        let quiet_peak = new_quiet
            .iter()
            .copied()
            .fold(0.0_f32, |a, s| a.max(s.abs()));
        let loud_peak = new_loud
            .iter()
            .copied()
            .fold(0.0_f32, |a, s| a.max(s.abs()));
        assert!(
            quiet_peak <= 1.0 && loud_peak <= 1.0,
            "peaks must stay <= 1.0, got quiet={quiet_peak:.4} loud={loud_peak:.4}"
        );

        let original_err = (original_ratio - 1.0).abs();
        let legacy_err = (legacy_ratio - original_ratio).abs();
        let new_err = (new_ratio - original_ratio).abs();
        assert!(
            original_err > 0.4,
            "test fixtures must start with a clear relative loudness gap, ratio={original_ratio:.3}"
        );
        assert!(
            new_err + 0.15 < legacy_err,
            "new loudness path must keep relative difference better than the old hard RMS lock: original={original_ratio:.3}, new={new_ratio:.3}, legacy={legacy_ratio:.3}"
        );
        assert!(
            (new_ratio - original_ratio).abs() < 0.08,
            "in-window contours should keep their relative loudness, original={original_ratio:.3}, new={new_ratio:.3}"
        );

        // Very quiet render: lift toward the floor without crossing the peak ceiling.
        let mut whisper = make_sine(0.08);
        normalize_mono_loudness(&mut whisper, sr);
        let whisper_rms = test_buffer_rms(&whisper);
        let whisper_peak = whisper.iter().copied().fold(0.0_f32, |a, s| a.max(s.abs()));
        assert!(
            whisper.iter().all(|s| s.abs() <= 1.0) && whisper_peak <= 0.91,
            "quiet lift must still honor the peak ceiling, peak={whisper_peak:.4}"
        );
        assert!(
            whisper_rms > 0.10 && whisper_rms < 0.20,
            "quiet render should rise toward the 0.16 floor, rms={whisper_rms:.4}"
        );

        // Very loud render: ease down toward 0.28 without clipping.
        let mut shout = make_sine(0.70);
        normalize_mono_loudness(&mut shout, sr);
        let shout_rms = test_buffer_rms(&shout);
        let shout_peak = shout.iter().copied().fold(0.0_f32, |a, s| a.max(s.abs()));
        assert!(
            shout.iter().all(|s| s.abs() <= 1.0) && shout_peak <= 0.91,
            "loud reduction must still honor the peak ceiling, peak={shout_peak:.4}"
        );
        assert!(
            shout_rms < 0.33 && shout_rms > 0.22,
            "loud render should ease toward 0.28, rms={shout_rms:.4}"
        );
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
        // 11 cycles comfortably exceed 10 seconds even with fused T+Sh affricate timing.
        let mut events = Vec::with_capacity(cycle.len() * 11 + 1);
        events.push(PhonemeEvent::new(Phoneme::Breath, 0.0));
        for _ in 0..11 {
            for &ph in &cycle {
                events.push(PhonemeEvent::new(ph, 0.6));
            }
        }
        let long_utterance = Utterance {
            events,
            is_question: false,
        };

        let config = SynthConfig::default();
        let audio =
            Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&long_utterance);
        assert!(
            audio.len() >= (config.sample_rate as usize) * 10,
            "expected >= 10 seconds of audio, got {} samples",
            audio.len()
        );
        assert!(
            audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "10-second utterance produced non-finite or unbounded output"
        );
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(
            rms > 0.01,
            "expected audible RMS in 10s utterance, got {rms}"
        );

        // Extreme short high-F0 tract (13.0 cm).
        let mut short_high = SpeakerProfile::neutral_female();
        short_high.anatomy.tract_length_cm = 13.0;
        short_high.anatomy.nasal_length_cm = 9.5;
        short_high.anatomy.fold_mass_scale = 0.55;
        short_high.anatomy.fold_stiffness_scale = 1.35;
        short_high.habits.base_f0_hz = 310.0;

        // Extreme long low-F0 tract (19.5 cm) + Giant Titan + Helium + SF6 + Syrinx.
        let mut long_low = SpeakerProfile::crisp_narrator();
        long_low.anatomy.tract_length_cm = 19.5;
        long_low.anatomy.nasal_length_cm = 13.8;
        long_low.anatomy.fold_mass_scale = 1.65;
        long_low.anatomy.fold_stiffness_scale = 0.78;
        long_low.habits.base_f0_hz = 72.0;

        let short_utterance = Utterance::demo_phrase();
        for profile in [
            short_high,
            long_low,
            SpeakerProfile::giant_titan(),
            SpeakerProfile::syrinx_chorus(),
            SpeakerProfile::neutral_male().with_gas(GasMedium::Helium),
            SpeakerProfile::neutral_male().with_gas(GasMedium::Sf6),
        ] {
            let out = Synthesizer::new(profile.clone(), config).synthesize(&short_utterance);
            assert!(
                !out.is_empty()
                    && out
                        .iter()
                        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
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

    #[test]
    fn phase_cd_biometrics_metamaterials_accents_self_voice_and_binaural_render_cleanly() {
        use crate::profile::WallMaterial;

        let utt = Utterance::demo_phrase();
        let config = SynthConfig::default();

        // 1. Metamaterial walls stay finite and audibly distinct from living mucosa.
        let mucosa = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);
        let cello = Synthesizer::new(
            SpeakerProfile::neutral_male().with_wall_material(WallMaterial::SpruceCello),
            config,
        )
        .synthesize(&utt);
        let glass = Synthesizer::new(
            SpeakerProfile::neutral_male().with_wall_material(WallMaterial::CrystalGlass),
            config,
        )
        .synthesize(&utt);
        for sig in [&cello, &glass] {
            assert_eq!(sig.len(), mucosa.len());
            assert!(
                sig.iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
            );
            let diff = (mucosa
                .iter()
                .zip(sig.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / (mucosa.len() as f32))
                .sqrt();
            assert!(
                diff > 0.005,
                "metamaterial wall should audibly color voice: diff={diff}"
            );
        }

        // 2. Biometrics + accent + bone-conduction self-voice render cleanly and differ from baseline.
        let bio_audio = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize_full(
            &utt,
            None,
            SpatialConfig::default(),
            BiometricState::head_cold(),
            AccentPreset::DarkSlavic.setting(),
            0.55,
            None,
        );
        assert_eq!(bio_audio.len(), mucosa.len());
        assert!(
            bio_audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        // 3. Full 3D stereo binaural synthesis pans -75 deg louder to the Left ear than Right ear.
        let stereo_left = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize_binaural(
                &utt,
                None,
                BinauralConfig {
                    azimuth_deg: -75.0,
                    ..BinauralConfig::default()
                },
                BiometricState::healthy(),
                ArticulatorySetting::neutral(),
                None,
            );
        assert_eq!(stereo_left.len(), mucosa.len());
        assert!(stereo_left.iter().all(|&[l, r]| l.is_finite()
            && r.is_finite()
            && (-1.0..=1.0).contains(&l)
            && (-1.0..=1.0).contains(&r)));
        let rms_l = (stereo_left.iter().map(|&[l, _]| l * l).sum::<f32>()
            / (stereo_left.len() as f32))
            .sqrt();
        let rms_r = (stereo_left.iter().map(|&[_, r]| r * r).sum::<f32>()
            / (stereo_left.len() as f32))
            .sqrt();
        assert!(
            rms_l > rms_r * 1.15,
            "binaural -75 deg should make left ear distinctly louder than right: L={rms_l:.4}, R={rms_r:.4}"
        );
    }

    #[test]
    fn formant_and_waveguide_tracts_both_render_cleanly_without_burst_glitches() {
        let utt = crate::text::text_to_utterance("Hello world! Pay the time and take the key.");
        let male = SpeakerProfile::neutral_male();

        let formant_audio = Synthesizer::new(
            male.clone(),
            SynthConfig {
                tract_model: TractModel::Formant,
                ..SynthConfig::default()
            },
        )
        .synthesize(&utt);
        let waveguide_audio = Synthesizer::new(
            male,
            SynthConfig {
                tract_model: TractModel::Waveguide,
                ..SynthConfig::default()
            },
        )
        .synthesize(&utt);

        assert_eq!(formant_audio.len(), waveguide_audio.len());
        assert!(
            formant_audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        assert!(
            waveguide_audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        // Verify the Klatt–Fant formant engine has zero 4.5 kHz laser-zap sample discontinuities.
        let max_diff = formant_audio
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 0.42,
            "formant tract had unexpected discontinuity glitch: max_diff={max_diff:.4}"
        );
    }

    #[test]
    fn high_resolution_96khz_oversampling_and_gtrack_roundtrip_work_cleanly() {
        let male = SpeakerProfile::neutral_male();
        let utt = crate::text::text_to_utterance(
            "[oq:0.42->0.76] [tl:4->18] Hello world! [/tl] [/oq] [f0:115->165->100] Smooth control. [/f0]",
        );
        let config_96k = SynthConfig {
            sample_rate: 96_000,
            oversample: 2,
            ..SynthConfig::default()
        };
        let synth = Synthesizer::new(male, config_96k);
        let audio = synth.synthesize(&utt);
        assert!(audio.len() > 150_000, "expected 96 kHz audio buffer");
        assert!(
            audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        let track = synth.compile_track(&utt, None);
        let roundtripped = GlottisTrack::from_text(&track.to_text()).expect("gtrack parse");
        let rendered = synth.synthesize_from_track(
            &roundtripped,
            SpatialConfig::default(),
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            0.0,
            None,
        );
        assert!(rendered.len() > 150_000);
        assert!(
            rendered
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        let rms = (rendered.iter().map(|s| s * s).sum::<f32>() / (rendered.len() as f32)).sqrt();
        assert!(rms > 0.05, "expected audible gtrack render, rms={rms:.4}");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lookahead_studio_limiter_preserves_sine_purity_bounds_transients_and_preserves_stereo_ild() {
        let sr = 44_100.0_f32;
        let f_hz = 440.0_f32;
        let n = 8_820_usize; // 200 ms

        // 1. Loud pure sine wave with an embedded sharp transient burst well above ceiling:
        //    limiter must keep every sample in [-0.98, 0.98] while maintaining near-zero THD
        //    on the steady sine wave!
        let mut buf: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i as f32) / sr;
                let base = 0.35 * (std::f32::consts::TAU * f_hz * t).sin();
                // Add a sudden 5 ms 4.5x loud crest burst near the beginning (10..15 ms).
                if (441..661).contains(&i) {
                    base * 4.5
                } else {
                    base
                }
            })
            .collect();
        normalize_mono_loudness(&mut buf, sr);
        let peak = buf.iter().copied().fold(0.0_f32, |a, s| a.max(s.abs()));
        assert!(
            buf.iter()
                .all(|s| s.is_finite() && (-0.98..=0.98).contains(s)),
            "look-ahead limiter must keep all samples strictly within [-0.98, 0.98], peak={peak}"
        );
        assert!(
            peak <= 0.91,
            "look-ahead limiter should cap peaks cleanly near 0.89 ceiling, got peak={peak:.4}"
        );

        // Measure THD on the steady-state tail (100..200 ms) using exact DFT bins at f, 2f, 3f, 5f.
        let steady = &buf[(n / 2)..];
        let dft_mag = |freq: f32| -> f64 {
            let len = steady.len();
            let denom = ((len - 1).max(1)) as f64;
            let w = std::f64::consts::TAU * f64::from(freq) / f64::from(sr);
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (k, &s) in steady.iter().enumerate() {
                let win = 0.5 - 0.5 * (std::f64::consts::TAU * (k as f64) / denom).cos();
                let (sn, cs) = (w * (k as f64)).sin_cos();
                let v = f64::from(s) * win;
                re += v * cs;
                im -= v * sn;
            }
            (re * re + im * im).sqrt()
        };
        let fund = dft_mag(f_hz).max(1e-12);
        let h2 = dft_mag(f_hz * 2.0);
        let h3 = dft_mag(f_hz * 3.0);
        let h5 = dft_mag(f_hz * 5.0);
        let thd = (h2 * h2 + h3 * h3 + h5 * h5).sqrt() / fund;
        assert!(
            thd < 0.005,
            "transparent look-ahead limiter must preserve pure linear sine with THD < 0.5%, got {:.4}%",
            thd * 100.0
        );

        // Also test a loud steady-state clipped-drive sine directly through `compute_lookahead_gain_envelope`.
        let loud_sine: Vec<f32> = (0..n)
            .map(|i| 1.45 * (std::f32::consts::TAU * f_hz * (i as f32) / sr).sin())
            .collect();
        let abs_loud: Vec<f32> = loud_sine.iter().map(|s| s.abs()).collect();
        let env = compute_lookahead_gain_envelope(&abs_loud, sr);
        let limited: Vec<f32> = loud_sine
            .iter()
            .zip(&env)
            .map(|(&s, &g)| limiter_safety_guard(s * g))
            .collect();
        assert!(limited.iter().all(|s| (-0.90..=0.90).contains(s)));
        let steady_lim = &limited[(n / 2)..];
        let dft_lim = |freq: f32| -> f64 {
            let len = steady_lim.len();
            let denom = ((len - 1).max(1)) as f64;
            let w = std::f64::consts::TAU * f64::from(freq) / f64::from(sr);
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (k, &s) in steady_lim.iter().enumerate() {
                let win = 0.5 - 0.5 * (std::f64::consts::TAU * (k as f64) / denom).cos();
                let (sn, cs) = (w * (k as f64)).sin_cos();
                let v = f64::from(s) * win;
                re += v * cs;
                im -= v * sn;
            }
            (re * re + im * im).sqrt()
        };
        let thd_lim = (dft_lim(f_hz * 3.0).hypot(dft_lim(f_hz * 5.0))) / dft_lim(f_hz).max(1e-12);
        assert!(
            thd_lim < 0.005,
            "look-ahead limiter must avoid waveshaper fuzz even when attenuating a 1.45x sine, got THD={:.4}%",
            thd_lim * 100.0
        );

        // 2. Stereo-linked limiter preserves exact L/R binaural ILD ratio even across loud transients.
        let mut stereo: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let s = 0.40 * (std::f32::consts::TAU * f_hz * (i as f32) / sr).sin();
                let burst = if (1000..1300).contains(&i) { 4.0 } else { 1.0 };
                [s * burst, s * burst * 0.5]
            })
            .collect();
        normalize_stereo_loudness(&mut stereo, sr);
        for &[l, r] in &stereo {
            assert!(
                l.is_finite()
                    && r.is_finite()
                    && (-0.98..=0.98).contains(&l)
                    && (-0.98..=0.98).contains(&r)
            );
            if l.abs() > 1e-4 {
                let ratio = r / l;
                assert!(
                    (ratio - 0.5).abs() < 1e-4,
                    "stereo-linked limiter must preserve exact ILD ratio 0.5, got {ratio:.6}"
                );
            }
        }
    }

    #[test]
    fn mic_profile_broadcast_dynamic_warms_low_end_versus_flat_reference() {
        use crate::profile::MicProfile;

        let utt = crate::text::text_to_utterance("Hello world! This is glottis speaking.");
        let config = SynthConfig::default();
        let sr = f64::from(config.sample_rate);

        let flat = Synthesizer::new(
            SpeakerProfile::neutral_male().with_mic_profile(MicProfile::FlatReference),
            config,
        )
        .synthesize(&utt);
        let broadcast = Synthesizer::new(
            SpeakerProfile::neutral_male().with_mic_profile(MicProfile::BroadcastDynamic),
            config,
        )
        .synthesize(&utt);

        assert_eq!(flat.len(), broadcast.len());
        assert!(
            flat.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        assert!(
            broadcast
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        let measure_warmth_db = |sig: &[f32]| -> f64 {
            let win_len = 1_764_usize;
            let hop = 882_usize;
            let denom = (win_len - 1) as f64;
            let low_freqs = [100.0_f64, 125.0, 150.0];
            let mid_freqs = [380.0_f64, 420.0, 470.0];
            let goertzel = |frame: &[f64], freq: f64| -> f64 {
                let coeff = 2.0 * (std::f64::consts::TAU * freq / sr).cos();
                let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
                for &x in frame {
                    let s0 = x + coeff * s1 - s2;
                    s2 = s1;
                    s1 = s0;
                }
                (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0)
            };
            let mut buf = vec![0.0_f64; win_len];
            let mut low_pwr = 0.0_f64;
            let mut mid_pwr = 0.0_f64;
            let mut pos = 0_usize;
            while pos + win_len <= sig.len() {
                for (i, dst) in buf.iter_mut().enumerate() {
                    let w = 0.54 - 0.46 * (std::f64::consts::TAU * (i as f64) / denom).cos();
                    *dst = f64::from(sig[pos + i]) * w;
                }
                for &f in &low_freqs {
                    low_pwr += goertzel(&buf, f);
                }
                for &f in &mid_freqs {
                    mid_pwr += goertzel(&buf, f);
                }
                pos += hop;
            }
            10.0 * (low_pwr.max(1e-24) / mid_pwr.max(1e-24)).log10()
        };

        let flat_warmth = measure_warmth_db(&flat);
        let broadcast_warmth = measure_warmth_db(&broadcast);
        assert!(
            broadcast_warmth > flat_warmth + 1.0,
            "expected BroadcastDynamic low-end warmth > FlatReference + 1.0 dB: broadcast={broadcast_warmth:+.2} dB vs flat={flat_warmth:+.2} dB"
        );
    }

    #[test]
    fn two_mass_glottis_with_formant_tract_renders_clean_bounded_speech() {
        let utt = crate::text::text_to_utterance("Hello world! This is glottis speaking.");
        let config = SynthConfig {
            glottis: GlottisKind::TwoMass,
            tract_model: TractModel::Formant,
            ..SynthConfig::default()
        };
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);

        assert!(
            audio.len() > 20_000,
            "expected multi-word speech buffer, got {} samples",
            audio.len()
        );
        assert!(
            audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "TwoMass + Formant tract produced non-finite or unbounded audio"
        );
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(
            rms > 0.05,
            "expected audible TwoMass + Formant speech RMS > 0.05, got {rms:.4}"
        );
        let max_step = audio
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_step < 0.72,
            "TwoMass + Formant tract produced unexpected loud impulse jump: {max_step:.4}"
        );
    }

    #[test]
    fn default_and_explicit_wavetable_banks_render_cleanly_across_pipelines() {
        let utt = Utterance::demo_phrase();
        let config = SynthConfig::default();
        let synth = Synthesizer::new(SpeakerProfile::neutral_female(), config);

        // Default `synthesize` & `synthesize_from_track` both engage `GlottalWavetableBank::for_profile`.
        let default_audio = synth.synthesize(&utt);
        let track = synth.compile_track(&utt, None);
        let track_audio = synth.synthesize_from_track(
            &track,
            SpatialConfig::default(),
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            0.0,
            None,
        );

        // Explicit wavetable bank overrides the profile default cleanly.
        let explicit_zero_bank = GlottalWavetableBank::default();
        let explicit_audio = synth.synthesize_with_wavetable_bank(&utt, Some(explicit_zero_bank));

        for (label, sig) in [
            ("default", &default_audio),
            ("track", &track_audio),
            ("explicit_bank", &explicit_audio),
        ] {
            assert!(
                sig.len() > 20_000,
                "{label} audio unexpectedly short: {}",
                sig.len()
            );
            assert!(
                sig.iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                "{label} audio produced non-finite or unbounded samples"
            );
            let rms = (sig.iter().map(|s| s * s).sum::<f32>() / (sig.len() as f32)).sqrt();
            assert!(rms > 0.05, "{label} audio unexpectedly quiet: rms={rms:.4}");
        }
    }

    #[test]
    fn continuum_glottis_and_hybrid_waveguide_render_clean_pop_free_speech() {
        use crate::prosody::{Phoneme, PhonemeEvent};

        let utt = crate::text::text_to_utterance("Hello world! Physical speech sings.");
        let vowel_utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::Ah, 0.8, 0.22),
                PhonemeEvent::with_duration(Phoneme::Ee, 0.8, 0.22),
                PhonemeEvent::with_duration(Phoneme::Oo, 0.8, 0.22),
            ],
            is_question: false,
        };
        let male = SpeakerProfile::neutral_male();

        let continuum_formant = Synthesizer::new(
            male.clone(),
            SynthConfig {
                glottis: GlottisKind::Continuum,
                tract_model: TractModel::Formant,
                ..SynthConfig::default()
            },
        )
        .synthesize(&utt);

        let hybrid_lf = Synthesizer::new(
            male.clone(),
            SynthConfig {
                glottis: GlottisKind::Lf,
                tract_model: TractModel::HybridWaveguide,
                ..SynthConfig::default()
            },
        )
        .synthesize(&utt);

        let hybrid_vowels = Synthesizer::new(
            male.clone(),
            SynthConfig {
                glottis: GlottisKind::Lf,
                tract_model: TractModel::HybridWaveguide,
                ..SynthConfig::default()
            },
        )
        .synthesize(&vowel_utt);

        let continuum_hybrid = Synthesizer::new(
            male,
            SynthConfig {
                glottis: GlottisKind::Continuum,
                tract_model: TractModel::HybridWaveguide,
                ..SynthConfig::default()
            },
        )
        .synthesize(&utt);

        for (label, audio, max_allowed_step) in [
            ("continuum+formant", &continuum_formant, 0.78_f32),
            ("lf+hybrid_vowels", &hybrid_vowels, 0.78_f32),
            ("lf+hybrid_waveguide", &hybrid_lf, 1.25_f32),
            ("continuum+hybrid_waveguide", &continuum_hybrid, 1.25_f32),
        ] {
            assert!(audio.len() > 15_000, "{label} unexpectedly short");
            assert!(
                audio
                    .iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                "{label} produced non-finite or unbounded audio"
            );
            let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
            assert!(
                rms > 0.04,
                "{label} produced unexpectedly quiet RMS={rms:.4}"
            );
            let max_step = audio
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_step < max_allowed_step,
                "{label} produced unexpected transient click: max_step={max_step:.4}"
            );
        }
    }

    #[test]
    fn frontier_kargyraa_overtone_lock_tri_syrinx_morph_and_head_motion_render_cleanly() {
        use crate::prosody::{Phoneme, PhonemeEvent};

        let vowel_utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Breath, 0.0),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.35),
                PhonemeEvent::with_duration(Phoneme::Ee, 0.75, 0.30),
            ],
            is_question: false,
        };
        let config = SynthConfig::default();

        let base_male = Synthesizer::new(SpeakerProfile::neutral_male(), config);
        let baseline = base_male.synthesize(&vowel_utt);

        // 1. Tuvan Kargyraa subharmonics + Sygit overtone locking.
        let throat_song = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .with_kargyraa_depth(0.85)
            .with_overtone_lock(Some(1_440.0), 0.90)
            .synthesize(&vowel_utt);

        // 2. Tri-syrinx harmonic chord (1.0 + 1.498 + 1.25 major triad).
        let tri_syrinx = Synthesizer::new(SpeakerProfile::syrinx_chorus(), config)
            .with_syrinx_second_ratio(1.25)
            .synthesize(&vowel_utt);

        // 3. Continuous perceptual voice metamorphosis (male -> female) across both pipelines.
        let morph_synth = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .with_morph_target(SpeakerProfile::neutral_female());
        let morphed = morph_synth.synthesize(&vowel_utt);
        let morph_track = morph_synth.compile_track(&vowel_utt, None);
        let morphed_track = morph_synth.synthesize_from_track(
            &morph_track,
            SpatialConfig::default(),
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            0.0,
            None,
        );

        // 4. 6-DOF dynamic studio head motion (at default and close-mic studio geometry).
        let head_motion = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .with_head_motion_depth(0.80)
            .synthesize(&vowel_utt);

        // 5. Explicit living GlottalManifold attachment.
        let custom_manifold = GlottalManifold::for_profile(&SpeakerProfile::neutral_female())
            .expect("female manifold");
        let with_manifold = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .with_glottal_manifold(custom_manifold)
            .synthesize(&vowel_utt);

        for (label, sig) in [
            ("kargyraa+overtone", &throat_song),
            ("tri_syrinx", &tri_syrinx),
            ("morph_target", &morphed),
            ("morph_target_track", &morphed_track),
            ("head_motion", &head_motion),
            ("custom_manifold", &with_manifold),
        ] {
            assert!(sig.len() > 15_000, "{label} unexpectedly short");
            assert!(
                sig.iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                "{label} produced non-finite or unbounded audio"
            );
            let rms = (sig.iter().map(|s| s * s).sum::<f32>() / (sig.len() as f32)).sqrt();
            assert!(
                rms > 0.04,
                "{label} produced unexpectedly quiet RMS={rms:.4}"
            );
            let max_step = sig
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_step < 0.78,
                "{label} produced unexpected click: max_step={max_step:.4}"
            );
        }

        // Verify each modulation audibly alters the output relative to static baseline.
        let rms_diff = |a: &[f32], b: &[f32]| -> f32 {
            let n = a.len().min(b.len()).max(1);
            (a[..n]
                .iter()
                .zip(&b[..n])
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                / (n as f32))
                .sqrt()
        };
        assert!(rms_diff(&baseline, &throat_song) > 0.02);
        assert!(rms_diff(&baseline, &morphed) > 0.02);
        assert!(rms_diff(&baseline, &head_motion) > 0.0005);
    }

    #[test]
    fn diphone_bank_synthesizes_clean_mono_and_binaural_speech() {
        use crate::acoustic_frame::{ANALYSIS_SR_HZ, BankSpeakerMeta};
        use crate::diphone::{DiphoneBank, DiphoneSymbol, DiphoneUnit};

        let make_frame = |voiced: bool, f0: f32, log_e: f32, c1: f32| AcousticFrame {
            mcep: {
                let mut m = [0.0_f32; crate::acoustic_frame::MCEP_ORDER];
                m[0] = -1.2;
                m[1] = c1;
                m[2] = -0.35;
                m[3] = 0.22;
                m
            },
            ap: if voiced {
                [0.03, 0.07, 0.14, 0.25, 0.42]
            } else {
                [1.0; crate::acoustic_frame::AP_BANDS]
            },
            f0_hz: if voiced { f0 } else { 0.0 },
            log_energy: log_e,
            voiced,
            tilt_db: 0.0,
        };

        let mut units = Vec::new();
        let pairs = [
            (DiphoneSymbol::Pau, DiphoneSymbol::Hh, false, false),
            (DiphoneSymbol::Hh, DiphoneSymbol::Eh, false, true),
            (DiphoneSymbol::Eh, DiphoneSymbol::L, true, true),
            (DiphoneSymbol::L, DiphoneSymbol::Ow, true, true),
            (DiphoneSymbol::Ow, DiphoneSymbol::Pau, true, false),
            (DiphoneSymbol::Pau, DiphoneSymbol::Ax, false, true),
            (DiphoneSymbol::Ax, DiphoneSymbol::Pau, true, false),
        ];
        for (idx, &(l, r, lv, rv)) in pairs.iter().enumerate() {
            let mut frames = Vec::new();
            for _ in 0..8 {
                frames.push(make_frame(lv, 118.0, if lv { -2.1 } else { -5.0 }, 0.45));
            }
            for _ in 0..8 {
                frames.push(make_frame(rv, 115.0, if rv { -2.0 } else { -5.2 }, -0.30));
            }
            units.push(DiphoneUnit::new(l, r, 1, 0, 0, 1, idx as u16, 8, frames));
        }

        let bank = DiphoneBank::from_units(
            BankSpeakerMeta {
                name: String::from("test-bank"),
                is_female: false,
                base_f0_hz: 116.0,
                tract_length_cm: 17.4,
                sample_rate: ANALYSIS_SR_HZ,
                mean_mcep: [0.0; crate::acoustic_frame::MCEP_ORDER],
            },
            units,
        );

        let utt = crate::text::text_to_utterance("Hello.");
        let synth = Synthesizer::new(
            SpeakerProfile::neutral_male(),
            SynthConfig {
                sample_rate: 48_000,
                ..SynthConfig::default()
            },
        );
        let mono = synth.synthesize_with_diphone_bank(
            &utt,
            &bank,
            None,
            SpatialConfig::default(),
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            0.0,
        );
        assert!(
            mono.len() > 8_000,
            "expected mono diphone audio, got {}",
            mono.len()
        );
        assert!(
            mono.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        let rms = (mono.iter().map(|s| s * s).sum::<f32>() / (mono.len() as f32)).sqrt();
        assert!(
            rms > 0.05,
            "expected audible diphone speech RMS, got {rms:.4}"
        );

        let binaural = synth.synthesize_binaural_with_diphone_bank(
            &utt,
            &bank,
            None,
            BinauralConfig {
                azimuth_deg: 35.0,
                ..BinauralConfig::default()
            },
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
        );
        assert_eq!(binaural.len(), mono.len());
        assert!(binaural.iter().all(|f| f[0].is_finite()
            && f[1].is_finite()
            && f[0].abs() <= 1.0
            && f[1].abs() <= 1.0));
    }

    #[test]
    fn end_to_end_synthesis_and_streaming_are_bit_identical_for_fixed_seed() {
        let utt = crate::text::text_to_utterance("Hello world.");
        let profile = SpeakerProfile::neutral_male();

        for (glottis, tract_model) in [
            (GlottisKind::Lf, TractModel::Formant),
            (GlottisKind::TwoMass, TractModel::Waveguide),
        ] {
            let cfg = SynthConfig {
                sample_rate: 22_050,
                glottis,
                tract_model,
                seed: 0xDEAD_BEEF_CAFE_BABE,
                ..SynthConfig::default()
            };
            let run_a = Synthesizer::new(profile.clone(), cfg).synthesize(&utt);
            let run_b = Synthesizer::new(profile.clone(), cfg).synthesize(&utt);
            assert_eq!(run_a.len(), run_b.len());
            assert!(
                run_a
                    .iter()
                    .zip(&run_b)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "offline synthesis ({glottis:?}, {tract_model:?}) must be bit-identical across runs"
            );
        }

        let stream_cfg = SynthConfig {
            sample_rate: 22_050,
            seed: 0x1234_5678_9ABC_DEF0,
            ..SynthConfig::default()
        };
        let mut s_a = crate::stream::StreamingSynthesizer::new(profile.clone(), stream_cfg);
        let mut s_b = crate::stream::StreamingSynthesizer::new(profile, stream_cfg);
        s_a.set_target(Phoneme::Ah, 122.0, false);
        s_b.set_target(Phoneme::Ah, 122.0, false);
        let mut buf_a = [0.0_f32; 512];
        let mut buf_b = [0.0_f32; 512];
        for _ in 0..8 {
            s_a.render_chunk(&mut buf_a);
            s_b.render_chunk(&mut buf_b);
            assert!(
                buf_a
                    .iter()
                    .zip(&buf_b)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "streaming synthesis must be bit-identical across runs"
            );
        }
    }
}
