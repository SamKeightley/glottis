//! Zero-dependency safe Rust physical vocal-tract speech synthesis engine.
//!
//! `glottis-core` implements the full CPU reference pipeline:
//! - [`profile`]: Speaker anatomy and motor-habit profiles.
//! - [`clone`]: Pure-Rust DSP acoustic analyzer and anatomical voice cloner from reference audio.
//! - [`convert`]: Physical speech-to-speech (voice-to-voice) conversion onto a target [`SpeakerProfile`].
//! - [`nlp`]: Zero-LLM symbolic English POS tagger, discourse pragmatics, and affective acting engine.
//! - [`text`]: Zero-dependency English text-to-phoneme (G2P) and discourse-aware prosody engine.
//! - [`prosody`]: Phoneme timeline, Klatt-style duration scaling, Fujisaki-inspired pitch contour, and breath planning.
//! - [`articulator`]: Critically damped spring-mass articulator dynamics and vocal-tract area-function synthesis.
//! - [`glottis`]: Self-oscillating two-mass (Ishizaka–Flanagan) vocal fold solver with pitch-synchronous aspiration.
//! - [`tract`]: 1D branched Kelly–Lochbaum waveguide (pharynx, oral cavity, nasal branch) with Reynolds turbulence.
//! - [`wav`]: Pure-Rust WAV encoder and decoder for PCM and float audio.
//! - [`stream`]: Real-time chunked [`StreamingSynthesizer`] with live speaker-profile morphing.
//! - [`synth`]: High-level [`Synthesizer`] orchestrating all stages.

#![forbid(unsafe_code)]

pub mod aero;
pub mod area_tables;
pub mod articulator;
pub mod benchmark;
pub mod biometrics;
pub mod clone;
pub mod convert;
pub mod director;
pub mod formant;
pub mod glottis;
pub mod gtrack;
pub mod lf_glottis;
pub mod lungs;
pub mod nlp;
pub mod performance;
pub mod profile;
pub mod prosody;
pub mod qta;
pub mod rng;
pub mod spatial;
pub mod stream;
pub mod synth;
pub mod text;
pub mod timbre;
pub mod tract;
pub mod wav;

pub use aero::{JetIncisorAero, OralAeroOutput, OralPressureChamber};
pub use area_tables::{ConsonantGesture, VowelSubstrate, consonant_gesture, superimpose_consonant_on_vowel};
pub use articulator::FacialRig;
pub use benchmark::{
    AudioForensicProfile, IntelligibilityReport, ProfileIntelligibility, ReferenceComparisonReport,
    VowelScore, analyze_audio_forensics, compare_to_reference_audio,
    evaluate_profile_intelligibility, run_intelligibility_benchmark,
};
pub use biometrics::{
    AccentPreset, ArticulatorySetting, BiometricState, CardiacModulation, HydrationEffects,
    accent_velum_bias, apply_articulatory_setting, apply_jaw_clench, apply_nasal_congestion,
    cardiac_modulation, hydration_effects,
};
pub use clone::{
    CloneReport, build_ame_weights, clone_voice_from_samples, compute_qcp_lpc_coeffs,
    estimate_epilarynx_twang, estimate_subharmonic_ratio, estimate_tract_eigenmodes,
    extract_effort_glottal_wavetables, extract_glottal_wavetable, optimize_cloned_profile,
};
pub use convert::{StreamingConverter, convert_voice};
pub use director::{DirectorState, DirectorTrack, EmotionPreset};
pub use formant::{
    FormantFrame, FormantTrack, FormantTract, IntraCycleCoupling, OversampleDecimator,
};
pub use glottis::{GlottalCycleState, GlottalVoiceQuality};
pub use gtrack::{DEFAULT_TRACK_HOP_S, GlottisTrack, TrackFrame, phoneme_from_code, phoneme_to_code};
pub use lf_glottis::{GlottalWavetable, GlottalWavetableBank, LfGlottis};
pub use lungs::{LungModel, LungOutput, NonSpeechFrame, NonSpeechKind, evaluate_non_speech};
pub use nlp::{
    AffectiveTone, DiscourseAnalysis, DiscourseRole, PosTag, TokenAnalysis, analyze_discourse,
};
pub use performance::{
    MuscleFrame, MuscleScore, capture_muscle_score, reperform_muscle_score,
};
pub use profile::{
    Anatomy, CharacterGender, CharacterInfo, GasMedium, MicProfile, SpeakerProfile,
    SpeakingHabits, WallMaterial,
};
pub use prosody::{
    Allophone, ArticulationPhase, ClauseKind, DiphthongKind, DiscourseMelody, EventDirectorMod,
    Phoneme, PhonemeEvent, ScheduledPhoneme, Utterance, VocalEventKind, accent_code_from_name,
};
pub use qta::{
    PitchTarget, QtaContour, QtaDimensionFilter, QtaState, build_qta_targets,
    build_qta_targets_from_scheduled,
};
pub use spatial::{
    BinauralConfig, BinauralSpatializer, BoneConductionFilter, MicProfileFilter,
    OralMicroAcoustics, SpatialConfig, SpatialRadiator, lombard_effort_offsets,
};
pub use stream::StreamingSynthesizer;
pub use synth::{GlottisKind, SynthConfig, Synthesizer, TractModel};
pub use text::{parse_pitch_spec_hz, text_to_utterance};
pub use timbre::TimbreEq;
pub use tract::{NoiseSpec, TractNoiseInjection, TractRadiation};
