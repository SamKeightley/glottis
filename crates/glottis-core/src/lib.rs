//! Zero-dependency safe Rust physical vocal-tract speech synthesis engine.
//!
//! `glottis-core` implements the full CPU reference pipeline:
//! - [`profile`]: Speaker anatomy and motor-habit profiles.
//! - [`clone`]: Pure-Rust DSP acoustic analyzer and anatomical voice cloner from reference audio.
//! - [`convert`]: Physical speech-to-speech (voice-to-voice) conversion onto a target [`SpeakerProfile`].
//! - [`text`]: Zero-dependency English text-to-phoneme (G2P) and discourse-aware prosody engine.
//! - [`prosody`]: Phoneme timeline, Klatt-style duration scaling, Fujisaki-inspired pitch contour, and breath planning.
//! - [`articulator`]: Critically damped spring-mass articulator dynamics and vocal-tract area-function synthesis.
//! - [`glottis`]: Self-oscillating two-mass (Ishizaka–Flanagan) vocal fold solver with pitch-synchronous aspiration.
//! - [`tract`]: 1D branched Kelly–Lochbaum waveguide (pharynx, oral cavity, nasal branch) with Reynolds turbulence.
//! - [`wav`]: Pure-Rust WAV encoder and decoder for PCM and float audio.
//! - [`stream`]: Real-time chunked [`StreamingSynthesizer`] with live speaker-profile morphing.
//! - [`synth`]: High-level [`Synthesizer`] orchestrating all stages.

#![forbid(unsafe_code)]

pub mod area_tables;
pub mod articulator;
pub mod benchmark;
pub mod clone;
pub mod convert;
pub mod director;
pub mod glottis;
pub mod lf_glottis;
pub mod lungs;
pub mod profile;
pub mod prosody;
pub mod rng;
pub mod spatial;
pub mod stream;
pub mod synth;
pub mod text;
pub mod timbre;
pub mod tract;
pub mod wav;

pub use articulator::FacialRig;
pub use benchmark::{
    IntelligibilityReport, ProfileIntelligibility, VowelScore, evaluate_profile_intelligibility,
    run_intelligibility_benchmark,
};
pub use clone::{
    CloneReport, clone_voice_from_samples, estimate_epilarynx_twang, estimate_subharmonic_ratio,
    estimate_tract_eigenmodes, extract_effort_glottal_wavetables, extract_glottal_wavetable,
    optimize_cloned_profile,
};
pub use convert::{StreamingConverter, convert_voice};
pub use director::{DirectorState, DirectorTrack, EmotionPreset};
pub use lf_glottis::{GlottalWavetable, GlottalWavetableBank, LfGlottis};
pub use lungs::{LungModel, LungOutput, NonSpeechFrame, NonSpeechKind, evaluate_non_speech};
pub use profile::{Anatomy, GasMedium, SpeakerProfile, SpeakingHabits};
pub use prosody::{
    Allophone, ArticulationPhase, ClauseKind, EventDirectorMod, Phoneme, PhonemeEvent,
    ScheduledPhoneme, Utterance, VocalEventKind,
};
pub use spatial::{OralMicroAcoustics, SpatialConfig, SpatialRadiator, lombard_effort_offsets};
pub use stream::StreamingSynthesizer;
pub use synth::{GlottisKind, SynthConfig, Synthesizer};
pub use text::{parse_pitch_spec_hz, text_to_utterance};
pub use timbre::TimbreEq;
pub use tract::{NoiseSpec, TractNoiseInjection, TractRadiation};
