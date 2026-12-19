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
pub mod clone;
pub mod convert;
pub mod glottis;
pub mod lf_glottis;
pub mod profile;
pub mod prosody;
pub mod rng;
pub mod stream;
pub mod synth;
pub mod text;
pub mod timbre;
pub mod tract;
pub mod wav;

pub use clone::{
    CloneReport, clone_voice_from_samples, estimate_subharmonic_ratio, extract_glottal_wavetable,
    optimize_cloned_profile,
};
pub use convert::{StreamingConverter, convert_voice};
pub use lf_glottis::{GlottalWavetable, LfGlottis};
pub use profile::{Anatomy, SpeakerProfile, SpeakingHabits};
pub use prosody::{ArticulationPhase, ClauseKind, Phoneme, PhonemeEvent, Utterance};
pub use stream::StreamingSynthesizer;
pub use synth::{GlottisKind, SynthConfig, Synthesizer};
pub use text::text_to_utterance;
pub use timbre::TimbreEq;
pub use tract::NoiseSpec;
