//! Zero-dependency safe Rust physical vocal-tract speech synthesis engine.
//!
//! `xovox-core` implements the full CPU reference pipeline:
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

pub mod acoustic_frame;
pub mod aero;
pub mod area_tables;
pub mod articulator;
pub mod audit;
pub mod benchmark;
pub mod biometrics;
pub mod clone;
pub mod consonant_table;
pub mod convert;
pub mod diphone;
pub mod director;
pub mod formant;
pub mod glottis;
pub mod lf_glottis;
mod loudness;
pub mod lungs;
pub mod nlp;
pub mod performance;
pub mod phone_check;
pub mod post;
pub mod profile;
pub mod prosody;
pub mod psola;
pub mod qta;
pub mod rng;
pub mod spatial;
pub mod stream;
pub mod synth;
pub mod text;
pub mod timbre;
pub mod tract;
pub mod vocoder;
pub mod voice_profile;
pub mod vowel_table;
pub mod wav;
pub mod xtrack;
/// Backward-compatible module alias for [`xtrack`].
pub use xtrack as gtrack;
/// Backward-compatible module alias for [`xtrack`].
pub use xtrack as ptrack;

pub use acoustic_frame::{
    ANALYSIS_SR_HZ, AP_BANDS, AcousticFrame, BankSpeakerMeta, FRAME_HOP_S, FRAME_HOP_SAMPLES_16K,
    FRAME_HOP_SAMPLES_32K, FULLBAND_ANALYSIS_SR_HZ, MCEP_ORDER,
};
pub use aero::{
    JetIncisorAero, OralAeroOutput, OralPressureChamber, PlosiveChamberState, PlosivePhase,
};
pub use area_tables::{
    ConsonantGesture, SENSITIVITY_MIN_AREA_CM2, VowelSubstrate, compute_formant_sensitivities,
    consonant_gesture, lock_area_to_formants, superimpose_consonant_on_vowel,
};
pub use articulator::{ArkitFaceFrame, FacialRig, apply_arkit_to_areas};
pub use benchmark::{
    AudioForensicProfile, IntelligibilityReport, ProfileIntelligibility, ReferenceComparisonReport,
    VowelScore, analyze_audio_forensics, compare_to_reference_audio,
    evaluate_profile_intelligibility, run_intelligibility_benchmark,
};
pub use biometrics::{
    AccentPreset, ArticulatorySetting, BiometricEnvelope, BiometricState, CardiacModulation,
    DEFAULT_BIOMETRIC_SLEW_S, HydrationEffects, accent_velum_bias, apply_articulatory_setting,
    apply_jaw_clench, apply_nasal_congestion, cardiac_modulation, hydration_effects,
};
pub use clone::{
    CloneReport, SourceLanguage, apply_measured_identity, build_ame_weights,
    clone_voice_from_samples, compute_qcp_lpc_coeffs, estimate_epilarynx_twang,
    estimate_subharmonic_ratio, estimate_tract_eigenmodes, extract_effort_glottal_wavetables,
    extract_glottal_manifold, extract_glottal_wavetable, measure_speaker_consonants,
    measure_speaker_pause_s, measure_speaker_vot_scale, measure_speaker_vowels,
    optimize_cloned_profile,
};
pub use consonant_table::{SpeakerConsonant, SpeakerConsonantTable};
pub use convert::{StreamingConverter, convert_voice};
pub use diphone::{
    DiphoneBank, DiphoneSelectStats, DiphoneSymbol, DiphoneUnit, GBANK_MAGIC, GBANK_VERSION,
    LEGACY_GBANK_MAGIC, LEGACY_PBANK_MAGIC, LabSegment, PBANK_MAGIC, PBANK_VERSION,
    SelectedDiphone, TargetSegment, XBANK_MAGIC, XBANK_VERSION, forced_align_confidence,
    forced_align_text, forced_align_utterance, parse_alignment_file, parse_cmu_arctic_lab,
    parse_praat_textgrid, text_to_diphone_symbols, utterance_to_diphone_targets,
};
pub use director::{DirectorState, DirectorTrack, EmotionPreset, NeuromuscularSynergy};
pub use formant::{
    FormantFrame, FormantTrack, FormantTract, IntraCycleCoupling, OversampleDecimator,
};
pub use glottis::{ContinuumGlottis, GlottalCycleState, GlottalVoiceQuality, RIBBON_STRIPS};
pub use lf_glottis::{GlottalManifold, GlottalWavetable, GlottalWavetableBank, LfGlottis};
pub use lungs::{
    LungModel, LungOutput, NonSpeechFrame, NonSpeechKind, evaluate_non_speech,
    evaluate_pre_speech_breath,
};
pub use nlp::{
    AffectiveTone, DiscourseAnalysis, DiscourseRole, PosTag, TokenAnalysis, analyze_discourse,
};
pub use performance::{MuscleFrame, MuscleScore, capture_muscle_score, reperform_muscle_score};
pub use post::{HnmSplit, PostConfig, Respirator, VoicingFrame, hnm_split, parse_biometrics};
pub use profile::{
    Anatomy, CharacterGender, CharacterInfo, GasMedium, MicProfile, SpeakerProfile, SpeakingHabits,
    VoiceAlgebraSpec, WallMaterial,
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
    BinauralConfig, BinauralSpatializer, BoneConductionFilter, HeadMotionModel, HeadPoseOffset,
    MicProfileFilter, OralMicroAcoustics, SpatialConfig, SpatialRadiator, lombard_effort_offsets,
};
pub use stream::{MpeVoiceState, StreamingSynthesizer};
pub use synth::{GlottisKind, SynthConfig, Synthesizer, TractModel};
pub use text::{parse_pitch_spec_hz, text_to_utterance};
pub use timbre::TimbreEq;
pub use tract::{NoiseSpec, TractNoiseInjection, TractRadiation};
pub use vocoder::{
    BARK_BINS, FULLBAND_BARK_BINS, FULLBAND_FFT_SIZE, FULLBAND_SPEC_BINS, VOCODER_FFT_SIZE,
    VOCODER_SPEC_BINS, VocoderSynthOptions, analyze_wav_world, analyze_wav_world_for_sr,
    compute_speaker_meta, compute_speaker_meta_for_sr, log_spectrum_to_mcep,
    log_spectrum_to_mcep_for_sr, mcep_to_log_spectrum_at_hz_for_sr, synthesize_world_frames,
    warp_fant_vtln_hz,
};
pub use voice_profile::{StoredGlottalSource, VoiceProfile};
pub use vowel_table::{SpeakerVowel, SpeakerVowelTable};
pub use xtrack::{
    DEFAULT_TRACK_HOP_S, GlottisTrack, PhonateTrack, TrackFrame, XovoxTrack, phoneme_from_code,
    phoneme_to_code,
};
