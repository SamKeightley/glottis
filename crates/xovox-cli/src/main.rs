//! Command-line runner for `XOVOX` physical vocal-tract synthesis, voice cloning,
//! speech-to-speech voice conversion, streaming morphing, benchmarking, and GPU FDTD rendering.

#![forbid(unsafe_code)]

mod prosody_extract;

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use xovox_core::director::NeuromuscularSynergy;
use xovox_core::lf_glottis::GlottalManifold;
use xovox_core::performance::{MuscleScore, capture_muscle_score, reperform_muscle_score};
use xovox_core::post::{PostConfig, Respirator, parse_biometrics, process as post_process};
use xovox_core::profile::VoiceAlgebraSpec;
use xovox_core::wav::{
    read_wav, write_wav_f32, write_wav_i16, write_wav_i24, write_wav_stereo_i16,
    write_wav_stereo_i24,
};
use xovox_core::{
    ANALYSIS_SR_HZ, AccentPreset, ArticulatorySetting, BankSpeakerMeta, BinauralConfig,
    BiometricState, CharacterGender, DiphoneBank, DirectorState, DirectorTrack, EmotionPreset,
    FULLBAND_ANALYSIS_SR_HZ, GasMedium, GlottalVoiceQuality, GlottalWavetable,
    GlottalWavetableBank, GlottisKind, GlottisTrack, LabSegment, MicProfile, Phoneme, PhonemeEvent,
    SourceLanguage, SpatialConfig, SpeakerConsonantTable, SpeakerProfile, SpeakerVowelTable,
    StoredGlottalSource, StreamingConverter, StreamingSynthesizer, SynthConfig, Synthesizer,
    TractModel, Utterance, VocoderSynthOptions, VoiceProfile, WallMaterial,
    analyze_wav_world_for_sr, apply_measured_identity, clone_voice_from_samples,
    compare_to_reference_audio, compute_speaker_meta_for_sr, convert_voice, forced_align_text,
    measure_speaker_consonants, measure_speaker_pause_s, measure_speaker_vowels,
    optimize_cloned_profile, parse_alignment_file, run_intelligibility_benchmark,
    synthesize_world_frames, text_to_utterance, utterance_to_diphone_targets,
};

const STREAM_CHUNK_SIZE: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WavFormat {
    Pcm16,
    Pcm24,
    Float32,
}

impl WavFormat {
    const fn label(self) -> &'static str {
        match self {
            Self::Pcm16 => "16-bit PCM",
            Self::Pcm24 => "24-bit PCM",
            Self::Float32 => "32-bit float",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct DirectRegionSpec {
    start_s: f32,
    end_s: f32,
    f0_shift_st: f32,
    larynx_delta: f32,
    gravel_delta: f32,
    pressure_scale: f32,
    rate_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum EngineKind {
    #[default]
    Auto,
    Diphone,
    Parametric,
}

/// Waveform generator used when speaking from a unit bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum VocoderMode {
    /// Real recorded waveforms (`.xwav`, or legacy `.pwav`/`.gwav`) when available, otherwise WORLD.
    #[default]
    Auto,
    /// Always use real recorded waveforms with TD-PSOLA (error if no `.xwav`/`.pwav`/`.gwav`).
    Psola,
    /// Always use the parametric WORLD vocoder.
    World,
}

#[derive(Debug, Clone)]
enum RunMode {
    Synthesize,
    ListProfiles,
    Convert(String),
    PipeConvert,
    StreamMorph(String),
    Benchmark,
    Intelligibility,
    Fdtd2d,
    CaptureScore {
        in_wav: String,
        out_score: String,
    },
    ExtractProsody(String),
    Reperform(String),
    RenderTrack(String),
    Multimodal3d,
    BuildBank {
        corpus_dir: String,
        out_bank: String,
    },
    BuildSpeaker {
        corpus_dir: String,
        out_profile: String,
        out_bank: String,
    },
    CopySynth(String),
    Audit(String),
    AuditCorpus(String),
    AuditAlign(String),
    AuditBank(String),
    PostWav(String),
    PostStdin,
}

enum RenderedAudio {
    Mono(Vec<f32>),
    Stereo(Vec<[f32; 2]>),
}

#[allow(clippy::struct_excessive_bools)]
struct CliArgs {
    profile_name: String,
    profile_explicit: bool,
    bank_path: Option<String>,
    engine: EngineKind,
    bank_name: Option<String>,
    bank_female: bool,
    bank_tract_cm: Option<f32>,
    bank_max_variants: usize,
    bank_f0_min: Option<f32>,
    bank_f0_max: Option<f32>,
    bank_sr: Option<u32>,
    align_from_bank: Option<String>,
    align_passes: u8,
    graft_spec: Option<String>,
    graft_tract: Option<String>,
    graft_folds: Option<String>,
    graft_habits: Option<String>,
    graft_space: Option<String>,
    size_scale: Option<f32>,
    pitch_shift_st: Option<f32>,
    clone_path: Option<String>,
    source_lang: SourceLanguage,
    optimize_steps: usize,
    gpu_fit: bool,
    gpu_fit_pop: Option<usize>,
    load_profile: Option<String>,
    save_profile: Option<String>,
    text_input: Option<String>,
    gas: Option<GasMedium>,
    material: Option<WallMaterial>,
    age_years: Option<f32>,
    emotion: Option<EmotionPreset>,
    accent: Option<AccentPreset>,
    synergy_arousal: Option<f32>,
    synergy_warmth: Option<f32>,
    synergy_dominance: Option<f32>,
    synergy_grit: Option<f32>,
    congestion: Option<f32>,
    clench: Option<f32>,
    hydration: Option<f32>,
    bpm: Option<f32>,
    adrenaline: Option<f32>,
    shiver: Option<f32>,
    self_voice: f32,
    binaural: bool,
    azimuth_deg: Option<f32>,
    elevation_deg: Option<f32>,
    distance_m: Option<f32>,
    angle_deg: Option<f32>,
    head_motion: Option<f32>,
    syrinx_ratio: Option<f32>,
    syrinx_ratio2: Option<f32>,
    kargyraa_depth: Option<f32>,
    overtone_hz: Option<f32>,
    overtone_strength: Option<f32>,
    morph_to: Option<String>,
    direct_regions: Vec<DirectRegionSpec>,
    mode: RunMode,
    glottis: GlottisKind,
    tract_model: TractModel,
    sample_rate: u32,
    oversample: u32,
    oq: Option<f32>,
    sq: Option<f32>,
    tilt_db: f32,
    tension: Option<f32>,
    pharynx_ratio: Option<f32>,
    palatal_vault: Option<f32>,
    sibilant_sharpness: Option<f32>,
    nasality: Option<f32>,
    prosody_dynamics: Option<f32>,
    drift: Option<f32>,
    mic_profile: Option<MicProfile>,
    mucosal_ripple: Option<f32>,
    glottal_skew: Option<f32>,
    trachea_length_cm: Option<f32>,
    vowel_space: Option<f32>,
    tongue_fronting: Option<f32>,
    incisor_gap_mm: Option<f32>,
    tempo_elasticity: Option<f32>,
    onset_softness: Option<f32>,
    abduction: Option<f32>,
    declination: Option<f32>,
    breath_intake: Option<f32>,
    export_track: Option<String>,
    out_json: Option<String>,
    compare_ref: Option<String>,
    compare_wav: Option<String>,
    vocoder: VocoderMode,
    audit_lines: usize,
    audit_out: Option<String>,
    wav_format: WavFormat,
    post_constriction: f32,
    post_biometrics: Option<String>,
    post_respirator: Respirator,
    post_lufs: f32,
    post_stdout: bool,
    out_path: String,
    out_path_explicit: bool,
    show_help: bool,
}

type UtterancePcmRef<'a> = (
    u16,
    &'a [LabSegment],
    &'a [xovox_core::AcousticFrame],
    &'a [i16],
);

#[allow(clippy::too_many_lines)]
fn print_usage() {
    eprintln!("xovox — physical vocal-tract speech synthesizer, cloner & converter");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("  xovox [VOICE SOURCE] [PHYSICS & DIRECTOR] [MODE] [OPTIONS]");
    eprintln!();
    eprintln!("VOICE SOURCE (pick one):");
    eprintln!(
        "  --clone <voice.wav>         Analyze a reference WAV and clone its vocal anatomy & habits"
    );
    eprintln!(
        "  --source-lang <en|uk|auto>  Reference language for cloned vowel measurement (default: auto)"
    );
    eprintln!(
        "  --optimize-steps <N>        Iterative synthesis-by-analysis refinement steps (default: 0)"
    );
    eprintln!(
        "  --gpu-fit                   Refine cloned Voice DNA via batched GPU evolutionary fitting"
    );
    eprintln!(
        "  --gpu-fit-pop <8..4096>     GPU evolutionary fitter population size (default: 64 with --gpu-fit)"
    );
    eprintln!(
        "  --load-profile <file>       Load a saved .xvx (or legacy .phonate/.glottis) speaker profile"
    );
    eprintln!(
        "  --graft <t>,<g>,<h>         Voice Algebra: combine <tract>,<glottis>,<habits> presets or characters"
    );
    eprintln!(
        "  --profile <name>            Core preset (male, female, narrator, veteran, giant, syrinx, morph)"
    );
    eprintln!(
        "                              or 20 base characters (e.g. chloe, elena, marcus, walter; default: male)"
    );
    eprintln!(
        "  --list-profiles             List all 6 core presets and 20 base character voices and exit"
    );
    eprintln!("  --save-profile <file>       Save the resolved/cloned speaker profile to disk");
    eprintln!();
    eprintln!("PHYSICS, BIOMETRICS, ACCENTS & 3D SPATIAL CONTROLS:");
    eprintln!(
        "  --gas <name>                Atmosphere: air, helium, sf6, trimix, alpine, alien-dense, martian-co2,"
    );
    eprintln!("                              cryo-methane, hydrogen-helium (1D & 2D FDTD)");
    eprintln!(
        "  --material <name>           Wall metamaterial: mucosa, cello, brass, stone, glass, chitin"
    );
    eprintln!(
        "  --age <5..95>               Physiological age modeling (pediatric growth to presbyphonia)"
    );
    eprintln!(
        "  --emotion <preset>          Acting preset: neutral, authority, whisper, shout, exhausted, terrified, singing"
    );
    eprintln!(
        "  --accent <preset>           Articulatory setting: neutral, american, rp, slavic, twang, french, tough, ukrainian-zone"
    );
    eprintln!(
        "  --congestion <0..1>         Sinus mucosal congestion (hyponasal head-cold turbinate occlusion)"
    );
    eprintln!(
        "  --clench <0..1>             Mandibular jaw clenching (gritted-teeth oral compression)"
    );
    eprintln!(
        "  --hydration <0..1>          Vocal-fold & mucosal hydration (0 = parched, 0.8 = healthy, 1 = lubricated)"
    );
    eprintln!(
        "  --bpm <50..190>             Cardiac pulse rate in BPM (systolic/diastolic F0 & pressure modulation)"
    );
    eprintln!(
        "  --adrenaline <0..1>         Sympathetic arousal drive (6-9 Hz tremor, pitch & breath tension)"
    );
    eprintln!(
        "  --shiver <0..1>             Thermoregulatory cold shivering (7-10 Hz respiratory/laryngeal bursts)"
    );
    eprintln!(
        "  --self-voice <0..1>         Cranial bone-conduction self-voice blend (185/520 Hz skull resonance)"
    );
    eprintln!(
        "  --binaural                  Render 2-channel 3D stereo binaural WAV (Woodworth ITD + head shadow + pinna)"
    );
    eprintln!(
        "  --azimuth <deg>             Binaural horizontal azimuth in degrees (-180..180, default: 0)"
    );
    eprintln!(
        "  --elevation <deg>           Binaural vertical elevation in degrees (-90..90, default: 0)"
    );
    eprintln!(
        "  --distance <meters>         Mic/listener distance in meters (close-mic <0.3m vs Lombard >1.5m)"
    );
    eprintln!(
        "  --angle <degrees>           Speaker head turn in degrees (-180..180, 0 = on-axis)"
    );
    eprintln!(
        "  --syrinx <ratio>            Avian dual-source secondary pitch ratio (e.g. 1.5; 1D & 2D FDTD)"
    );
    eprintln!(
        "  --oq <0.25..0.88>           Klatt glottal Open Quotient override (smaller = pressed, larger = soft)"
    );
    eprintln!(
        "  --sq <1.0..5.0>             Klatt glottal Speed Quotient / opening-to-closing skew override"
    );
    eprintln!(
        "  --tilt <0..28>              Klatt spectral tilt attenuation in dB at 3 kHz (0 = bright, 18 = velvety)"
    );
    eprintln!(
        "  --tension <-1.0..1.0>       Phonation tension continuum (-1 = slack/breathy, 0 = modal, +1 = pressed/tense)"
    );
    eprintln!(
        "  --pharynx-ratio <0.35..0.62> Pharynx-to-tract length ratio (lower = bright oral, higher = deep pharyngeal)"
    );
    eprintln!(
        "  --palatal-vault <-1.0..1.0> Palatal arch height (-1 = flat low palate, +1 = high cathedral vault)"
    );
    eprintln!(
        "  --sibilant-sharpness <-1.0..1.0> Dentition sibilant sharpness (-1 = soft/lispy, +1 = keen bright /s, z, sh/)"
    );
    eprintln!(
        "  --nasality <-0.5..0.5>      Baseline velopharyngeal coupling bias (-0.5 = denasal, +0.5 = warm mask nasality)"
    );
    eprintln!(
        "  --prosody-dynamics <0.4..1.8> Stress-timed rhythmic contrast & metrical dynamics multiplier (default: 1.0)"
    );
    eprintln!(
        "  --drift <0.0..1.0>          Slow 1-3 Hz neuromuscular motor-unit drift & return-phase micro-variation"
    );
    print_dna_usage();
    print_frontier_usage();
    eprintln!();
    eprintln!("MODE:");
    eprintln!(
        "  --text <sentence>           Synthesize English text with inline physics/acting tags:"
    );
    eprintln!(
        "                              [stress], [whisper]..[/whisper], [breath], [pause:200ms], [sigh], [laugh],"
    );
    eprintln!(
        "                              [grunt], [gasp], [throat-clear], [sing:a3]..[/sing], [emotion:<name>],"
    );
    eprintln!(
        "                              [gas:<name>]..[/gas], [material:<name>]..[/material], [accent:<name>]..[/accent],"
    );
    eprintln!(
        "                              [cold]..[/cold], [clenched]..[/clenched], [dry]..[/dry], [congestion:0.8],"
    );
    eprintln!(
        "                              [clench:0.7], [hydration:0.2], [bpm:140], [adrenaline:0.8], [self-voice:0.4],"
    );
    eprintln!(
        "                              [azimuth:45], [pitch:+2st], [oq:0.4->0.75], [sq:2.5], [tl:4->18],"
    );
    eprintln!(
        "                              [f0:110->155->95], [larynx:-0.4->+0.3], [twang:0.1->0.7], [rate:0.85]"
    );
    eprintln!(
        "  --export-track <file.xtrack> Export the compiled 0.5 ms high-resolution acoustic parameter track"
    );
    eprintln!(
        "  --render-track <file.xtrack> Render audio directly from an edited .xtrack (or .ptrack/.gtrack) score"
    );
    eprintln!("  --build-bank <dir> <out.xbank>");
    eprintln!(
        "                              Build a non-AI Multisyn v2 .xbank bank from wav/+lab/ (.lab/.TextGrid), txt/, or flat dir"
    );
    eprintln!("  --build-speaker <dir> <out.xvx> <out.xbank>");
    eprintln!(
        "                              Build a self-contained character .xvx profile + linked 2-pass .xbank unit bank"
    );
    eprintln!(
        "  --align-from <boot.xbank>   Bootstrap pure-Rust Viterbi forced alignment from wav/ + txt/ (English & Ukrainian)"
    );
    eprintln!(
        "  --align-passes <1..=4>      Forced-alignment passes for --build-bank/--build-speaker (default: 2 self-aligned)"
    );
    eprintln!(
        "  --vocoder <auto|psola|world> Unit-bank waveform engine (auto = real recorded waveforms via .xwav when present)"
    );
    eprintln!(
        "  --audit <clip.wav>          Objective voice quality audit (add --compare-ref <real.wav> for same-line DTW/MCD)"
    );
    eprintln!(
        "  --audit-corpus <dir>        Held-out resynthesis audit of a profile/bank against real corpus lines"
    );
    eprintln!(
        "  --audit-bank <bank.xbank>   Phone-label purity of a unit bank (2-fold Gaussian phone classifier)"
    );
    eprintln!(
        "  --audit-lines <N>           Number of corpus lines for --audit-corpus (default: 8)"
    );
    eprintln!(
        "  --audit-out <dir>           Write real / copy-synth / WORLD / PSOLA audit WAVs for listening"
    );
    eprintln!(
        "  --bank-sr <16000|32000>     Override analysis sample rate (default: auto 32 kHz fullband for >=22 kHz WAVs)"
    );
    eprintln!(
        "  --copy-synth <in.wav>       Run pure-DSP WORLD vocoder copy-synthesis (or Fant VTLN conversion with --profile)"
    );
    eprintln!("  --post-wav <in.wav>         Shape voiced audio only; requires --load-profile");
    eprintln!(
        "  --post-stdin --post-stdout  Process raw 48 kHz little-endian f32 PCM through stdin/stdout"
    );
    eprintln!("  --constriction <0..1>       Voiced-only constriction amount (default: 0)");
    eprintln!("  --biometrics <preset|JSON>  Biometric preset or flat BiometricState JSON object");
    eprintln!("  --respirator <none|gp5|seva> Apply a gas-mask cavity and diaphragm preset");
    eprintln!(
        "  --lufs <value>              Integrated loudness target (default: -23 LUFS; true peak: -1 dBTP)"
    );
    eprintln!(
        "  --bank <path.xbank>         Explicit .xbank diphone bank for synthesis (auto-discovered in banks/ by default)"
    );
    eprintln!("  --engine <auto|diphone|parametric>");
    eprintln!(
        "                              Synthesis engine selector (default: auto uses banks/*.xbank when present)"
    );
    eprintln!(
        "  --bank-name <id>            Speaker name metadata for --build-bank (default: corpus directory name)"
    );
    eprintln!(
        "  --bank-female               Mark --build-bank speaker metadata as female (default: male)"
    );
    eprintln!(
        "  --bank-tract-cm <8..40>     Reference vocal-tract length in cm for --build-bank (default: 14.8 F / 17.4 M)"
    );
    eprintln!(
        "  --bank-max-variants <0..256> Max diphone variants per pair (0 = full-corpus contiguous Multisyn, default: 0)"
    );
    eprintln!(
        "  --bank-f0-min <40..400>     Minimum F0 analysis search bound in Hz for --build-bank/--copy-synth"
    );
    eprintln!(
        "  --bank-f0-max <80..700>     Maximum F0 analysis search bound in Hz for --build-bank/--copy-synth"
    );
    eprintln!(
        "  --convert <source.wav>      Speech-to-speech: preserve source acting/prosody with target anatomy"
    );
    eprintln!(
        "  --pipe-convert              Real-time streaming voice conversion: raw LE f32 mono PCM stdin -> stdout (44.1 kHz)"
    );
    eprintln!(
        "  --stream-morph <target>     Stream 512-sample chunks morphing live to a preset across /a e i o u/"
    );
    eprintln!("  --capture-score <in.wav> <out.mscore>");
    eprintln!(
        "                              Invert a mono WAV recording into an editable physical .mscore muscle score"
    );
    eprintln!("  --extract-prosody <in.wav> --out-json <file.json>");
    eprintln!(
        "                              Extract timing, pitch, energy, pauses and estimated delivery"
    );
    eprintln!(
        "  --reperform <score.mscore>  Re-perform a .mscore muscle score through the active speaker profile"
    );
    eprintln!("  --direct-region <s:e:f0:lar:grav:p:r>");
    eprintln!(
        "                              Edit a region of --reperform (start_s:end_s:f0_st:larynx:gravel:pressure:rate)"
    );
    eprintln!(
        "  --multimodal-3d             Inspect 3D multimodal (1,0)/(0,1) cutoffs & 500 Hz vs 6.5 kHz cross-mode energy"
    );
    eprintln!(
        "                              (requires --features gpu; optionally pass --out <path.wav> to render probe WAV)"
    );
    eprintln!(
        "  --benchmark                 Run CPU (and GPU when built with --features gpu) synthesis benchmarks"
    );
    eprintln!(
        "  --intelligibility           Run 12-vowel Peterson-Barney, /r/, /l/, and 13-band LTAS conformance benchmark"
    );
    eprintln!(
        "  --compare-ref <real.wav>    Compare rendered speech (or --compare-wav) against a real human voice WAV"
    );
    eprintln!(
        "  --compare-wav <synth.wav>   Existing WAV file to diff against --compare-ref without re-synthesizing"
    );
    eprintln!(
        "  --fdtd-2d                   Synthesize speech via 2D GPU Yee FDTD track renderer (requires --features gpu)"
    );
    eprintln!();
    eprintln!("OUTPUT OPTIONS:");
    eprintln!("  --out <path.wav>            Output WAV path (default: xovox_demo.wav)");
    eprintln!("  --glottis <lf|two-mass|continuum>");
    eprintln!(
        "                              Vocal-fold excitation model (default: lf; alias: ribbon)"
    );
    eprintln!("  --tract <formant|waveguide|hybrid-waveguide>");
    eprintln!(
        "                              Vocal-tract acoustic engine (default: formant; alias: hybrid)"
    );
    eprintln!(
        "  --sample-rate <Hz>          Output sample rate (e.g. 44100, 48000, 96000; default: 44100)"
    );
    eprintln!("  --oversample <1|2|4>        Internal physics oversampling factor (default: 2)");
    eprintln!(
        "  --wav-i24                   Write 24-bit studio PCM WAV (mono or stereo binaural)"
    );
    eprintln!(
        "  --wav-f32                   Write 32-bit IEEE float WAV instead of 16-bit PCM (mono modes)"
    );
    eprintln!("  --help                      Show this help message");
}

fn print_dna_usage() {
    eprintln!("  --mic <flat|condenser|broadcast|intimate|stage>");
    eprintln!(
        "                              Studio microphone & acoustic voicing profile (overrides anatomy.mic_profile)"
    );
    eprintln!(
        "  --mucosal-ripple <0..1>     Superior-inferior vocal-fold mucosal-wave ripple amplitude"
    );
    eprintln!(
        "  --glottal-skew <-0.25..0.25> Glottal pulse opening-vs-closing skew bias (Rothenberg/Alku NAQ)"
    );
    eprintln!(
        "  --trachea <9..18>           Subglottal tracheal airway length in cm (shifts Sg1/Sg2 resonances)"
    );
    eprintln!(
        "  --vowel-space <0.75..1.25>  Articulatory vowel-space expansion multiplier (compact vs hyper-articulate)"
    );
    eprintln!(
        "  --tongue-fronting <-1..1>   Habitual tongue fronting/backing posture bias (-1 backed, +1 fronted)"
    );
    eprintln!(
        "  --incisor-gap <0.5..4.0>    Upper-to-lower incisor jet gap in mm (shapes /s, z, sh/ frication)"
    );
    eprintln!(
        "  --tempo-elasticity <0..1>   Foot-level stressed vs unstressed rhythm push/pull elasticity"
    );
    eprintln!(
        "  --onset-softness <0..1>     Voicing onset softness (0 crisp glottal attack, 1 soft breathy onset)"
    );
    eprintln!(
        "  --abduction <0..1>          Pre-voiceless glottal abduction anticipation strength"
    );
    eprintln!(
        "  --declination <0.4..1.8>    Declarative F0 declination slope multiplier across clauses"
    );
    eprintln!("  --breath-intake <0..1>      Natural phrase-start respiratory inhalation level");
}

fn print_frontier_usage() {
    eprintln!("  --kargyraa <0..1>           Tuvan Kargyraa F0/2 ventricular subharmonic depth");
    eprintln!(
        "  --overtone-hz <400..6000>   Tuvan Sygit/Khoomei whistle overtone lock target frequency (Hz)"
    );
    eprintln!(
        "  --overtone-strength <0..1>  Tuvan whistle overtone lock strength (default: 0.85 with --overtone-hz)"
    );
    eprintln!("  --syrinx-ratio2 <0..4>      Avian tri-source syrinx third harmonic chord ratio");
    eprintln!(
        "  --head-motion <0..1>        6-DOF dynamic studio head-sway microphone motion depth"
    );
    eprintln!(
        "  --morph-to <profile>        Perceptual mid-utterance metamorphosis target profile"
    );
    eprintln!("  --graft-tract <profile>     Voice Algebra skull/tract geometry source override");
    eprintln!("  --graft-folds <profile>     Voice Algebra vocal-fold oscillator source override");
    eprintln!("  --graft-habits <profile>    Voice Algebra prosodic/motor habits source override");
    eprintln!("  --graft-space <profile>     4-way Voice Algebra acoustic space/wall/mic source");
    eprintln!(
        "  --size-scale <0.65..1.80>   4-way Voice Algebra proportional linear anatomical scale"
    );
    eprintln!(
        "  --pitch-shift <-18..18>     4-way Voice Algebra log-frequency pitch shift in semitones"
    );
    eprintln!(
        "  --synergy-arousal <-1..1>   Coupled neuromuscular arousal axis (-1 weary .. +1 urgent)"
    );
    eprintln!(
        "  --synergy-warmth <-1..1>    Coupled neuromuscular warmth axis (-1 stern .. +1 smiling)"
    );
    eprintln!(
        "  --synergy-dominance <-1..1> Coupled neuromuscular dominance axis (-1 intimate .. +1 commanding)"
    );
    eprintln!("  --synergy-grit <0..1>       Coupled neuromuscular ventricular grit drive");
}

fn parse_f32_range(flag: &str, raw: &str, min: f32, max: f32) -> Result<f32, String> {
    let val = raw
        .parse::<f32>()
        .map_err(|err| format!("error: invalid {flag} `{raw}`: {err}"))?;
    if !val.is_finite() || !(min..=max).contains(&val) {
        return Err(format!(
            "error: {flag} `{raw}` out of range (expected {min}..={max})"
        ));
    }
    Ok(val)
}

fn parse_direct_region(spec: &str) -> Result<DirectRegionSpec, String> {
    let parts: Vec<&str> = spec.split(':').map(str::trim).collect();
    if parts.len() != 7 || parts.iter().any(|p| p.is_empty()) {
        return Err(format!(
            "error: --direct-region expects `<start_s:end_s:f0_st:larynx:gravel:pressure:rate>`, got `{spec}`"
        ));
    }
    let start_s = parse_f32_range("--direct-region start_s", parts[0], 0.0, 3600.0)?;
    let end_s = parse_f32_range("--direct-region end_s", parts[1], 0.0, 3600.0)?;
    if end_s <= start_s {
        return Err(format!(
            "error: --direct-region end_s ({end_s}) must be greater than start_s ({start_s})"
        ));
    }
    let f0_shift_st = parse_f32_range("--direct-region f0_st", parts[2], -24.0, 24.0)?;
    let larynx_delta = parse_f32_range("--direct-region larynx", parts[3], -2.0, 2.0)?;
    let gravel_delta = parse_f32_range("--direct-region gravel", parts[4], -1.0, 1.0)?;
    let pressure_scale = parse_f32_range("--direct-region pressure", parts[5], 0.0, 4.0)?;
    let rate_scale = parse_f32_range("--direct-region rate", parts[6], 0.25, 4.0)?;
    Ok(DirectRegionSpec {
        start_s,
        end_s,
        f0_shift_st,
        larynx_delta,
        gravel_delta,
        pressure_scale,
        rate_scale,
    })
}

fn parse_source_language(raw: &str) -> Result<SourceLanguage, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "en" | "english" => Ok(SourceLanguage::English),
        "uk" | "ua" | "ukrainian" => Ok(SourceLanguage::Ukrainian),
        "auto" | "agnostic" | "language-agnostic" => Ok(SourceLanguage::LanguageAgnostic),
        _ => Err(format!(
            "error: unknown --source-lang `{raw}` (expected: en, uk, auto)"
        )),
    }
}

fn parse_args() -> Result<CliArgs, String> {
    parse_args_from(env::args().skip(1))
}

#[allow(clippy::too_many_lines)]
fn parse_args_from<I, S>(iter: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut cli = CliArgs {
        profile_name: String::from("male"),
        profile_explicit: false,
        bank_path: None,
        engine: EngineKind::Auto,
        bank_name: None,
        bank_female: false,
        bank_tract_cm: None,
        bank_max_variants: 0,
        bank_f0_min: None,
        bank_f0_max: None,
        bank_sr: None,
        align_from_bank: None,
        align_passes: 2,
        graft_spec: None,
        graft_tract: None,
        graft_folds: None,
        graft_habits: None,
        graft_space: None,
        size_scale: None,
        pitch_shift_st: None,
        clone_path: None,
        source_lang: SourceLanguage::LanguageAgnostic,
        optimize_steps: 0,
        gpu_fit: false,
        gpu_fit_pop: None,
        load_profile: None,
        save_profile: None,
        text_input: None,
        gas: None,
        material: None,
        age_years: None,
        emotion: None,
        accent: None,
        synergy_arousal: None,
        synergy_warmth: None,
        synergy_dominance: None,
        synergy_grit: None,
        congestion: None,
        clench: None,
        hydration: None,
        bpm: None,
        adrenaline: None,
        shiver: None,
        self_voice: 0.0,
        binaural: false,
        azimuth_deg: None,
        elevation_deg: None,
        distance_m: None,
        angle_deg: None,
        head_motion: None,
        syrinx_ratio: None,
        syrinx_ratio2: None,
        kargyraa_depth: None,
        overtone_hz: None,
        overtone_strength: None,
        morph_to: None,
        direct_regions: Vec::new(),
        mode: RunMode::Synthesize,
        glottis: GlottisKind::Lf,
        tract_model: TractModel::Formant,
        sample_rate: 44_100,
        oversample: 2,
        oq: None,
        sq: None,
        tilt_db: 0.0,
        tension: None,
        pharynx_ratio: None,
        palatal_vault: None,
        sibilant_sharpness: None,
        nasality: None,
        prosody_dynamics: None,
        drift: None,
        mic_profile: None,
        mucosal_ripple: None,
        glottal_skew: None,
        trachea_length_cm: None,
        vowel_space: None,
        tongue_fronting: None,
        incisor_gap_mm: None,
        tempo_elasticity: None,
        onset_softness: None,
        abduction: None,
        declination: None,
        breath_intake: None,
        export_track: None,
        out_json: None,
        compare_ref: None,
        compare_wav: None,
        vocoder: VocoderMode::Auto,
        audit_lines: 8,
        audit_out: None,
        wav_format: WavFormat::Pcm16,
        post_constriction: 0.0,
        post_biometrics: None,
        post_respirator: Respirator::None,
        post_lufs: -23.0,
        post_stdout: false,
        out_path: String::from("xovox_demo.wav"),
        out_path_explicit: false,
        show_help: false,
    };

    let mut args = iter.into_iter().map(Into::into);
    while let Some(arg) = args.next() {
        if try_parse_dna_flag(arg.as_str(), &mut args, &mut cli)?
            || try_parse_frontier_flag(arg.as_str(), &mut args, &mut cli)?
            || try_parse_diphone_flag(arg.as_str(), &mut args, &mut cli)?
        {
            continue;
        }
        let mut next_val = |flag: &str| {
            args.next()
                .ok_or_else(|| format!("error: {flag} requires a value"))
        };
        match arg.as_str() {
            "--help" | "-h" => {
                cli.show_help = true;
                return Ok(cli);
            }
            "--clone" => cli.clone_path = Some(next_val("--clone")?),
            "--source-lang" => {
                let raw = next_val("--source-lang")?;
                cli.source_lang = parse_source_language(&raw)?;
            }
            "--optimize-steps" => {
                let raw = next_val("--optimize-steps")?;
                cli.optimize_steps = raw
                    .parse::<usize>()
                    .map_err(|err| format!("error: invalid --optimize-steps `{raw}`: {err}"))?;
            }
            "--gpu-fit" => cli.gpu_fit = true,
            "--load-profile" => cli.load_profile = Some(next_val("--load-profile")?),
            "--post-wav" => cli.mode = RunMode::PostWav(next_val("--post-wav")?),
            "--post-stdin" => cli.mode = RunMode::PostStdin,
            "--post-stdout" => cli.post_stdout = true,
            "--constriction" => {
                cli.post_constriction =
                    parse_f32_range("--constriction", &next_val("--constriction")?, 0.0, 1.0)?;
            }
            "--biometrics" => cli.post_biometrics = Some(next_val("--biometrics")?),
            "--respirator" => {
                let raw = next_val("--respirator")?;
                cli.post_respirator = Respirator::from_name(&raw).ok_or_else(|| {
                    format!("error: unknown --respirator `{raw}` (expected: none, gp5, seva)")
                })?;
            }
            "--lufs" => {
                cli.post_lufs = parse_f32_range("--lufs", &next_val("--lufs")?, -70.0, 0.0)?;
            }
            "--save-profile" => cli.save_profile = Some(next_val("--save-profile")?),
            "--profile" => {
                cli.profile_name = next_val("--profile")?;
                cli.profile_explicit = true;
            }
            "--list-profiles" => cli.mode = RunMode::ListProfiles,
            "--graft" => cli.graft_spec = Some(next_val("--graft")?),
            "--gas" => {
                let raw = next_val("--gas")?;
                let parsed = GasMedium::from_name(&raw).ok_or_else(|| {
                    format!(
                        "error: unknown --gas `{raw}` (expected: air, helium, sf6, trimix, alpine, alien-dense, martian-co2, cryo-methane, hydrogen-helium)"
                    )
                })?;
                cli.gas = Some(parsed);
            }
            "--material" => {
                let raw = next_val("--material")?;
                let parsed = WallMaterial::from_name(&raw).ok_or_else(|| {
                    format!(
                        "error: unknown --material `{raw}` (expected: mucosa, cello, brass, stone, glass, chitin)"
                    )
                })?;
                cli.material = Some(parsed);
            }
            "--age" => {
                let raw = next_val("--age")?;
                cli.age_years = Some(parse_f32_range("--age", &raw, 5.0, 95.0)?);
            }
            "--emotion" => {
                let raw = next_val("--emotion")?;
                let parsed = EmotionPreset::from_name(&raw).ok_or_else(|| {
                    format!(
                        "error: unknown --emotion `{raw}` (expected: neutral, authority, whisper, shout, exhausted, terrified, singing)"
                    )
                })?;
                cli.emotion = Some(parsed);
            }
            "--accent" => {
                let raw = next_val("--accent")?;
                let parsed = AccentPreset::from_name(&raw).ok_or_else(|| {
                    format!(
                        "error: unknown --accent `{raw}` (expected: neutral, american, rp, slavic, twang, french, tough, ukrainian-zone)"
                    )
                })?;
                cli.accent = Some(parsed);
            }
            "--congestion" => {
                let raw = next_val("--congestion")?;
                cli.congestion = Some(parse_f32_range("--congestion", &raw, 0.0, 1.0)?);
            }
            "--clench" => {
                let raw = next_val("--clench")?;
                cli.clench = Some(parse_f32_range("--clench", &raw, 0.0, 1.0)?);
            }
            "--hydration" => {
                let raw = next_val("--hydration")?;
                cli.hydration = Some(parse_f32_range("--hydration", &raw, 0.0, 1.0)?);
            }
            "--bpm" => {
                let raw = next_val("--bpm")?;
                cli.bpm = Some(parse_f32_range("--bpm", &raw, 50.0, 190.0)?);
            }
            "--adrenaline" => {
                let raw = next_val("--adrenaline")?;
                cli.adrenaline = Some(parse_f32_range("--adrenaline", &raw, 0.0, 1.0)?);
            }
            "--shiver" => {
                let raw = next_val("--shiver")?;
                cli.shiver = Some(parse_f32_range("--shiver", &raw, 0.0, 1.0)?);
            }
            "--self-voice" => {
                let raw = next_val("--self-voice")?;
                cli.self_voice = parse_f32_range("--self-voice", &raw, 0.0, 1.0)?;
            }
            "--binaural" => cli.binaural = true,
            "--azimuth" => {
                let raw = next_val("--azimuth")?;
                cli.azimuth_deg = Some(parse_f32_range("--azimuth", &raw, -180.0, 180.0)?);
            }
            "--elevation" => {
                let raw = next_val("--elevation")?;
                cli.elevation_deg = Some(parse_f32_range("--elevation", &raw, -90.0, 90.0)?);
            }
            "--distance" => {
                let raw = next_val("--distance")?;
                cli.distance_m = Some(parse_f32_range("--distance", &raw, 0.03, 25.0)?);
            }
            "--angle" => {
                let raw = next_val("--angle")?;
                cli.angle_deg = Some(parse_f32_range("--angle", &raw, -180.0, 180.0)?);
            }
            "--syrinx" => {
                let raw = next_val("--syrinx")?;
                cli.syrinx_ratio = Some(parse_f32_range("--syrinx", &raw, 0.0, 4.0)?);
            }
            "--capture-score" => {
                let in_wav = next_val("--capture-score <in.wav>")?;
                let out_score = next_val("--capture-score <out.mscore>")?;
                cli.mode = RunMode::CaptureScore { in_wav, out_score };
            }
            "--extract-prosody" => {
                cli.mode = RunMode::ExtractProsody(next_val("--extract-prosody")?);
            }
            "--out-json" => cli.out_json = Some(next_val("--out-json")?),
            "--reperform" => cli.mode = RunMode::Reperform(next_val("--reperform")?),
            "--render-track" => cli.mode = RunMode::RenderTrack(next_val("--render-track")?),
            "--export-track" => cli.export_track = Some(next_val("--export-track")?),
            "--oq" => cli.oq = Some(parse_f32_range("--oq", &next_val("--oq")?, 0.25, 0.88)?),
            "--sq" => cli.sq = Some(parse_f32_range("--sq", &next_val("--sq")?, 1.0, 5.0)?),
            "--tilt" => {
                cli.tilt_db = parse_f32_range("--tilt", &next_val("--tilt")?, 0.0, 28.0)?;
            }
            "--tension" => {
                cli.tension = Some(parse_f32_range(
                    "--tension",
                    &next_val("--tension")?,
                    -1.0,
                    1.0,
                )?);
            }
            "--pharynx-ratio" => {
                cli.pharynx_ratio = Some(parse_f32_range(
                    "--pharynx-ratio",
                    &next_val("--pharynx-ratio")?,
                    0.35,
                    0.62,
                )?);
            }
            "--palatal-vault" => {
                cli.palatal_vault = Some(parse_f32_range(
                    "--palatal-vault",
                    &next_val("--palatal-vault")?,
                    -1.0,
                    1.0,
                )?);
            }
            "--sibilant-sharpness" => {
                cli.sibilant_sharpness = Some(parse_f32_range(
                    "--sibilant-sharpness",
                    &next_val("--sibilant-sharpness")?,
                    -1.0,
                    1.0,
                )?);
            }
            "--nasality" => {
                cli.nasality = Some(parse_f32_range(
                    "--nasality",
                    &next_val("--nasality")?,
                    -0.5,
                    0.5,
                )?);
            }
            "--prosody-dynamics" => {
                cli.prosody_dynamics = Some(parse_f32_range(
                    "--prosody-dynamics",
                    &next_val("--prosody-dynamics")?,
                    0.4,
                    1.8,
                )?);
            }
            "--drift" => {
                cli.drift = Some(parse_f32_range("--drift", &next_val("--drift")?, 0.0, 1.0)?);
            }
            "--sample-rate" => {
                let raw = next_val("--sample-rate")?;
                let sr = raw
                    .parse::<u32>()
                    .map_err(|err| format!("error: invalid --sample-rate `{raw}`: {err}"))?;
                if !(8_000..=192_000).contains(&sr) {
                    return Err(format!(
                        "error: --sample-rate `{raw}` out of range (expected 8000..=192000)"
                    ));
                }
                cli.sample_rate = sr;
            }
            "--oversample" => {
                let raw = next_val("--oversample")?;
                cli.oversample = match raw.trim() {
                    "1" => 1,
                    "2" => 2,
                    "4" => 4,
                    other => {
                        return Err(format!(
                            "error: invalid --oversample `{other}` (expected: 1, 2, 4)"
                        ));
                    }
                };
            }
            "--direct-region" => {
                let raw = next_val("--direct-region")?;
                cli.direct_regions.push(parse_direct_region(&raw)?);
            }
            "--multimodal-3d" => cli.mode = RunMode::Multimodal3d,
            "--convert" => cli.mode = RunMode::Convert(next_val("--convert")?),
            "--pipe-convert" => cli.mode = RunMode::PipeConvert,
            "--stream-morph" => cli.mode = RunMode::StreamMorph(next_val("--stream-morph")?),
            "--benchmark" => cli.mode = RunMode::Benchmark,
            "--intelligibility" => cli.mode = RunMode::Intelligibility,
            "--compare-ref" => cli.compare_ref = Some(next_val("--compare-ref")?),
            "--compare-wav" => cli.compare_wav = Some(next_val("--compare-wav")?),
            "--fdtd-2d" => cli.mode = RunMode::Fdtd2d,
            "--text" => cli.text_input = Some(next_val("--text")?),
            "--glottis" => {
                let raw = next_val("--glottis")?;
                cli.glottis = match raw.trim().to_ascii_lowercase().as_str() {
                    "lf" => GlottisKind::Lf,
                    "two-mass" => GlottisKind::TwoMass,
                    "continuum" | "ribbon" => GlottisKind::Continuum,
                    other => {
                        return Err(format!(
                            "error: unknown --glottis `{other}` (expected: lf, two-mass, continuum)"
                        ));
                    }
                };
            }
            "--tract" => {
                let raw = next_val("--tract")?;
                cli.tract_model = match raw.trim().to_ascii_lowercase().as_str() {
                    "formant" | "klatt" => TractModel::Formant,
                    "waveguide" | "tube" | "1d" => TractModel::Waveguide,
                    "hybrid-waveguide" | "hybrid_waveguide" | "hybrid" => {
                        TractModel::HybridWaveguide
                    }
                    other => {
                        return Err(format!(
                            "error: unknown --tract `{other}` (expected: formant, waveguide, hybrid-waveguide)"
                        ));
                    }
                };
            }
            "--wav-i24" => cli.wav_format = WavFormat::Pcm24,
            "--wav-f32" => cli.wav_format = WavFormat::Float32,
            "--out" => {
                cli.out_path = next_val("--out")?;
                cli.out_path_explicit = true;
            }
            other => return Err(format!("error: unknown argument `{other}`")),
        }
    }

    if matches!(cli.mode, RunMode::ExtractProsody(_)) && cli.out_json.is_none() {
        return Err("error: --extract-prosody requires --out-json <file.json>".into());
    }
    if cli.out_json.is_some() && !matches!(cli.mode, RunMode::ExtractProsody(_)) {
        return Err("error: --out-json requires --extract-prosody <in.wav>".into());
    }
    Ok(cli)
}

fn try_parse_dna_flag(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
    cli: &mut CliArgs,
) -> Result<bool, String> {
    let mut next_val = || {
        args.next()
            .ok_or_else(|| format!("error: {flag} requires a value"))
    };
    match flag {
        "--mic" => {
            let raw = next_val()?;
            let parsed = MicProfile::from_name(&raw).ok_or_else(|| {
                format!(
                    "error: unknown --mic `{raw}` (expected: flat, condenser, broadcast, intimate, stage)"
                )
            })?;
            cli.mic_profile = Some(parsed);
        }
        "--mucosal-ripple" => {
            cli.mucosal_ripple = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--glottal-skew" => {
            cli.glottal_skew = Some(parse_f32_range(flag, &next_val()?, -0.25, 0.25)?);
        }
        "--trachea" => {
            cli.trachea_length_cm = Some(parse_f32_range(flag, &next_val()?, 9.0, 18.0)?);
        }
        "--vowel-space" => {
            cli.vowel_space = Some(parse_f32_range(flag, &next_val()?, 0.75, 1.25)?);
        }
        "--tongue-fronting" => {
            cli.tongue_fronting = Some(parse_f32_range(flag, &next_val()?, -1.0, 1.0)?);
        }
        "--incisor-gap" => {
            cli.incisor_gap_mm = Some(parse_f32_range(flag, &next_val()?, 0.5, 4.0)?);
        }
        "--tempo-elasticity" => {
            cli.tempo_elasticity = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--onset-softness" => {
            cli.onset_softness = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--abduction" => {
            cli.abduction = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--declination" => {
            cli.declination = Some(parse_f32_range(flag, &next_val()?, 0.4, 1.8)?);
        }
        "--breath-intake" => {
            cli.breath_intake = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_parse_frontier_flag(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
    cli: &mut CliArgs,
) -> Result<bool, String> {
    let mut next_val = || {
        args.next()
            .ok_or_else(|| format!("error: {flag} requires a value"))
    };
    match flag {
        "--gpu-fit-pop" => {
            let raw = next_val()?;
            let pop = raw
                .parse::<usize>()
                .map_err(|err| format!("error: invalid {flag} `{raw}`: {err}"))?;
            cli.gpu_fit_pop = Some(pop.clamp(8, 4_096));
        }
        "--kargyraa" => {
            cli.kargyraa_depth = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--overtone-hz" => {
            cli.overtone_hz = Some(parse_f32_range(flag, &next_val()?, 400.0, 6_000.0)?);
        }
        "--overtone-strength" => {
            cli.overtone_strength = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--syrinx-ratio2" => {
            cli.syrinx_ratio2 = Some(parse_f32_range(flag, &next_val()?, 0.0, 4.0)?);
        }
        "--head-motion" => {
            cli.head_motion = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        "--morph-to" => {
            cli.morph_to = Some(next_val()?);
        }
        "--graft-tract" => {
            cli.graft_tract = Some(next_val()?);
        }
        "--graft-folds" => {
            cli.graft_folds = Some(next_val()?);
        }
        "--graft-habits" => {
            cli.graft_habits = Some(next_val()?);
        }
        "--graft-space" => {
            cli.graft_space = Some(next_val()?);
        }
        "--size-scale" => {
            cli.size_scale = Some(parse_f32_range(flag, &next_val()?, 0.65, 1.80)?);
        }
        "--pitch-shift" => {
            cli.pitch_shift_st = Some(parse_f32_range(flag, &next_val()?, -18.0, 18.0)?);
        }
        "--synergy-arousal" => {
            cli.synergy_arousal = Some(parse_f32_range(flag, &next_val()?, -1.0, 1.0)?);
        }
        "--synergy-warmth" => {
            cli.synergy_warmth = Some(parse_f32_range(flag, &next_val()?, -1.0, 1.0)?);
        }
        "--synergy-dominance" => {
            cli.synergy_dominance = Some(parse_f32_range(flag, &next_val()?, -1.0, 1.0)?);
        }
        "--synergy-grit" => {
            cli.synergy_grit = Some(parse_f32_range(flag, &next_val()?, 0.0, 1.0)?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[allow(clippy::too_many_lines)]
fn try_parse_diphone_flag(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
    cli: &mut CliArgs,
) -> Result<bool, String> {
    let mut next_val = || {
        args.next()
            .ok_or_else(|| format!("error: {flag} requires a value"))
    };
    match flag {
        "--build-bank" => {
            let corpus_dir = next_val()?;
            let out_bank = next_val()?;
            cli.mode = RunMode::BuildBank {
                corpus_dir,
                out_bank,
            };
        }
        "--build-speaker" => {
            let corpus_dir = next_val()?;
            let out_profile = next_val()?;
            let out_bank = next_val()?;
            cli.mode = RunMode::BuildSpeaker {
                corpus_dir,
                out_profile,
                out_bank,
            };
        }
        "--copy-synth" => {
            cli.mode = RunMode::CopySynth(next_val()?);
        }
        "--audit" => {
            cli.mode = RunMode::Audit(next_val()?);
        }
        "--audit-corpus" => {
            cli.mode = RunMode::AuditCorpus(next_val()?);
        }
        "--audit-align" => {
            cli.mode = RunMode::AuditAlign(next_val()?);
        }
        "--audit-bank" => {
            cli.mode = RunMode::AuditBank(next_val()?);
        }
        "--audit-lines" => {
            let raw = next_val()?;
            let n = raw
                .parse::<usize>()
                .map_err(|err| format!("error: invalid {flag} `{raw}`: {err}"))?;
            cli.audit_lines = n.clamp(1, 200);
        }
        "--audit-out" => {
            cli.audit_out = Some(next_val()?);
        }
        "--vocoder" => {
            let raw = next_val()?;
            cli.vocoder = match raw.trim().to_ascii_lowercase().as_str() {
                "auto" => VocoderMode::Auto,
                "psola" | "waveform" | "real" => VocoderMode::Psola,
                "world" | "parametric" => VocoderMode::World,
                other => {
                    return Err(format!(
                        "error: unknown --vocoder `{other}` (expected: auto, psola, world)"
                    ));
                }
            };
        }
        "--bank" => {
            cli.bank_path = Some(next_val()?);
        }
        "--engine" => {
            let raw = next_val()?;
            cli.engine = match raw.trim().to_ascii_lowercase().as_str() {
                "auto" => EngineKind::Auto,
                "diphone" | "bank" | "unit" => EngineKind::Diphone,
                "parametric" | "formant" | "rules" => EngineKind::Parametric,
                other => {
                    return Err(format!(
                        "error: unknown --engine `{other}` (expected: auto, diphone, parametric)"
                    ));
                }
            };
        }
        "--bank-name" => {
            cli.bank_name = Some(next_val()?);
        }
        "--bank-female" => {
            cli.bank_female = true;
        }
        "--bank-tract-cm" => {
            cli.bank_tract_cm = Some(parse_f32_range(flag, &next_val()?, 8.0, 40.0)?);
        }
        "--bank-max-variants" => {
            let raw = next_val()?;
            let parsed = raw
                .parse::<usize>()
                .map_err(|err| format!("error: invalid {flag} `{raw}`: {err}"))?;
            cli.bank_max_variants = parsed.min(256);
        }
        "--bank-sr" => {
            let raw = next_val()?;
            let sr = raw
                .parse::<u32>()
                .map_err(|err| format!("error: invalid {flag} `{raw}`: {err}"))?;
            if sr != ANALYSIS_SR_HZ && sr != FULLBAND_ANALYSIS_SR_HZ {
                return Err(format!(
                    "error: {flag} expects `16000` or `32000`, got `{sr}`"
                ));
            }
            cli.bank_sr = Some(sr);
        }
        "--align-from" => {
            cli.align_from_bank = Some(next_val()?);
        }
        "--align-passes" => {
            let raw = next_val()?;
            let passes = raw
                .parse::<u8>()
                .map_err(|err| format!("error: invalid {flag} `{raw}`: {err}"))?;
            if !(1..=4).contains(&passes) {
                return Err(format!("error: {flag} expects 1..=4, got `{passes}`"));
            }
            cli.align_passes = passes;
        }
        "--bank-f0-min" => {
            cli.bank_f0_min = Some(parse_f32_range(flag, &next_val()?, 40.0, 400.0)?);
        }
        "--bank-f0-max" => {
            cli.bank_f0_max = Some(parse_f32_range(flag, &next_val()?, 80.0, 700.0)?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn find_default_bank_file(filename: &str) -> Option<String> {
    if let Some(stem) = filename
        .strip_suffix(".xbank")
        .or_else(|| filename.strip_suffix(".pbank"))
        .or_else(|| filename.strip_suffix(".gbank"))
    {
        for ext in ["xbank", "pbank", "gbank"] {
            let cand_name = format!("{stem}.{ext}");
            if let Some(found) = find_default_bank_file_exact(&cand_name) {
                return Some(found);
            }
        }
    }
    find_default_bank_file_exact(filename)
}

fn find_default_bank_file_exact(filename: &str) -> Option<String> {
    let candidates = [
        Path::new("banks").join(filename),
        Path::new("..").join("banks").join(filename),
        Path::new("..").join("..").join("banks").join(filename),
    ];
    for cand in candidates {
        if cand.is_file() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for ancestor in dir.ancestors().take(4) {
            let cand = ancestor.join("banks").join(filename);
            if cand.is_file() {
                return Some(cand.to_string_lossy().into_owned());
            }
        }
    }
    None
}

fn is_safe_linked_bank_ref(bank_ref: &str) -> bool {
    if bank_ref.is_empty()
        || bank_ref.starts_with("\\\\")
        || bank_ref.starts_with("//")
        || bank_ref.contains('\0')
    {
        return false;
    }
    let path = Path::new(bank_ref);
    let is_valid_bank = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("xbank")
                || ext.eq_ignore_ascii_case("pbank")
                || ext.eq_ignore_ascii_case("gbank")
        });
    if !is_valid_bank {
        return false;
    }
    for comp in path.components() {
        match comp {
            std::path::Component::ParentDir => return false,
            std::path::Component::Prefix(prefix) => {
                if matches!(
                    prefix.kind(),
                    std::path::Prefix::UNC(..)
                        | std::path::Prefix::VerbatimUNC(..)
                        | std::path::Prefix::DeviceNS(..)
                ) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn canonical_within_allowed_roots(candidate: &Path, profile_path: Option<&str>) -> Option<String> {
    let canon = fs::canonicalize(candidate).ok()?;
    if !canon.is_file() {
        return None;
    }
    if let Some(prof_path) = profile_path
        && let Some(parent) = Path::new(prof_path).parent()
        && !parent.as_os_str().is_empty()
        && let Ok(root) = fs::canonicalize(parent)
        && canon.starts_with(&root)
    {
        return Some(canon.to_string_lossy().into_owned());
    }
    if let Ok(cwd) = std::env::current_dir()
        && let Ok(cwd_canon) = fs::canonicalize(cwd)
        && canon.starts_with(&cwd_canon)
    {
        return Some(canon.to_string_lossy().into_owned());
    }
    None
}

fn resolve_linked_unit_bank(profile_path: Option<&str>, bank_ref: &str) -> Option<String> {
    if !is_safe_linked_bank_ref(bank_ref) {
        return None;
    }
    let direct = Path::new(bank_ref);
    if let Some(prof_path) = profile_path
        && !direct.is_absolute()
        && let Some(parent) = Path::new(prof_path).parent()
        && !parent.as_os_str().is_empty()
        && let Some(found) = canonical_within_allowed_roots(&parent.join(direct), profile_path)
    {
        return Some(found);
    }
    canonical_within_allowed_roots(direct, profile_path)
}

fn resolve_diphone_bank_path(
    cli: &CliArgs,
    profile: &SpeakerProfile,
    profile_unit_bank: Option<&str>,
) -> Result<Option<String>, String> {
    if cli.engine == EngineKind::Parametric {
        return Ok(None);
    }
    if let Some(ref explicit) = cli.bank_path {
        return Ok(Some(explicit.clone()));
    }
    // A `.glottis` profile with its OWN linked `unit_bank=` uses that speaker's own bank
    // automatically unless overridden by `--engine parametric` or explicit physical modes.
    if let Some(linked) = profile_unit_bank {
        let compat_auto = cli.glottis == GlottisKind::Lf
            && cli.tract_model == TractModel::Formant
            && cli.morph_to.is_none();
        if cli.engine == EngineKind::Diphone || compat_auto {
            if let Some(found) = resolve_linked_unit_bank(cli.load_profile.as_deref(), linked) {
                return Ok(Some(found));
            }
            if cli.engine == EngineKind::Diphone {
                return Err(format!(
                    "error: profile linked unit bank `{linked}` was not found"
                ));
            }
            eprintln!(
                "note: profile linked unit bank `{linked}` not found; speaking from parametric profile"
            );
            return Ok(None);
        }
    }
    if cli.engine == EngineKind::Auto
        && (cli.glottis != GlottisKind::Lf
            || cli.tract_model != TractModel::Formant
            || cli.clone_path.is_some()
            || cli.load_profile.is_some()
            || cli.morph_to.is_some())
    {
        return Ok(None);
    }

    let prefer_female =
        profile.habits.base_f0_hz >= 152.0 || profile.anatomy.tract_length_cm <= 15.9;
    let search_order = if prefer_female {
        [
            "studio_female_fullband.xbank",
            "us_female_slt.xbank",
            "studio_male_fullband.xbank",
            "us_male_rms.xbank",
        ]
    } else {
        [
            "studio_male_fullband.xbank",
            "us_male_rms.xbank",
            "studio_female_fullband.xbank",
            "us_female_slt.xbank",
        ]
    };
    for cand in search_order {
        if let Some(found) = find_default_bank_file(cand) {
            return Ok(Some(found));
        }
    }

    if cli.engine == EngineKind::Diphone {
        Err(format!(
            "error: --engine diphone requested, but neither `banks/{}` nor `--bank <path.xbank>` was found",
            search_order[0]
        ))
    } else {
        Ok(None)
    }
}

struct CorpusPair {
    stem: String,
    wav_path: std::path::PathBuf,
    align_path: Option<std::path::PathBuf>,
    txt_path: Option<std::path::PathBuf>,
}

fn collect_corpus_pairs(
    corpus_dir: &str,
    allow_txt_alignment: bool,
) -> Result<Vec<CorpusPair>, String> {
    let root = Path::new(corpus_dir);
    if !root.is_dir() {
        return Err(format!(
            "error: corpus directory `{corpus_dir}` does not exist"
        ));
    }
    let wav_sub = root.join("wav");
    let wav_dir = if wav_sub.is_dir() {
        wav_sub
    } else {
        root.to_path_buf()
    };
    let lab_dir = root.join("lab");
    let txt_dir = root.join("txt");

    let mut pairs: Vec<CorpusPair> = Vec::new();
    let entries = fs::read_dir(&wav_dir)
        .map_err(|err| format!("error reading `{}`: {err}", wav_dir.display()))?;
    for entry in entries.flatten() {
        let wav_path = entry.path();
        if wav_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            && let Some(stem) = wav_path.file_stem().and_then(|s| s.to_str())
        {
            let align_path = [
                lab_dir.join(format!("{stem}.TextGrid")),
                lab_dir.join(format!("{stem}.lab")),
                wav_dir.join(format!("{stem}.TextGrid")),
                wav_dir.join(format!("{stem}.lab")),
                root.join(format!("{stem}.TextGrid")),
                root.join(format!("{stem}.lab")),
            ]
            .into_iter()
            .find(|p| p.is_file());
            let txt_path = [
                txt_dir.join(format!("{stem}.txt")),
                wav_dir.join(format!("{stem}.normalized.txt")),
                wav_dir.join(format!("{stem}.txt")),
                root.join(format!("{stem}.normalized.txt")),
                root.join(format!("{stem}.txt")),
            ]
            .into_iter()
            .find(|p| p.is_file());
            if align_path.is_some() || (allow_txt_alignment && txt_path.is_some()) {
                pairs.push(CorpusPair {
                    stem: stem.to_owned(),
                    wav_path,
                    align_path,
                    txt_path,
                });
            }
        }
    }
    pairs.sort_by(|a, b| a.stem.cmp(&b.stem));
    if pairs.is_empty() {
        return Err(format!(
            "error: no matching *.wav + *.{{lab,TextGrid}} (or *.txt with --align-from) found in `{corpus_dir}`"
        ));
    }
    Ok(pairs)
}

#[derive(Clone, Copy)]
struct BankBuildOverrides<'a> {
    speaker_name: &'a str,
    is_female: bool,
    tract_cm: f32,
    f0_min: f32,
    f0_max: f32,
    bootstrap_path: Option<&'a str>,
}

struct AnalyzedUtt {
    utt_id: u16,
    labs: Vec<LabSegment>,
    frames: Vec<xovox_core::AcousticFrame>,
    pcm: Vec<i16>,
    forced_text: Option<String>,
    align_conf: f32,
}

#[allow(clippy::too_many_lines)]
fn build_bank_from_corpus(
    cli: &CliArgs,
    corpus_dir: &str,
    out_bank: &str,
    overrides: BankBuildOverrides<'_>,
) -> Result<DiphoneBank, String> {
    let started = Instant::now();
    let bootstrap_bank = if let Some(boot_path) = overrides.bootstrap_path {
        Some(DiphoneBank::load_from_file(boot_path).map_err(|err| {
            format!("error loading --align-from bootstrap bank `{boot_path}`: {err}")
        })?)
    } else {
        None
    };

    let pairs = collect_corpus_pairs(corpus_dir, bootstrap_bank.is_some())?;

    // Auto-select fullband 32 kHz (0â€“16 kHz studio air) when input WAVs are >= 22.05 kHz.
    let first_sr = pairs[0]
        .wav_path
        .to_str()
        .and_then(|p| read_wav(p).ok())
        .map_or(ANALYSIS_SR_HZ, |w| w.sample_rate);
    let analysis_sr = cli.bank_sr.unwrap_or(if first_sr >= 22_050 {
        FULLBAND_ANALYSIS_SR_HZ
    } else {
        ANALYSIS_SR_HZ
    });
    let max_variants = cli.bank_max_variants.min(256);

    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(pairs.len().max(1));
    println!(
        "Analyzing {} sentences from `{corpus_dir}` across {threads} threads (src={} Hz -> analysis={} Hz, female={}, tract={:.1} cm, max_var={max_variants})...",
        pairs.len(),
        first_sr,
        analysis_sr,
        overrides.is_female,
        overrides.tract_cm,
    );

    let indexed_pairs: Vec<(u16, CorpusPair)> = pairs
        .into_iter()
        .enumerate()
        .take(usize::from(u16::MAX))
        .map(|(i, p)| (i as u16, p))
        .collect();
    let chunk_size = indexed_pairs.len().div_ceil(threads).max(1);
    let boot_ref = bootstrap_bank.as_ref();

    let mut analyzed: Vec<AnalyzedUtt> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in indexed_pairs.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (utt_id, pair) in chunk {
                    let Some(wav_str) = pair.wav_path.to_str() else {
                        continue;
                    };
                    let Ok(wav) = read_wav(wav_str) else {
                        continue;
                    };
                    let frames = analyze_wav_world_for_sr(
                        &wav.samples,
                        wav.sample_rate,
                        overrides.f0_min,
                        overrides.f0_max,
                        analysis_sr,
                    );
                    if frames.len() < 4 {
                        continue;
                    }
                    let (labs, forced_text, align_conf) = if let Some(ref ap) = pair.align_path {
                        let Ok(raw_lab) = fs::read_to_string(ap) else {
                            continue;
                        };
                        let lab_text = raw_lab.trim_start_matches('\u{FEFF}');
                        (parse_alignment_file(lab_text), None, 1.0_f32)
                    } else if let (Some(tp), Some(boot)) = (&pair.txt_path, boot_ref) {
                        let Ok(raw_txt) = fs::read_to_string(tp) else {
                            continue;
                        };
                        let txt = raw_txt.trim_start_matches('\u{FEFF}').trim().to_owned();
                        if txt.is_empty() {
                            continue;
                        }
                        let (aligned, conf) = forced_align_text(&frames, &txt, boot);
                        (aligned, Some(txt), conf)
                    } else {
                        continue;
                    };
                    if labs.len() >= 2 {
                        let pcm = xovox_core::psola::resample_pcm_to_i16(
                            &wav.samples,
                            wav.sample_rate,
                            analysis_sr,
                        );
                        local.push(AnalyzedUtt {
                            utt_id: *utt_id,
                            labs,
                            frames,
                            pcm,
                            forced_text,
                            align_conf,
                        });
                    }
                }
                local
            }));
        }
        let mut merged = Vec::new();
        for h in handles {
            if let Ok(part) = h.join() {
                merged.extend(part);
            }
        }
        merged
    });
    analyzed.sort_by_key(|u| u.utt_id);
    if analyzed.is_empty() {
        return Err(String::from(
            "error: failed to analyze any valid utterances",
        ));
    }

    let total_frames: usize = analyzed.iter().map(|u| u.frames.len()).sum();
    let mut all_frames = Vec::with_capacity(total_frames);
    for utt in &analyzed {
        all_frames.extend_from_slice(&utt.frames);
    }
    let meta = compute_speaker_meta_for_sr(
        &all_frames,
        overrides.speaker_name,
        overrides.is_female,
        overrides.tract_cm,
        analysis_sr,
    );

    let forced_count = analyzed.iter().filter(|u| u.forced_text.is_some()).count();
    let p1_min_conf = if forced_count >= 50 {
        0.72_f32
    } else {
        0.45_f32
    };
    let p2_min_conf = if forced_count >= 50 {
        0.76_f32
    } else {
        0.45_f32
    };
    let mut final_min_conf = p1_min_conf;
    if cli.align_passes >= 2 && forced_count >= 10 {
        let mut pass1_refs: Vec<(u16, &[LabSegment], &[xovox_core::AcousticFrame])> = analyzed
            .iter()
            .filter(|u| u.forced_text.is_none() || u.align_conf >= p1_min_conf)
            .map(|u| (u.utt_id, u.labs.as_slice(), u.frames.as_slice()))
            .collect();
        if pass1_refs.len() < 8 {
            pass1_refs = analyzed
                .iter()
                .map(|u| (u.utt_id, u.labs.as_slice(), u.frames.as_slice()))
                .collect();
        }
        let p1_kept = pass1_refs.len();
        let p1_mean_conf: f32 =
            analyzed.iter().map(|u| u.align_conf).sum::<f32>() / (analyzed.len().max(1) as f32);
        let pass1_bank =
            DiphoneBank::build_from_utterances(meta.clone(), &pass1_refs, max_variants);
        println!(
            "  Pass 1 forced alignment: kept {p1_kept}/{forced_count} clean utts (mean conf={p1_mean_conf:.2}, {} pairs) -> running Pass 2 speaker self-alignment...",
            pass1_bank.covered_pair_count()
        );
        let p2_chunk = analyzed.len().div_ceil(threads).max(1);
        let p1_ref = &pass1_bank;
        std::thread::scope(|scope| {
            for chunk in analyzed.chunks_mut(p2_chunk) {
                scope.spawn(move || {
                    for utt in chunk.iter_mut() {
                        if let Some(ref txt) = utt.forced_text {
                            let (refined, conf) = forced_align_text(&utt.frames, txt, p1_ref);
                            if refined.len() >= 2 {
                                utt.labs = refined;
                                utt.align_conf = conf;
                            }
                        }
                    }
                });
            }
        });
        let mut pass2_refs: Vec<(u16, &[LabSegment], &[xovox_core::AcousticFrame])> = analyzed
            .iter()
            .filter(|u| u.forced_text.is_none() || u.align_conf >= p2_min_conf)
            .map(|u| (u.utt_id, u.labs.as_slice(), u.frames.as_slice()))
            .collect();
        if pass2_refs.len() < 8 {
            pass2_refs = analyzed
                .iter()
                .map(|u| (u.utt_id, u.labs.as_slice(), u.frames.as_slice()))
                .collect();
        }
        let p2_mean_conf: f32 = analyzed
            .iter()
            .filter(|u| u.forced_text.is_none() || u.align_conf >= p2_min_conf)
            .map(|u| u.align_conf)
            .sum::<f32>()
            / (pass2_refs.len().max(1) as f32);
        println!(
            "  Pass 2 speaker self-alignment: retained {}/{} high-confidence utts (mean conf={p2_mean_conf:.2})",
            pass2_refs.len(),
            analyzed.len()
        );
        final_min_conf = if pass2_refs.len() < 8 {
            f32::NEG_INFINITY
        } else {
            p2_min_conf
        };
    }
    let hop_samples = (analysis_sr / 200) as usize;
    let mut final_refs: Vec<UtterancePcmRef<'_>> = analyzed
        .iter()
        .filter(|u| u.forced_text.is_none() || u.align_conf >= final_min_conf)
        .map(|u| {
            (
                u.utt_id,
                u.labs.as_slice(),
                u.frames.as_slice(),
                u.pcm.as_slice(),
            )
        })
        .collect();
    if final_refs.is_empty() {
        final_refs = analyzed
            .iter()
            .map(|u| {
                (
                    u.utt_id,
                    u.labs.as_slice(),
                    u.frames.as_slice(),
                    u.pcm.as_slice(),
                )
            })
            .collect();
    }
    let (bank, bank_pcm) =
        DiphoneBank::build_from_utterances_with_pcm(meta, &final_refs, hop_samples, max_variants);

    if let Some(parent) = Path::new(out_bank).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("error creating directory `{}`: {err}", parent.display()))?;
    }
    let encoded = bank.save_to_bytes();
    fs::write(out_bank, &encoded)
        .map_err(|err| format!("error writing `.xbank` file `{out_bank}`: {err}"))?;
    let xwav_path = if out_bank.as_bytes().ends_with(b".gbank")
        || out_bank.as_bytes().ends_with(b".GBANK")
    {
        xovox_core::psola::companion_gwav_path(out_bank)
    } else if out_bank.as_bytes().ends_with(b".pbank") || out_bank.as_bytes().ends_with(b".PBANK") {
        xovox_core::psola::companion_pwav_path(out_bank)
    } else {
        xovox_core::psola::companion_xwav_path(out_bank)
    };
    let pool = xovox_core::psola::WaveformPool::new(analysis_sr, bank_pcm);
    if pool.matches_bank(&bank) {
        pool.save_to_file(&xwav_path)?;
        println!(
            "  Saved real-waveform pool `{xwav_path}` ({:.1} MB, {} Hz) for TD-PSOLA playback",
            (pool.pcm.len() * 2) as f64 / (1024.0 * 1024.0),
            pool.sample_rate
        );
    } else {
        eprintln!("warning: waveform pool length mismatch; `.xwav` not written");
    }

    let elapsed_s = started.elapsed().as_secs_f64();
    let size_mb = (encoded.len() as f64) / (1024.0 * 1024.0);
    println!(
        "Built Multisyn v2 `{out_bank}` in {elapsed_s:.2}s ({size_mb:.2} MB): speaker=`{}`, sr={} Hz, median_F0={:.1} Hz, tract={:.1} cm, pairs={}/1681, units={}, pool_frames={} (from {} utts)",
        bank.meta.name,
        bank.meta.sample_rate,
        bank.meta.base_f0_hz,
        bank.meta.tract_length_cm,
        bank.covered_pair_count(),
        bank.units.len(),
        bank.frame_pool.len(),
        analyzed.len(),
    );
    Ok(bank)
}

fn run_build_bank(cli: &CliArgs, corpus_dir: &str, out_bank: &str) -> Result<(), String> {
    let speaker_name = cli.bank_name.clone().unwrap_or_else(|| {
        Path::new(corpus_dir)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("studio-corpus")
            .to_owned()
    });
    let is_female = cli.bank_female;
    let tract_cm = cli
        .bank_tract_cm
        .unwrap_or(if is_female { 14.8 } else { 17.4 });
    let f0_min = cli
        .bank_f0_min
        .unwrap_or(if is_female { 105.0 } else { 55.0 });
    let f0_max = cli
        .bank_f0_max
        .unwrap_or(if is_female { 380.0 } else { 230.0 });
    let _bank = build_bank_from_corpus(
        cli,
        corpus_dir,
        out_bank,
        BankBuildOverrides {
            speaker_name: &speaker_name,
            is_female,
            tract_cm,
            f0_min,
            f0_max,
            bootstrap_path: cli.align_from_bank.as_deref(),
        },
    )?;
    Ok(())
}

fn resample_linear_mono(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return samples.to_vec();
    }
    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let max_idx = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let lo = (pos.floor() as usize).min(max_idx);
        let hi = (lo + 1).min(max_idx);
        let frac = (pos - lo as f64) as f32;
        out.push(samples[lo] * (1.0 - frac) + samples[hi] * frac);
    }
    out
}

#[allow(clippy::too_many_lines)]
fn run_build_speaker(
    cli: &CliArgs,
    corpus_dir: &str,
    out_profile: &str,
    out_bank: &str,
) -> Result<(), String> {
    let speaker_name = cli.bank_name.clone().unwrap_or_else(|| {
        Path::new(corpus_dir)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("speaker")
            .to_owned()
    });
    let pairs = collect_corpus_pairs(corpus_dir, true)?;

    // 1. Assemble up to 42 seconds of clean audio from the speaker's clips for VoiceProfile cloning.
    let mut clone_samples: Vec<f32> = Vec::new();
    let mut clone_sr: u32 = 0;
    let mut clips_used = 0usize;
    let max_clone_s = 42.0_f64;
    for pair in &pairs {
        let Some(wav_str) = pair.wav_path.to_str() else {
            continue;
        };
        let Ok(wav) = read_wav(wav_str) else {
            continue;
        };
        if wav.samples.len() < (wav.sample_rate as usize / 5) {
            continue;
        }
        if clone_sr == 0 {
            clone_sr = wav.sample_rate;
        }
        let seg = resample_linear_mono(&wav.samples, wav.sample_rate, clone_sr);
        clone_samples.extend_from_slice(&seg);
        clone_samples.resize(clone_samples.len() + (clone_sr as usize / 4), 0.0);
        clips_used += 1;
        if (clone_samples.len() as f64) / f64::from(clone_sr) >= max_clone_s {
            break;
        }
    }
    if clone_samples.is_empty() || clone_sr == 0 {
        return Err(format!(
            "error: no readable WAV clips found in `{corpus_dir}` for speaker profile cloning"
        ));
    }

    println!(
        "Cloning speaker profile `{speaker_name}` from {clips_used} clips ({:.1}s @ {clone_sr} Hz)...",
        (clone_samples.len() as f64) / f64::from(clone_sr)
    );
    let mut report = clone_voice_from_samples(&clone_samples, clone_sr, speaker_name.clone());
    if cli.optimize_steps > 0 {
        report = optimize_cloned_profile(report, &clone_samples, clone_sr, cli.optimize_steps);
    }
    let gpu_fit_pop = cli.gpu_fit_pop.unwrap_or(64).clamp(8, 4_096);
    if cli.gpu_fit {
        #[cfg(feature = "gpu")]
        {
            report.profile =
                run_gpu_fit(&report, &clone_samples, clone_sr as f32, gpu_fit_pop, false);
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err(format!(
                "--gpu-fit (pop={gpu_fit_pop}) requires building xovox-cli with `--features gpu`"
            ));
        }
    }

    let wavetable_bank =
        build_wavetable_bank(&report.effort_wavetables, report.glottal_wavetable.as_ref());
    let vowels = measure_speaker_vowels(&clone_samples, clone_sr, cli.source_lang);
    let consonants = measure_speaker_consonants(&clone_samples, clone_sr);
    let pause_median_s = measure_speaker_pause_s(&clone_samples, clone_sr);
    apply_measured_identity(&mut report.profile, &vowels, &consonants);

    let is_female = cli.bank_female || report.median_f0_hz >= 158.0;
    let tract_cm = cli
        .bank_tract_cm
        .unwrap_or(report.profile.anatomy.tract_length_cm.clamp(11.0, 22.0));
    let f0_min = cli
        .bank_f0_min
        .unwrap_or((report.median_f0_hz * 0.50).clamp(50.0, 140.0));
    let f0_max = cli
        .bank_f0_max
        .unwrap_or((report.median_f0_hz * 2.15).clamp(180.0, 460.0));

    // 2. Pick explicit `--align-from`, or auto-pick a same-sex studio bank if transcripts need
    //    pure-Rust forced alignment.
    let needs_forced_align = pairs
        .iter()
        .any(|p| p.align_path.is_none() && p.txt_path.is_some());
    let auto_boot = if cli.align_from_bank.is_none() && needs_forced_align {
        let cands = if is_female {
            ["studio_female_fullband.xbank", "us_female_slt.xbank"]
        } else {
            ["studio_male_fullband.xbank", "us_male_rms.xbank"]
        };
        cands.into_iter().find_map(find_default_bank_file)
    } else {
        None
    };
    let bootstrap_path = cli.align_from_bank.as_deref().or(auto_boot.as_deref());
    if needs_forced_align && bootstrap_path.is_none() {
        return Err(String::from(
            "error: corpus contains .txt transcripts requiring forced alignment; pass `--align-from <boot.xbank>`",
        ));
    }

    let _bank = build_bank_from_corpus(
        cli,
        corpus_dir,
        out_bank,
        BankBuildOverrides {
            speaker_name: &speaker_name,
            is_female,
            tract_cm,
            f0_min,
            f0_max,
            bootstrap_path,
        },
    )?;

    // 3. Save self-contained `.glottis` VoiceProfile linked directly to this speaker's own `.gbank`.
    if let Some(parent) = Path::new(out_profile).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("error creating directory `{}`: {err}", parent.display()))?;
    }
    let saved = VoiceProfile::new(
        report.profile,
        StoredGlottalSource {
            wavetable_bank,
            glottal_manifold: report.glottal_manifold,
        },
    )
    .with_vowels(vowels)
    .with_consonants(consonants)
    .with_pause_median_s(pause_median_s)
    .with_unit_bank(out_bank);
    saved
        .save_to_file(out_profile)
        .map_err(|err| format!("error saving speaker profile `{out_profile}`: {err}"))?;

    println!(
        "Saved linked speaker profile `{speaker_name}` (F0={:.1} Hz, tract={tract_cm:.2} cm, vowels={}, fricatives={}, unit_bank=`{out_bank}`) -> {out_profile}",
        report.median_f0_hz,
        saved.vowels.len(),
        saved.consonants.len(),
    );
    Ok(())
}

fn identity_profile_from_meta(meta: &BankSpeakerMeta) -> SpeakerProfile {
    SpeakerProfile {
        name: format!("copy:{}", meta.name),
        anatomy: xovox_core::Anatomy {
            tract_length_cm: meta.tract_length_cm,
            pharynx_ratio: if meta.is_female { 0.45 } else { 0.50 },
            lip_protrusion_bias: 0.0,
            larynx_height: 0.0,
            epilarynx_twang: if meta.is_female { 0.20 } else { 0.24 },
            chest_resonance: if meta.is_female { 0.24 } else { 0.28 },
            ..xovox_core::Anatomy::default()
        },
        habits: xovox_core::SpeakingHabits {
            base_f0_hz: meta.base_f0_hz,
            glottal_rd: if meta.is_female { 0.98 } else { 0.72 },
            breathiness: if meta.is_female { 0.085 } else { 0.05 },
            jitter_amount: 0.004,
            shimmer_amount: 0.012,
            gravel: 0.0,
            subharmonic: 0.0,
            ..xovox_core::SpeakingHabits::default()
        },
    }
}

fn run_copy_synth(
    cli: &CliArgs,
    in_wav: &str,
    profile: &SpeakerProfile,
    biometrics: BiometricState,
    accent: ArticulatorySetting,
    config: SynthConfig,
) -> Result<(Vec<f32>, String), String> {
    let wav = read_wav(in_wav).map_err(|err| format!("error reading `{in_wav}`: {err}"))?;
    let f0_min = cli.bank_f0_min.unwrap_or(55.0);
    let f0_max = cli.bank_f0_max.unwrap_or(420.0);
    let analysis_sr = cli.bank_sr.unwrap_or(if wav.sample_rate >= 22_050 {
        FULLBAND_ANALYSIS_SR_HZ
    } else {
        ANALYSIS_SR_HZ
    });
    let mut frames =
        analyze_wav_world_for_sr(&wav.samples, wav.sample_rate, f0_min, f0_max, analysis_sr);
    if frames.is_empty() {
        return Err(format!("error: `{in_wav}` produced zero analysis frames"));
    }
    let stem = Path::new(in_wav)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("copy-src");
    let prelim_meta =
        compute_speaker_meta_for_sr(&frames, stem, cli.bank_female, 16.0, analysis_sr);
    let inferred_female = cli.bank_female || prelim_meta.base_f0_hz >= 152.0;
    let src_tract = cli
        .bank_tract_cm
        .unwrap_or(if inferred_female { 14.8 } else { 17.4 });
    let meta = BankSpeakerMeta {
        is_female: inferred_female,
        tract_length_cm: src_tract,
        sample_rate: analysis_sr,
        ..prelim_meta
    };

    let custom_sculpt = cli.profile_explicit
        || cli.gas.is_some()
        || cli.age_years.is_some()
        || cli.graft_spec.is_some()
        || cli.load_profile.is_some()
        || cli.pitch_shift_st.is_some()
        || cli.size_scale.is_some()
        || cli.syrinx_ratio.is_some()
        || cli.kargyraa_depth.is_some()
        || cli.overtone_hz.is_some();

    let target_profile = if custom_sculpt {
        let pitch_ratio = (profile.habits.base_f0_hz / meta.base_f0_hz.max(40.0)).clamp(0.35, 3.0);
        if (pitch_ratio - 1.0).abs() > 0.03 {
            for frame in &mut frames {
                if frame.voiced && frame.f0_hz > 35.0 {
                    frame.f0_hz = (frame.f0_hz * pitch_ratio).clamp(35.0, 900.0);
                }
            }
        }
        profile.clone()
    } else {
        identity_profile_from_meta(&meta)
    };

    let opts = VocoderSynthOptions {
        sample_rate: config.sample_rate,
        seed: config.seed,
        kargyraa_depth: cli.kargyraa_depth.unwrap_or(0.0),
        syrinx_ratio: cli
            .syrinx_ratio
            .unwrap_or(target_profile.anatomy.syrinx_ratio),
        syrinx_second_ratio: cli.syrinx_ratio2.unwrap_or(0.0),
        overtone_lock_hz: cli.overtone_hz,
        overtone_lock_strength: cli
            .overtone_strength
            .unwrap_or(if cli.overtone_hz.is_some() { 0.85 } else { 0.0 }),
    };
    let audio = synthesize_world_frames(&frames, &meta, &target_profile, biometrics, accent, opts);
    let label = if custom_sculpt {
        format!("copy-synth:{stem} -> {}", target_profile.name)
    } else {
        format!("copy-synth:{stem} (identity, F0={:.1} Hz)", meta.base_f0_hz)
    };
    println!(
        "WORLD copy-synthesis `{in_wav}` ({} frames, src F0={:.1} Hz, female={inferred_female}) -> `{label}`",
        frames.len(),
        meta.base_f0_hz
    );
    Ok((audio, label))
}

fn parse_named_preset(name: &str, allow_morph: bool) -> Result<SpeakerProfile, String> {
    let normalized = name.trim().to_ascii_lowercase();
    if !allow_morph && normalized == "morph" {
        return Err(String::from(
            "error: unknown morph target `morph` (expected a core preset or one of the 20 base characters; run `--list-profiles`)",
        ));
    }
    SpeakerProfile::by_name(&normalized).ok_or_else(|| {
        if allow_morph {
            format!(
                "error: unknown profile `{normalized}` (expected a core preset, `morph`, or one of the 20 base characters; run `--list-profiles`)"
            )
        } else {
            format!(
                "error: unknown morph target `{normalized}` (expected a core preset or one of the 20 base characters; run `--list-profiles`)"
            )
        }
    })
}

fn run_list_profiles() {
    let rule = "-".repeat(102);
    println!("=== XOVOX Speaker Profiles ===");
    println!();
    println!("Core Presets (6 + `morph` 50/50 male/female blend):");
    println!(
        "  {:<12} {:<8} {:>4} {:>9} {:>8}  {:<18}  Description",
        "ID", "Gender", "Age", "Base F0", "Tract", "Mic Profile"
    );
    println!("  {rule}");
    let core: [(&str, &str, SpeakerProfile, &str); 6] = [
        (
            "male",
            "Male",
            SpeakerProfile::neutral_male(),
            "Adult male reference voice",
        ),
        (
            "female",
            "Female",
            SpeakerProfile::neutral_female(),
            "Adult female reference voice",
        ),
        (
            "narrator",
            "Male",
            SpeakerProfile::crisp_narrator(),
            "Crisp deep broadcast narrator",
        ),
        (
            "veteran",
            "Male",
            SpeakerProfile::gravelly_veteran(),
            "Deep gravelly veteran with subharmonics",
        ),
        (
            "giant",
            "Mythic",
            SpeakerProfile::giant_titan(),
            "29 cm mythical giant / titan tract",
        ),
        (
            "syrinx",
            "Dual",
            SpeakerProfile::syrinx_chorus(),
            "Dual-source avian syrinx fifth chorus",
        ),
    ];
    for (id, kind, prof, desc) in &core {
        println!(
            "  {id:<12} {kind:<8} {:>4.0} {:>6.0} Hz {:>5.1} cm  {:<18}  {desc}",
            prof.anatomy.age_years,
            prof.habits.base_f0_hz,
            prof.anatomy.tract_length_cm,
            prof.anatomy.mic_profile.label(),
        );
    }

    let catalog = SpeakerProfile::character_catalog();
    for (heading, gender) in [
        (
            "Base Characters â€” Women (10, Ages 18-60):",
            CharacterGender::Female,
        ),
        (
            "Base Characters â€” Men (10, Ages 18-60):",
            CharacterGender::Male,
        ),
    ] {
        println!();
        println!("{heading}");
        println!(
            "  {:<12} {:<8} {:>4} {:>9} {:>8}  {:<18}  Archetype",
            "ID", "Gender", "Age", "Base F0", "Tract", "Mic Profile"
        );
        println!("  {rule}");
        for info in catalog.iter().filter(|c| c.gender == gender) {
            println!(
                "  {:<12} {:<8} {:>4} {:>6.0} Hz {:>5.1} cm  {:<18}  {}",
                info.id,
                info.gender,
                info.age_years,
                info.profile.habits.base_f0_hz,
                info.profile.anatomy.tract_length_cm,
                info.profile.anatomy.mic_profile.label(),
                info.archetype,
            );
        }
    }
}

#[derive(Default)]
struct ClonedGlottalSource {
    wavetable_bank: Option<GlottalWavetableBank>,
    glottal_manifold: Option<GlottalManifold>,
    vowels: SpeakerVowelTable,
    consonants: SpeakerConsonantTable,
    pause_median_s: f32,
    embedded_units: Option<DiphoneBank>,
    unit_bank: Option<String>,
}

fn parse_graft_parts(
    spec: &str,
) -> Result<(SpeakerProfile, SpeakerProfile, SpeakerProfile), String> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() != 3 || parts.iter().any(|part| part.is_empty()) {
        return Err(format!(
            "error: --graft expects `<tract>,<glottis>,<habits>` (e.g. `female,veteran,narrator`), got `{spec}`"
        ));
    }
    let tract = parse_named_preset(parts[0], true)?;
    let glottis = parse_named_preset(parts[1], true)?;
    let habits = parse_named_preset(parts[2], true)?;
    Ok((tract, glottis, habits))
}

fn apply_voice_algebra(
    cli: &CliArgs,
    base: SpeakerProfile,
) -> Result<(SpeakerProfile, bool), String> {
    let has_four_way =
        cli.graft_space.is_some() || cli.size_scale.is_some() || cli.pitch_shift_st.is_some();
    let has_axis_override =
        cli.graft_tract.is_some() || cli.graft_folds.is_some() || cli.graft_habits.is_some();

    if !has_four_way && !has_axis_override && cli.graft_spec.is_none() {
        return Ok((base, false));
    }

    let (mut tract, mut folds, mut habits) = if let Some(ref spec) = cli.graft_spec {
        parse_graft_parts(spec)?
    } else {
        (base.clone(), base.clone(), base.clone())
    };

    if let Some(ref name) = cli.graft_tract {
        tract = parse_named_preset(name, true)?;
    }
    if let Some(ref name) = cli.graft_folds {
        folds = parse_named_preset(name, true)?;
    }
    if let Some(ref name) = cli.graft_habits {
        habits = parse_named_preset(name, true)?;
    }

    if !has_four_way {
        let grafted = SpeakerProfile::graft(&tract, &folds, &habits);
        if !matches!(cli.mode, RunMode::PipeConvert) {
            println!(
                "Grafted voice `{}` (tract={:.2} cm, F0={:.1} Hz, rate={:.2}x)",
                grafted.name,
                grafted.anatomy.tract_length_cm,
                grafted.habits.base_f0_hz,
                grafted.habits.speaking_rate,
            );
        }
        return Ok((grafted, false));
    }

    let space = if let Some(ref name) = cli.graft_space {
        parse_named_preset(name, true)?
    } else if cli.graft_spec.is_some() {
        tract.clone()
    } else {
        base.clone()
    };

    let any_graft = cli.graft_spec.is_some() || has_axis_override || cli.graft_space.is_some();
    let label = if any_graft {
        format!(
            "algebra({}+{}+{}+{})",
            tract.name, folds.name, habits.name, space.name
        )
    } else {
        base.name
    };
    let size_scale = cli.size_scale.unwrap_or(1.0).clamp(0.65, 1.80);
    let pitch_shift_semitones = cli.pitch_shift_st.unwrap_or(0.0).clamp(-18.0, 18.0);
    let composed = SpeakerProfile::compose_algebra(
        VoiceAlgebraSpec {
            skull_tract: &tract,
            vocal_folds: &folds,
            motor_habits: &habits,
            acoustic_space: &space,
            age_override: cli.age_years,
            size_scale,
            pitch_shift_semitones,
        },
        label,
    );
    if !matches!(cli.mode, RunMode::PipeConvert) {
        println!(
            "Composed 4-way Voice Algebra `{}` (tract={:.2} cm, F0={:.1} Hz, size={size_scale:.2}x, pitch={pitch_shift_semitones:+.1} st)",
            composed.name, composed.anatomy.tract_length_cm, composed.habits.base_f0_hz,
        );
    }
    Ok((composed, cli.age_years.is_some()))
}

fn build_wavetable_bank(
    effort_wavetables: &[Option<GlottalWavetable>; 3],
    fallback: Option<&GlottalWavetable>,
) -> Option<GlottalWavetableBank> {
    let modal = effort_wavetables[1]
        .as_ref()
        .or(fallback)
        .or(effort_wavetables[0].as_ref())
        .or(effort_wavetables[2].as_ref())
        .copied()?;
    Some(GlottalWavetableBank {
        soft: effort_wavetables[0].unwrap_or(modal),
        modal,
        pressed: effort_wavetables[2].unwrap_or(modal),
    })
}

fn write_output_wav(
    path: &str,
    sample_rate: u32,
    samples: &[f32],
    format: WavFormat,
) -> Result<(), String> {
    let result = match format {
        WavFormat::Pcm16 => write_wav_i16(path, sample_rate, samples),
        WavFormat::Pcm24 => write_wav_i24(path, sample_rate, samples),
        WavFormat::Float32 => write_wav_f32(path, sample_rate, samples),
    };
    result.map_err(|err| format!("error writing `{path}` ({}): {err}", format.label()))
}

fn run_post_processing(cli: &CliArgs) -> Result<(), String> {
    let (input, sample_rate) = match &cli.mode {
        RunMode::PostWav(path) => {
            if cli.post_stdout {
                return Err(String::from(
                    "--post-stdout is only valid with --post-stdin",
                ));
            }
            if !cli.out_path_explicit {
                return Err(String::from("--post-wav requires --out <out.wav>"));
            }
            let wav = read_wav(path)
                .map_err(|err| format!("error reading post-process WAV `{path}`: {err}"))?;
            (wav.samples, wav.sample_rate)
        }
        RunMode::PostStdin => {
            const MAX_POST_STDIN_BYTES: u64 = 48_000 * 3_600 * 4;
            if !cli.post_stdout {
                return Err(String::from("--post-stdin requires --post-stdout"));
            }
            let mut bytes = Vec::new();
            io::stdin()
                .lock()
                .take(MAX_POST_STDIN_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|err| format!("error reading raw PCM from stdin: {err}"))?;
            if bytes.len() as u64 > MAX_POST_STDIN_BYTES {
                return Err(String::from(
                    "raw 48 kHz f32 PCM input exceeds 3600 s maximum duration",
                ));
            }
            if !bytes.len().is_multiple_of(4) {
                return Err(String::from(
                    "raw 48 kHz f32 PCM input must contain a whole number of samples",
                ));
            }
            let (chunks, _) = bytes.as_chunks::<4>();
            let samples = chunks
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            (samples, 48_000)
        }
        _ => {
            return Err(String::from(
                "internal error: post-processing mode not selected",
            ));
        }
    };
    let profile_path = cli
        .load_profile
        .as_deref()
        .ok_or_else(|| String::from("post-processing requires --load-profile <speaker.xvx>"))?;
    let profile = VoiceProfile::load_from_file(profile_path)
        .map_err(|err| format!("error loading profile `{profile_path}`: {err}"))?;
    let biometrics = match cli.post_biometrics.as_deref() {
        Some(value) => {
            parse_biometrics(value).map_err(|err| format!("error parsing --biometrics: {err}"))?
        }
        None => BiometricState::healthy(),
    };
    let output = post_process(
        &input,
        sample_rate,
        &PostConfig {
            constriction: cli.post_constriction,
            biometrics,
            pitch_anchor_hz: Some(profile.speaker.habits.base_f0_hz),
            respirator: cli.post_respirator,
            target_lufs: cli.post_lufs,
        },
    );
    if matches!(cli.mode, RunMode::PostStdin) {
        let mut stdout = io::stdout().lock();
        for chunk in output.chunks(4_096) {
            let mut bytes = Vec::with_capacity(chunk.len() * 4);
            for sample in chunk {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            stdout
                .write_all(&bytes)
                .map_err(|err| format!("error writing raw PCM to stdout: {err}"))?;
        }
        stdout
            .flush()
            .map_err(|err| format!("error flushing raw PCM to stdout: {err}"))?;
    } else {
        write_wav_i24(&cli.out_path, 48_000, &output).map_err(|err| {
            format!(
                "error writing 24-bit post-process WAV `{}`: {err}",
                cli.out_path
            )
        })?;
        eprintln!(
            "Post-processed {} samples -> {} (48 kHz mono, 24-bit PCM)",
            output.len(),
            cli.out_path
        );
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn resolve_cloned_profile(
    cli: &CliArgs,
    wav_path: &str,
) -> Result<(SpeakerProfile, ClonedGlottalSource), String> {
    let wav = read_wav(wav_path)
        .map_err(|err| format!("error reading reference voice `{wav_path}`: {err}"))?;
    let label = Path::new(wav_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cloned-voice");
    let mut report =
        clone_voice_from_samples(&wav.samples, wav.sample_rate, format!("clone:{label}"));
    if cli.optimize_steps > 0 {
        report = optimize_cloned_profile(report, &wav.samples, wav.sample_rate, cli.optimize_steps);
    }
    let pipe_mode = matches!(cli.mode, RunMode::PipeConvert);
    let gpu_fit_pop = cli.gpu_fit_pop.unwrap_or(64).clamp(8, 4_096);
    if cli.gpu_fit {
        #[cfg(feature = "gpu")]
        {
            report.profile = run_gpu_fit(
                &report,
                &wav.samples,
                wav.sample_rate as f32,
                gpu_fit_pop,
                pipe_mode,
            );
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err(format!(
                "--gpu-fit (pop={gpu_fit_pop}) requires building xovox-cli with `--features gpu`"
            ));
        }
    }
    let effort_count = report
        .effort_wavetables
        .iter()
        .filter(|wt| wt.is_some())
        .count();
    let manifold_cycles = report
        .glottal_manifold
        .as_ref()
        .map_or(0, |manifold| manifold.cycles.len());
    if !pipe_mode {
        println!(
            "Analyzed `{wav_path}` ({} voiced frames @ {} Hz, opt_steps={}, gpu_fit={}):",
            report.voiced_frames, wav.sample_rate, cli.optimize_steps, cli.gpu_fit
        );
        println!(
            "  F0: {:.1} Hz (range {:.1} st) | Formants: F1={:.0} F2={:.0} F3={:.0} Hz",
            report.median_f0_hz,
            report.f0_range_semitones,
            report.formants_hz[0],
            report.formants_hz[1],
            report.formants_hz[2],
        );
        println!(
            "  Fitted anatomy: tract={:.2} cm, pharynx={:.2}, piriform={:.2} cm, chest={:.2}, Rd={:.2}, gravel={:.2}, SHR={:.2}, harmonicity={:.2}",
            report.profile.anatomy.tract_length_cm,
            report.profile.anatomy.pharynx_ratio,
            report.profile.anatomy.piriform_length_cm,
            report.profile.anatomy.chest_resonance,
            report.profile.habits.glottal_rd,
            report.profile.habits.gravel,
            report.profile.habits.subharmonic,
            report.harmonicity,
        );
        println!(
            "  Tract eigenmodes: [{:.3}, {:.3}, {:.3}, {:.3}] | twang={:.2} | effort_wavetables={effort_count}/3 | manifold_cycles={manifold_cycles}",
            report.profile.anatomy.tract_eigenmodes[0],
            report.profile.anatomy.tract_eigenmodes[1],
            report.profile.anatomy.tract_eigenmodes[2],
            report.profile.anatomy.tract_eigenmodes[3],
            report.profile.anatomy.epilarynx_twang,
        );
    }
    let bank = build_wavetable_bank(&report.effort_wavetables, report.glottal_wavetable.as_ref());
    let vowels = measure_speaker_vowels(&wav.samples, wav.sample_rate, cli.source_lang);
    if !pipe_mode && vowels.is_present() {
        println!("  speaker vowels: {} stored in the profile", vowels.len());
    }
    let consonants = measure_speaker_consonants(&wav.samples, wav.sample_rate);
    if !pipe_mode && consonants.is_present() {
        println!(
            "  speaker fricatives: {} stored in the profile",
            consonants.len()
        );
    }
    let pause_median_s = measure_speaker_pause_s(&wav.samples, wav.sample_rate);
    if !pipe_mode && pause_median_s >= 0.05 {
        println!("  speaker pause: {pause_median_s:.3}s stored in the profile");
    }
    apply_measured_identity(&mut report.profile, &vowels, &consonants);
    Ok((
        report.profile,
        ClonedGlottalSource {
            wavetable_bank: bank,
            glottal_manifold: report.glottal_manifold,
            vowels,
            consonants,
            pause_median_s,
            embedded_units: None,
            unit_bank: None,
        },
    ))
}

#[allow(clippy::too_many_lines)]
fn resolve_profile(cli: &CliArgs) -> Result<(SpeakerProfile, ClonedGlottalSource), String> {
    let pipe_mode = matches!(cli.mode, RunMode::PipeConvert);
    let (base_profile, cloned_source) = if let Some(ref profile_path) = cli.load_profile {
        let loaded = VoiceProfile::load_from_file(profile_path)
            .map_err(|err| format!("error loading profile `{profile_path}`: {err}"))?;
        if !pipe_mode {
            println!(
                "Loaded speaker profile `{}` from `{profile_path}`",
                loaded.speaker.name
            );
            if loaded.source.is_present() {
                println!("  cloned glottal source: stored in profile");
            }
            if loaded.vowels.is_present() {
                println!(
                    "  speaker vowels: {} stored in profile",
                    loaded.vowels.len()
                );
            }
            if loaded.consonants.is_present() {
                println!(
                    "  speaker fricatives: {} stored in profile",
                    loaded.consonants.len()
                );
            }
            if let Some(ref embedded) = loaded.units {
                println!(
                    "  speaker embedded unit bank: {} pairs, {} units stored in profile",
                    embedded.covered_pair_count(),
                    embedded.units.len()
                );
            }
            if let Some(ref ub) = loaded.unit_bank {
                println!("  speaker unit bank: `{ub}` stored in profile");
            }
        }
        (
            loaded.speaker,
            ClonedGlottalSource {
                wavetable_bank: loaded.source.wavetable_bank,
                glottal_manifold: loaded.source.glottal_manifold,
                vowels: loaded.vowels,
                consonants: loaded.consonants,
                pause_median_s: loaded.pause_median_s,
                embedded_units: loaded.units,
                unit_bank: loaded.unit_bank,
            },
        )
    } else if let Some(ref wav_path) = cli.clone_path {
        resolve_cloned_profile(cli, wav_path)?
    } else if cli.graft_spec.is_some() {
        (
            SpeakerProfile::neutral_male(),
            ClonedGlottalSource::default(),
        )
    } else {
        if cli.gpu_fit {
            #[cfg(not(feature = "gpu"))]
            {
                return Err(String::from(
                    "--gpu-fit requires building xovox-cli with `--features gpu`",
                ));
            }
            #[cfg(feature = "gpu")]
            {
                eprintln!("note: --gpu-fit is only applied when used with --clone <voice.wav>");
            }
        }
        (
            parse_named_preset(&cli.profile_name, true)?,
            ClonedGlottalSource::default(),
        )
    };

    let (mut profile, age_applied) = apply_voice_algebra(cli, base_profile)?;

    if !age_applied && let Some(age) = cli.age_years {
        profile = profile.with_age(age);
    }
    if let Some(gas) = cli.gas {
        profile = profile.with_gas(gas);
    }
    if let Some(material) = cli.material {
        profile = profile.with_wall_material(material);
    }
    if let Some(ratio) = cli.syrinx_ratio {
        profile.anatomy.syrinx_ratio = ratio;
    }
    if let Some(tension) = cli.tension {
        profile.habits.phonation_tension = tension.clamp(-1.0, 1.0);
    }
    if let Some(pharynx_ratio) = cli.pharynx_ratio {
        profile.anatomy.pharynx_ratio = pharynx_ratio.clamp(0.35, 0.62);
    }
    if let Some(palatal_vault) = cli.palatal_vault {
        profile.anatomy.palatal_vault = palatal_vault.clamp(-1.0, 1.0);
    }
    if let Some(sibilant_sharpness) = cli.sibilant_sharpness {
        profile.anatomy.sibilant_sharpness = sibilant_sharpness.clamp(-1.0, 1.0);
    }
    if let Some(nasality) = cli.nasality {
        profile.anatomy.nasal_coupling_bias = nasality.clamp(-0.5, 0.5);
    }
    if let Some(prosody_dynamics) = cli.prosody_dynamics {
        profile.habits.prosodic_dynamics = prosody_dynamics.clamp(0.4, 1.8);
    }
    if let Some(drift) = cli.drift {
        profile.habits.neuromuscular_drift = drift.clamp(0.0, 1.0);
    }
    apply_dna_overrides(cli, &mut profile);
    if let Some(synergy) = build_synergy(cli) {
        profile = synergy.apply_synergy_to_profile(&profile);
    }

    Ok((profile, cloned_source))
}

fn build_synergy(cli: &CliArgs) -> Option<NeuromuscularSynergy> {
    if cli.synergy_arousal.is_none()
        && cli.synergy_warmth.is_none()
        && cli.synergy_dominance.is_none()
        && cli.synergy_grit.is_none()
    {
        return None;
    }
    Some(
        NeuromuscularSynergy {
            arousal: cli.synergy_arousal.unwrap_or(0.0),
            warmth: cli.synergy_warmth.unwrap_or(0.0),
            dominance: cli.synergy_dominance.unwrap_or(0.0),
            vocal_grit: cli.synergy_grit.unwrap_or(0.0),
        }
        .clamped(),
    )
}

fn resolve_morph_target(cli: &CliArgs) -> Result<Option<SpeakerProfile>, String> {
    cli.morph_to
        .as_deref()
        .map(|name| parse_named_preset(name, true))
        .transpose()
}

#[allow(clippy::large_types_passed_by_value)]
fn build_synthesizer(
    profile: SpeakerProfile,
    config: SynthConfig,
    cli: &CliArgs,
    morph_target: Option<SpeakerProfile>,
    glottal_manifold: Option<GlottalManifold>,
    vowels: SpeakerVowelTable,
    consonants: SpeakerConsonantTable,
) -> Synthesizer {
    let mut synth = Synthesizer::new(profile, config)
        .with_vowel_table(vowels)
        .with_consonant_table(consonants);
    if let Some(depth) = cli.head_motion {
        synth = synth.with_head_motion_depth(depth.clamp(0.0, 1.0));
    }
    if let Some(depth) = cli.kargyraa_depth {
        synth = synth.with_kargyraa_depth(depth.clamp(0.0, 1.0));
    }
    if let Some(target_hz) = cli.overtone_hz {
        let strength = cli.overtone_strength.unwrap_or(0.85).clamp(0.0, 1.0);
        synth = synth.with_overtone_lock(Some(target_hz.clamp(400.0, 6_000.0)), strength);
    }
    if let Some(ratio2) = cli.syrinx_ratio2 {
        synth = synth.with_syrinx_second_ratio(ratio2.clamp(0.0, 4.0));
    }
    if let Some(target) = morph_target {
        synth = synth.with_morph_target(target);
    }
    if let Some(manifold) = glottal_manifold {
        synth = synth.with_glottal_manifold(manifold);
    }
    synth
}

fn apply_dna_overrides(cli: &CliArgs, profile: &mut SpeakerProfile) {
    if let Some(mic) = cli.mic_profile {
        profile.anatomy.mic_profile = mic;
    }
    if let Some(ripple) = cli.mucosal_ripple {
        profile.anatomy.mucosal_ripple = ripple.clamp(0.0, 1.0);
    }
    if let Some(skew) = cli.glottal_skew {
        profile.anatomy.glottal_skew_bias = skew.clamp(-0.25, 0.25);
    }
    if let Some(trachea) = cli.trachea_length_cm {
        profile.anatomy.trachea_length_cm = trachea.clamp(9.0, 18.0);
    }
    if let Some(vowel_space) = cli.vowel_space {
        profile.anatomy.vowel_space_expansion = vowel_space.clamp(0.75, 1.25);
    }
    if let Some(fronting) = cli.tongue_fronting {
        profile.anatomy.tongue_fronting_bias = fronting.clamp(-1.0, 1.0);
    }
    if let Some(gap) = cli.incisor_gap_mm {
        profile.anatomy.incisor_gap_mm = gap.clamp(0.5, 4.0);
    }
    if let Some(elasticity) = cli.tempo_elasticity {
        profile.habits.tempo_elasticity = elasticity.clamp(0.0, 1.0);
    }
    if let Some(softness) = cli.onset_softness {
        profile.habits.voicing_onset_softness = softness.clamp(0.0, 1.0);
    }
    if let Some(abduction) = cli.abduction {
        profile.habits.abduction_anticipation = abduction.clamp(0.0, 1.0);
    }
    if let Some(declination) = cli.declination {
        profile.habits.declination_slope = declination.clamp(0.4, 1.8);
    }
    if let Some(breath_intake) = cli.breath_intake {
        profile.habits.breath_intake_level = breath_intake.clamp(0.0, 1.0);
    }
}

fn build_biometrics(cli: &CliArgs) -> BiometricState {
    let base = BiometricState::healthy();
    BiometricState {
        sinus_congestion: cli.congestion.unwrap_or(base.sinus_congestion),
        jaw_clench: cli.clench.unwrap_or(base.jaw_clench),
        hydration: cli.hydration.unwrap_or(base.hydration),
        heart_rate_bpm: cli.bpm.unwrap_or(base.heart_rate_bpm),
        adrenaline: cli.adrenaline.unwrap_or(base.adrenaline),
        shiver: cli.shiver.unwrap_or(base.shiver),
    }
    .clamped()
}

fn build_accent(cli: &CliArgs) -> ArticulatorySetting {
    cli.accent
        .map_or_else(ArticulatorySetting::neutral, AccentPreset::setting)
}

fn build_binaural_config(cli: &CliArgs) -> BinauralConfig {
    let def = BinauralConfig::default();
    BinauralConfig {
        azimuth_deg: cli.azimuth_deg.unwrap_or(def.azimuth_deg),
        elevation_deg: cli.elevation_deg.unwrap_or(def.elevation_deg),
        distance_m: cli.distance_m.unwrap_or(def.distance_m),
        head_turn_deg: cli.angle_deg.unwrap_or(def.head_turn_deg).abs().min(180.0),
        self_voice_mix: cli.self_voice,
        proximity_enable: def.proximity_enable,
    }
}

fn run_capture_score(in_wav: &str, out_score: &str) -> Result<(), String> {
    let wav =
        read_wav(in_wav).map_err(|err| format!("error reading source audio `{in_wav}`: {err}"))?;
    let score = capture_muscle_score(&wav.samples, wav.sample_rate);
    let score_text = score.to_score_text();
    fs::write(out_score, score_text)
        .map_err(|err| format!("error writing muscle score `{out_score}`: {err}"))?;
    println!(
        "Captured muscle score `{in_wav}` -> `{out_score}` ({:.2}s, {} frames @ {:.0} ms hop, mean F0={:.1} Hz)",
        score.duration_s(),
        score.frames.len(),
        score.frame_hop_s * 1000.0,
        score.source_f0_mean_hz,
    );
    Ok(())
}

fn run_reperform(
    score_path: &str,
    regions: &[DirectRegionSpec],
    profile: &SpeakerProfile,
    config: SynthConfig,
) -> Result<Vec<f32>, String> {
    let text = fs::read_to_string(score_path)
        .map_err(|err| format!("error reading muscle score `{score_path}`: {err}"))?;
    let mut score = MuscleScore::from_score_text(&text)
        .map_err(|err| format!("error parsing muscle score `{score_path}`: {err}"))?;
    for region in regions {
        score.direct_region(
            region.start_s,
            region.end_s,
            region.f0_shift_st,
            region.larynx_delta,
            region.gravel_delta,
            region.pressure_scale,
            region.rate_scale,
        );
    }
    println!(
        "Re-performing `{score_path}` ({:.2}s, {} frames, {} directed region(s)) on `{}` (material={}, F0={:.1} Hz)...",
        score.duration_s(),
        score.frames.len(),
        regions.len(),
        profile.name,
        profile.anatomy.wall_material.as_str(),
        profile.habits.base_f0_hz,
    );
    Ok(reperform_muscle_score(&score, profile, config))
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_lines, clippy::unnecessary_wraps)]
fn run_multimodal_3d(
    profile: &SpeakerProfile,
    config: SynthConfig,
    render_probe_wav: bool,
) -> Result<Option<Vec<f32>>, String> {
    use std::f32::consts::TAU;

    use xovox_core::area_tables::resample_mri_area_with_anatomy;
    use xovox_core::glottis::GlottalControl;
    use xovox_core::lf_glottis::LfGlottis;
    use xovox_core::rng::Rng;
    use xovox_core::tract::DEFAULT_TRACT_SEGMENTS;
    use xovox_gpu::{Multimodal3dSolver, MultimodalConfig};

    let sample_rate = config.sample_rate.max(8_000);
    let sr_f = sample_rate as f32;
    let mm_cfg = MultimodalConfig {
        sample_rate_hz: sr_f,
        tract_length_cm: profile.anatomy.tract_length_cm,
        gas_sound_speed_cm_s: profile.anatomy.gas_sound_speed_cm_s,
        wall_damping: profile.anatomy.wall_damping,
        ..MultimodalConfig::default()
    };
    let plane_cfg = MultimodalConfig {
        eccentricity: 0.0,
        cross_mode_coupling: 0.0,
        ..mm_cfg
    };

    let mut ah_areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];
    let mut s_areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];
    resample_mri_area_with_anatomy(Phoneme::Ah, &profile.anatomy, false, &mut ah_areas);
    resample_mri_area_with_anatomy(Phoneme::S, &profile.anatomy, false, &mut s_areas);

    let probe_freqs = [500.0_f32, 2500.0, 4500.0, 6500.0];
    let drive_sine = |solver: &mut Multimodal3dSolver, freq_hz: f32| -> f32 {
        solver.reset();
        let n = 1024_usize;
        let exc: Vec<f32> = (0..n)
            .map(|i| (TAU * freq_hz * (i as f32) / sr_f).sin())
            .collect();
        let _ = solver.render_block(&exc);
        solver.last_cross_mode_energy()
    };

    println!(
        "=== 3D Multimodal Cross-Mode Inspection (`{}`, L={:.2} cm, c={:.0} cm/s, fs={} Hz) ===",
        profile.name, mm_cfg.tract_length_cm, mm_cfg.gas_sound_speed_cm_s, sample_rate,
    );

    for (label, areas) in [("/a/ (vowel)", &ah_areas), ("/s/ (sibilant)", &s_areas)] {
        let mut solver = Multimodal3dSolver::new(mm_cfg, areas);
        let plane = Multimodal3dSolver::new(plane_cfg, areas);

        // Identify the widest oral cavity segment (24..43) where transverse modes propagate first.
        let mut oral_seg = 30_usize.min(areas.len().saturating_sub(1));
        let mut max_oral_area = 0.0_f32;
        for (idx, &a) in areas.iter().enumerate().skip(24).take(19) {
            if a > max_oral_area {
                max_oral_area = a;
                oral_seg = idx;
            }
        }
        let (fc_10, fc_01) = solver.mode_cutoffs_hz(oral_seg);
        let resp_3d = solver.compute_transfer_response(areas, &probe_freqs);
        let resp_1d = plane.compute_transfer_response(areas, &probe_freqs);

        let energy_low = drive_sine(&mut solver, 500.0);
        let energy_high = drive_sine(&mut solver, 6500.0);
        let ratio_db = 10.0 * ((energy_high.max(1e-12)) / (energy_low.max(1e-12))).log10();

        println!(
            "  {label}: oral peak seg {oral_seg} (A={max_oral_area:.2} cm^2) -> f_c(1,0)={fc_10:.0} Hz, f_c(0,1)={fc_01:.0} Hz"
        );
        println!(
            "    Transfer |H| 3D vs 1D: 500 Hz = {:.2} dB (delta {:+.2} dB) | 6.5 kHz = {:.2} dB (delta {:+.2} dB)",
            resp_3d[0],
            resp_3d[0] - resp_1d[0],
            resp_3d[3],
            resp_3d[3] - resp_1d[3],
        );
        println!(
            "    Cross-mode energy: E(500 Hz) = {energy_low:.3e} | E(6.5 kHz) = {energy_high:.3e} ({ratio_db:+.1} dB HF gain)"
        );
    }

    if !render_probe_wav {
        return Ok(None);
    }

    // Render a 0.6s 3D multimodal probe WAV: 0.35s /a/ glottal vowel + 0.25s /s/ alveolar fricative.
    let ah_samples = ((sr_f * 0.35).round() as usize).max(1);
    let s_samples = ((sr_f * 0.25).round() as usize).max(1);
    let dt = 1.0 / sr_f;

    let mut solver = Multimodal3dSolver::new(mm_cfg, &ah_areas);
    let mut glottis = LfGlottis::new();
    let mut rng = Rng::new(config.seed);
    let ah_target = Phoneme::Ah.target();
    let control = GlottalControl {
        target_f0_hz: profile.habits.base_f0_hz,
        lung_pressure_pa: ah_target.lung_pressure_pa,
        voicing: ah_target.voicing,
        phrase_end_factor: 0.0,
        supraglottal_pressure_pa: 0.0,
    };

    let mut ah_exc = Vec::with_capacity(ah_samples);
    for i in 0..ah_samples {
        let fade = ((i as f32) / (sr_f * 0.015)).min(1.0);
        let out = glottis.step(control, &profile.anatomy, &profile.habits, &mut rng, dt);
        ah_exc.push(out.excitation * fade);
    }
    let mut samples = solver.render_block(&ah_exc);

    solver.set_areas(&s_areas);
    let mut prev_noise = 0.0_f32;
    for i in 0..s_samples {
        let env = ((i as f32) / (sr_f * 0.015)).min(1.0)
            * (((s_samples - i) as f32) / (sr_f * 0.020)).min(1.0);
        let white = rng.next_bipolar();
        let hp = white - 0.72 * prev_noise;
        prev_noise = white;
        let fric_amp = hp * 0.12 * env;
        samples.push(solver.step_sample(0.0, Some((36, fric_amp))));
    }

    let peak = samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if peak > 1e-6 {
        let gain = 0.9 / peak;
        for sample in &mut samples {
            *sample *= gain;
        }
    }

    Ok(Some(samples))
}

#[cfg(not(feature = "gpu"))]
fn run_multimodal_3d(
    _profile: &SpeakerProfile,
    _config: SynthConfig,
    _render_probe_wav: bool,
) -> Result<Option<Vec<f32>>, String> {
    Err(String::from(
        "--multimodal-3d requires building xovox-cli with `--features gpu`",
    ))
}

fn build_director_and_spatial(cli: &CliArgs) -> (Option<DirectorTrack>, SpatialConfig) {
    let spatial_cfg = SpatialConfig {
        head_angle_deg: cli.angle_deg.unwrap_or(0.0),
        mic_distance_m: cli
            .distance_m
            .unwrap_or(SpatialConfig::default().mic_distance_m),
        ..SpatialConfig::default()
    };
    let director = cli.emotion.map(|preset| {
        let mut state: DirectorState = preset.to_state();
        if let Some(dist) = cli.distance_m {
            state.mic_distance_m = dist;
        }
        if let Some(angle) = cli.angle_deg {
            state.head_angle_deg = angle;
        }
        DirectorTrack::constant(state)
    });
    (director, spatial_cfg)
}

fn run_intelligibility() {
    let report = run_intelligibility_benchmark();
    println!("=== XOVOX Intelligibility & Acoustic Conformance Benchmark ===");
    println!();
    println!("Peterson-Barney 12-Vowel Formant & Bark Accuracy:");
    println!(
        "{:<8} {:>24}   {:>24}   {:>8}",
        "Vowel", "Measured F1/F2/F3 (Hz)", "Target F1/F2/F3 (Hz)", "Bark Err"
    );
    println!("{}", "-".repeat(72));
    for score in &report.vowels {
        let measured = format!(
            "{:4.0} / {:4.0} / {:4.0}",
            score.measured_hz[0], score.measured_hz[1], score.measured_hz[2]
        );
        let target = format!(
            "{:4.0} / {:4.0} / {:4.0}",
            score.target_hz[0], score.target_hz[1], score.target_hz[2]
        );
        println!(
            "{:<8} {:>24}   {:>24}   {:>8.2}",
            format!("{:?}", score.phoneme),
            measured,
            target,
            score.bark_error,
        );
    }
    println!("{}", "-".repeat(72));
    println!(
        "Mean 12-vowel Bark error:  {:.2} Bark",
        report.mean_vowel_bark_error
    );
    println!(
        "Rhotic /r/ F3:             {:.1} Hz (target < 1800 Hz)",
        report.rhotic_f3_hz
    );
    println!(
        "Dark - Light /l/ F2 shift: {:+.1} Hz (negative = darker coda /l/)",
        report.dark_light_l_f2_delta_hz
    );
    println!();
    println!("Per-Profile 13-Band LTAS & Speech Intelligibility Metrics:");
    println!(
        "{:<18} {:>9} {:>9} {:>7} {:>9} {:>9} {:>9} {:>9} {:>7}",
        "Profile", "LTAS RMSE", "F3-F1", "Duty", "Crest", "CVR", "SII Clar", "/i/ F2", "SylMod"
    );
    println!("{}", "-".repeat(96));
    for prof in &report.profiles {
        println!(
            "{:<18} {:>6.2} dB {:>+6.2} dB {:>6.1}% {:>6.2} dB {:>+6.2} dB {:>+6.2} dB {:>+6.2} dB {:>7.2}",
            prof.name,
            prof.ltas_rmse_db,
            prof.f3_minus_f1_db,
            prof.active_duty_cycle * 100.0,
            prof.crest_factor_db,
            prof.consonant_vowel_ratio_db,
            prof.clarity_band_ratio_db,
            prof.vowel_i_f2_prominence_db,
            prof.syllable_mod_depth,
        );
    }
}

#[cfg(feature = "gpu")]
fn run_gpu_fit(
    report: &xovox_core::CloneReport,
    reference_samples: &[f32],
    sample_rate_hz: f32,
    population_size: usize,
    pipe_mode: bool,
) -> SpeakerProfile {
    let config = xovox_gpu::fitter::BatchFitConfig {
        population_size: population_size.clamp(8, 4_096),
        ..xovox_gpu::fitter::BatchFitConfig::default()
    };
    let started = Instant::now();
    let fitted =
        xovox_gpu::fitter::fit_voice_dna_gpu(report, reference_samples, sample_rate_hz, config);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !pipe_mode {
        println!(
            "GPU Voice DNA evolutionary fit complete (pop={}, gens={}, {elapsed_ms:.2} ms): tract={:.2} cm, pharynx={:.3}, nasal={:.2} cm",
            config.population_size,
            config.generations,
            fitted.anatomy.tract_length_cm,
            fitted.anatomy.pharynx_ratio,
            fitted.anatomy.nasal_length_cm,
        );
    }
    fitted
}

#[allow(clippy::too_many_arguments)]
fn run_stream_morph(
    initial: &SpeakerProfile,
    target_name: &str,
    config: SynthConfig,
    director_state: Option<DirectorState>,
    spatial_cfg: SpatialConfig,
    biometrics: BiometricState,
    accent: ArticulatorySetting,
    self_voice_mix: f32,
    binaural_cfg: Option<BinauralConfig>,
) -> Result<(RenderedAudio, SpeakerProfile), String> {
    let target = parse_named_preset(target_name, false)?;
    let vowels = [
        Phoneme::Ah,
        Phoneme::Eh,
        Phoneme::Ee,
        Phoneme::Oh,
        Phoneme::Oo,
    ];
    let chunks_per_vowel = 35_usize; // ~0.41s per vowel at 44.1 kHz (~2.03s total)
    let total_chunks = vowels.len() * chunks_per_vowel;

    let mut synth = StreamingSynthesizer::new(initial.clone(), config);
    if let Some(state) = director_state {
        synth.set_director(state);
    }
    synth.set_spatial(spatial_cfg);
    synth.set_biometrics(biometrics);
    synth.set_accent(accent);
    synth.set_self_voice(self_voice_mix);
    if let Some(b_cfg) = binaural_cfg {
        synth.set_binaural(b_cfg);
    }

    let rendered = if binaural_cfg.is_some() {
        let mut frames = Vec::with_capacity(total_chunks * STREAM_CHUNK_SIZE);
        let mut chunk = [[0.0_f32; 2]; STREAM_CHUNK_SIZE];

        for chunk_idx in 0..total_chunks {
            let t = (chunk_idx as f32) / ((total_chunks - 1) as f32);
            let vowel = vowels[(chunk_idx / chunks_per_vowel).min(vowels.len() - 1)];
            let f0 = initial.habits.base_f0_hz
                + (target.habits.base_f0_hz - initial.habits.base_f0_hz) * t;

            synth.set_profile(initial.lerp(&target, t));
            synth.set_target(vowel, f0, false);
            synth.render_chunk_binaural(&mut chunk);
            frames.extend_from_slice(&chunk);
        }
        RenderedAudio::Stereo(frames)
    } else {
        let mut samples = Vec::with_capacity(total_chunks * STREAM_CHUNK_SIZE);
        let mut chunk = [0.0_f32; STREAM_CHUNK_SIZE];

        for chunk_idx in 0..total_chunks {
            let t = (chunk_idx as f32) / ((total_chunks - 1) as f32);
            let vowel = vowels[(chunk_idx / chunks_per_vowel).min(vowels.len() - 1)];
            let f0 = initial.habits.base_f0_hz
                + (target.habits.base_f0_hz - initial.habits.base_f0_hz) * t;

            synth.set_profile(initial.lerp(&target, t));
            synth.set_target(vowel, f0, false);
            synth.render_chunk(&mut chunk);
            samples.extend_from_slice(&chunk);
        }
        RenderedAudio::Mono(samples)
    };

    println!(
        "Stream-morphed `{}` -> `{}` across /a/ -> /e/ -> /i/ -> /o/ -> /u/ ({total_chunks} x {STREAM_CHUNK_SIZE}-sample chunks)",
        initial.name, target.name
    );
    Ok((rendered, target))
}

fn build_benchmark_utterance() -> Utterance {
    let pattern = [
        Phoneme::Ah,
        Phoneme::M,
        Phoneme::Eh,
        Phoneme::N,
        Phoneme::Ee,
        Phoneme::S,
        Phoneme::Oh,
        Phoneme::L,
        Phoneme::Oo,
        Phoneme::H,
    ];
    let mut events = Vec::with_capacity(25);
    for idx in 0..25 {
        let phoneme = pattern[idx % pattern.len()];
        let stress = if phoneme.is_vowel() { 0.8 } else { 0.4 };
        events.push(PhonemeEvent::with_duration(phoneme, stress, 0.20));
    }
    Utterance {
        events,
        is_question: false,
    }
}

fn run_benchmark(profile: &SpeakerProfile, config: SynthConfig) {
    println!(
        "=== xovox-cli benchmark (profile=`{}`, sample_rate={} Hz) ===",
        profile.name, config.sample_rate
    );

    // 1. CPU offline Synthesizer (5-second utterance)
    let utterance = build_benchmark_utterance();
    let synth = Synthesizer::new(profile.clone(), config);
    let t0 = Instant::now();
    let offline_samples = synth.synthesize(&utterance);
    let offline_elapsed_s = t0.elapsed().as_secs_f64();
    let offline_dur_s = f64::from(offline_samples.len() as u32) / f64::from(config.sample_rate);
    let offline_sps = (offline_samples.len() as f64) / offline_elapsed_s.max(1e-9);
    let offline_rtf = offline_dur_s / offline_elapsed_s.max(1e-9);
    println!(
        "CPU Synthesizer:          {:.2} ms | {:.0} samples/s | RTF = {:.2}x ({:.2}s audio, {} samples)",
        offline_elapsed_s * 1000.0,
        offline_sps,
        offline_rtf,
        offline_dur_s,
        offline_samples.len(),
    );

    // 2. CPU StreamingSynthesizer (512-sample chunks over 5 seconds)
    let target_samples = (config.sample_rate as usize) * 5;
    let total_chunks = target_samples.div_ceil(STREAM_CHUNK_SIZE);
    let rendered_samples = total_chunks * STREAM_CHUNK_SIZE;
    let vowels = [
        Phoneme::Ah,
        Phoneme::Eh,
        Phoneme::Ee,
        Phoneme::Oh,
        Phoneme::Oo,
    ];
    let mut stream = StreamingSynthesizer::new(profile.clone(), config);
    let mut chunk = [0.0_f32; STREAM_CHUNK_SIZE];
    let mut checksum = 0.0_f32;

    let t1 = Instant::now();
    for idx in 0..total_chunks {
        let vowel = vowels[(idx / 86) % vowels.len()];
        stream.set_target(vowel, profile.habits.base_f0_hz, false);
        stream.render_chunk(&mut chunk);
        checksum += chunk[0];
    }
    let stream_elapsed_s = t1.elapsed().as_secs_f64();
    let stream_dur_s = (rendered_samples as f64) / f64::from(config.sample_rate);
    let stream_sps = (rendered_samples as f64) / stream_elapsed_s.max(1e-9);
    let stream_rtf = stream_dur_s / stream_elapsed_s.max(1e-9);
    println!(
        "CPU StreamingSynthesizer: {:.2} ms | {:.0} samples/s | RTF = {:.2}x ({total_chunks} x {STREAM_CHUNK_SIZE} chunks, check={checksum:.3})",
        stream_elapsed_s * 1000.0,
        stream_sps,
        stream_rtf,
    );

    #[cfg(feature = "gpu")]
    run_gpu_benchmarks(profile);
}

#[cfg(feature = "gpu")]
fn run_gpu_benchmarks(profile: &SpeakerProfile) {
    use xovox_core::articulator::{ArticulatorTarget, build_tract_areas};
    use xovox_core::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS};
    use xovox_gpu::backend::{GpuFdtd2dEngine, GpuWaveguideEngine};
    use xovox_gpu::{
        GpuFdtd2dConfig, GpuTractConfig, SagittalMaskOptions, build_anatomical_sagittal_mask,
    };

    // 3. GPU 1D Batched Waveguide (64 voices x 256 steps)
    let batch_size = 64_usize;
    let wg_steps = 256_usize;
    let tract_cfg = GpuTractConfig {
        batch_size: batch_size as u32,
        tract_segments: DEFAULT_TRACT_SEGMENTS as u32,
        nasal_segments: DEFAULT_NASAL_SEGMENTS as u32,
        ..GpuTractConfig::default()
    };

    let mut single_areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];
    build_tract_areas(
        &ArticulatorTarget::neutral(),
        &profile.anatomy,
        &mut single_areas,
    );

    match GpuWaveguideEngine::new_headless(tract_cfg) {
        Ok(mut engine) => {
            let mut areas = Vec::with_capacity(batch_size * DEFAULT_TRACT_SEGMENTS);
            for _ in 0..batch_size {
                areas.extend_from_slice(&single_areas);
            }
            let nasal_areas = vec![1.6_f32; batch_size * DEFAULT_NASAL_SEGMENTS];
            let mut excitations = Vec::with_capacity(wg_steps);
            for step in 0..wg_steps {
                excitations.push(vec![if step == 0 { 1.0_f32 } else { 0.0_f32 }; batch_size]);
            }

            let t0 = Instant::now();
            match engine.run_batch(&areas, &nasal_areas, &excitations) {
                Ok(out) => {
                    let elapsed_s = t0.elapsed().as_secs_f64();
                    let voice_steps = (batch_size * wg_steps) as f64;
                    let throughput = voice_steps / elapsed_s.max(1e-9);
                    println!(
                        "GPU Waveguide 1D (64x256): {:.2} ms | {:.0} voice-steps/s (output frames={})",
                        elapsed_s * 1000.0,
                        throughput,
                        out.len(),
                    );
                }
                Err(err) => println!("GPU Waveguide 1D benchmark failed: {err}"),
            }
        }
        Err(err) => println!("GPU Waveguide 1D benchmark skipped (no GPU adapter): {err}"),
    }

    // 4. GPU 2D Yee FDTD (256 steps on 64x32 anatomical sagittal grid)
    let width = 64_u32;
    let height = 32_u32;
    let fdtd_steps = 256_usize;
    let dx = 0.0045_f32;
    let gas = GasMedium::Custom {
        sound_speed_cm_s: profile.anatomy.gas_sound_speed_cm_s,
        density_g_cm3: profile.anatomy.gas_density_g_cm3,
    };
    let fdtd_cfg = GpuFdtd2dConfig {
        width,
        height,
        dx,
        glottis_x: 5,
        glottis_y: height / 2,
        syrinx_x: 7,
        syrinx_y: (height / 2).saturating_add(1),
        lip_x: (width * 72) / 100,
        lip_y: height / 2,
        ..GpuFdtd2dConfig::for_gas(gas)
    }
    .with_gas(gas);
    let mask =
        build_anatomical_sagittal_mask(&fdtd_cfg, &single_areas, SagittalMaskOptions::default());

    match GpuFdtd2dEngine::new_headless(fdtd_cfg, &mask) {
        Ok(mut engine) => {
            let mut excitations = vec![0.0_f32; fdtd_steps];
            excitations[0] = 1.0;

            let t0 = Instant::now();
            match engine.run_steps(&excitations) {
                Ok(out) => {
                    let elapsed_s = t0.elapsed().as_secs_f64();
                    let steps_per_s = (fdtd_steps as f64) / elapsed_s.max(1e-9);
                    let mcell_steps_per_s = (steps_per_s * f64::from(width * height)) / 1_000_000.0;
                    println!(
                        "GPU FDTD 2D (64x32x256):   {:.2} ms | {:.0} steps/s | {:.2} Mcell-steps/s (samples={})",
                        elapsed_s * 1000.0,
                        steps_per_s,
                        mcell_steps_per_s,
                        out.len(),
                    );
                }
                Err(err) => println!("GPU FDTD 2D benchmark failed: {err}"),
            }
        }
        Err(err) => println!("GPU FDTD 2D benchmark skipped (no GPU adapter): {err}"),
    }
}

#[cfg(feature = "gpu")]
#[allow(clippy::unnecessary_wraps)]
fn run_fdtd_2d(
    track: &GlottisTrack,
    profile: &SpeakerProfile,
    config: SynthConfig,
) -> Result<Vec<f32>, String> {
    let fdtd_cfg = xovox_gpu::FdtdTrackRenderConfig {
        sample_rate: config.sample_rate.max(8_000),
        seed: config.seed,
        ..xovox_gpu::FdtdTrackRenderConfig::default()
    };
    let started = Instant::now();
    let samples = xovox_gpu::render_track_fdtd_2d(track, profile, fdtd_cfg);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "GPU 2D FDTD track synthesis complete ({}x{} grid, dx={:.4} m, hybrid_mix={:.2}, {} frames, {:.2}s in {elapsed_ms:.2} ms)",
        fdtd_cfg.width,
        fdtd_cfg.height,
        fdtd_cfg.dx_m,
        fdtd_cfg.hybrid_mix,
        track.frames.len(),
        track.duration_s,
    );
    Ok(samples)
}

#[cfg(not(feature = "gpu"))]
fn run_fdtd_2d(
    _track: &GlottisTrack,
    _profile: &SpeakerProfile,
    _config: SynthConfig,
) -> Result<Vec<f32>, String> {
    Err(String::from(
        "--fdtd-2d requires rebuilding xovox-cli with `--features gpu`",
    ))
}

fn run_pipe_convert(profile: SpeakerProfile, config: SynthConfig) -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut converter = StreamingConverter::new(profile, config);
    let mut in_bytes = [0u8; STREAM_CHUNK_SIZE * 4];
    let mut in_samples = [0.0_f32; STREAM_CHUNK_SIZE];
    let mut out_samples = [0.0_f32; STREAM_CHUNK_SIZE];
    let mut out_bytes = [0u8; STREAM_CHUNK_SIZE * 4];
    let mut carry = [0u8; 4];
    let mut carry_len = 0usize;

    loop {
        let read = stdin.read(&mut in_bytes[carry_len..])?;
        if read == 0 {
            break;
        }
        in_bytes[..carry_len].copy_from_slice(&carry[..carry_len]);
        let total_bytes = carry_len + read;
        let sample_count = total_bytes / 4;
        let consumed = sample_count * 4;
        carry_len = total_bytes - consumed;
        if carry_len > 0 {
            carry[..carry_len].copy_from_slice(&in_bytes[consumed..total_bytes]);
        }
        if sample_count == 0 {
            continue;
        }

        let (chunks, _) = in_bytes[..consumed].as_chunks::<4>();
        for (i, &chunk) in chunks.iter().enumerate() {
            in_samples[i] = f32::from_le_bytes(chunk);
        }
        converter.process_chunk(
            &in_samples[..sample_count],
            &mut out_samples[..sample_count],
        );
        for (i, &sample) in out_samples[..sample_count].iter().enumerate() {
            out_bytes[i * 4..(i + 1) * 4].copy_from_slice(&sample.to_le_bytes());
        }
        stdout.write_all(&out_bytes[..consumed])?;
        stdout.flush()?;
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    if cli.show_help {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if matches!(cli.mode, RunMode::PostWav(_) | RunMode::PostStdin) {
        return match run_post_processing(&cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("{message}");
                ExitCode::FAILURE
            }
        };
    }
    if matches!(cli.mode, RunMode::ListProfiles) {
        run_list_profiles();
        return ExitCode::SUCCESS;
    }
    if matches!(cli.mode, RunMode::Intelligibility) {
        run_intelligibility();
        return ExitCode::SUCCESS;
    }
    if let RunMode::ExtractProsody(ref input) = cli.mode {
        let output = cli.out_json.as_deref().expect("validated --out-json");
        if let Err(msg) = prosody_extract::run(input, output) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let RunMode::CaptureScore {
        ref in_wav,
        ref out_score,
    } = cli.mode
    {
        if let Err(msg) = run_capture_score(in_wav, out_score) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let RunMode::BuildBank {
        ref corpus_dir,
        ref out_bank,
    } = cli.mode
    {
        if let Err(msg) = run_build_bank(&cli, corpus_dir, out_bank) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let RunMode::BuildSpeaker {
        ref corpus_dir,
        ref out_profile,
        ref out_bank,
    } = cli.mode
    {
        if let Err(msg) = run_build_speaker(&cli, corpus_dir, out_profile, out_bank) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let RunMode::Audit(ref wav_path) = cli.mode {
        if let Err(msg) = run_audit_file(wav_path, cli.compare_ref.as_deref()) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let RunMode::AuditAlign(ref corpus_dir) = cli.mode {
        if let Err(msg) = run_audit_align(&cli, corpus_dir) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let RunMode::AuditBank(ref bank_path) = cli.mode {
        match DiphoneBank::load_from_file(bank_path) {
            Ok(bank) => {
                let purity = xovox_core::phone_check::bank_label_purity(&bank);
                println!(
                    "=== Phone-label purity: `{bank_path}` ({}, {} units) ===",
                    bank.meta.name,
                    bank.units.len()
                );
                println!("  {}", purity.summary());
                println!("  top confusions: {}", purity.confusion_text(10));
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("error loading `{bank_path}`: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(ref synth_wav_path) = cli.compare_wav {
        let Some(ref ref_wav_path) = cli.compare_ref else {
            eprintln!("error: --compare-wav requires --compare-ref <real_voice.wav>");
            return ExitCode::FAILURE;
        };
        if let Err(msg) = run_compare_wav_files(synth_wav_path, ref_wav_path) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let (profile, cloned_source) = match resolve_profile(&cli) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    if let RunMode::AuditCorpus(ref corpus_dir) = cli.mode {
        if let Err(msg) = run_audit_corpus(&cli, corpus_dir, &profile, &cloned_source) {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    let morph_target = match resolve_morph_target(&cli) {
        Ok(target) => target,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(ref save_path) = cli.save_profile {
        let mut saved = VoiceProfile::new(
            profile.clone(),
            StoredGlottalSource {
                wavetable_bank: cloned_source.wavetable_bank,
                glottal_manifold: cloned_source.glottal_manifold.clone(),
            },
        )
        .with_vowels(cloned_source.vowels)
        .with_consonants(cloned_source.consonants)
        .with_pause_median_s(cloned_source.pause_median_s);
        if let Some(ref ub) = cloned_source.unit_bank {
            saved = saved.with_unit_bank(ub.clone());
        }
        if let Some(ref embedded) = cloned_source.embedded_units {
            saved = saved.with_units(embedded.clone());
        }
        if let Err(err) = saved.save_to_file(save_path) {
            eprintln!("error saving profile `{save_path}`: {err}");
            return ExitCode::FAILURE;
        }
        if !matches!(cli.mode, RunMode::PipeConvert) {
            if saved.source.is_present() {
                println!(
                    "Saved speaker profile `{}` with cloned glottal source -> {save_path}",
                    profile.name
                );
            } else {
                println!("Saved speaker profile `{}` -> {save_path}", profile.name);
            }
        }
    }

    let (director, spatial_cfg) = build_director_and_spatial(&cli);
    let biometrics = build_biometrics(&cli);
    let accent = build_accent(&cli);
    let binaural_cfg = build_binaural_config(&cli);
    let config = SynthConfig {
        sample_rate: cli.sample_rate,
        glottis: cli.glottis,
        tract_model: cli.tract_model,
        oversample: cli.oversample,
        voice_quality: GlottalVoiceQuality {
            oq_override: cli.oq,
            sq_override: cli.sq,
            tilt_db: cli.tilt_db,
            glottalization: 0.0,
        },
        ..SynthConfig::default()
    };
    let (rendered, label) = match cli.mode {
        RunMode::Benchmark => {
            run_benchmark(&profile, config);
            return ExitCode::SUCCESS;
        }
        RunMode::ListProfiles
        | RunMode::Intelligibility
        | RunMode::CaptureScore { .. }
        | RunMode::ExtractProsody(_)
        | RunMode::BuildBank { .. }
        | RunMode::BuildSpeaker { .. }
        | RunMode::Audit(_)
        | RunMode::AuditCorpus(_)
        | RunMode::AuditAlign(_)
        | RunMode::AuditBank(_) => {
            unreachable!("handled above")
        }
        RunMode::CopySynth(ref in_wav) => {
            match run_copy_synth(&cli, in_wav, &profile, biometrics, accent, config) {
                Ok((audio, lbl)) => (RenderedAudio::Mono(audio), lbl),
                Err(msg) => {
                    eprintln!("{msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        RunMode::PostWav(_) | RunMode::PostStdin => return ExitCode::FAILURE,
        RunMode::PipeConvert => {
            if let Err(err) = run_pipe_convert(profile, config) {
                eprintln!("error in --pipe-convert: {err}");
                return ExitCode::FAILURE;
            }
            return ExitCode::SUCCESS;
        }
        RunMode::Convert(ref src_path) => {
            let src_wav = match read_wav(src_path) {
                Ok(w) => w,
                Err(err) => {
                    eprintln!("error reading source audio `{src_path}`: {err}");
                    return ExitCode::FAILURE;
                }
            };
            println!(
                "Converting `{src_path}` ({} Hz) -> target anatomy `{}`...",
                src_wav.sample_rate, profile.name
            );
            (
                RenderedAudio::Mono(convert_voice(
                    &src_wav.samples,
                    src_wav.sample_rate,
                    &profile,
                    config,
                )),
                profile.name.clone(),
            )
        }
        RunMode::Reperform(ref score_path) => {
            match run_reperform(score_path, &cli.direct_regions, &profile, config) {
                Ok(audio) => (
                    RenderedAudio::Mono(audio),
                    format!("{} (reperform)", profile.name),
                ),
                Err(msg) => {
                    eprintln!("{msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        RunMode::RenderTrack(ref track_path) => {
            let track = match GlottisTrack::load_from_file(track_path) {
                Ok(t) => t,
                Err(err) => {
                    eprintln!("error loading .gtrack `{track_path}`: {err}");
                    return ExitCode::FAILURE;
                }
            };
            println!(
                "Rendering `{track_path}` ({:.2}s, {} frames @ {:.1} ms hop, {}x oversample) through `{}`...",
                track.duration_s,
                track.frames.len(),
                track.hop_s * 1000.0,
                config.oversample,
                profile.name
            );
            let synth = build_synthesizer(
                profile.clone(),
                config,
                &cli,
                morph_target,
                cloned_source.glottal_manifold,
                cloned_source.vowels,
                cloned_source.consonants,
            );
            if cli.binaural {
                let stereo = synth.synthesize_from_track_binaural(
                    &track,
                    binaural_cfg,
                    biometrics,
                    accent,
                    cloned_source.wavetable_bank,
                );
                (
                    RenderedAudio::Stereo(stereo),
                    format!("{} (gtrack binaural)", profile.name),
                )
            } else {
                let mono = synth.synthesize_from_track(
                    &track,
                    spatial_cfg,
                    biometrics,
                    accent,
                    cli.self_voice,
                    cloned_source.wavetable_bank,
                );
                (
                    RenderedAudio::Mono(mono),
                    format!("{} (gtrack)", profile.name),
                )
            }
        }
        RunMode::Multimodal3d => match run_multimodal_3d(&profile, config, cli.out_path_explicit) {
            Ok(Some(audio)) => (
                RenderedAudio::Mono(audio),
                format!("{} (3D multimodal probe)", profile.name),
            ),
            Ok(None) => return ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("{msg}");
                return ExitCode::FAILURE;
            }
        },
        RunMode::StreamMorph(ref target_name) => {
            let dir_state = director.as_ref().map(|track| track.evaluate(0.0));
            match run_stream_morph(
                &profile,
                target_name,
                config,
                dir_state,
                spatial_cfg,
                biometrics,
                accent,
                cli.self_voice,
                cli.binaural.then_some(binaural_cfg),
            ) {
                Ok((audio, target)) => (audio, format!("{} -> {}", profile.name, target.name)),
                Err(msg) => {
                    eprintln!("{msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        RunMode::Fdtd2d => {
            let mut utterance = cli
                .text_input
                .as_deref()
                .map_or_else(Utterance::demo_phrase, text_to_utterance);
            utterance.scale_pauses_to_speaker(cloned_source.pause_median_s);
            let synth = build_synthesizer(
                profile.clone(),
                config,
                &cli,
                morph_target,
                cloned_source.glottal_manifold,
                cloned_source.vowels,
                cloned_source.consonants,
            );
            let track = synth.compile_track(&utterance, director.as_ref());
            if let Some(ref track_out) = cli.export_track {
                if let Err(err) = track.save_to_file(track_out) {
                    eprintln!("error exporting .gtrack `{track_out}`: {err}");
                    return ExitCode::FAILURE;
                }
                println!(
                    "Exported {} frames ({:.2}s @ {:.1} ms hop) -> {track_out}",
                    track.frames.len(),
                    track.duration_s,
                    track.hop_s * 1000.0
                );
            }
            match run_fdtd_2d(&track, &profile, config) {
                Ok(audio) => (
                    RenderedAudio::Mono(audio),
                    format!("{} (2D FDTD)", profile.name),
                ),
                Err(msg) => {
                    eprintln!("{msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        RunMode::Synthesize => {
            let mut utterance = cli
                .text_input
                .as_deref()
                .map_or_else(Utterance::demo_phrase, text_to_utterance);
            utterance.scale_pauses_to_speaker(cloned_source.pause_median_s);
            let morph_suffix = morph_target
                .as_ref()
                .map_or_default(|target| format!(" -> {}", target.name));
            let synth = build_synthesizer(
                profile.clone(),
                config,
                &cli,
                morph_target,
                cloned_source.glottal_manifold,
                cloned_source.vowels,
                cloned_source.consonants,
            );
            if let Some(ref track_out) = cli.export_track {
                let track = synth.compile_track(&utterance, director.as_ref());
                if let Err(err) = track.save_to_file(track_out) {
                    eprintln!("error exporting .gtrack `{track_out}`: {err}");
                    return ExitCode::FAILURE;
                }
                println!(
                    "Exported {} frames ({:.2}s @ {:.1} ms hop) -> {track_out}",
                    track.frames.len(),
                    track.duration_s,
                    track.hop_s * 1000.0
                );
            }
            let resolved_bank =
                match resolve_diphone_bank_path(&cli, &profile, cloned_source.unit_bank.as_deref())
                {
                    Ok(path) => path,
                    Err(msg) => {
                        eprintln!("{msg}");
                        return ExitCode::FAILURE;
                    }
                };
            let active_bank: Option<(String, DiphoneBank)> =
                if let Some(ref bank_path) = resolved_bank {
                    match DiphoneBank::load_from_file(bank_path) {
                        Ok(b) => Some((bank_path.clone(), b)),
                        Err(err) => {
                            eprintln!("error loading diphone bank `{bank_path}`: {err}");
                            return ExitCode::FAILURE;
                        }
                    }
                } else if cli.engine != EngineKind::Parametric
                    && cli.glottis == GlottisKind::Lf
                    && cli.tract_model == TractModel::Formant
                    && cli.morph_to.is_none()
                {
                    cloned_source
                        .embedded_units
                        .map(|b| (String::from("<embedded in profile>"), b))
                } else {
                    None
                };
            if let Some((ref bank_path, ref bank)) = active_bank {
                let sched_preview =
                    xovox_core::prosody::schedule_utterance(&utterance, &profile.habits);
                let qta_preview = xovox_core::qta::build_qta_targets_from_scheduled(
                    &sched_preview,
                    &profile.habits,
                );
                let targets_preview = utterance_to_diphone_targets(&utterance, &sched_preview);
                let own_speaker = bank.meta.name == profile.name
                    || profile.name.strip_prefix("clone:") == Some(bank.meta.name.as_str());
                let preview_f0 = if own_speaker && bank.meta.base_f0_hz > 40.0 {
                    bank.meta.base_f0_hz
                } else {
                    profile.habits.base_f0_hz
                };
                let (sel_preview, stats) =
                    bank.select_units_viterbi_with_qta(&targets_preview, &qta_preview, preview_f0);
                if std::env::var("XOVOX_SEL_DUMP").is_ok()
                    || std::env::var("PHONATE_SEL_DUMP").is_ok()
                    || std::env::var("GLOTTIS_SEL_DUMP").is_ok()
                {
                    for s in &sel_preview {
                        let u = &bank.units[s.unit_index];
                        eprintln!(
                            "  sel {:?}-{:?} utt={} seg={} len={} contig={} tgt={:.3}-{:.3}",
                            u.left,
                            u.right,
                            u.utt_id,
                            u.seg_idx,
                            u.frame_len,
                            s.is_contiguous_with_prev,
                            s.start_s,
                            s.end_s
                        );
                    }
                }
                let contig_pct = if stats.total_diphones > 1 {
                    100.0 * (stats.contiguous_joins as f32) / ((stats.total_diphones - 1) as f32)
                } else {
                    0.0
                };
                println!(
                    "Using Multisyn v2 bank `{bank_path}` ({}, {} Hz, F0={:.1} Hz, {} pairs, {} units) -> `{}` | {}/{} contiguous ({contig_pct:.0}% unbroken spans, max_run={})",
                    bank.meta.name,
                    bank.meta.sample_rate,
                    bank.meta.base_f0_hz,
                    bank.covered_pair_count(),
                    bank.units.len(),
                    profile.name,
                    stats.contiguous_joins,
                    stats.total_diphones.saturating_sub(1),
                    stats.max_contiguous_run,
                );
                if cli.binaural {
                    let stereo = synth.synthesize_binaural_with_diphone_bank(
                        &utterance,
                        bank,
                        director.as_ref(),
                        binaural_cfg,
                        biometrics,
                        accent,
                    );
                    (
                        RenderedAudio::Stereo(stereo),
                        format!(
                            "{} [diphone:{}, binaural az={:+.0}deg el={:+.0}deg]",
                            profile.name,
                            bank.meta.name,
                            binaural_cfg.azimuth_deg,
                            binaural_cfg.elevation_deg
                        ),
                    )
                } else {
                    let gwav_pool = if cli.vocoder == VocoderMode::World
                        || bank_path.starts_with('<')
                    {
                        None
                    } else {
                        let xwav_path =
                            xovox_core::psola::resolve_companion_waveform_path(bank_path);
                        match xovox_core::psola::WaveformPool::load_from_file(&xwav_path) {
                            Ok(pool) if pool.matches_bank(bank) => Some(pool),
                            Ok(_) => {
                                eprintln!(
                                    "warning: `{xwav_path}` does not match the bank; using WORLD"
                                );
                                None
                            }
                            Err(_) => None,
                        }
                    };
                    if cli.vocoder == VocoderMode::Psola && gwav_pool.is_none() {
                        eprintln!(
                            "error: --vocoder psola requires a matching `.xwav` (or `.pwav`/`.gwav`) next to `{bank_path}` (rebuild the bank)"
                        );
                        return ExitCode::FAILURE;
                    }
                    if let Some(ref pool) = gwav_pool {
                        if std::env::var("XOVOX_XWAV_CHECK").is_ok()
                            || std::env::var("PHONATE_PWAV_CHECK").is_ok()
                            || std::env::var("GLOTTIS_GWAV_CHECK").is_ok()
                        {
                            let hop = pool.hop_samples;
                            let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut n) =
                                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                            for (fi, fr) in bank.frame_pool.iter().enumerate().step_by(7) {
                                let seg = &pool.pcm[fi * hop..(fi + 1) * hop];
                                let ms = seg
                                    .iter()
                                    .map(|&v| f64::from(v) * f64::from(v))
                                    .sum::<f64>()
                                    / hop as f64;
                                let y = 0.5 * (ms / (32768.0 * 32768.0) + 1e-12).ln();
                                let x = f64::from(fr.log_energy);
                                sx += x;
                                sy += y;
                                sxx += x * x;
                                syy += y * y;
                                sxy += x * y;
                                n += 1.0;
                            }
                            let cov = sxy / n - (sx / n) * (sy / n);
                            let r = cov
                                / ((sxx / n - (sx / n).powi(2)).sqrt()
                                    * (syy / n - (sy / n).powi(2)).sqrt());
                            eprintln!(
                                "gwav check: frame log-energy vs pcm log-rms correlation r = {r:.3} (n={n})"
                            );
                        }
                        let mono = synth.synthesize_with_diphone_bank_psola(&utterance, bank, pool);
                        (
                            RenderedAudio::Mono(mono),
                            format!(
                                "{} [diphone:{}, real-waveform PSOLA]",
                                profile.name, bank.meta.name
                            ),
                        )
                    } else {
                        let mono = synth.synthesize_with_diphone_bank(
                            &utterance,
                            bank,
                            director.as_ref(),
                            spatial_cfg,
                            biometrics,
                            accent,
                            cli.self_voice,
                        );
                        (
                            RenderedAudio::Mono(mono),
                            format!("{} [diphone:{}]", profile.name, bank.meta.name),
                        )
                    }
                }
            } else if cli.binaural {
                let stereo = synth.synthesize_binaural(
                    &utterance,
                    director.as_ref(),
                    binaural_cfg,
                    biometrics,
                    accent,
                    cloned_source.wavetable_bank,
                );
                (
                    RenderedAudio::Stereo(stereo),
                    format!(
                        "{}{morph_suffix} (binaural az={:+.0}deg el={:+.0}deg)",
                        profile.name, binaural_cfg.azimuth_deg, binaural_cfg.elevation_deg
                    ),
                )
            } else {
                let mono = synth.synthesize_full(
                    &utterance,
                    director.as_ref(),
                    spatial_cfg,
                    biometrics,
                    accent,
                    cli.self_voice,
                    cloned_source.wavetable_bank,
                );
                (
                    RenderedAudio::Mono(mono),
                    format!("{}{morph_suffix}", profile.name),
                )
            }
        }
    };

    match rendered {
        RenderedAudio::Mono(samples) => {
            if let Err(err) =
                write_output_wav(&cli.out_path, config.sample_rate, &samples, cli.wav_format)
            {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
            let dur_s = (samples.len() as f32) / (config.sample_rate as f32);
            println!(
                "Synthesized {} samples ({dur_s:.2}s @ {} Hz, {}) for `{label}` -> {}",
                samples.len(),
                config.sample_rate,
                cli.wav_format.label(),
                cli.out_path,
            );
            if let Some(ref ref_wav_path) = cli.compare_ref
                && let Err(msg) =
                    run_compare_against_ref(&samples, config.sample_rate, &label, ref_wav_path)
            {
                eprintln!("{msg}");
                return ExitCode::FAILURE;
            }
        }
        RenderedAudio::Stereo(frames) => {
            let write_res = match cli.wav_format {
                WavFormat::Pcm24 => {
                    write_wav_stereo_i24(&cli.out_path, config.sample_rate, &frames)
                }
                WavFormat::Pcm16 | WavFormat::Float32 => {
                    write_wav_stereo_i16(&cli.out_path, config.sample_rate, &frames)
                }
            };
            if let Err(err) = write_res {
                eprintln!("error writing stereo WAV `{}`: {err}", cli.out_path);
                return ExitCode::FAILURE;
            }
            let stereo_label = if cli.wav_format == WavFormat::Pcm24 {
                "24-bit PCM stereo"
            } else {
                "16-bit PCM stereo"
            };
            let dur_s = (frames.len() as f32) / (config.sample_rate as f32);
            println!(
                "Synthesized {} stereo frames ({dur_s:.2}s @ {} Hz, {stereo_label}) for `{label}` -> {}",
                frames.len(),
                config.sample_rate,
                cli.out_path,
            );
            if let Some(ref ref_wav_path) = cli.compare_ref {
                let mono_downmix: Vec<f32> =
                    frames.iter().map(|f| f32::midpoint(f[0], f[1])).collect();
                if let Err(msg) =
                    run_compare_against_ref(&mono_downmix, config.sample_rate, &label, ref_wav_path)
                {
                    eprintln!("{msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }
    ExitCode::SUCCESS
}

fn run_compare_against_ref(
    synth_samples: &[f32],
    synth_sr: u32,
    synth_label: &str,
    ref_wav_path: &str,
) -> Result<(), String> {
    let ref_wav = read_wav(ref_wav_path)
        .map_err(|err| format!("error reading reference WAV `{ref_wav_path}`: {err}"))?;
    let report = compare_to_reference_audio(
        synth_samples,
        synth_sr as f32,
        synth_label,
        &ref_wav.samples,
        ref_wav.sample_rate as f32,
        ref_wav_path,
    );
    println!();
    print!("{}", report.format_report());
    Ok(())
}

/// Measures forced-aligner boundary accuracy (ms) against ground-truth `.TextGrid`/`.lab`
/// alignments for corpora that ship both transcripts (`txt/`) and reference labels (`lab/`),
/// running the same bootstrap + speaker self-alignment passes used by `--build-speaker`.
#[allow(clippy::too_many_lines)]
fn run_audit_align(cli: &CliArgs, corpus_dir: &str) -> Result<(), String> {
    struct AlignCase {
        stem: String,
        frames: Vec<xovox_core::AcousticFrame>,
        truth: Vec<LabSegment>,
        text: String,
        pred: Vec<LabSegment>,
    }
    let boot_path = cli
        .align_from_bank
        .as_deref()
        .ok_or_else(|| String::from("error: --audit-align needs --align-from <boot.xbank>"))?;
    let boot = DiphoneBank::load_from_file(boot_path)?;
    let pairs = collect_corpus_pairs(corpus_dir, true)?;
    let limit = cli.audit_lines.max(1) * 10;
    let mut cases: Vec<AlignCase> = Vec::new();
    for pair in pairs
        .iter()
        .filter(|p| p.align_path.is_some() && p.txt_path.is_some())
        .take(limit)
    {
        let (Some(align_path), Some(txt_path)) = (&pair.align_path, &pair.txt_path) else {
            continue;
        };
        let Some(wav_str) = pair.wav_path.to_str() else {
            continue;
        };
        let Ok(wav) = read_wav(wav_str) else { continue };
        let Ok(lab_text) = fs::read_to_string(align_path) else {
            continue;
        };
        let Ok(raw_transcript) = fs::read_to_string(txt_path) else {
            continue;
        };
        let truth = parse_alignment_file(lab_text.trim_start_matches('\u{FEFF}'));
        let frames = analyze_wav_world_for_sr(
            &wav.samples,
            wav.sample_rate,
            55.0,
            420.0,
            boot.meta.sample_rate,
        );
        let text = raw_transcript
            .trim_start_matches('\u{FEFF}')
            .trim()
            .to_owned();
        let (pred, _) = forced_align_text(&frames, &text, &boot);
        cases.push(AlignCase {
            stem: pair.stem.clone(),
            frames,
            truth,
            text,
            pred,
        });
    }
    if cases.is_empty() {
        return Err(String::from(
            "error: no utterances with both lab/ ground truth and txt/ transcripts",
        ));
    }
    let score = |cases: &[AlignCase], label: &str, dump: bool| {
        let mut errors_ms: Vec<f32> = Vec::new();
        let mut matched = 0usize;
        let mut truth_total = 0usize;
        let mut worst_dump: (f32, String) = (0.0, String::new());
        for case in cases {
            let truth: Vec<&LabSegment> = case
                .truth
                .iter()
                .filter(|s| s.symbol != xovox_core::DiphoneSymbol::Pau)
                .collect();
            let pred: Vec<&LabSegment> = case
                .pred
                .iter()
                .filter(|s| s.symbol != xovox_core::DiphoneSymbol::Pau)
                .collect();
            if truth.is_empty() || pred.is_empty() {
                continue;
            }
            let (pred_len, truth_len) = (pred.len(), truth.len());
            let mut dp = vec![0u16; (pred_len + 1) * (truth_len + 1)];
            for pi in 1..=pred_len {
                for tj in 1..=truth_len {
                    dp[pi * (truth_len + 1) + tj] = if pred[pi - 1].symbol == truth[tj - 1].symbol {
                        dp[(pi - 1) * (truth_len + 1) + tj - 1] + 1
                    } else {
                        dp[(pi - 1) * (truth_len + 1) + tj].max(dp[pi * (truth_len + 1) + tj - 1])
                    };
                }
            }
            let (mut pi, mut tj) = (pred_len, truth_len);
            let mut utt_err = 0.0_f32;
            let mut utt_cnt = 0usize;
            let mut rows: Vec<String> = Vec::new();
            while pi > 0 && tj > 0 {
                if pred[pi - 1].symbol == truth[tj - 1].symbol {
                    let err_ms = 1000.0 * (pred[pi - 1].start_s - truth[tj - 1].start_s).abs();
                    errors_ms.push(err_ms);
                    errors_ms.push(1000.0 * (pred[pi - 1].end_s - truth[tj - 1].end_s).abs());
                    utt_err += err_ms;
                    utt_cnt += 1;
                    rows.push(format!(
                        "{:?}\tpred {:.3}-{:.3}\ttruth {:.3}-{:.3}\terr {err_ms:.0} ms",
                        truth[tj - 1].symbol,
                        pred[pi - 1].start_s,
                        pred[pi - 1].end_s,
                        truth[tj - 1].start_s,
                        truth[tj - 1].end_s
                    ));
                    matched += 1;
                    pi -= 1;
                    tj -= 1;
                } else if dp[(pi - 1) * (truth_len + 1) + tj] >= dp[pi * (truth_len + 1) + tj - 1] {
                    pi -= 1;
                } else {
                    tj -= 1;
                }
            }
            truth_total += truth_len;
            let utt_mae = utt_err / utt_cnt.max(1) as f32;
            if utt_mae > worst_dump.0 {
                rows.reverse();
                worst_dump = (
                    utt_mae,
                    format!("[{}] MAE {utt_mae:.0} ms\n{}", case.stem, rows.join("\n")),
                );
            }
        }
        if errors_ms.is_empty() {
            return;
        }
        errors_ms.sort_by(f32::total_cmp);
        let k = errors_ms.len();
        let mae = errors_ms.iter().sum::<f32>() / k as f32;
        let pct =
            |lim: f32| 100.0 * errors_ms.iter().filter(|&&e| e <= lim).count() as f32 / k as f32;
        println!(
            "=== {label}: {} utts, {matched}/{truth_total} phones matched ===",
            cases.len()
        );
        println!(
            "  boundary MAE {mae:.1} ms | median {:.1} ms | p90 {:.1} ms",
            errors_ms[k / 2],
            errors_ms[k * 9 / 10]
        );
        println!(
            "  within 10 ms {:.1}% | within 20 ms {:.1}% | within 40 ms {:.1}% | over 100 ms {:.1}%",
            pct(10.0),
            pct(20.0),
            pct(40.0),
            100.0 - pct(100.0)
        );
        if dump {
            println!("Worst utterance:\n{}", worst_dump.1);
        }
    };
    let dump = std::env::var("XOVOX_ALIGN_DUMP").is_ok()
        || std::env::var("PHONATE_ALIGN_DUMP").is_ok()
        || std::env::var("GLOTTIS_ALIGN_DUMP").is_ok();
    score(
        &cases,
        "Pass 1 (bootstrap bank)",
        dump && cli.align_passes < 2,
    );
    for pass in 2..=cli.align_passes.max(1) {
        let refs: Vec<(u16, &[LabSegment], &[xovox_core::AcousticFrame])> = cases
            .iter()
            .enumerate()
            .map(|(i, c)| (i as u16, c.pred.as_slice(), c.frames.as_slice()))
            .collect();
        let self_bank = DiphoneBank::build_from_utterances(boot.meta.clone(), &refs, 0);
        for c in &mut cases {
            let (pred, _) = forced_align_text(&c.frames, &c.text, &self_bank);
            if pred.len() >= 2 {
                c.pred = pred;
            }
        }
        score(
            &cases,
            &format!("Pass {pass} (speaker self-alignment)"),
            dump && pass == cli.align_passes,
        );
    }
    Ok(())
}

fn run_audit_file(wav_path: &str, reference: Option<&str>) -> Result<(), String> {
    let wav = read_wav(wav_path).map_err(|err| format!("error reading `{wav_path}`: {err}"))?;
    let ref_wav = match reference {
        Some(p) => {
            Some(read_wav(p).map_err(|err| format!("error reading reference `{p}`: {err}"))?)
        }
        None => None,
    };
    let audit = xovox_core::audit::audit_voice_quality(
        &wav.samples,
        wav.sample_rate as f32,
        wav_path,
        ref_wav
            .as_ref()
            .map(|r| (r.samples.as_slice(), r.sample_rate as f32)),
    );
    print!("{}", audit.format_report());
    Ok(())
}

#[derive(Default, Clone, Copy)]
struct PhoneAccum {
    n: usize,
    top1: f32,
    top3: f32,
    broad: f32,
    gop: f32,
}

impl PhoneAccum {
    fn add(&mut self, r: &xovox_core::phone_check::PhoneRecognition) {
        if r.phones == 0 {
            return;
        }
        self.n += 1;
        self.top1 += r.top1_pct;
        self.top3 += r.top3_pct;
        self.broad += r.broad_pct;
        self.gop += r.mean_gop;
    }

    fn row(&self, name: &str) -> String {
        let n = self.n.max(1) as f32;
        format!(
            "{name:<26} {:>7.1} {:>7.1} {:>8.1} {:>8.2}",
            self.top1 / n,
            self.top3 / n,
            self.broad / n,
            self.gop / n
        )
    }
}

#[derive(Default, Clone, Copy)]
struct AuditAccum {
    n: usize,
    mcd: f32,
    f0_cents: f32,
    vuv: f32,
    f0_off: f32,
    dur: f32,
    splices: f32,
    flat: f32,
    p2v: f32,
    score: f32,
}

impl AuditAccum {
    fn add(&mut self, a: &xovox_core::audit::VoiceQualityAudit) {
        self.n += 1;
        if let Some(ref m) = a.reference {
            self.mcd += m.mcd_db;
            self.f0_cents += m.f0_rmse_cents;
            self.vuv += m.vuv_error_pct;
            self.f0_off += m.median_f0_delta_st.abs();
            self.dur += m.duration_ratio;
        }
        self.splices += a.splices_per_s;
        self.flat += a.flatness_2_5k;
        self.p2v += a.formant_p2v_db;
        self.score += a.score;
    }

    fn row(&self, name: &str) -> String {
        let n = self.n.max(1) as f32;
        format!(
            "{name:<26} {:>7.2} {:>8.0} {:>7.1} {:>7.2} {:>6.2} {:>8.2} {:>7.3} {:>7.1} {:>6.0}",
            self.mcd / n,
            self.f0_cents / n,
            self.vuv / n,
            self.f0_off / n,
            self.dur / n,
            self.splices / n,
            self.flat / n,
            self.p2v / n,
            self.score / n
        )
    }
}

/// Honest held-out resynthesis audit: for N real corpus lines, the line's own recording is
/// removed from unit selection, its text is synthesized, and the result is compared frame by
/// frame with the real recording (plus a WORLD copy-synthesis vocoder ceiling).
#[allow(clippy::too_many_lines)]
fn run_audit_corpus(
    cli: &CliArgs,
    corpus_dir: &str,
    profile: &SpeakerProfile,
    cloned_source: &ClonedGlottalSource,
) -> Result<(), String> {
    let bank_path = resolve_diphone_bank_path(cli, profile, cloned_source.unit_bank.as_deref())?
        .ok_or_else(|| {
            String::from("error: --audit-corpus needs a unit bank (linked profile or --bank)")
        })?;
    let mut bank = DiphoneBank::load_from_file(&bank_path)?;
    let xwav_path = xovox_core::psola::resolve_companion_waveform_path(&bank_path);
    let pool = xovox_core::psola::WaveformPool::load_from_file(&xwav_path)
        .ok()
        .filter(|p| p.matches_bank(&bank));
    let sample_rate = cli.sample_rate.max(16_000);
    let config = SynthConfig {
        sample_rate,
        ..SynthConfig::default()
    };
    let pairs = collect_corpus_pairs(corpus_dir, true)?;

    // Candidate lines: non-empty transcript, 2-9 s long.
    let mut candidates: Vec<(usize, String, xovox_core::wav::WavAudio)> = Vec::new();
    let mut eligible: Vec<usize> = Vec::new();
    for (idx, pair) in pairs.iter().enumerate() {
        if let Some(ref tp) = pair.txt_path
            && fs::read_to_string(tp)
                .is_ok_and(|t| t.trim_start_matches('\u{FEFF}').trim().len() > 8)
        {
            eligible.push(idx);
        }
    }
    let want = cli.audit_lines.max(1);
    let stride = (eligible.len() / want).max(1);
    for slot in 0..want {
        let base = slot * stride + stride / 2;
        for probe in 0..stride.min(40) {
            let k = base + probe;
            if k >= eligible.len() {
                break;
            }
            let idx = eligible[k];
            let pair = &pairs[idx];
            let Some(wav_str) = pair.wav_path.to_str() else {
                continue;
            };
            let Ok(wav) = read_wav(wav_str) else { continue };
            let dur = wav.samples.len() as f32 / wav.sample_rate as f32;
            if !(2.0..=9.0).contains(&dur) {
                continue;
            }
            let Some(ref tp) = pair.txt_path else {
                continue;
            };
            let text = fs::read_to_string(tp)
                .map_err(|err| format!("error reading `{}`: {err}", tp.display()))?
                .trim_start_matches('\u{FEFF}')
                .trim()
                .to_owned();
            candidates.push((idx, text, wav));
            break;
        }
    }
    if candidates.is_empty() {
        return Err(String::from(
            "error: no eligible 2-9 s transcribed lines found for audit",
        ));
    }
    if let Some(ref dir) = cli.audit_out {
        fs::create_dir_all(dir).map_err(|err| format!("error creating `{dir}`: {err}"))?;
    }

    println!(
        "=== Held-out resynthesis audit: `{}` ({} lines, bank `{bank_path}`, real-waveform pool: {}) ===",
        profile.name,
        candidates.len(),
        if pool.is_some() { "yes" } else { "no" }
    );
    let (_, spatial_cfg) = build_director_and_spatial(cli);
    let biometrics = build_biometrics(cli);
    let accent = build_accent(cli);
    let synth = Synthesizer::new(profile.clone(), config);
    let copy_meta = bank.meta.clone();
    let copy_profile = identity_profile_from_meta(&copy_meta);
    let (mut acc_copy, mut acc_world, mut acc_psola) = (
        AuditAccum::default(),
        AuditAccum::default(),
        AuditAccum::default(),
    );
    let mut worst_lines: Vec<(f32, String)> = Vec::new();

    // Phone recognizability (Goodness of Pronunciation): speaker-dependent Gaussian phone
    // models trained on the half of the bank that does NOT contain the audited line.
    let purity = xovox_core::phone_check::bank_label_purity(&bank);
    println!("  bank phone-label purity: {}", purity.summary());
    let even_clf = xovox_core::phone_check::PhoneClassifier::from_bank(&bank, |u| u % 2 == 0);
    let odd_clf = xovox_core::phone_check::PhoneClassifier::from_bank(&bank, |u| u % 2 == 1);
    let mut phone_acc: [PhoneAccum; 4] = Default::default();
    let mut psola_confusions: Vec<(xovox_core::DiphoneSymbol, xovox_core::DiphoneSymbol, usize)> =
        Vec::new();

    for (idx, text, wav) in &candidates {
        let stem = pairs[*idx].stem.clone();
        bank.set_excluded_utterance(Some(*idx as u16));
        let reference = Some((wav.samples.as_slice(), wav.sample_rate as f32));
        let mut utterance = text_to_utterance(text);
        utterance.scale_pauses_to_speaker(cloned_source.pause_median_s);

        let frames = analyze_wav_world_for_sr(
            &wav.samples,
            wav.sample_rate,
            55.0,
            420.0,
            copy_meta.sample_rate,
        );
        let copy = synthesize_world_frames(
            &frames,
            &copy_meta,
            &copy_profile,
            BiometricState::default(),
            ArticulatorySetting::default(),
            VocoderSynthOptions {
                sample_rate,
                ..VocoderSynthOptions::default()
            },
        );
        let a_copy =
            xovox_core::audit::audit_voice_quality(&copy, sample_rate as f32, "copy", reference);
        acc_copy.add(&a_copy);

        let world = synth.synthesize_with_diphone_bank(
            &utterance,
            &bank,
            None,
            spatial_cfg,
            biometrics,
            accent,
            0.0,
        );
        let a_world =
            xovox_core::audit::audit_voice_quality(&world, sample_rate as f32, "world", reference);
        acc_world.add(&a_world);

        let psola = pool
            .as_ref()
            .map(|p| synth.synthesize_with_diphone_bank_psola(&utterance, &bank, p));
        let a_psola = psola.as_ref().map(|s| {
            xovox_core::audit::audit_voice_quality(s, sample_rate as f32, "psola", reference)
        });
        if let Some(ref a) = a_psola {
            acc_psola.add(a);
        }

        let best = a_psola.as_ref().unwrap_or(&a_world);
        let worst_spot = best
            .reference
            .as_ref()
            .and_then(|m| m.worst_segments.first().copied())
            .map_or_else(String::new, |(t, v)| format!(" worst @{t:.2}s ({v:.1} dB)"));
        println!(
            "  [{stem}] {} | MCD copy {:.2} / world {:.2}{} | {}{}",
            if text.chars().count() > 48 {
                format!("{}...", text.chars().take(45).collect::<String>())
            } else {
                text.clone()
            },
            a_copy.reference.as_ref().map_or(0.0, |m| m.mcd_db),
            a_world.reference.as_ref().map_or(0.0, |m| m.mcd_db),
            a_psola
                .as_ref()
                .and_then(|a| a.reference.as_ref())
                .map_or_else(String::new, |m| format!(" / psola {:.2}", m.mcd_db)),
            best.grade.label(),
            worst_spot
        );
        worst_lines.push((best.score, format!("[{stem}] {}", best.issues.join("; "))));

        let clf = if *idx % 2 == 0 { &odd_clf } else { &even_clf };
        let recognize = |samples: &[f32], sr: u32| {
            let fr = analyze_wav_world_for_sr(samples, sr, 55.0, 420.0, copy_meta.sample_rate);
            let (labs, _) = forced_align_text(&fr, text, &bank);
            clf.recognize_alignment(&fr, &labs)
        };
        let r_real = recognize(&wav.samples, wav.sample_rate);
        let r_copy = recognize(&copy, sample_rate);
        let r_world = recognize(&world, sample_rate);
        let r_psola = psola.as_ref().map(|s| recognize(s, sample_rate));
        println!(
            "      phones top-1 %: real {:.0} / copy {:.0} / world {:.0}{}",
            r_real.top1_pct,
            r_copy.top1_pct,
            r_world.top1_pct,
            r_psola
                .as_ref()
                .map_or_else(String::new, |r| format!(" / psola {:.0}", r.top1_pct))
        );
        phone_acc[0].add(&r_real);
        phone_acc[1].add(&r_copy);
        phone_acc[2].add(&r_world);
        if let Some(ref r) = r_psola {
            phone_acc[3].add(r);
            for &(e, g, n) in &r.confusions {
                if let Some(slot) = psola_confusions.iter_mut().find(|c| c.0 == e && c.1 == g) {
                    slot.2 += n;
                } else {
                    psola_confusions.push((e, g, n));
                }
            }
        }

        if let Some(ref dir) = cli.audit_out {
            let base = Path::new(dir);
            let _ = write_wav_i16(
                base.join(format!("{stem}_0_real.wav")),
                wav.sample_rate,
                &wav.samples,
            );
            let _ = write_wav_i16(
                base.join(format!("{stem}_1_copysynth.wav")),
                sample_rate,
                &copy,
            );
            let _ = write_wav_i16(
                base.join(format!("{stem}_2_world.wav")),
                sample_rate,
                &world,
            );
            if let Some(ref s) = psola {
                let _ = write_wav_i16(base.join(format!("{stem}_3_psola.wav")), sample_rate, s);
            }
        }
    }
    bank.set_excluded_utterance(None);

    println!();
    println!(
        "{:<26} {:>7} {:>8} {:>7} {:>7} {:>6} {:>8} {:>7} {:>7} {:>6}",
        "System (mean)",
        "MCD dB",
        "F0 cents",
        "V/UV %",
        "|dF0|st",
        "dur x",
        "splice/s",
        "flat",
        "P2V dB",
        "score"
    );
    println!("{}", "-".repeat(100));
    println!("{}", acc_copy.row("WORLD copy-synth (ceiling)"));
    println!("{}", acc_world.row("Unit bank + WORLD vocoder"));
    if acc_psola.n > 0 {
        println!("{}", acc_psola.row("Unit bank + real-wave PSOLA"));
    }
    println!();
    println!(
        "{:<26} {:>7} {:>7} {:>8} {:>8}   (held-out Gaussian phone classifier, forced-aligned to the text)",
        "Phone recognizability", "top-1%", "top-3%", "broad %", "GOP"
    );
    println!("{}", "-".repeat(100));
    for (acc, name) in phone_acc.iter().zip([
        "Real recording",
        "WORLD copy-synth (ceiling)",
        "Unit bank + WORLD vocoder",
        "Unit bank + real-wave PSOLA",
    ]) {
        if acc.n > 0 {
            println!("{}", acc.row(name));
        }
    }
    if !psola_confusions.is_empty() {
        psola_confusions.sort_by_key(|item| std::cmp::Reverse(item.2));
        let txt: Vec<String> = psola_confusions
            .iter()
            .take(10)
            .map(|&(e, g, n)| format!("{}→{} ×{n}", e.as_str(), g.as_str()))
            .collect();
        println!(
            "Most frequent PSOLA phone confusions (expected→heard): {}",
            txt.join(", ")
        );
    }
    if phone_acc[0].n > 0 && phone_acc[3].n > 0 {
        let real = phone_acc[0].top1 / phone_acc[0].n as f32;
        let synth = phone_acc[3].top1 / phone_acc[3].n as f32;
        println!(
            "Synthesized phones are recognized {:.0}% as often as the actor's own phones (top-1 {synth:.1}% vs {real:.1}%).",
            100.0 * synth / real.max(1e-3)
        );
    }

    worst_lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!();
    println!("Lowest-scoring lines (best available system):");
    for (score, line) in worst_lines.iter().take(3) {
        println!("  {score:5.0}  {line}");
    }
    Ok(())
}

fn run_compare_wav_files(synth_wav_path: &str, ref_wav_path: &str) -> Result<(), String> {
    let synth_wav = read_wav(synth_wav_path)
        .map_err(|err| format!("error reading candidate WAV `{synth_wav_path}`: {err}"))?;
    run_compare_against_ref(
        &synth_wav.samples,
        synth_wav.sample_rate,
        synth_wav_path,
        ref_wav_path,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_voiced_only_post_processing_options() {
        let wav = parse_args_from([
            "--post-wav",
            "neural.wav",
            "--load-profile",
            "speaker.glottis",
            "--constriction",
            "0.7",
            "--biometrics",
            "head_cold",
            "--respirator",
            "gp5",
            "--lufs",
            "-21",
            "--out",
            "processed.wav",
        ])
        .expect("parse post-wav flags");
        assert!(matches!(wav.mode, RunMode::PostWav(ref path) if path == "neural.wav"));
        assert_eq!(wav.post_constriction, 0.7);
        assert_eq!(wav.post_biometrics.as_deref(), Some("head_cold"));
        assert_eq!(wav.post_respirator, Respirator::Gp5);
        assert_eq!(wav.post_lufs, -21.0);
        assert_eq!(wav.out_path, "processed.wav");

        let pipe = parse_args_from(["--post-stdin", "--post-stdout"]).expect("parse raw PCM modes");
        assert!(matches!(pipe.mode, RunMode::PostStdin));
        assert!(pipe.post_stdout);
        assert!(parse_args_from(["--constriction", "1.1"]).is_err());
        assert!(parse_args_from(["--lufs", "-80"]).is_err());
        assert!(parse_args_from(["--respirator", "unknown"]).is_err());
    }

    #[test]
    fn parse_phase_cd_flags_and_build_configs() {
        let cli = parse_args_from([
            "--profile",
            "female",
            "--material",
            "cello",
            "--accent",
            "rp",
            "--congestion",
            "0.75",
            "--clench",
            "0.4",
            "--hydration",
            "0.25",
            "--bpm",
            "132",
            "--adrenaline",
            "0.6",
            "--shiver",
            "0.3",
            "--self-voice",
            "0.35",
            "--binaural",
            "--azimuth",
            "-60",
            "--elevation",
            "25",
            "--distance",
            "0.8",
            "--angle",
            "30",
            "--text",
            "Hello world",
            "--out",
            "stereo.wav",
        ])
        .expect("parse phase C/D flags");

        assert_eq!(cli.material, Some(WallMaterial::SpruceCello));
        assert_eq!(cli.accent, Some(AccentPreset::ReceivedPronunciation));
        assert!(cli.binaural);
        assert!(cli.out_path_explicit);

        let (profile, _) = resolve_profile(&cli).expect("resolve profile");
        assert_eq!(profile.anatomy.wall_material, WallMaterial::SpruceCello);

        let bio = build_biometrics(&cli);
        assert!((bio.sinus_congestion - 0.75).abs() < 1e-5);
        assert!((bio.jaw_clench - 0.4).abs() < 1e-5);
        assert!((bio.hydration - 0.25).abs() < 1e-5);
        assert!((bio.heart_rate_bpm - 132.0).abs() < 1e-5);
        assert!((bio.adrenaline - 0.6).abs() < 1e-5);
        assert!((bio.shiver - 0.3).abs() < 1e-5);

        let accent = build_accent(&cli);
        assert_eq!(accent, AccentPreset::ReceivedPronunciation.setting());

        let b_cfg = build_binaural_config(&cli);
        assert!((b_cfg.azimuth_deg + 60.0).abs() < 1e-5);
        assert!((b_cfg.elevation_deg - 25.0).abs() < 1e-5);
        assert!((b_cfg.distance_m - 0.8).abs() < 1e-5);
        assert!((b_cfg.head_turn_deg - 30.0).abs() < 1e-5);
        assert!((b_cfg.self_voice_mix - 0.35).abs() < 1e-5);
    }

    #[test]
    fn parse_extract_prosody_mode() {
        let cli = parse_args_from([
            "--out-json",
            "prosody.json",
            "--extract-prosody",
            "line.wav",
        ])
        .expect("parse prosody extraction");
        assert!(matches!(cli.mode, RunMode::ExtractProsody(ref path) if path == "line.wav"));
        assert_eq!(cli.out_json.as_deref(), Some("prosody.json"));
        assert!(parse_args_from(["--extract-prosody", "line.wav"]).is_err());
        assert!(parse_args_from(["--out-json", "prosody.json"]).is_err());
    }

    #[test]
    fn parse_score_modes_and_direct_region() {
        let cap = parse_args_from(["--capture-score", "in.wav", "out.mscore"])
            .expect("parse capture-score");
        assert!(matches!(
            cap.mode,
            RunMode::CaptureScore { ref in_wav, ref out_score }
            if in_wav == "in.wav" && out_score == "out.mscore"
        ));

        let rep = parse_args_from([
            "--reperform",
            "perf.mscore",
            "--direct-region",
            "0.2:0.8:+3.5:-0.4:0.25:1.2:0.85",
            "--material",
            "brass",
        ])
        .expect("parse reperform + direct-region");
        assert!(matches!(rep.mode, RunMode::Reperform(ref p) if p == "perf.mscore"));
        assert_eq!(rep.direct_regions.len(), 1);
        let r = rep.direct_regions[0];
        assert!((r.start_s - 0.2).abs() < 1e-5);
        assert!((r.end_s - 0.8).abs() < 1e-5);
        assert!((r.f0_shift_st - 3.5).abs() < 1e-5);
        assert!((r.larynx_delta + 0.4).abs() < 1e-5);
        assert!((r.gravel_delta - 0.25).abs() < 1e-5);
        assert!((r.pressure_scale - 1.2).abs() < 1e-5);
        assert!((r.rate_scale - 0.85).abs() < 1e-5);

        assert!(parse_direct_region("0.8:0.2:0:0:0:1:1").is_err());
        assert!(parse_direct_region("0.2:0.8:0:0").is_err());

        let mm = parse_args_from(["--multimodal-3d"]).expect("parse multimodal-3d");
        assert!(matches!(mm.mode, RunMode::Multimodal3d));
        assert!(!mm.out_path_explicit);
        assert_eq!(mm.tract_model, TractModel::Formant);

        let wg = parse_args_from(["--tract", "waveguide"]).expect("parse tract waveguide");
        assert_eq!(wg.tract_model, TractModel::Waveguide);
        let fm = parse_args_from(["--tract", "klatt"]).expect("parse tract klatt");
        assert_eq!(fm.tract_model, TractModel::Formant);
        assert!(parse_args_from(["--tract", "neural"]).is_err());

        let hr = parse_args_from([
            "--sample-rate",
            "96000",
            "--oversample",
            "4",
            "--wav-i24",
            "--oq",
            "0.62",
            "--sq",
            "2.4",
            "--tilt",
            "11.5",
            "--export-track",
            "out.gtrack",
        ])
        .expect("parse hi-res flags");
        assert_eq!(hr.sample_rate, 96_000);
        assert_eq!(hr.oversample, 4);
        assert_eq!(hr.wav_format, WavFormat::Pcm24);
        assert_eq!(hr.oq, Some(0.62));
        assert_eq!(hr.sq, Some(2.4));
        assert!((hr.tilt_db - 11.5).abs() < 1e-5);
        assert_eq!(hr.export_track.as_deref(), Some("out.gtrack"));
        let rt = parse_args_from(["--render-track", "edited.gtrack"]).expect("parse render-track");
        assert!(matches!(rt.mode, RunMode::RenderTrack(ref p) if p == "edited.gtrack"));
        let cmp = parse_args_from([
            "--compare-wav",
            "synth.wav",
            "--compare-ref",
            "real_actor.wav",
        ])
        .expect("parse compare flags");
        assert_eq!(cmp.compare_wav.as_deref(), Some("synth.wav"));
        assert_eq!(cmp.compare_ref.as_deref(), Some("real_actor.wav"));
        assert!(parse_args_from(["--oversample", "3"]).is_err());
        assert!(parse_args_from(["--sample-rate", "4000"]).is_err());
    }

    #[test]
    fn parse_diphone_and_copy_synth_flags() {
        let bb = parse_args_from([
            "--build-bank",
            "corpus/slt",
            "banks/slt.gbank",
            "--bank-name",
            "cmu-us-slt",
            "--bank-female",
            "--bank-tract-cm",
            "14.8",
            "--bank-max-variants",
            "12",
            "--bank-f0-min",
            "110",
            "--bank-f0-max",
            "340",
        ])
        .expect("parse build-bank flags");
        assert!(matches!(
            bb.mode,
            RunMode::BuildBank { ref corpus_dir, ref out_bank }
            if corpus_dir == "corpus/slt" && out_bank == "banks/slt.gbank"
        ));
        assert_eq!(bb.bank_name.as_deref(), Some("cmu-us-slt"));
        assert!(bb.bank_female);
        assert_eq!(bb.bank_tract_cm, Some(14.8));
        assert_eq!(bb.bank_max_variants, 12);

        let dp = parse_args_from([
            "--profile",
            "elena",
            "--engine",
            "diphone",
            "--bank",
            "banks/us_female_slt.gbank",
            "--text",
            "Good morning.",
        ])
        .expect("parse diphone flags");
        assert_eq!(dp.engine, EngineKind::Diphone);
        assert_eq!(dp.bank_path.as_deref(), Some("banks/us_female_slt.gbank"));
        assert!(dp.profile_explicit);

        let loaded = parse_args_from(["--load-profile", "speaker.glottis", "--text", "You alive?"])
            .expect("parse loaded profile");
        assert!(
            resolve_diphone_bank_path(&loaded, &SpeakerProfile::neutral_male(), None)
                .expect("resolve loaded profile engine")
                .is_none(),
            "a loaded profile without a linked unit_bank must speak from the profile, not a foreign unit bank"
        );
        let loaded_diphone = parse_args_from([
            "--load-profile",
            "speaker.glottis",
            "--engine",
            "diphone",
            "--bank",
            "banks/us_male_rms.gbank",
            "--text",
            "You alive?",
        ])
        .expect("parse explicit diphone profile");
        assert_eq!(
            resolve_diphone_bank_path(&loaded_diphone, &SpeakerProfile::neutral_male(), None)
                .expect("explicit bank")
                .as_deref(),
            Some("banks/us_male_rms.gbank")
        );

        let bs = parse_args_from([
            "--build-speaker",
            "skif_uk",
            "profiles/skif_uk.glottis",
            "banks/skif_uk.gbank",
            "--bank-name",
            "skif-uk",
            "--align-passes",
            "2",
        ])
        .expect("parse --build-speaker flags");
        assert!(matches!(
            bs.mode,
            RunMode::BuildSpeaker {
                ref corpus_dir,
                ref out_profile,
                ref out_bank,
            } if corpus_dir == "skif_uk"
                && out_profile == "profiles/skif_uk.glottis"
                && out_bank == "banks/skif_uk.gbank"
        ));
        assert_eq!(bs.align_passes, 2);
        assert_eq!(
            parse_args_from(["--align-passes", "4"])
                .expect("accept up to 4 align passes")
                .align_passes,
            4
        );
        assert!(parse_args_from(["--align-passes", "0"]).is_err());
        assert!(parse_args_from(["--align-passes", "5"]).is_err());

        let cs = parse_args_from(["--copy-synth", "input.wav", "--out", "copy.wav"])
            .expect("parse copy-synth flags");
        assert!(matches!(cs.mode, RunMode::CopySynth(ref p) if p == "input.wav"));
        assert!(!cs.profile_explicit);
        assert!(parse_args_from(["--engine", "neural"]).is_err());
    }

    #[test]
    fn parse_rejects_invalid_material_accent_and_ranges() {
        assert!(parse_args_from(["--material", "plutonium"]).is_err());
        assert!(parse_args_from(["--accent", "martian"]).is_err());
        assert!(parse_args_from(["--bpm", "240"]).is_err());
        assert!(parse_args_from(["--congestion", "1.5"]).is_err());
        assert!(parse_args_from(["--elevation", "120"]).is_err());
        assert!(parse_args_from(["--self-voice", "-0.1"]).is_err());
    }

    #[test]
    fn parse_and_clamp_fine_grained_voice_character_flags() {
        let cli = parse_args_from([
            "--profile",
            "male",
            "--tension",
            "-0.45",
            "--pharynx-ratio",
            "0.58",
            "--palatal-vault",
            "0.65",
            "--sibilant-sharpness",
            "-0.30",
            "--nasality",
            "0.25",
            "--prosody-dynamics",
            "1.45",
            "--drift",
            "0.72",
        ])
        .expect("parse 7 voice-character flags");

        let (profile, _) = resolve_profile(&cli).expect("resolve character profile");
        assert!((profile.habits.phonation_tension - (-0.45)).abs() < 1e-6);
        assert!((profile.anatomy.pharynx_ratio - 0.58).abs() < 1e-6);
        assert!((profile.anatomy.palatal_vault - 0.65).abs() < 1e-6);
        assert!((profile.anatomy.sibilant_sharpness - (-0.30)).abs() < 1e-6);
        assert!((profile.anatomy.nasal_coupling_bias - 0.25).abs() < 1e-6);
        assert!((profile.habits.prosodic_dynamics - 1.45).abs() < 1e-6);
        assert!((profile.habits.neuromuscular_drift - 0.72).abs() < 1e-6);

        // Parser rejects out-of-range values for every character flag.
        assert!(parse_args_from(["--tension", "-1.1"]).is_err());
        assert!(parse_args_from(["--tension", "1.1"]).is_err());
        assert!(parse_args_from(["--pharynx-ratio", "0.30"]).is_err());
        assert!(parse_args_from(["--pharynx-ratio", "0.65"]).is_err());
        assert!(parse_args_from(["--palatal-vault", "-1.5"]).is_err());
        assert!(parse_args_from(["--palatal-vault", "1.5"]).is_err());
        assert!(parse_args_from(["--sibilant-sharpness", "-1.2"]).is_err());
        assert!(parse_args_from(["--sibilant-sharpness", "1.2"]).is_err());
        assert!(parse_args_from(["--nasality", "-0.6"]).is_err());
        assert!(parse_args_from(["--nasality", "0.6"]).is_err());
        assert!(parse_args_from(["--prosody-dynamics", "0.3"]).is_err());
        assert!(parse_args_from(["--prosody-dynamics", "1.9"]).is_err());
        assert!(parse_args_from(["--drift", "-0.05"]).is_err());
        assert!(parse_args_from(["--drift", "1.05"]).is_err());

        // `resolve_profile` strictly clamps even programmatic out-of-range overrides.
        let mut hi = parse_args_from(["--profile", "female"]).expect("female base");
        hi.tension = Some(3.0);
        hi.pharynx_ratio = Some(0.99);
        hi.palatal_vault = Some(2.5);
        hi.sibilant_sharpness = Some(4.0);
        hi.nasality = Some(1.5);
        hi.prosody_dynamics = Some(5.0);
        hi.drift = Some(2.0);
        let (hi_p, _) = resolve_profile(&hi).expect("resolve clamped high");
        assert!((hi_p.habits.phonation_tension - 1.0).abs() < 1e-6);
        assert!((hi_p.anatomy.pharynx_ratio - 0.62).abs() < 1e-6);
        assert!((hi_p.anatomy.palatal_vault - 1.0).abs() < 1e-6);
        assert!((hi_p.anatomy.sibilant_sharpness - 1.0).abs() < 1e-6);
        assert!((hi_p.anatomy.nasal_coupling_bias - 0.5).abs() < 1e-6);
        assert!((hi_p.habits.prosodic_dynamics - 1.8).abs() < 1e-6);
        assert!((hi_p.habits.neuromuscular_drift - 1.0).abs() < 1e-6);

        let mut lo = parse_args_from(["--profile", "female"]).expect("female base");
        lo.tension = Some(-3.0);
        lo.pharynx_ratio = Some(0.10);
        lo.palatal_vault = Some(-2.5);
        lo.sibilant_sharpness = Some(-4.0);
        lo.nasality = Some(-1.5);
        lo.prosody_dynamics = Some(0.05);
        lo.drift = Some(-1.0);
        let (lo_p, _) = resolve_profile(&lo).expect("resolve clamped low");
        assert!((lo_p.habits.phonation_tension - (-1.0)).abs() < 1e-6);
        assert!((lo_p.anatomy.pharynx_ratio - 0.35).abs() < 1e-6);
        assert!((lo_p.anatomy.palatal_vault - (-1.0)).abs() < 1e-6);
        assert!((lo_p.anatomy.sibilant_sharpness - (-1.0)).abs() < 1e-6);
        assert!((lo_p.anatomy.nasal_coupling_bias - (-0.5)).abs() < 1e-6);
        assert!((lo_p.habits.prosodic_dynamics - 0.4).abs() < 1e-6);
        assert!((lo_p.habits.neuromuscular_drift - 0.0).abs() < 1e-6);
    }

    #[test]
    fn parse_list_profiles_and_character_catalog_names() {
        let list_cli = parse_args_from(["--list-profiles"]).expect("parse --list-profiles");
        assert!(matches!(list_cli.mode, RunMode::ListProfiles));

        let chloe_cli = parse_args_from(["--profile", "chloe"]).expect("parse --profile chloe");
        let (chloe, _) = resolve_profile(&chloe_cli).expect("resolve chloe");
        assert_eq!(chloe.name, "chloe");
        assert!((chloe.habits.base_f0_hz - 224.0).abs() < 1e-4);
        assert!((chloe.anatomy.tract_length_cm - 14.2).abs() < 1e-4);

        let walter_cli = parse_args_from(["--profile", "WALTER"]).expect("parse --profile WALTER");
        let (walter, _) = resolve_profile(&walter_cli).expect("resolve walter");
        assert_eq!(walter.name, "walter");
        assert!((walter.habits.base_f0_hz - 88.0).abs() < 1e-4);
        assert!((walter.anatomy.tract_length_cm - 18.8).abs() < 1e-4);

        let graft_cli = parse_args_from(["--graft", "chloe,walter,elena"])
            .expect("parse --graft with base characters");
        let (grafted, _) = resolve_profile(&graft_cli).expect("resolve character graft");
        assert!((grafted.anatomy.tract_length_cm - chloe.anatomy.tract_length_cm).abs() < 1e-4);
        assert!((grafted.habits.base_f0_hz - walter.habits.base_f0_hz).abs() < 1e-4);

        let morph_cli = parse_args_from(["--stream-morph", "aria"]).expect("parse stream-morph");
        assert!(matches!(morph_cli.mode, RunMode::StreamMorph(ref t) if t == "aria"));
        assert!(parse_named_preset("aria", false).is_ok());
        assert!(parse_named_preset("morph", true).is_ok());
        assert!(parse_named_preset("morph", false).is_err());
        assert!(parse_named_preset("not-a-voice", true).is_err());

        for info in SpeakerProfile::character_catalog() {
            let parsed = parse_named_preset(info.id, false).expect("character valid for morph");
            assert_eq!(parsed, info.profile);
        }
    }

    #[test]
    fn parse_and_clamp_voice_dna_and_mic_profile_flags() {
        let cli = parse_args_from([
            "--profile",
            "male",
            "--mic",
            "broadcast",
            "--mucosal-ripple",
            "0.42",
            "--glottal-skew",
            "-0.15",
            "--trachea",
            "15.2",
            "--vowel-space",
            "1.16",
            "--tongue-fronting",
            "0.35",
            "--incisor-gap",
            "2.4",
            "--tempo-elasticity",
            "0.78",
            "--onset-softness",
            "0.64",
            "--abduction",
            "0.81",
            "--declination",
            "1.35",
            "--breath-intake",
            "0.52",
        ])
        .expect("parse all 12 Voice DNA and mic flags");

        let (profile, _) = resolve_profile(&cli).expect("resolve DNA profile");
        assert_eq!(profile.anatomy.mic_profile, MicProfile::BroadcastDynamic);
        assert!((profile.anatomy.mucosal_ripple - 0.42).abs() < 1e-6);
        assert!((profile.anatomy.glottal_skew_bias + 0.15).abs() < 1e-6);
        assert!((profile.anatomy.trachea_length_cm - 15.2).abs() < 1e-6);
        assert!((profile.anatomy.vowel_space_expansion - 1.16).abs() < 1e-6);
        assert!((profile.anatomy.tongue_fronting_bias - 0.35).abs() < 1e-6);
        assert!((profile.anatomy.incisor_gap_mm - 2.4).abs() < 1e-6);
        assert!((profile.habits.tempo_elasticity - 0.78).abs() < 1e-6);
        assert!((profile.habits.voicing_onset_softness - 0.64).abs() < 1e-6);
        assert!((profile.habits.abduction_anticipation - 0.81).abs() < 1e-6);
        assert!((profile.habits.declination_slope - 1.35).abs() < 1e-6);
        assert!((profile.habits.breath_intake_level - 0.52).abs() < 1e-6);

        // Verify all 5 short --mic names resolve cleanly.
        for (name, expected) in [
            ("flat", MicProfile::FlatReference),
            ("condenser", MicProfile::StudioCondenser),
            ("broadcast", MicProfile::BroadcastDynamic),
            ("intimate", MicProfile::CloseIntimate),
            ("stage", MicProfile::StageRoom),
        ] {
            let parsed = parse_args_from(["--mic", name]).expect("valid mic");
            assert_eq!(parsed.mic_profile, Some(expected));
        }

        // Reject invalid mic name and out-of-range DNA values.
        assert!(parse_args_from(["--mic", "megaphone"]).is_err());
        assert!(parse_args_from(["--mucosal-ripple", "1.2"]).is_err());
        assert!(parse_args_from(["--glottal-skew", "0.35"]).is_err());
        assert!(parse_args_from(["--trachea", "22.0"]).is_err());
        assert!(parse_args_from(["--vowel-space", "0.5"]).is_err());
        assert!(parse_args_from(["--tongue-fronting", "-1.5"]).is_err());
        assert!(parse_args_from(["--incisor-gap", "5.0"]).is_err());
        assert!(parse_args_from(["--tempo-elasticity", "-0.1"]).is_err());
        assert!(parse_args_from(["--onset-softness", "1.4"]).is_err());
        assert!(parse_args_from(["--abduction", "-0.2"]).is_err());
        assert!(parse_args_from(["--declination", "2.2"]).is_err());
        assert!(parse_args_from(["--breath-intake", "1.5"]).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parse_frontier_20_feature_flags_and_ranges() {
        let cli = parse_args_from([
            "--glottis",
            "continuum",
            "--tract",
            "hybrid-waveguide",
            "--kargyraa",
            "0.72",
            "--overtone-hz",
            "1680",
            "--overtone-strength",
            "0.92",
            "--syrinx-ratio2",
            "2.0",
            "--head-motion",
            "0.65",
            "--morph-to",
            "giant",
            "--graft",
            "chloe,walter,elena",
            "--graft-space",
            "giant",
            "--size-scale",
            "1.25",
            "--pitch-shift",
            "-4.0",
            "--synergy-arousal",
            "0.85",
            "--synergy-warmth",
            "0.25",
            "--synergy-dominance",
            "0.70",
            "--synergy-grit",
            "0.45",
            "--gpu-fit",
            "--gpu-fit-pop",
            "256",
            "--fdtd-2d",
            "--text",
            "Hello frontier",
        ])
        .expect("parse all 20-feature frontier flags");

        assert_eq!(cli.glottis, GlottisKind::Continuum);
        assert_eq!(cli.tract_model, TractModel::HybridWaveguide);
        assert_eq!(cli.kargyraa_depth, Some(0.72));
        assert_eq!(cli.overtone_hz, Some(1_680.0));
        assert_eq!(cli.overtone_strength, Some(0.92));
        assert_eq!(cli.syrinx_ratio2, Some(2.0));
        assert_eq!(cli.head_motion, Some(0.65));
        assert_eq!(cli.morph_to.as_deref(), Some("giant"));
        assert_eq!(cli.graft_space.as_deref(), Some("giant"));
        assert_eq!(cli.size_scale, Some(1.25));
        assert_eq!(cli.pitch_shift_st, Some(-4.0));
        assert!(cli.gpu_fit);
        assert_eq!(cli.gpu_fit_pop, Some(256));
        assert!(matches!(cli.mode, RunMode::Fdtd2d));
        assert_eq!(cli.text_input.as_deref(), Some("Hello frontier"));

        // Aliases for --glottis and --tract plus default --overtone-strength (None -> 0.85).
        let aliases = parse_args_from([
            "--glottis",
            "ribbon",
            "--tract",
            "hybrid",
            "--overtone-hz",
            "2200",
        ])
        .expect("parse continuum/hybrid aliases");
        assert_eq!(aliases.glottis, GlottisKind::Continuum);
        assert_eq!(aliases.tract_model, TractModel::HybridWaveguide);
        assert_eq!(aliases.overtone_hz, Some(2_200.0));
        assert_eq!(aliases.overtone_strength, None);

        // Morph target resolution & synthesizer fluent wiring.
        let morph = resolve_morph_target(&cli)
            .expect("resolve morph target")
            .expect("morph target present");
        assert_eq!(morph, SpeakerProfile::giant_titan());
        let bad_morph = parse_args_from(["--morph-to", "nonexistent-voice"]).expect("parse bad");
        assert!(resolve_morph_target(&bad_morph).is_err());

        // 4-way Voice Algebra composition preserves space/scale/pitch cleanly.
        let alg_cli = parse_args_from([
            "--graft",
            "chloe,walter,elena",
            "--graft-space",
            "giant",
            "--size-scale",
            "1.25",
            "--pitch-shift",
            "-4.0",
        ])
        .expect("parse 4-way algebra");
        let chloe = SpeakerProfile::by_name("chloe").expect("chloe");
        let walter = SpeakerProfile::by_name("walter").expect("walter");
        let elena = SpeakerProfile::by_name("elena").expect("elena");
        let giant = SpeakerProfile::giant_titan();
        let (composed, _) = resolve_profile(&alg_cli).expect("resolve 4-way algebra");
        assert!(
            (composed.anatomy.tract_length_cm - chloe.anatomy.tract_length_cm * 1.25).abs() < 1e-3
        );
        let expected_f0 = elena.habits.base_f0_hz * 2.0_f32.powf(-4.0 / 12.0);
        assert!((composed.habits.base_f0_hz - expected_f0).abs() < 1e-2);
        assert!((composed.anatomy.room_mix - giant.anatomy.room_mix).abs() < 1e-6);
        assert!((composed.anatomy.chest_resonance - giant.anatomy.chest_resonance).abs() < 1e-6);

        // 3-way --graft-tract/--graft-folds/--graft-habits without 4-way flags preserves 3-way graft.
        let three_way = parse_args_from([
            "--graft-tract",
            "chloe",
            "--graft-folds",
            "walter",
            "--graft-habits",
            "elena",
        ])
        .expect("parse 3-way axis flags");
        let (graft3, _) = resolve_profile(&three_way).expect("resolve 3-way axis graft");
        assert!((graft3.anatomy.tract_length_cm - chloe.anatomy.tract_length_cm).abs() < 1e-4);
        assert!((graft3.habits.base_f0_hz - walter.habits.base_f0_hz).abs() < 1e-4);

        // Programmatic out-of-range size_scale & pitch_shift_st clamp cleanly in resolve_profile.
        let mut clamp_alg = parse_args_from(["--profile", "male"]).expect("male");
        clamp_alg.size_scale = Some(3.0);
        clamp_alg.pitch_shift_st = Some(30.0);
        let male = SpeakerProfile::neutral_male();
        let (clamped_p, _) = resolve_profile(&clamp_alg).expect("resolve clamped algebra");
        assert!(
            (clamped_p.anatomy.tract_length_cm - male.anatomy.tract_length_cm * 1.80).abs() < 1e-3
        );
        let expected_hi_f0 = male.habits.base_f0_hz * 2.0_f32.powf(18.0 / 12.0);
        assert!((clamped_p.habits.base_f0_hz - expected_hi_f0).abs() < 1e-2);

        // Neuromuscular synergy coupling & clamping.
        let syn_cli = parse_args_from([
            "--profile",
            "male",
            "--synergy-arousal",
            "0.85",
            "--synergy-warmth",
            "0.25",
            "--synergy-dominance",
            "0.70",
            "--synergy-grit",
            "0.45",
        ])
        .expect("parse synergy");
        let syn = build_synergy(&syn_cli).expect("synergy active");
        assert!(syn.to_director_state().effort > 0.85);
        let (syn_prof, _) = resolve_profile(&syn_cli).expect("resolve synergy profile");
        assert!(syn_prof.anatomy.vowel_space_expansion > male.anatomy.vowel_space_expansion + 0.12);
        assert!(syn_prof.habits.prosodic_dynamics > male.habits.prosodic_dynamics + 0.25);
        assert!(syn_prof.habits.gravel > male.habits.gravel + 0.20);
        let _synth = build_synthesizer(
            syn_prof,
            SynthConfig::default(),
            &cli,
            Some(morph),
            None,
            SpeakerVowelTable::empty(),
            SpeakerConsonantTable::empty(),
        );

        // --gpu-fit-pop clamping (8..=4096) and validation.
        let pop_lo = parse_args_from(["--gpu-fit-pop", "2"]).expect("clamp low pop");
        assert_eq!(pop_lo.gpu_fit_pop, Some(8));
        let pop_hi = parse_args_from(["--gpu-fit-pop", "99999"]).expect("clamp high pop");
        assert_eq!(pop_hi.gpu_fit_pop, Some(4_096));
        assert!(parse_args_from(["--gpu-fit-pop", "abc"]).is_err());

        // Exotic planetary/cryogenic atmospheres parse cleanly through --gas.
        for (name, expected) in [
            ("alien-dense", GasMedium::alien_dense()),
            ("alien", GasMedium::alien_dense()),
            ("martian-co2", GasMedium::martian_co2()),
            ("martian", GasMedium::martian_co2()),
            ("cryo-methane", GasMedium::cryo_methane()),
            ("titan", GasMedium::cryo_methane()),
            ("hydrogen-helium", GasMedium::hydrogen_helium()),
            ("h2he", GasMedium::hydrogen_helium()),
        ] {
            let parsed = parse_args_from(["--gas", name]).expect("exotic gas");
            assert_eq!(parsed.gas, Some(expected));
        }
        assert!(parse_args_from(["--gas", "kryptonite"]).is_err());

        // Out-of-range rejections across every frontier flag.
        assert!(parse_args_from(["--glottis", "plasma"]).is_err());
        assert!(parse_args_from(["--kargyraa", "-0.1"]).is_err());
        assert!(parse_args_from(["--kargyraa", "1.2"]).is_err());
        assert!(parse_args_from(["--overtone-hz", "200"]).is_err());
        assert!(parse_args_from(["--overtone-hz", "8000"]).is_err());
        assert!(parse_args_from(["--overtone-strength", "1.3"]).is_err());
        assert!(parse_args_from(["--syrinx-ratio2", "-0.1"]).is_err());
        assert!(parse_args_from(["--syrinx-ratio2", "4.5"]).is_err());
        assert!(parse_args_from(["--head-motion", "-0.1"]).is_err());
        assert!(parse_args_from(["--head-motion", "1.2"]).is_err());
        assert!(parse_args_from(["--size-scale", "0.5"]).is_err());
        assert!(parse_args_from(["--size-scale", "2.0"]).is_err());
        assert!(parse_args_from(["--pitch-shift", "-20"]).is_err());
        assert!(parse_args_from(["--pitch-shift", "20"]).is_err());
        assert!(parse_args_from(["--synergy-arousal", "1.5"]).is_err());
        assert!(parse_args_from(["--synergy-warmth", "-1.5"]).is_err());
        assert!(parse_args_from(["--synergy-dominance", "2.0"]).is_err());
        assert!(parse_args_from(["--synergy-grit", "-0.1"]).is_err());
        assert!(parse_args_from(["--synergy-grit", "1.2"]).is_err());
    }

    #[test]
    fn parse_source_lang_aliases_default_and_rejection() {
        let default_cli = parse_args_from(["--profile", "male"]).expect("default args");
        assert_eq!(default_cli.source_lang, SourceLanguage::LanguageAgnostic);

        for (alias, expected) in [
            ("en", SourceLanguage::English),
            ("English", SourceLanguage::English),
            ("uk", SourceLanguage::Ukrainian),
            ("UA", SourceLanguage::Ukrainian),
            ("ukrainian", SourceLanguage::Ukrainian),
            ("auto", SourceLanguage::LanguageAgnostic),
            ("agnostic", SourceLanguage::LanguageAgnostic),
            ("Language-Agnostic", SourceLanguage::LanguageAgnostic),
        ] {
            let parsed =
                parse_args_from(["--clone", "ref.wav", "--source-lang", alias]).expect(alias);
            assert_eq!(parsed.source_lang, expected, "alias `{alias}`");
        }

        assert!(parse_args_from(["--source-lang", "klingon"]).is_err());
        assert!(parse_args_from(["--source-lang"]).is_err());
    }

    #[test]
    fn linked_unit_bank_rejects_traversal_unc_and_non_gbank_paths() {
        assert!(!is_safe_linked_bank_ref(r"\\attacker\share\evil.gbank"));
        assert!(!is_safe_linked_bank_ref("//attacker/share/evil.gbank"));
        assert!(!is_safe_linked_bank_ref("../banks/evil.gbank"));
        assert!(!is_safe_linked_bank_ref("banks/../secret.gbank"));
        assert!(!is_safe_linked_bank_ref("/etc/passwd"));
        assert!(!is_safe_linked_bank_ref("README.md"));
        assert!(is_safe_linked_bank_ref("banks/skif_en.xbank"));
        assert!(is_safe_linked_bank_ref("banks/skif_en.pbank"));
        assert!(is_safe_linked_bank_ref("banks/skif_en.gbank"));
        assert!(
            resolve_linked_unit_bank(Some("profiles/a.glottis"), r"\\attacker\share\evil.gbank")
                .is_none()
        );
        assert!(resolve_linked_unit_bank(Some("profiles/a.glottis"), "../Cargo.toml").is_none());
    }

    #[test]
    fn pipe_convert_parses_with_graft_and_voice_algebra_profiles() {
        let female = SpeakerProfile::neutral_female();
        let veteran = SpeakerProfile::gravelly_veteran();
        let narrator = SpeakerProfile::crisp_narrator();
        let male = SpeakerProfile::neutral_male();

        let grafted = parse_args_from(["--graft", "female,veteran,narrator", "--pipe-convert"])
            .expect("parse grafted pipe-convert");
        assert!(matches!(grafted.mode, RunMode::PipeConvert));
        let (prof, _) = resolve_profile(&grafted).expect("resolve grafted profile");
        assert!((prof.anatomy.tract_length_cm - female.anatomy.tract_length_cm).abs() < 1e-4);
        assert!((prof.habits.gravel - veteran.habits.gravel).abs() < 1e-4);
        assert!(
            (prof.habits.articulator_stiffness_hz - narrator.habits.articulator_stiffness_hz).abs()
                < 1e-4
        );

        let algebra =
            parse_args_from(["--profile", "male", "--pitch-shift", "-3", "--pipe-convert"])
                .expect("parse voice-algebra pipe-convert");
        assert!(matches!(algebra.mode, RunMode::PipeConvert));
        let (alg_prof, _) = resolve_profile(&algebra).expect("resolve algebra profile");
        let expected_f0 = male.habits.base_f0_hz * 2.0_f32.powf(-3.0 / 12.0);
        assert!((alg_prof.habits.base_f0_hz - expected_f0).abs() < 1e-2);
        assert!((alg_prof.anatomy.tract_length_cm - male.anatomy.tract_length_cm).abs() < 1e-4);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn multimodal_3d_inspection_and_probe_render_cleanly() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();
        assert!(
            run_multimodal_3d(&profile, config, false)
                .expect("multimodal inspection")
                .is_none()
        );
        let probe = run_multimodal_3d(&profile, config, true)
            .expect("multimodal probe")
            .expect("probe samples");
        assert!(probe.len() > 1_000, "expected multimodal probe samples");
        assert!(
            probe
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        let rms = (probe.iter().map(|s| s * s).sum::<f32>() / (probe.len() as f32)).sqrt();
        assert!(
            rms > 1e-4,
            "multimodal 3D probe must emit non-silent audio, got rms={rms}"
        );
    }
}
