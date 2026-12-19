//! Command-line runner for `glottis` physical vocal-tract synthesis, voice cloning,
//! speech-to-speech voice conversion, streaming morphing, benchmarking, and GPU FDTD rendering.

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use glottis_core::wav::{read_wav, write_wav_f32, write_wav_i16};
use glottis_core::{
    DirectorState, DirectorTrack, EmotionPreset, GasMedium, GlottalWavetable,
    GlottalWavetableBank, GlottisKind, Phoneme, PhonemeEvent, SpatialConfig, SpeakerProfile,
    StreamingConverter, StreamingSynthesizer, SynthConfig, Synthesizer, Utterance,
    clone_voice_from_samples, convert_voice, optimize_cloned_profile,
    run_intelligibility_benchmark, text_to_utterance,
};

const STREAM_CHUNK_SIZE: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WavFormat {
    Pcm16,
    Float32,
}

impl WavFormat {
    const fn label(self) -> &'static str {
        match self {
            Self::Pcm16 => "16-bit PCM",
            Self::Float32 => "32-bit float",
        }
    }
}

#[derive(Debug, Clone)]
enum RunMode {
    Synthesize,
    Convert(String),
    PipeConvert,
    StreamMorph(String),
    Benchmark,
    Intelligibility,
    Fdtd2d,
}

struct CliArgs {
    profile_name: String,
    graft_spec: Option<String>,
    clone_path: Option<String>,
    optimize_steps: usize,
    gpu_fit: bool,
    load_profile: Option<String>,
    save_profile: Option<String>,
    text_input: Option<String>,
    gas: Option<GasMedium>,
    age_years: Option<f32>,
    emotion: Option<EmotionPreset>,
    distance_m: Option<f32>,
    angle_deg: Option<f32>,
    syrinx_ratio: Option<f32>,
    mode: RunMode,
    glottis: GlottisKind,
    wav_format: WavFormat,
    out_path: String,
    show_help: bool,
}

fn print_usage() {
    eprintln!("glottis-cli — physical vocal-tract speech synthesizer, cloner & converter");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("  glottis-cli [VOICE SOURCE] [PHYSICS & DIRECTOR] [MODE] [OPTIONS]");
    eprintln!();
    eprintln!("VOICE SOURCE (pick one):");
    eprintln!("  --clone <voice.wav>         Analyze a reference WAV and clone its vocal anatomy & habits");
    eprintln!("  --optimize-steps <N>        Iterative synthesis-by-analysis refinement steps (default: 0)");
    eprintln!("  --gpu-fit                   Refine cloned anatomy via batched GPU evolutionary fitting");
    eprintln!("  --load-profile <file>       Load a saved .glottis speaker profile");
    eprintln!("  --graft <t>,<g>,<h>         Voice Algebra: combine <tract>,<glottis>,<habits> presets");
    eprintln!("  --profile <name>            Preset: male, female, narrator, veteran, giant, syrinx, morph (default: male)");
    eprintln!("  --save-profile <file>       Save the resolved/cloned speaker profile to disk");
    eprintln!();
    eprintln!("PHYSICS, ACTING & SPATIAL CONTROLS:");
    eprintln!("  --gas <name>                Atmosphere: air, helium, sf6, trimix, alpine (1D & 2D FDTD)");
    eprintln!("  --age <5..95>               Physiological age modeling (pediatric growth to presbyphonia)");
    eprintln!("  --emotion <preset>          Acting preset: neutral, authority, whisper, shout, exhausted, terrified, singing");
    eprintln!("  --distance <meters>         Mic distance in meters (close-mic proximity <0.3m vs far-field Lombard >1.5m)");
    eprintln!("  --angle <degrees>           Head azimuth in degrees (-180..180, 0 = on-axis)");
    eprintln!("  --syrinx <ratio>            Avian dual-source secondary pitch ratio (e.g. 1.5; 1D & 2D FDTD)");
    eprintln!();
    eprintln!("MODE:");
    eprintln!("  --text <sentence>           Synthesize English text (supports [stress], [whisper], [breath], [pause:200ms])");
    eprintln!("  --convert <source.wav>      Speech-to-speech: preserve source acting/prosody with target anatomy");
    eprintln!("  --pipe-convert              Real-time streaming voice conversion: raw LE f32 mono PCM stdin -> stdout (44.1 kHz)");
    eprintln!("  --stream-morph <target>     Stream 512-sample chunks morphing live to a preset across /a e i o u/");
    eprintln!("  --benchmark                 Run CPU (and GPU when built with --features gpu) synthesis benchmarks");
    eprintln!("  --intelligibility           Run 12-vowel Peterson-Barney, /r/, /l/, and 13-band LTAS conformance benchmark");
    eprintln!("  --fdtd-2d                   Synthesize a 0.6s /a/ vowel via 2D GPU Yee FDTD (requires --features gpu)");
    eprintln!();
    eprintln!("OUTPUT OPTIONS:");
    eprintln!("  --out <path.wav>            Output WAV path (default: glottis_demo.wav)");
    eprintln!("  --glottis <lf|two-mass>     Vocal-fold excitation model (default: lf)");
    eprintln!("  --wav-f32                   Write 32-bit IEEE float WAV instead of 16-bit PCM");
    eprintln!("  --help                      Show this help message");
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

#[allow(clippy::too_many_lines)]
fn parse_args() -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        profile_name: String::from("male"),
        graft_spec: None,
        clone_path: None,
        optimize_steps: 0,
        gpu_fit: false,
        load_profile: None,
        save_profile: None,
        text_input: None,
        gas: None,
        age_years: None,
        emotion: None,
        distance_m: None,
        angle_deg: None,
        syrinx_ratio: None,
        mode: RunMode::Synthesize,
        glottis: GlottisKind::Lf,
        wav_format: WavFormat::Pcm16,
        out_path: String::from("glottis_demo.wav"),
        show_help: false,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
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
            "--optimize-steps" => {
                let raw = next_val("--optimize-steps")?;
                cli.optimize_steps = raw
                    .parse::<usize>()
                    .map_err(|err| format!("error: invalid --optimize-steps `{raw}`: {err}"))?;
            }
            "--gpu-fit" => cli.gpu_fit = true,
            "--load-profile" => cli.load_profile = Some(next_val("--load-profile")?),
            "--save-profile" => cli.save_profile = Some(next_val("--save-profile")?),
            "--profile" => cli.profile_name = next_val("--profile")?,
            "--graft" => cli.graft_spec = Some(next_val("--graft")?),
            "--gas" => {
                let raw = next_val("--gas")?;
                let parsed = GasMedium::from_name(&raw).ok_or_else(|| {
                    format!(
                        "error: unknown --gas `{raw}` (expected: air, helium, sf6, trimix, alpine)"
                    )
                })?;
                cli.gas = Some(parsed);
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
            "--convert" => cli.mode = RunMode::Convert(next_val("--convert")?),
            "--pipe-convert" => cli.mode = RunMode::PipeConvert,
            "--stream-morph" => cli.mode = RunMode::StreamMorph(next_val("--stream-morph")?),
            "--benchmark" => cli.mode = RunMode::Benchmark,
            "--intelligibility" => cli.mode = RunMode::Intelligibility,
            "--fdtd-2d" => cli.mode = RunMode::Fdtd2d,
            "--text" => cli.text_input = Some(next_val("--text")?),
            "--glottis" => {
                let raw = next_val("--glottis")?;
                cli.glottis = match raw.as_str() {
                    "lf" => GlottisKind::Lf,
                    "two-mass" => GlottisKind::TwoMass,
                    other => {
                        return Err(format!(
                            "error: unknown --glottis `{other}` (expected: lf, two-mass)"
                        ));
                    }
                };
            }
            "--wav-f32" => cli.wav_format = WavFormat::Float32,
            "--out" => cli.out_path = next_val("--out")?,
            other => return Err(format!("error: unknown argument `{other}`")),
        }
    }

    Ok(cli)
}

fn parse_named_preset(name: &str, allow_morph: bool) -> Result<SpeakerProfile, String> {
    let normalized = name.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "male" | "neutral-male" | "neutral_male" => Ok(SpeakerProfile::neutral_male()),
        "female" | "neutral-female" | "neutral_female" => Ok(SpeakerProfile::neutral_female()),
        "narrator" | "crisp-narrator" | "crisp_narrator" => Ok(SpeakerProfile::crisp_narrator()),
        "veteran" | "gravelly-veteran" | "gravelly_veteran" => {
            Ok(SpeakerProfile::gravelly_veteran())
        }
        "giant" | "giant-titan" | "giant_titan" | "titan" => Ok(SpeakerProfile::giant_titan()),
        "syrinx" | "syrinx-chorus" | "syrinx_chorus" => Ok(SpeakerProfile::syrinx_chorus()),
        "morph" if allow_morph => {
            Ok(SpeakerProfile::neutral_male().lerp(&SpeakerProfile::neutral_female(), 0.5))
        }
        other if allow_morph => Err(format!(
            "error: unknown profile `{other}` (expected: male, female, narrator, veteran, giant, syrinx, morph)"
        )),
        other => Err(format!(
            "error: unknown morph target `{other}` (expected: male, female, narrator, veteran, giant, syrinx)"
        )),
    }
}

fn parse_graft_spec(spec: &str) -> Result<SpeakerProfile, String> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() != 3 || parts.iter().any(|part| part.is_empty()) {
        return Err(format!(
            "error: --graft expects `<tract>,<glottis>,<habits>` (e.g. `female,veteran,narrator`), got `{spec}`"
        ));
    }
    let tract = parse_named_preset(parts[0], true)?;
    let glottis = parse_named_preset(parts[1], true)?;
    let habits = parse_named_preset(parts[2], true)?;
    Ok(SpeakerProfile::graft(&tract, &glottis, &habits))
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
        WavFormat::Float32 => write_wav_f32(path, sample_rate, samples),
    };
    result.map_err(|err| format!("error writing `{path}` ({}): {err}", format.label()))
}

fn resolve_cloned_profile(
    cli: &CliArgs,
    wav_path: &str,
) -> Result<(SpeakerProfile, Option<GlottalWavetableBank>), String> {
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
    if cli.gpu_fit {
        #[cfg(feature = "gpu")]
        {
            report.profile = run_gpu_fit(&report);
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err(String::from(
                "--gpu-fit requires building glottis-cli with `--features gpu`",
            ));
        }
    }
    let effort_count = report
        .effort_wavetables
        .iter()
        .filter(|wt| wt.is_some())
        .count();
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
        "  Tract eigenmodes: [{:.3}, {:.3}, {:.3}, {:.3}] | twang={:.2} | effort_wavetables={effort_count}/3",
        report.profile.anatomy.tract_eigenmodes[0],
        report.profile.anatomy.tract_eigenmodes[1],
        report.profile.anatomy.tract_eigenmodes[2],
        report.profile.anatomy.tract_eigenmodes[3],
        report.profile.anatomy.epilarynx_twang,
    );
    let bank = build_wavetable_bank(&report.effort_wavetables, report.glottal_wavetable.as_ref());
    Ok((report.profile, bank))
}

fn resolve_profile(
    cli: &CliArgs,
) -> Result<(SpeakerProfile, Option<GlottalWavetableBank>), String> {
    let (mut profile, bank) = if let Some(ref profile_path) = cli.load_profile {
        let loaded = SpeakerProfile::load_from_file(profile_path)
            .map_err(|err| format!("error loading profile `{profile_path}`: {err}"))?;
        println!("Loaded speaker profile `{}` from `{profile_path}`", loaded.name);
        (loaded, None)
    } else if let Some(ref wav_path) = cli.clone_path {
        resolve_cloned_profile(cli, wav_path)?
    } else if let Some(ref graft_spec) = cli.graft_spec {
        let grafted = parse_graft_spec(graft_spec)?;
        println!(
            "Grafted voice `{}` (tract={:.2} cm, F0={:.1} Hz, rate={:.2}x)",
            grafted.name,
            grafted.anatomy.tract_length_cm,
            grafted.habits.base_f0_hz,
            grafted.habits.speaking_rate,
        );
        (grafted, None)
    } else {
        if cli.gpu_fit {
            #[cfg(not(feature = "gpu"))]
            {
                return Err(String::from(
                    "--gpu-fit requires building glottis-cli with `--features gpu`",
                ));
            }
            #[cfg(feature = "gpu")]
            {
                eprintln!("note: --gpu-fit is only applied when used with --clone <voice.wav>");
            }
        }
        (parse_named_preset(&cli.profile_name, true)?, None)
    };

    if let Some(age) = cli.age_years {
        profile = profile.with_age(age);
    }
    if let Some(gas) = cli.gas {
        profile = profile.with_gas(gas);
    }
    if let Some(ratio) = cli.syrinx_ratio {
        profile.anatomy.syrinx_ratio = ratio;
    }

    Ok((profile, bank))
}

fn build_director_and_spatial(cli: &CliArgs) -> (Option<DirectorTrack>, SpatialConfig) {
    let spatial_cfg = SpatialConfig {
        head_angle_deg: cli.angle_deg.unwrap_or(0.0),
        mic_distance_m: cli.distance_m.unwrap_or(SpatialConfig::default().mic_distance_m),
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
    println!("=== glottis Intelligibility & Acoustic Conformance Benchmark ===");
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
        "{:<18} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Profile", "LTAS RMSE", "F3-F1", "Duty", "Crest", "CVR"
    );
    println!("{}", "-".repeat(72));
    for prof in &report.profiles {
        println!(
            "{:<18} {:>7.2} dB {:>+7.2} dB {:>8.1}% {:>7.2} dB {:>+7.2} dB",
            prof.name,
            prof.ltas_rmse_db,
            prof.f3_minus_f1_db,
            prof.active_duty_cycle * 100.0,
            prof.crest_factor_db,
            prof.consonant_vowel_ratio_db,
        );
    }
}

#[cfg(feature = "gpu")]
fn run_gpu_fit(report: &glottis_core::CloneReport) -> SpeakerProfile {
    let config = glottis_gpu::fitter::BatchFitConfig::default();
    let started = Instant::now();
    let fitted = glottis_gpu::fitter::fit_anatomy_batched(report, config);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "GPU batched evolutionary fit complete (pop={}, gens={}, {:.2} ms): tract={:.2} cm, pharynx={:.3}, nasal={:.2} cm",
        config.population_size,
        config.generations,
        elapsed_ms,
        fitted.anatomy.tract_length_cm,
        fitted.anatomy.pharynx_ratio,
        fitted.anatomy.nasal_length_cm,
    );
    fitted
}

fn run_stream_morph(
    initial: &SpeakerProfile,
    target_name: &str,
    config: SynthConfig,
    director_state: Option<DirectorState>,
    spatial_cfg: SpatialConfig,
) -> Result<(Vec<f32>, SpeakerProfile), String> {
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

    println!(
        "Stream-morphed `{}` -> `{}` across /a/ -> /e/ -> /i/ -> /o/ -> /u/ ({total_chunks} x {STREAM_CHUNK_SIZE}-sample chunks)",
        initial.name, target.name
    );
    Ok((samples, target))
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
        "=== glottis-cli benchmark (profile=`{}`, sample_rate={} Hz) ===",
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
    use glottis_core::articulator::{ArticulatorTarget, build_tract_areas};
    use glottis_core::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS};
    use glottis_gpu::backend::{GpuFdtd2dEngine, GpuWaveguideEngine};
    use glottis_gpu::{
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
            match engine.synthesize_steps(&excitations) {
                Ok(out) => {
                    let elapsed_s = t0.elapsed().as_secs_f64();
                    let steps_per_s = (fdtd_steps as f64) / elapsed_s.max(1e-9);
                    let mcell_steps_per_s =
                        (steps_per_s * f64::from(width * height)) / 1_000_000.0;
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
#[allow(clippy::too_many_lines)]
fn run_fdtd_2d(profile: &SpeakerProfile, config: SynthConfig) -> Result<Vec<f32>, String> {
    use glottis_core::articulator::build_tract_areas;
    use glottis_core::glottis::{GlottalControl, TwoMassGlottis};
    use glottis_core::rng::Rng;
    use glottis_core::tract::DEFAULT_TRACT_SEGMENTS;
    use glottis_gpu::backend::GpuFdtd2dEngine;
    use glottis_gpu::{GpuFdtd2dConfig, SagittalMaskOptions, build_anatomical_sagittal_mask};

    let width = 64_u32;
    let height = 32_u32;
    let audio_rate = config.sample_rate.max(8_000);
    let dx = 0.0045_f32;
    let gas = GasMedium::Custom {
        sound_speed_cm_s: profile.anatomy.gas_sound_speed_cm_s,
        density_g_cm3: profile.anatomy.gas_density_g_cm3,
    };
    let mut fdtd_cfg = GpuFdtd2dConfig {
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

    // Pick an integer oversampling ratio that guarantees CFL stability for any atmospheric gas.
    let oversample = ((1.0_f32 / fdtd_cfg.dt) / (audio_rate as f32))
        .ceil()
        .clamp(1.0, 32.0) as usize;
    let fdtd_rate = (audio_rate as usize) * oversample;
    let dt = 1.0_f32 / (fdtd_rate as f32);
    fdtd_cfg.dt = dt;

    let ah_target = Phoneme::Ah.target();
    let mut areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];
    build_tract_areas(&ah_target, &profile.anatomy, &mut areas);
    let mask_opts = SagittalMaskOptions {
        piriform_depth_cm: profile.anatomy.piriform_length_cm,
        giant_scale: (profile.anatomy.tract_length_cm / 17.5).clamp(0.75, 2.0),
        ..SagittalMaskOptions::default()
    };
    let mask = build_anatomical_sagittal_mask(&fdtd_cfg, &areas, mask_opts);

    let mut engine = GpuFdtd2dEngine::new_headless(fdtd_cfg, &mask)
        .map_err(|err| format!("error initializing GPU 2D FDTD engine: {err}"))?;

    let audio_samples = ((audio_rate as f32) * 0.6).round() as usize;
    let total_steps = audio_samples * oversample;
    let mut glottis = TwoMassGlottis::new();
    let mut rng = Rng::new(config.seed);

    let dual_syrinx = profile.anatomy.syrinx_ratio > 0.05;
    let mut syrinx_glottis = TwoMassGlottis::new();
    let mut syrinx_rng = Rng::new(config.seed ^ 0x5359_5249_4E58_0001);

    let mut excitations = Vec::with_capacity(total_steps);
    let mut syrinx_excitations = if dual_syrinx {
        Vec::with_capacity(total_steps)
    } else {
        Vec::new()
    };

    let control = GlottalControl {
        target_f0_hz: profile.habits.base_f0_hz,
        lung_pressure_pa: ah_target.lung_pressure_pa,
        voicing: ah_target.voicing,
        phrase_end_factor: 0.0,
        supraglottal_pressure_pa: 0.0,
    };
    let syrinx_control = GlottalControl {
        target_f0_hz: (profile.habits.base_f0_hz * profile.anatomy.syrinx_ratio)
            .clamp(45.0, 1200.0),
        ..control
    };
    for _ in 0..total_steps {
        let out = glottis.step(control, &profile.anatomy, &profile.habits, &mut rng, dt);
        excitations.push(out.excitation);
        if dual_syrinx {
            let s_out = syrinx_glottis.step(
                syrinx_control,
                &profile.anatomy,
                &profile.habits,
                &mut syrinx_rng,
                dt,
            );
            syrinx_excitations.push(s_out.excitation);
        }
    }

    let started = Instant::now();
    let chunk_steps = 1024_usize;
    let mut raw_mic = Vec::with_capacity(total_steps);
    if dual_syrinx {
        for (g_chunk, s_chunk) in excitations
            .chunks(chunk_steps)
            .zip(syrinx_excitations.chunks(chunk_steps))
        {
            let mic_chunk = engine
                .run_steps_dual_source(g_chunk, s_chunk)
                .map_err(|err| format!("GPU 2D FDTD dual-source step failed: {err}"))?;
            raw_mic.extend_from_slice(&mic_chunk);
        }
    } else {
        for exc_chunk in excitations.chunks(chunk_steps) {
            let mic_chunk = engine
                .run_steps(exc_chunk)
                .map_err(|err| format!("GPU 2D FDTD step failed: {err}"))?;
            raw_mic.extend_from_slice(&mic_chunk);
        }
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    // Decimate by `oversample` back to `audio_rate` and peak-normalize to 0.9.
    let mut samples = Vec::with_capacity(audio_samples);
    let inv_over = 1.0_f32 / (oversample as f32);
    for group in raw_mic.chunks_exact(oversample) {
        let avg = group.iter().copied().sum::<f32>() * inv_over;
        samples.push(if avg.is_finite() { avg } else { 0.0 });
    }

    let peak = samples
        .iter()
        .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if peak > 1e-6 {
        let gain = 0.9 / peak;
        for sample in &mut samples {
            *sample *= gain;
        }
    }

    println!(
        "GPU 2D FDTD /a/ synthesis complete ({width}x{height} anatomical grid, c={:.0} m/s, CFL={:.2}, oversample={}x, syrinx={:.2}, {total_steps} steps in {elapsed_ms:.2} ms)",
        fdtd_cfg.sound_speed,
        fdtd_cfg.cfl_number(),
        oversample,
        profile.anatomy.syrinx_ratio,
    );
    Ok(samples)
}

#[cfg(not(feature = "gpu"))]
fn run_fdtd_2d(_profile: &SpeakerProfile, _config: SynthConfig) -> Result<Vec<f32>, String> {
    Err(String::from(
        "--fdtd-2d requires building glottis-cli with `--features gpu`",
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
        converter.process_chunk(&in_samples[..sample_count], &mut out_samples[..sample_count]);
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
    if matches!(cli.mode, RunMode::Intelligibility) {
        run_intelligibility();
        return ExitCode::SUCCESS;
    }

    let (profile, wavetable_bank) = match resolve_profile(&cli) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(ref save_path) = cli.save_profile {
        if let Err(err) = profile.save_to_file(save_path) {
            eprintln!("error saving profile `{save_path}`: {err}");
            return ExitCode::FAILURE;
        }
        println!("Saved speaker profile `{}` -> {save_path}", profile.name);
    }

    let (director, spatial_cfg) = build_director_and_spatial(&cli);
    let config = SynthConfig {
        glottis: cli.glottis,
        ..SynthConfig::default()
    };
    let (samples, label) = match cli.mode {
        RunMode::Benchmark => {
            run_benchmark(&profile, config);
            return ExitCode::SUCCESS;
        }
        RunMode::Intelligibility => unreachable!("handled above"),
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
                convert_voice(&src_wav.samples, src_wav.sample_rate, &profile, config),
                profile.name.clone(),
            )
        }
        RunMode::StreamMorph(ref target_name) => {
            let dir_state = director.as_ref().map(|track| track.evaluate(0.0));
            match run_stream_morph(&profile, target_name, config, dir_state, spatial_cfg) {
                Ok((audio, target)) => (audio, format!("{} -> {}", profile.name, target.name)),
                Err(msg) => {
                    eprintln!("{msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        RunMode::Fdtd2d => match run_fdtd_2d(&profile, config) {
            Ok(audio) => (audio, format!("{} (2D FDTD /a/)", profile.name)),
            Err(msg) => {
                eprintln!("{msg}");
                return ExitCode::FAILURE;
            }
        },
        RunMode::Synthesize => {
            let utterance = cli
                .text_input
                .as_deref()
                .map_or_else(Utterance::demo_phrase, text_to_utterance);
            let synth = Synthesizer::new(profile.clone(), config);
            (
                synth.synthesize_directed(
                    &utterance,
                    director.as_ref(),
                    spatial_cfg,
                    wavetable_bank,
                ),
                profile.name.clone(),
            )
        }
    };

    if let Err(err) = write_output_wav(&cli.out_path, config.sample_rate, &samples, cli.wav_format)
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
    ExitCode::SUCCESS
}
