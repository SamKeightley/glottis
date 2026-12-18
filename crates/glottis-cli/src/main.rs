//! Command-line runner for `glottis` physical vocal-tract synthesis, voice cloning,
//! and speech-to-speech voice conversion.

#![forbid(unsafe_code)]

use std::env;
use std::path::Path;
use std::process::ExitCode;

use glottis_core::wav::{read_wav, write_wav_i16};
use glottis_core::{
    SpeakerProfile, SynthConfig, Synthesizer, Utterance, clone_voice_from_samples, convert_voice,
    optimize_cloned_profile, text_to_utterance,
};

struct CliArgs {
    profile_name: String,
    clone_path: Option<String>,
    optimize_steps: usize,
    load_profile: Option<String>,
    save_profile: Option<String>,
    convert_path: Option<String>,
    text_input: Option<String>,
    out_path: String,
    show_help: bool,
}

fn print_usage() {
    eprintln!("glottis-cli — physical vocal-tract speech synthesizer, cloner & converter");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("  glottis-cli [VOICE SOURCE] [MODE] [--out <path.wav>]");
    eprintln!();
    eprintln!("VOICE SOURCE (pick one):");
    eprintln!("  --clone <voice.wav>         Analyze a reference WAV and clone its vocal anatomy & habits");
    eprintln!("  --optimize-steps <N>        Iterative synthesis-by-analysis refinement steps (default: 0)");
    eprintln!("  --load-profile <file>       Load a saved .glottis speaker profile");
    eprintln!("  --profile <name>            Built-in preset: male, female, narrator, morph (default: male)");
    eprintln!("  --save-profile <file>       Save the resolved/cloned speaker profile to disk");
    eprintln!();
    eprintln!("MODE:");
    eprintln!("  --text <sentence>           Synthesize English text (supports [stress], [whisper], [breath], [pause:200ms])");
    eprintln!("  --convert <source.wav>      Speech-to-speech: preserve source acting/prosody with target anatomy");
    eprintln!("  --out <path.wav>            Output 16-bit PCM WAV path (default: glottis_demo.wav)");
    eprintln!("  --help                      Show this help message");
}

fn parse_args() -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        profile_name: String::from("male"),
        clone_path: None,
        optimize_steps: 0,
        load_profile: None,
        save_profile: None,
        convert_path: None,
        text_input: None,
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
            "--load-profile" => cli.load_profile = Some(next_val("--load-profile")?),
            "--save-profile" => cli.save_profile = Some(next_val("--save-profile")?),
            "--profile" => cli.profile_name = next_val("--profile")?,
            "--convert" => cli.convert_path = Some(next_val("--convert")?),
            "--text" => cli.text_input = Some(next_val("--text")?),
            "--out" => cli.out_path = next_val("--out")?,
            other => return Err(format!("error: unknown argument `{other}`")),
        }
    }

    Ok(cli)
}

fn resolve_profile(cli: &CliArgs) -> Result<SpeakerProfile, String> {
    if let Some(ref profile_path) = cli.load_profile {
        let profile = SpeakerProfile::load_from_file(profile_path)
            .map_err(|err| format!("error loading profile `{profile_path}`: {err}"))?;
        println!("Loaded speaker profile `{}` from `{profile_path}`", profile.name);
        return Ok(profile);
    }

    if let Some(ref wav_path) = cli.clone_path {
        let wav = read_wav(wav_path)
            .map_err(|err| format!("error reading reference voice `{wav_path}`: {err}"))?;
        let label = Path::new(wav_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cloned-voice");
        let mut report =
            clone_voice_from_samples(&wav.samples, wav.sample_rate, format!("clone:{label}"));
        if cli.optimize_steps > 0 {
            report = optimize_cloned_profile(
                report,
                &wav.samples,
                wav.sample_rate,
                cli.optimize_steps,
            );
        }
        println!(
            "Analyzed `{wav_path}` ({} voiced frames @ {} Hz, opt_steps={}):",
            report.voiced_frames, wav.sample_rate, cli.optimize_steps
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
            "  Fitted anatomy: tract={:.2} cm, pharynx={:.2}, harmonicity={:.2}, rate={:.2}x, crispness={:.1} Hz",
            report.profile.anatomy.tract_length_cm,
            report.profile.anatomy.pharynx_ratio,
            report.harmonicity,
            report.speaking_rate,
            report.profile.habits.articulator_stiffness_hz,
        );
        return Ok(report.profile);
    }

    match cli.profile_name.as_str() {
        "male" => Ok(SpeakerProfile::neutral_male()),
        "female" => Ok(SpeakerProfile::neutral_female()),
        "narrator" => Ok(SpeakerProfile::crisp_narrator()),
        "morph" => Ok(SpeakerProfile::neutral_male().lerp(&SpeakerProfile::neutral_female(), 0.5)),
        other => Err(format!(
            "error: unknown profile `{other}` (expected: male, female, narrator, morph)"
        )),
    }
}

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

    let profile = match resolve_profile(&cli) {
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

    let config = SynthConfig::default();
    let samples = if let Some(ref src_path) = cli.convert_path {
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
        convert_voice(&src_wav.samples, src_wav.sample_rate, &profile, config)
    } else {
        let utterance = cli
            .text_input
            .as_deref()
            .map_or_else(Utterance::demo_phrase, text_to_utterance);
        let synth = Synthesizer::new(profile.clone(), config);
        synth.synthesize(&utterance)
    };

    if let Err(err) = write_wav_i16(&cli.out_path, config.sample_rate, &samples) {
        eprintln!("error writing `{}`: {err}", cli.out_path);
        return ExitCode::FAILURE;
    }

    let dur_s = (samples.len() as f32) / (config.sample_rate as f32);
    println!(
        "Synthesized {} samples ({dur_s:.2}s @ {} Hz) for `{}` -> {}",
        samples.len(),
        config.sample_rate,
        profile.name,
        cli.out_path,
    );
    ExitCode::SUCCESS
}
