//! Original-performance prosody analysis for the CLI.

use glottis_core::{ANALYSIS_SR_HZ, analyze_wav_world_for_sr};

struct Prosody {
    duration_s: f32,
    active_speech_s: f32,
    leading_silence_s: f32,
    trailing_silence_s: f32,
    median_f0_hz: Option<f32>,
    f0_p10_hz: Option<f32>,
    f0_p90_hz: Option<f32>,
    f0_contour_10hz: Vec<Option<f32>>,
    energy_contour_10hz: Vec<f32>,
    pauses_s: Vec<[f32; 2]>,
    inferred_delivery: &'static str,
    inferred_effort: f32,
}

fn percentile(values: &mut [f32], p: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let position = p * (values.len() - 1) as f32;
    let lo = position.floor() as usize;
    let hi = position.ceil() as usize;
    Some(values[lo] + (values[hi] - values[lo]) * (position - lo as f32))
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum::<f64>()
        / samples.len() as f64;
    mean_sq.sqrt() as f32
}

impl Prosody {
    #[allow(clippy::too_many_lines)]
    fn analyze(samples: &[f32], sample_rate: u32) -> Result<Self, String> {
        if sample_rate < 100 || samples.is_empty() {
            return Err("error: prosody extraction requires nonempty audio at >= 100 Hz".into());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("error: WAV contains non-finite samples".into());
        }
        let sr = sample_rate as usize;
        let duration_s = samples.len() as f32 / sample_rate as f32;
        let windows = samples.len().saturating_mul(100).div_ceil(sr);
        let energies: Vec<f32> = (0..windows)
            .map(|i| rms(&samples[i * sr / 100..((i + 1) * sr / 100).min(samples.len())]))
            .collect();
        let peak = energies.iter().copied().fold(0.0_f32, f32::max);
        let threshold = (peak * 0.03).max(1e-5);
        let active: Vec<bool> = energies.iter().map(|&e| e > threshold).collect();
        let first = active.iter().position(|&a| a);
        let last = active.iter().rposition(|&a| a);
        let time = |i: usize| ((i * sr / 100).min(samples.len())) as f32 / sample_rate as f32;
        let leading_silence_s = first.map_or(duration_s, time);
        let trailing_silence_s = last.map_or(0.0, |i| duration_s - time(i + 1));
        let active_speech_s = active
            .iter()
            .enumerate()
            .filter(|(_, a)| **a)
            .map(|(i, _)| time(i + 1) - time(i))
            .fold(0.0, |sum, duration| sum + duration);
        let mut pauses_s = Vec::new();
        if let (Some(first), Some(last)) = (first, last) {
            let mut i = first;
            while i < last {
                if active[i] {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < last && !active[i] {
                    i += 1;
                }
                if i * sr / 100 - start * sr / 100 >= sr.saturating_mul(120).div_ceil(1000) {
                    pauses_s.push([time(start), time(i)]);
                }
            }
        }

        let frames = analyze_wav_world_for_sr(samples, sample_rate, 55.0, 500.0, ANALYSIS_SR_HZ);
        let pitches: Vec<f32> = frames
            .iter()
            .enumerate()
            .filter(|(i, f)| {
                active.get(i / 2).copied().unwrap_or(false)
                    && f.voiced
                    && f.f0_hz.is_finite()
                    && f.f0_hz > 0.0
            })
            .map(|(_, f)| f.f0_hz)
            .collect();
        let median_f0_hz = percentile(&mut pitches.clone(), 0.5);
        let f0_p10_hz = percentile(&mut pitches.clone(), 0.1);
        let f0_p90_hz = percentile(&mut pitches.clone(), 0.9);
        let mut active_energy: Vec<f32> = energies
            .iter()
            .zip(&active)
            .filter_map(|(&e, &a)| a.then_some(e))
            .collect();
        let median_energy = percentile(&mut active_energy, 0.5).unwrap_or(1e-6);
        let bins = windows.div_ceil(10);
        let mut f0_contour_10hz = Vec::with_capacity(bins);
        let mut energy_contour_10hz = Vec::with_capacity(bins);
        for bin in 0..bins {
            let start = bin * sr / 10;
            let end = ((bin + 1) * sr / 10).min(samples.len());
            let e = rms(&samples[start..end]);
            energy_contour_10hz.push((20.0 * (e.max(1e-6) / median_energy).log10()).max(-80.0));
            let mut local_pitch: Vec<f32> = frames
                .iter()
                .enumerate()
                .skip(bin * 20)
                .take(20)
                .filter(|(i, f)| {
                    active.get(i / 2).copied().unwrap_or(false)
                        && f.voiced
                        && f.f0_hz.is_finite()
                        && f.f0_hz > 0.0
                })
                .map(|(_, f)| f.f0_hz)
                .collect();
            let local = percentile(&mut local_pitch, 0.5);
            f0_contour_10hz.push(local.zip(median_f0_hz).map(|(f, m)| 12.0 * (f / m).log2()));
        }
        let level_db = 20.0 * median_energy.max(1e-6).log10();
        let active_frames = active.iter().filter(|&&a| a).count() * 2;
        let voiced_fraction = pitches.len() as f32 / active_frames.max(1) as f32;
        let inferred_delivery = if first.is_none() {
            "calm"
        } else if voiced_fraction < 0.25 && level_db < -22.0 {
            "whisper"
        } else if level_db >= -10.0 {
            "shouting"
        } else if level_db >= -17.0 {
            "urgent"
        } else if level_db < -30.0 {
            "calm"
        } else {
            "conversational"
        };
        let inferred_effort = if first.is_none() {
            0.0
        } else {
            ((level_db + 50.0) / 45.0).clamp(0.0, 1.0)
        };
        Ok(Self {
            duration_s,
            active_speech_s,
            leading_silence_s,
            trailing_silence_s,
            median_f0_hz,
            f0_p10_hz,
            f0_p90_hz,
            f0_contour_10hz,
            energy_contour_10hz,
            pauses_s,
            inferred_delivery,
            inferred_effort,
        })
    }

    fn json(&self) -> String {
        fn number(n: Option<f32>) -> String {
            n.map_or_else(|| "null".into(), |v| format!("{v:.4}"))
        }
        let pitch = self
            .f0_contour_10hz
            .iter()
            .map(|&v| number(v))
            .collect::<Vec<_>>()
            .join(", ");
        let energy = self
            .energy_contour_10hz
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect::<Vec<_>>()
            .join(", ");
        let pauses = self
            .pauses_s
            .iter()
            .map(|p| format!("[{:.4}, {:.4}]", p[0], p[1]))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{{\n  \"duration_s\": {:.4},\n  \"active_speech_s\": {:.4},\n  \"leading_silence_s\": {:.4},\n  \"trailing_silence_s\": {:.4},\n  \"median_f0_hz\": {},\n  \"f0_p10_hz\": {},\n  \"f0_p90_hz\": {},\n  \"f0_contour_10hz\": [{}],\n  \"energy_contour_10hz\": [{}],\n  \"pauses_s\": [{}],\n  \"inferred_delivery\": \"{}\",\n  \"inferred_effort\": {:.4}\n}}\n",
            self.duration_s,
            self.active_speech_s,
            self.leading_silence_s,
            self.trailing_silence_s,
            number(self.median_f0_hz),
            number(self.f0_p10_hz),
            number(self.f0_p90_hz),
            pitch,
            energy,
            pauses,
            self.inferred_delivery,
            self.inferred_effort
        )
    }
}

fn same_file(input: &str, output: &str) -> bool {
    let same_path = std::fs::canonicalize(input)
        .ok()
        .zip(std::fs::canonicalize(output).ok())
        .is_some_and(|(source, destination)| source == destination);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        same_path
            || std::fs::metadata(input)
                .ok()
                .zip(std::fs::metadata(output).ok())
                .is_some_and(|(source, destination)| {
                    source.dev() == destination.dev() && source.ino() == destination.ino()
                })
    }
    #[cfg(not(unix))]
    {
        same_path
    }
}

pub(super) fn run(input: &str, output: &str) -> Result<(), String> {
    if same_file(input, output) {
        return Err("error: prosody JSON output must not overwrite the input WAV".into());
    }
    let wav =
        glottis_core::wav::read_wav(input).map_err(|e| format!("error reading `{input}`: {e}"))?;
    let result = Prosody::analyze(&wav.samples, wav.sample_rate)?;
    std::fs::write(output, result.json()).map_err(|e| format!("error writing `{output}`: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_whisper_and_shout_report_pauses_and_schema() {
        let sr = 16_000;
        let mut noise = 1_u32;
        let make = |shout: bool, noise: &mut u32| -> Vec<f32> {
            (0..sr * 2)
                .map(|i| {
                    if !(sr / 5..sr * 4 / 5).contains(&i) && !(sr..sr * 8 / 5).contains(&i) {
                        return 0.0;
                    }
                    if shout {
                        0.8 * (2.0 * std::f32::consts::PI * 180.0 * i as f32 / sr as f32).sin()
                    } else {
                        *noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        ((*noise >> 8) as f32 / 16_777_216.0 - 0.5) * 0.03
                    }
                })
                .collect()
        };
        let whisper = Prosody::analyze(&make(false, &mut noise), sr).unwrap();
        let shout = Prosody::analyze(&make(true, &mut noise), sr).unwrap();
        assert_eq!(whisper.inferred_delivery, "whisper");
        assert_eq!(shout.inferred_delivery, "shouting");
        assert!(shout.inferred_effort > whisper.inferred_effort);
        for result in [&whisper, &shout] {
            assert!((result.duration_s - 2.0).abs() < 0.001);
            assert!((result.active_speech_s - 1.2).abs() < 0.011);
            assert!((result.leading_silence_s - 0.2).abs() < 0.011);
            assert!((result.trailing_silence_s - 0.4).abs() < 0.011);
            assert_eq!(result.pauses_s.len(), 1);
            assert!((result.pauses_s[0][0] - 0.8).abs() < 0.011);
            assert!((result.pauses_s[0][1] - 1.0).abs() < 0.011);
            assert_eq!(result.f0_contour_10hz.len(), 20);
            assert_eq!(result.energy_contour_10hz.len(), 20);
            let json = result.json();
            for key in [
                "duration_s",
                "active_speech_s",
                "leading_silence_s",
                "trailing_silence_s",
                "median_f0_hz",
                "f0_p10_hz",
                "f0_p90_hz",
                "f0_contour_10hz",
                "energy_contour_10hz",
                "pauses_s",
                "inferred_delivery",
                "inferred_effort",
            ] {
                assert!(json.contains(&format!("\"{key}\":")));
            }
        }
        assert!(whisper.median_f0_hz.is_none());
        assert!((shout.median_f0_hz.unwrap() - 180.0).abs() < 5.0);
    }

    #[test]
    fn silent_and_invalid_audio_are_handled() {
        let silence = Prosody::analyze(&[0.0; 1600], 16_000).unwrap();
        assert_eq!(silence.leading_silence_s, silence.duration_s);
        assert_eq!(silence.trailing_silence_s, 0.0);
        assert!(silence.median_f0_hz.is_none());
        assert_eq!(silence.inferred_effort, 0.0);
        assert_eq!(
            silence.json(),
            "{\n  \"duration_s\": 0.1000,\n  \"active_speech_s\": 0.0000,\n  \"leading_silence_s\": 0.1000,\n  \"trailing_silence_s\": 0.0000,\n  \"median_f0_hz\": null,\n  \"f0_p10_hz\": null,\n  \"f0_p90_hz\": null,\n  \"f0_contour_10hz\": [null],\n  \"energy_contour_10hz\": [0.0000],\n  \"pauses_s\": [],\n  \"inferred_delivery\": \"calm\",\n  \"inferred_effort\": 0.0000\n}\n"
        );
        assert!(Prosody::analyze(&[], 16_000).is_err());
        assert!(Prosody::analyze(&[f32::NAN], 16_000).is_err());
    }

    #[test]
    fn pause_threshold_and_partial_final_bin_at_44100_hz() {
        let sr = 44_100;
        let mut samples = vec![0.1; sr];
        samples[sr / 5..sr / 5 + sr * 11 / 100].fill(0.0);
        samples[sr / 2..sr / 2 + sr * 12 / 100].fill(0.0);
        samples.extend_from_slice(&[0.1; 441]);
        let result = Prosody::analyze(&samples, sr as u32).unwrap();
        assert_eq!(result.pauses_s.len(), 1);
        assert!((result.pauses_s[0][0] - 0.5).abs() < 0.001);
        assert!((result.pauses_s[0][1] - 0.62).abs() < 0.001);
        assert_eq!(result.f0_contour_10hz.len(), 11);
        assert_eq!(result.energy_contour_10hz.len(), 11);
    }
}
