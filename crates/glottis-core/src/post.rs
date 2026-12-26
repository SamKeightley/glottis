//! Voiced-only post-processing for neural speech renders.
//!
//! The pitch-synchronous splitter keeps non-periodic detail in a separate residual so physical
//! voice shaping does not resynthesize neural consonants.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

use crate::{BiometricState, LungModel};

/// Required output sample rate for post-processed audio.
pub const POST_SAMPLE_RATE_HZ: u32 = 48_000;
const MIN_POST_INPUT_SR_HZ: u32 = 1_000;
const MAX_POST_INPUT_SR_HZ: u32 = 768_000;
/// Maximum output length (1 hour at 48 kHz), preventing unbounded allocations on hostile inputs.
const MAX_POST_OUTPUT_SAMPLES: usize = POST_SAMPLE_RATE_HZ as usize * 3_600;
const FRAME_HOP_MS: usize = 5;
const FRAME_HOP: usize = POST_SAMPLE_RATE_HZ as usize * FRAME_HOP_MS / 1_000;
const ANALYSIS_WINDOW: usize = POST_SAMPLE_RATE_HZ as usize * 30 / 1_000;
const MIN_F0_HZ: f32 = 65.0;
const MAX_F0_HZ: f32 = 700.0;

/// Respirator cavity and diaphragm presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Respirator {
    /// No cavity or diaphragm coloration.
    #[default]
    None,
    /// GP-5 style compact dead-air chamber.
    Gp5,
    /// SEVA style larger, lower-resonance chamber.
    Seva,
}

impl Respirator {
    /// Parses a case-insensitive respirator preset name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "gp5" => Some(Self::Gp5),
            "seva" => Some(Self::Seva),
            _ => None,
        }
    }
}

/// Controls the voiced-only post-processing stage.
#[derive(Debug, Clone, Copy)]
pub struct PostConfig {
    /// Amount of vocal constriction in `[0, 1]`.
    pub constriction: f32,
    /// Physiological state applied to the voiced component.
    pub biometrics: BiometricState,
    /// Speaker's expected habitual fundamental frequency, used to guide pitch analysis.
    pub pitch_anchor_hz: Option<f32>,
    /// Respirator cavity preset.
    pub respirator: Respirator,
    /// Integrated loudness target in LUFS.
    pub target_lufs: f32,
}

impl Default for PostConfig {
    fn default() -> Self {
        Self {
            constriction: 0.0,
            biometrics: BiometricState::healthy(),
            pitch_anchor_hz: None,
            respirator: Respirator::None,
            target_lufs: -23.0,
        }
    }
}

/// Pitch/aperiodicity analysis for a 5 ms frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoicingFrame {
    /// Estimated fundamental frequency, or zero when no periodic source was detected.
    pub f0_hz: f32,
    /// Aperiodicity in `[0, 1]`; lower values are more periodic.
    pub aperiodicity: f32,
    /// Smoothed periodicity confidence in `[0, 1]`.
    pub confidence: f32,
}

/// Output from pitch-synchronous separation, before cavity processing/mastering.
#[derive(Debug, Clone, PartialEq)]
pub struct HnmSplit {
    /// Pitch-synchronous harmonic component.
    pub voiced: Vec<f32>,
    /// Original audio minus the voiced component.
    pub residual: Vec<f32>,
    /// Per-5-ms pitch and aperiodicity analysis.
    pub frames: Vec<VoicingFrame>,
}

/// Splits audio into a periodic harmonic estimate and its exact difference residual.
///
/// The returned residual is constructed by subtraction, so recombining the two channels
/// reproduces every input sample up to floating-point rounding.
#[must_use]
pub fn hnm_split(input: &[f32], sample_rate: u32, pitch_anchor_hz: Option<f32>) -> HnmSplit {
    let audio = resample(input, sample_rate, POST_SAMPLE_RATE_HZ);
    let frames = analyze_voicing(&audio, pitch_anchor_hz);
    let mut voiced = vec![0.0; audio.len()];
    let max_lag = POST_SAMPLE_RATE_HZ as f32 / MIN_F0_HZ;

    for (index, out) in voiced.iter_mut().enumerate() {
        let frame_pos = index as f32 / FRAME_HOP as f32;
        let left = (frame_pos.floor() as usize).min(frames.len().saturating_sub(1));
        let right = (left + 1).min(frames.len().saturating_sub(1));
        let blend = (frame_pos - left as f32).clamp(0.0, 1.0);
        let f0 = lerp(frames[left].f0_hz, frames[right].f0_hz, blend);
        let confidence = lerp(frames[left].confidence, frames[right].confidence, blend);
        if f0 <= 0.0 || confidence <= 0.0 {
            continue;
        }
        let period = POST_SAMPLE_RATE_HZ as f32 / f0;
        if period > max_lag {
            continue;
        }
        let mut cycle_sum = 0.0;
        let mut cycle_count = 0.0;
        for cycle in -2..=2 {
            let source = index as f32 + cycle as f32 * period;
            if source >= 0.0 && source < audio.len() as f32 {
                cycle_sum += interpolate(&audio, source);
                cycle_count += 1.0;
            }
        }
        if cycle_count > 0.0 {
            *out = cycle_sum / cycle_count * confidence;
        }
    }

    let residual = audio
        .iter()
        .zip(&voiced)
        .map(|(sample, harmonic)| sample - harmonic)
        .collect();
    HnmSplit {
        voiced,
        residual,
        frames,
    }
}

/// Applies voiced-only physical shaping, cavity acoustics, and loudness/peak mastering.
///
/// The input is resampled to 48 kHz and the returned mono samples are finite and peak-limited.
#[must_use]
pub fn process(input: &[f32], sample_rate: u32, config: &PostConfig) -> Vec<f32> {
    if input.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let split = hnm_split(input, sample_rate, config.pitch_anchor_hz);
    let constriction = finite_clamp(config.constriction, 0.0, 1.0, 0.0);
    let biometric = sanitize_biometrics(config.biometrics);
    let tilt = (0.15
        + 0.65 * constriction
        + 0.20 * biometric.jaw_clench
        + 0.12 * biometric.sinus_congestion
        + 0.10 * (0.8 - biometric.hydration).max(0.0))
    .clamp(0.0, 0.88);
    let twang = (0.08 * constriction + 0.10 * biometric.adrenaline).clamp(0.0, 0.16);
    let gravel = (0.012 * constriction + 0.022 * (1.0 - biometric.hydration)).clamp(0.0, 0.04);
    let mut lowpass_state = 0.0;
    let mut phase = 0.0;
    let mut recombined = Vec::with_capacity(split.residual.len());
    for (index, (voice, residual)) in split.voiced.iter().zip(&split.residual).enumerate() {
        let frame = &split.frames[(index / FRAME_HOP).min(split.frames.len() - 1)];
        lowpass_state += 0.075 * (*voice - lowpass_state);
        phase = (phase + TAU * frame.f0_hz.max(0.0) / POST_SAMPLE_RATE_HZ as f32) % TAU;
        let shaped = *voice * (1.0 - tilt) + lowpass_state * tilt;
        let bright = shaped + twang * (shaped - lowpass_state);
        let subharmonic = gravel * shaped.abs() * (phase * 0.5).sin();
        recombined.push(bright + subharmonic + residual);
    }

    if config.respirator == Respirator::None {
        master(&recombined, config.target_lufs)
    } else {
        let cavity_audio = apply_respirator(&recombined, config.respirator, biometric);
        master(&cavity_audio, config.target_lufs)
    }
}

/// Parses common biometric presets or a flat JSON object of numeric `BiometricState` fields.
///
/// # Errors
/// Returns an error for an unknown preset, malformed JSON, unknown field, or non-numeric value.
pub fn parse_biometrics(value: &str) -> Result<BiometricState, String> {
    let preset = match value.trim().to_ascii_lowercase().as_str() {
        "healthy" | "none" => Some(BiometricState::healthy()),
        "head_cold" | "head-cold" => Some(BiometricState::head_cold()),
        "clenched_grit" | "clenched-grit" => Some(BiometricState::clenched_grit()),
        "parched" => Some(BiometricState::parched()),
        "panicked" => Some(BiometricState::panicked()),
        "freezing" => Some(BiometricState::freezing()),
        _ => None,
    };
    if let Some(state) = preset {
        return Ok(state);
    }
    let body = value
        .trim()
        .strip_prefix('{')
        .and_then(|v| v.strip_suffix('}'))
        .ok_or_else(|| String::from("expected a biometric preset or flat JSON object"))?;
    let mut state = BiometricState::healthy();
    for pair in body.split(',').filter(|part| !part.trim().is_empty()) {
        let (key, raw) = pair
            .split_once(':')
            .ok_or_else(|| format!("invalid biometric JSON field `{pair}`"))?;
        let key = key.trim().trim_matches('"');
        let value = raw
            .trim()
            .trim_matches('"')
            .parse::<f32>()
            .map_err(|_| format!("invalid numeric biometric value `{raw}`"))?;
        if !value.is_finite() {
            return Err(format!("biometric value for `{key}` must be finite"));
        }
        match key {
            "sinus_congestion" => state.sinus_congestion = finite_clamp(value, 0.0, 1.0, 0.0),
            "jaw_clench" => state.jaw_clench = finite_clamp(value, 0.0, 1.0, 0.0),
            "hydration" => state.hydration = finite_clamp(value, 0.0, 1.0, 0.8),
            "heart_rate_bpm" => state.heart_rate_bpm = finite_clamp(value, 50.0, 190.0, 72.0),
            "adrenaline" => state.adrenaline = finite_clamp(value, 0.0, 1.0, 0.0),
            "shiver" => state.shiver = finite_clamp(value, 0.0, 1.0, 0.0),
            _ => return Err(format!("unknown biometric field `{key}`")),
        }
    }
    Ok(state)
}

fn analyze_voicing(audio: &[f32], pitch_anchor_hz: Option<f32>) -> Vec<VoicingFrame> {
    if audio.is_empty() {
        return vec![VoicingFrame {
            f0_hz: 0.0,
            aperiodicity: 1.0,
            confidence: 0.0,
        }];
    }
    let frame_count = audio.len().div_ceil(FRAME_HOP);
    let window_radius = ANALYSIS_WINDOW / 2;
    let anchor = pitch_anchor_hz
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(140.0);
    let min_f0 = (anchor / 3.2).clamp(MIN_F0_HZ, 220.0);
    let max_f0 = (anchor * 3.2).clamp(180.0, MAX_F0_HZ);
    let min_lag = (POST_SAMPLE_RATE_HZ as f32 / max_f0).round() as usize;
    let max_lag = (POST_SAMPLE_RATE_HZ as f32 / min_f0).round() as usize;
    let mut frames = Vec::with_capacity(frame_count);

    for frame_index in 0..frame_count {
        let center = frame_index * FRAME_HOP;
        let start = center.saturating_sub(window_radius);
        let end = (center + window_radius).min(audio.len());
        let window = &audio[start..end];
        let energy = window.iter().map(|sample| sample * sample).sum::<f32>();
        if window.len() < max_lag + 8 || energy / (window.len() as f32) < 1e-7 {
            frames.push(VoicingFrame {
                f0_hz: 0.0,
                aperiodicity: 1.0,
                confidence: 0.0,
            });
            continue;
        }

        let mut best_lag = 0;
        let mut best_correlation = 0.0_f32;
        for lag in min_lag..=max_lag.min(window.len() / 2) {
            let mut cross = 0.0;
            let mut left_energy = 0.0;
            let mut right_energy = 0.0;
            for offset in 0..window.len() - lag {
                let left = window[offset];
                let right = window[offset + lag];
                cross += left * right;
                left_energy += left * left;
                right_energy += right * right;
            }
            let denominator = (left_energy * right_energy).sqrt();
            let correlation = if denominator > 1e-12 {
                cross / denominator
            } else {
                0.0
            };
            if correlation > best_correlation {
                best_correlation = correlation;
                best_lag = lag;
            }
        }
        let confidence = ((best_correlation - 0.42) / 0.36).clamp(0.0, 1.0);
        let f0_hz = if best_lag > 0 && confidence > 0.0 {
            POST_SAMPLE_RATE_HZ as f32 / best_lag as f32
        } else {
            0.0
        };
        frames.push(VoicingFrame {
            f0_hz,
            aperiodicity: (1.0 - best_correlation).clamp(0.0, 1.0),
            confidence,
        });
    }

    // Close the 5 ms confidence gaps at voiced onsets and offsets with a 10 ms cosine ramp.
    let ramp_frames = (10 / FRAME_HOP_MS).max(1);
    let original = frames.clone();
    for (index, orig) in original.iter().enumerate() {
        if orig.confidence == 0.0 {
            continue;
        }
        for distance in 1..=ramp_frames {
            let weight =
                f32::midpoint(1.0, (PI * distance as f32 / (ramp_frames + 1) as f32).cos());
            let candidate = orig.confidence * weight * 0.5;
            for neighbor in [index.checked_sub(distance), index.checked_add(distance)] {
                if let Some(neighbor) = neighbor.filter(|value| *value < frames.len())
                    && frames[neighbor].confidence < candidate
                {
                    frames[neighbor].confidence = candidate;
                    if frames[neighbor].f0_hz == 0.0 {
                        frames[neighbor].f0_hz = orig.f0_hz;
                        frames[neighbor].aperiodicity = orig.aperiodicity;
                    }
                }
            }
        }
    }
    frames
}

fn apply_respirator(input: &[f32], preset: Respirator, biometric: BiometricState) -> Vec<f32> {
    if preset == Respirator::None {
        return input.to_vec();
    }
    let (lowpass, chamber_hz, chamber_q, diaphragm_hz, diaphragm_q) = match preset {
        Respirator::None => unreachable!(),
        Respirator::Gp5 => (0.28, 720.0, 0.75, 2_450.0, 1.2),
        Respirator::Seva => (0.16, 410.0, 0.92, 1_650.0, 1.45),
    };
    let mut chamber = Biquad::bandpass(chamber_hz, chamber_q);
    let mut diaphragm = Biquad::bandpass(diaphragm_hz, diaphragm_q);
    let mut low_state = 0.0;
    let mut lungs = LungModel::new();
    lungs.set_exertion(
        (0.18 + biometric.adrenaline * 0.45 + biometric.shiver * 0.25).clamp(0.0, 0.8),
    );
    let mut output = Vec::with_capacity(input.len());
    for sample in input {
        let lung = lungs.step(100.0, 18.0, 0.0, false, 1.0 / POST_SAMPLE_RATE_HZ as f32);
        let flutter = 1.0 + 0.012 * (1.0 - lung.volume_fraction) + lung.breathiness_boost * 0.04;
        low_state += lowpass * (*sample * flutter - low_state);
        output.push(
            (low_state + chamber.process(*sample) * 0.20 + diaphragm.process(*sample) * 0.07)
                .clamp(-8.0, 8.0),
        );
    }
    output
}

fn master(input: &[f32], target_lufs: f32) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let target = finite_clamp(target_lufs, -70.0, 0.0, -23.0);
    let mut hp_x = 0.0;
    let mut hp_y = 0.0;
    let hp_alpha = 1.0 / (1.0 + TAU * 60.0 / POST_SAMPLE_RATE_HZ as f32);
    let mut shelf_low = 0.0;
    let mut weighted_energy = 0.0;
    for sample in input {
        let highpass = hp_alpha * (hp_y + *sample - hp_x);
        hp_x = *sample;
        hp_y = highpass;
        shelf_low += 0.12 * (highpass - shelf_low);
        let weighted = highpass + 0.35 * (highpass - shelf_low);
        weighted_energy += weighted * weighted;
    }
    let loudness = 10.0 * (weighted_energy / input.len() as f32).max(1e-12).log10() - 0.691;
    let requested_gain = 10.0_f32.powf((target - loudness) / 20.0).clamp(0.0, 1000.0);
    let peak = true_peak(input);
    let ceiling = 10.0_f32.powf(-1.0 / 20.0);
    let gain = requested_gain.min(if peak > 0.0 {
        ceiling / peak
    } else {
        requested_gain
    });
    input
        .iter()
        .map(|sample| (sample * gain).clamp(-ceiling, ceiling))
        .collect()
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    fn bandpass(frequency: f32, q: f32) -> Self {
        let omega = TAU * frequency / POST_SAMPLE_RATE_HZ as f32;
        let alpha = omega.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * omega.cos() / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        let output = (self.b0 * input + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2)
            .clamp(-8.0, 8.0);
        self.x2 = self.x1;
        self.x1 = input;
        self.y2 = self.y1;
        self.y1 = output;
        output
    }
}

fn true_peak(input: &[f32]) -> f32 {
    crate::loudness::mono_true_peak(input) as f32
}

fn sanitize_biometrics(mut state: BiometricState) -> BiometricState {
    state.sinus_congestion = finite_clamp(state.sinus_congestion, 0.0, 1.0, 0.0);
    state.jaw_clench = finite_clamp(state.jaw_clench, 0.0, 1.0, 0.0);
    state.hydration = finite_clamp(state.hydration, 0.0, 1.0, 0.8);
    state.heart_rate_bpm = finite_clamp(state.heart_rate_bpm, 50.0, 190.0, 72.0);
    state.adrenaline = finite_clamp(state.adrenaline, 0.0, 1.0, 0.0);
    state.shiver = finite_clamp(state.shiver, 0.0, 1.0, 0.0);
    state
}

fn finite_clamp(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn resample(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty()
        || !(MIN_POST_INPUT_SR_HZ..=MAX_POST_INPUT_SR_HZ).contains(&from_rate)
        || to_rate == 0
    {
        return Vec::new();
    }
    if from_rate == to_rate {
        let len = input.len().min(MAX_POST_OUTPUT_SAMPLES);
        return input[..len]
            .iter()
            .map(|value| finite_clamp(*value, -1.0, 1.0, 0.0))
            .collect();
    }
    let Some(scaled) = (input.len() as u64).checked_mul(u64::from(to_rate)) else {
        return Vec::new();
    };
    let Ok(raw_len) = usize::try_from(scaled / u64::from(from_rate)) else {
        return Vec::new();
    };
    let output_len = raw_len.min(MAX_POST_OUTPUT_SAMPLES);
    (0..output_len)
        .map(|index| {
            let position = index as f64 * f64::from(from_rate) / f64::from(to_rate);
            let left = (position.floor() as usize).min(input.len() - 1);
            let right = (left + 1).min(input.len() - 1);
            let amount = (position - left as f64) as f32;
            let a = finite_clamp(input[left], -1.0, 1.0, 0.0);
            let b = finite_clamp(input[right], -1.0, 1.0, 0.0);
            lerp(a, b, amount)
        })
        .collect()
}

fn interpolate(input: &[f32], position: f32) -> f32 {
    let left = (position.floor() as usize).min(input.len() - 1);
    let right = (left + 1).min(input.len() - 1);
    lerp(input[left], input[right], position - left as f32)
}

const fn lerp(start: f32, end: f32, amount: f32) -> f32 {
    start + (end - start) * amount
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hnm_residual_preserves_unvoiced_segment_and_voiced_changes_with_constriction() {
        let mut signal = Vec::new();
        for index in 0..POST_SAMPLE_RATE_HZ as usize {
            let t = index as f32 / POST_SAMPLE_RATE_HZ as f32;
            let voiced = (TAU * 120.0 * t).sin() * 0.45 + (TAU * 240.0 * t).sin() * 0.12;
            let fricative = if (0.45..0.65).contains(&t) {
                let mut noise = index as u32 + 0x9e37_79b9;
                noise ^= noise >> 16;
                noise = noise.wrapping_mul(0x7feb_352d);
                noise ^= noise >> 15;
                noise = noise.wrapping_mul(0x846c_a68b);
                noise ^= noise >> 16;
                (noise as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.18
            } else {
                0.0
            };
            signal.push(if (0.1..0.45).contains(&t) || (0.65..0.9).contains(&t) {
                voiced + fricative
            } else {
                fricative
            });
        }
        let split = hnm_split(&signal, POST_SAMPLE_RATE_HZ, Some(120.0));
        let (error, energy) = signal[23_000..30_000]
            .iter()
            .zip(&split.residual[23_000..30_000])
            .fold((0.0, 0.0), |(error, energy), (source, residual)| {
                (error + (source - residual).powi(2), energy + source.powi(2))
            });
        let snr = 10.0 * (energy / error.max(1e-20)).log10();
        assert!(snr > 40.0, "unvoiced residual SNR was {snr:.1} dB");

        let config = PostConfig {
            constriction: 0.0,
            ..PostConfig::default()
        };
        let open = process(&signal, POST_SAMPLE_RATE_HZ, &config);
        let constricted = process(
            &signal,
            POST_SAMPLE_RATE_HZ,
            &PostConfig {
                constriction: 1.0,
                ..config
            },
        );
        let diff = open[6_000..40_000]
            .iter()
            .zip(&constricted[6_000..40_000])
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>();
        assert!(diff > 0.01);
    }

    #[test]
    fn respirator_presets_are_finite_and_spectrally_distinct() {
        let signal = (0..POST_SAMPLE_RATE_HZ as usize / 2)
            .map(|index| (TAU * 440.0 * index as f32 / POST_SAMPLE_RATE_HZ as f32).sin() * 0.4)
            .collect::<Vec<_>>();
        let gp5 = process(
            &signal,
            POST_SAMPLE_RATE_HZ,
            &PostConfig {
                respirator: Respirator::Gp5,
                ..PostConfig::default()
            },
        );
        let seva = process(
            &signal,
            POST_SAMPLE_RATE_HZ,
            &PostConfig {
                respirator: Respirator::Seva,
                ..PostConfig::default()
            },
        );
        assert!(gp5.iter().chain(&seva).all(|sample| sample.is_finite()));
        assert!(
            gp5.iter()
                .all(|sample| sample.abs() <= 10.0_f32.powf(-1.0 / 20.0))
        );
        assert!(
            gp5.iter()
                .zip(&seva)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                > 1.0
        );
    }

    #[test]
    fn biometric_json_is_clamped_and_unknown_fields_are_rejected() {
        let parsed = parse_biometrics(r#"{"jaw_clench": 1.2, "hydration": 0.3}"#).unwrap();
        assert_eq!(parsed.jaw_clench, 1.0);
        assert_eq!(parsed.hydration, 0.3);
        assert!(parse_biometrics(r#"{"other": 1}"#).is_err());
    }

    #[test]
    fn out_of_range_sample_rates_fail_closed_without_oom() {
        assert_eq!(process(&[0.5; 64], 1, &PostConfig::default()).len(), 0);
        assert_eq!(process(&[0.5; 64], 999, &PostConfig::default()).len(), 0);
        assert_eq!(
            process(&[0.5; 64], 1_000_000, &PostConfig::default()).len(),
            0
        );
    }
}
