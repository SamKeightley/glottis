//! ITU-R BS.1770 K-weighted programme loudness normalization.

const TARGET_LUFS: f64 = -23.0;
const ABSOLUTE_GATE_LUFS: f64 = -70.0;
const RELATIVE_GATE_LU: f64 = -10.0;
const TRUE_PEAK_CEILING: f64 = 0.891_250_938_133_745_6;

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self {
            b0: b[0] / a[0],
            b1: b[1] / a[0],
            b2: b[2] / a[0],
            a1: a[1] / a[0],
            a2: a[2] / a[0],
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

fn high_pass(sample_rate: f64) -> Biquad {
    let omega = std::f64::consts::TAU * 38.135_470_876_024_44 / sample_rate;
    let cosine = omega.cos();
    let alpha = omega.sin() / (2.0 * 0.500_327_037_323_877_3);
    Biquad::new(
        [
            f64::midpoint(1.0, cosine),
            -(1.0 + cosine),
            f64::midpoint(1.0, cosine),
        ],
        [1.0 + alpha, -2.0 * cosine, 1.0 - alpha],
    )
}

fn high_shelf(sample_rate: f64) -> Biquad {
    let gain = 10.0_f64.powf(3.999_843_853_973_347 / 40.0);
    let omega = std::f64::consts::TAU * 1_681.974_450_955_533 / sample_rate;
    let cosine = omega.cos();
    let alpha = omega.sin() / (2.0 * 0.707_175_236_955_419_6);
    let root = gain.sqrt();
    Biquad::new(
        [
            gain * ((gain + 1.0) + (gain - 1.0) * cosine + 2.0 * root * alpha),
            -2.0 * gain * ((gain - 1.0) + (gain + 1.0) * cosine),
            gain * ((gain + 1.0) + (gain - 1.0) * cosine - 2.0 * root * alpha),
        ],
        [
            (gain + 1.0) - (gain - 1.0) * cosine + 2.0 * root * alpha,
            2.0 * ((gain - 1.0) - (gain + 1.0) * cosine),
            (gain + 1.0) - (gain - 1.0) * cosine - 2.0 * root * alpha,
        ],
    )
}

fn k_weight(channel: &[f32], sample_rate: f64) -> Vec<f64> {
    let mut shelf = high_shelf(sample_rate);
    let mut high_pass = high_pass(sample_rate);
    channel
        .iter()
        .map(|&sample| {
            let finite = if sample.is_finite() {
                f64::from(sample)
            } else {
                0.0
            };
            high_pass.process(shelf.process(finite))
        })
        .collect()
}

fn gated_loudness(channels: &[&[f32]], sample_rate: f64) -> Option<f64> {
    let weighted: Vec<Vec<f64>> = channels
        .iter()
        .map(|channel| k_weight(channel, sample_rate))
        .collect();
    let sample_count = weighted.first()?.len();
    if sample_count == 0 {
        return None;
    }
    let block_len = ((sample_rate * 0.4).round() as usize)
        .max(1)
        .min(sample_count);
    let hop = ((sample_rate * 0.1).round() as usize).max(1);
    let mut energies = Vec::new();
    let mut start = 0;
    while start + block_len <= sample_count {
        let energy = weighted
            .iter()
            .map(|channel| {
                channel[start..start + block_len]
                    .iter()
                    .map(|sample| sample * sample)
                    .sum::<f64>()
                    / (block_len as f64)
            })
            .sum::<f64>();
        energies.push(energy);
        start += hop;
    }
    if energies.is_empty() {
        energies.push(
            weighted
                .iter()
                .map(|channel| channel.iter().map(|sample| sample * sample).sum::<f64>())
                .sum::<f64>()
                / (sample_count as f64),
        );
    }
    let absolute_energy = 10.0_f64.powf((ABSOLUTE_GATE_LUFS + 0.691) / 10.0);
    let absolute_gated: Vec<f64> = energies
        .iter()
        .copied()
        .filter(|energy| *energy >= absolute_energy)
        .collect();
    if absolute_gated.is_empty() {
        return None;
    }
    let preliminary = absolute_gated.iter().sum::<f64>() / (absolute_gated.len() as f64);
    let relative_energy = preliminary * 10.0_f64.powf(RELATIVE_GATE_LU / 10.0);
    let gated: Vec<f64> = absolute_gated
        .into_iter()
        .filter(|energy| *energy >= relative_energy)
        .collect();
    let integrated_energy = gated.iter().sum::<f64>() / (gated.len() as f64);
    Some(-0.691 + 10.0 * integrated_energy.log10())
}

fn interpolate4(samples: &[f32], index: usize, fraction: f64) -> f64 {
    let at = |offset: isize| -> f64 {
        let max_idx = samples.len().saturating_sub(1).cast_signed();
        let pos = index
            .cast_signed()
            .saturating_add(offset)
            .clamp(0, max_idx)
            .cast_unsigned();
        if samples[pos].is_finite() {
            f64::from(samples[pos])
        } else {
            0.0
        }
    };
    let p0 = at(-1);
    let p1 = at(0);
    let p2 = at(1);
    let p3 = at(2);
    let t = fraction;
    p1 + 0.5
        * t
        * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
}

pub(crate) fn mono_true_peak(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut peak = 0.0_f64;
    for index in 0..samples.len() {
        peak = peak.max(interpolate4(samples, index, 0.0).abs());
        if index + 1 < samples.len() {
            for phase in 1..4 {
                peak = peak.max(interpolate4(samples, index, f64::from(phase) * 0.25).abs());
            }
        }
    }
    peak
}

#[cfg(test)]
fn linked_true_peak(stereo: &[[f32; 2]]) -> f64 {
    let left: Vec<f32> = stereo.iter().map(|frame| frame[0]).collect();
    let right: Vec<f32> = stereo.iter().map(|frame| frame[1]).collect();
    mono_true_peak(&left).max(mono_true_peak(&right))
}

fn limit_true_peak_mono(samples: &mut [f32]) {
    for _ in 0..8 {
        let peak = mono_true_peak(samples);
        if peak <= TRUE_PEAK_CEILING || peak <= 1e-12 {
            return;
        }
        let gain = TRUE_PEAK_CEILING / peak;
        let mut limited = vec![false; samples.len()];
        for index in 0..samples.len() {
            if (0..4).any(|phase| {
                interpolate4(samples, index, f64::from(phase) * 0.25).abs() > TRUE_PEAK_CEILING
            }) {
                let lo = index.saturating_sub(1);
                let hi = (index + 2).min(samples.len() - 1);
                limited[lo..=hi].fill(true);
            }
        }
        for (sample, should_limit) in samples.iter_mut().zip(limited) {
            if should_limit && sample.is_finite() {
                *sample = (f64::from(*sample) * gain) as f32;
            }
        }
    }
}

fn limit_true_peak_stereo(samples: &mut [[f32; 2]]) {
    if samples.is_empty() {
        return;
    }
    for _ in 0..8 {
        let left: Vec<f32> = samples.iter().map(|frame| frame[0]).collect();
        let right: Vec<f32> = samples.iter().map(|frame| frame[1]).collect();
        let mut limited = vec![false; samples.len()];
        let mut gain = 1.0_f64;
        for channel in [&left, &right] {
            for index in 0..channel.len() {
                let peak = (0..4)
                    .map(|phase| interpolate4(channel, index, f64::from(phase) * 0.25).abs())
                    .fold(0.0_f64, f64::max);
                if peak > TRUE_PEAK_CEILING {
                    gain = gain.min(TRUE_PEAK_CEILING / peak);
                    let lo = index.saturating_sub(1);
                    let hi = (index + 2).min(samples.len() - 1);
                    limited[lo..=hi].fill(true);
                }
            }
        }
        if gain >= 1.0 {
            return;
        }
        for (frame, should_limit) in samples.iter_mut().zip(limited) {
            if should_limit {
                frame[0] = if frame[0].is_finite() {
                    (f64::from(frame[0]) * gain) as f32
                } else {
                    0.0
                };
                frame[1] = if frame[1].is_finite() {
                    (f64::from(frame[1]) * gain) as f32
                } else {
                    0.0
                };
            }
        }
    }
}

fn sanitize_and_clamp_mono(samples: &mut [f32]) {
    for sample in samples.iter_mut() {
        *sample = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
}

fn sanitize_and_clamp_stereo(samples: &mut [[f32; 2]]) {
    for frame in samples.iter_mut() {
        for sample in frame {
            *sample = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

pub(crate) fn normalize_mono(samples: &mut [f32], sample_rate_hz: f32) {
    let sample_rate = f64::from(sample_rate_hz.max(8_000.0));
    for _ in 0..4 {
        let Some(loudness) = gated_loudness(&[samples], sample_rate) else {
            sanitize_and_clamp_mono(samples);
            return;
        };
        let gain = 10.0_f64.powf((TARGET_LUFS - loudness) / 20.0).min(1_000.0);
        for sample in samples.iter_mut() {
            *sample = if sample.is_finite() {
                (f64::from(*sample) * gain) as f32
            } else {
                0.0
            };
        }
        limit_true_peak_mono(samples);
        if (loudness - TARGET_LUFS).abs() < 0.1 {
            break;
        }
    }
    sanitize_and_clamp_mono(samples);
}

pub(crate) fn normalize_stereo(samples: &mut [[f32; 2]], sample_rate_hz: f32) {
    if samples.is_empty() {
        return;
    }
    let sample_rate = f64::from(sample_rate_hz.max(8_000.0));
    for _ in 0..4 {
        let left: Vec<f32> = samples.iter().map(|frame| frame[0]).collect();
        let right: Vec<f32> = samples.iter().map(|frame| frame[1]).collect();
        let Some(loudness) = gated_loudness(&[&left, &right], sample_rate) else {
            sanitize_and_clamp_stereo(samples);
            return;
        };
        let gain = 10.0_f64.powf((TARGET_LUFS - loudness) / 20.0).min(1_000.0);
        for frame in samples.iter_mut() {
            for sample in frame {
                *sample = if sample.is_finite() {
                    (f64::from(*sample) * gain) as f32
                } else {
                    0.0
                };
            }
        }
        limit_true_peak_stereo(samples);
        if (loudness - TARGET_LUFS).abs() < 0.1 {
            break;
        }
    }
    sanitize_and_clamp_stereo(samples);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measured_lufs(samples: &[f32], sample_rate: f64) -> f64 {
        gated_loudness(&[samples], sample_rate).expect("fixture contains active audio")
    }

    #[test]
    fn mono_lufs_normalization_handles_quiet_and_loud_transient_buffers() {
        let sample_rate = 48_000.0_f32;
        let len = 48_000;
        for (amplitude, transient) in [(0.01, 0.9), (0.8, 1.0)] {
            let mut audio: Vec<f32> = (0..len)
                .map(|index| {
                    amplitude * (std::f32::consts::TAU * 220.0 * index as f32 / sample_rate).sin()
                })
                .collect();
            audio[len / 2] = transient;
            normalize_mono(&mut audio, sample_rate);
            let lufs = measured_lufs(&audio, f64::from(sample_rate));
            assert!((lufs - TARGET_LUFS).abs() < 0.5, "got {lufs:.2} LUFS");
            assert!(
                mono_true_peak(&audio) <= TRUE_PEAK_CEILING + 1e-4,
                "true peak exceeds -1 dBTP: {}",
                mono_true_peak(&audio)
            );
        }
    }

    #[test]
    fn stereo_normalization_preserves_channel_balance_and_true_peak() {
        let sample_rate = 48_000.0_f32;
        let mut audio: Vec<[f32; 2]> = (0..48_000)
            .map(|index| {
                let sample =
                    0.02 * (std::f32::consts::TAU * 220.0 * index as f32 / sample_rate).sin();
                [sample, sample * 0.5]
            })
            .collect();
        audio[12_000] = [1.0, 0.5];
        normalize_stereo(&mut audio, sample_rate);
        let left: Vec<f32> = audio.iter().map(|frame| frame[0]).collect();
        let right: Vec<f32> = audio.iter().map(|frame| frame[1]).collect();
        let lufs = gated_loudness(&[&left, &right], f64::from(sample_rate)).unwrap();
        assert!((lufs - TARGET_LUFS).abs() < 0.5, "got {lufs:.2} LUFS");
        assert!((linked_true_peak(&audio) - TRUE_PEAK_CEILING).abs() < 1e-4);
        assert!(
            audio
                .iter()
                .all(|frame| (frame[1] - frame[0] * 0.5).abs() < 1e-6)
        );
    }

    #[test]
    fn below_gate_buffers_are_still_sanitized_and_clamped() {
        let mut mono = vec![f32::NAN, f32::INFINITY, 2.5, -2.5];
        normalize_mono(&mut mono, 48_000.0);
        assert!(
            mono.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        let mut stereo = vec![[f32::NAN, 2.5], [f32::NEG_INFINITY, -2.5]];
        normalize_stereo(&mut stereo, 48_000.0);
        assert!(
            stereo
                .iter()
                .flatten()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
    }

    #[test]
    fn stereo_true_peak_limiter_converges_on_step_overshoot() {
        let mut stereo: Vec<[f32; 2]> = [10.0, 0.88, 0.88, 0.86, 0.86, 0.86]
            .into_iter()
            .map(|v| [v, v])
            .collect();
        limit_true_peak_stereo(&mut stereo);
        assert!(
            linked_true_peak(&stereo) <= TRUE_PEAK_CEILING + 1e-4,
            "stereo true peak overshot ceiling: {}",
            linked_true_peak(&stereo)
        );
    }
}
