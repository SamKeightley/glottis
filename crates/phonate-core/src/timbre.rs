//! 8-band long-term average spectrum (LTAS) timbre equalizer and spectral-tilt analysis.

use std::f64::consts::TAU;

/// Center frequencies (Hz) for the 8-band LTAS timbre equalizer.
pub const TIMBRE_BANDS_HZ: [f32; 8] = [250.0, 500.0, 800.0, 1250.0, 2000.0, 3150.0, 4500.0, 6300.0];

/// Quality factor (`Q`) for each Audio EQ Cookbook peaking-EQ band.
const BAND_Q: f64 = 1.4;

/// Maximum absolute per-band gain in decibels.
const MAX_GAIN_DB: f32 = 9.0;

/// Gains smaller than this magnitude (in dB) are treated as transparent pass-through.
const BYPASS_THRESHOLD_DB: f32 = 0.05;

/// Direct Form II Transposed biquad filter section.
#[derive(Debug, Clone, Copy)]
struct PeakingBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl PeakingBiquad {
    /// Returns a unity-gain identity filter.
    const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Designs a peaking EQ biquad using the Audio EQ Cookbook formulas in `f64` precision.
    fn peaking(center_hz: f32, sample_rate_hz: f32, gain_db: f32) -> Self {
        let fs = f64::from(sample_rate_hz);
        let f0 = f64::from(center_hz);
        if fs <= 0.0 || f0 <= 0.0 || f0 >= 0.49 * fs || gain_db.abs() < BYPASS_THRESHOLD_DB {
            return Self::identity();
        }

        let amp = 10.0_f64.powf(f64::from(gain_db) / 40.0);
        let omega = TAU * f0 / fs;
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * BAND_Q);

        let b0 = 1.0 + alpha * amp;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0 - alpha * amp;
        let a0 = 1.0 + alpha / amp;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha / amp;
        let inv_a0 = 1.0 / a0;

        Self {
            b0: (b0 * inv_a0) as f32,
            b1: (b1 * inv_a0) as f32,
            b2: (b2 * inv_a0) as f32,
            a1: (a1 * inv_a0) as f32,
            a2: (a2 * inv_a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Processes a single audio sample through the biquad.
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 8-band peaking-EQ cascade matching [`TIMBRE_BANDS_HZ`].
#[derive(Debug, Clone)]
pub struct TimbreEq {
    bands: [PeakingBiquad; 8],
    bypass: bool,
}

impl Default for TimbreEq {
    fn default() -> Self {
        Self::flat()
    }
}

impl TimbreEq {
    /// Creates a flat, zero-cost pass-through equalizer.
    #[must_use]
    pub const fn flat() -> Self {
        Self {
            bands: [PeakingBiquad::identity(); 8],
            bypass: true,
        }
    }

    /// Constructs an 8-band peaking EQ from per-band gains in dB (clamped to `-9.0..=9.0` dB).
    #[must_use]
    pub fn from_gains_db(gains_db: [f32; 8], sample_rate_hz: f32) -> Self {
        let mut bands = [PeakingBiquad::identity(); 8];
        let mut active = false;

        for i in 0..8 {
            let clamped = gains_db[i].clamp(-MAX_GAIN_DB, MAX_GAIN_DB);
            if clamped.abs() >= BYPASS_THRESHOLD_DB {
                active = true;
                bands[i] = PeakingBiquad::peaking(TIMBRE_BANDS_HZ[i], sample_rate_hz, clamped);
            }
        }

        Self {
            bands,
            bypass: !active,
        }
    }

    /// Processes a single audio sample (fast pass-through when all gains are near `0 dB`).
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        if self.bypass {
            return x;
        }
        let mut y = x;
        for band in &mut self.bands {
            y = band.process(y);
        }
        y
    }
}

/// Measures the zero-mean long-term average spectrum (in dB) at [`TIMBRE_BANDS_HZ`].
///
/// Uses Goertzel power estimation over active 32 ms Hamming-windowed frames (50% overlap),
/// then subtracts the 8-band mean so the result captures relative spectral tilt rather than level.
#[must_use]
pub fn measure_ltas_db(samples: &[f32], sample_rate_hz: f32) -> [f32; 8] {
    if samples.len() < 16 || sample_rate_hz <= 0.0 || !sample_rate_hz.is_finite() {
        return [0.0; 8];
    }

    let max_abs = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if max_abs < 1e-6 {
        return [0.0; 8];
    }

    let target_len = ((sample_rate_hz * 0.032).round() as usize).clamp(32, 4096);
    let frame_len = target_len.min(samples.len());
    let hop_len = (frame_len / 2).max(1);

    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.54 - 0.46 * (TAU * (i as f64) / denom).cos())
        .collect();

    let fs = f64::from(sample_rate_hz);
    let mut coeffs = [0.0_f64; 8];
    let mut valid_band = [false; 8];
    for i in 0..8 {
        let freq = f64::from(TIMBRE_BANDS_HZ[i]);
        if freq < 0.49 * fs {
            coeffs[i] = 2.0 * (TAU * freq / fs).cos();
            valid_band[i] = true;
        }
    }

    let rms_threshold = f64::from((max_abs * 0.03).max(1e-4));
    let mut power_accum = [0.0_f64; 8];
    let mut active_frames = 0_usize;

    let mut start = 0_usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        let mut energy = 0.0_f64;
        for &s in frame {
            let v = f64::from(s);
            energy += v * v;
        }
        let rms = (energy / (frame_len as f64)).sqrt();

        if rms >= rms_threshold {
            for b in 0..8 {
                if !valid_band[b] {
                    continue;
                }
                let coeff = coeffs[b];
                let mut prev1 = 0.0_f64;
                let mut prev2 = 0.0_f64;
                for (&s, &w) in frame.iter().zip(&window) {
                    let cur = f64::from(s) * w + coeff * prev1 - prev2;
                    prev2 = prev1;
                    prev1 = cur;
                }
                let power = (prev1 * prev1 + prev2 * prev2 - coeff * prev1 * prev2).max(0.0);
                power_accum[b] += power;
            }
            active_frames += 1;
        }
        start += hop_len;
    }

    if active_frames == 0 {
        return [0.0; 8];
    }

    let inv_frames = 1.0 / (active_frames as f64);
    let mut ltas_db = [0.0_f64; 8];
    let mut sum_db = 0.0_f64;
    for b in 0..8 {
        let mean_power = (power_accum[b] * inv_frames).max(1e-18);
        ltas_db[b] = 10.0 * mean_power.log10();
        sum_db += ltas_db[b];
    }

    let mean_db = sum_db / 8.0;
    let mut out = [0.0_f32; 8];
    for b in 0..8 {
        out[b] = (ltas_db[b] - mean_db) as f32;
    }
    out
}

/// Estimates Fant's LF glottal waveshape parameter `Rd` in `[0.65, 2.1]` from LTAS tilt and harmonicity.
///
/// Steeper low-to-high spectral tilt `(band[0] + band[1]) - (band[4] + band[5])` and lower
/// `harmonicity` (`0.0..=1.0`) map to higher (softer/breathier) `Rd` values.
#[must_use]
pub fn estimate_glottal_rd_from_tilt(ltas_db: [f32; 8], harmonicity: f32) -> f32 {
    let tilt_db = (ltas_db[0] + ltas_db[1]) - (ltas_db[4] + ltas_db[5]);
    let rd_from_tilt = 0.62 + (tilt_db - 20.0) * 0.020;
    let harmonicity_offset = (0.72 - harmonicity.clamp(0.0, 1.0)) * 0.50;
    (rd_from_tilt + harmonicity_offset).clamp(0.55, 1.85)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_gain_db(eq: &mut TimbreEq, freq_hz: f32, sample_rate_hz: f32) -> f32 {
        let total = 16_384_usize;
        let skip = 4_096_usize;
        let mut in_sq = 0.0_f64;
        let mut out_sq = 0.0_f64;

        for i in 0..total {
            let phase = std::f32::consts::TAU * freq_hz * (i as f32) / sample_rate_hz;
            let x = phase.sin();
            let y = eq.process_sample(x);
            if i >= skip {
                in_sq += f64::from(x) * f64::from(x);
                out_sq += f64::from(y) * f64::from(y);
            }
        }
        (10.0 * (out_sq / in_sq).log10()) as f32
    }

    #[test]
    fn flat_eq_is_transparent() {
        let mut eq = TimbreEq::flat();
        for i in 0..256 {
            let x = ((i as f32) * 0.13).sin();
            assert_eq!(eq.process_sample(x).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn peaking_eq_boosts_target_band_selectively() {
        let gains = [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut eq_low = TimbreEq::from_gains_db(gains, 44_100.0);
        let gain_250 = sine_gain_db(&mut eq_low, 250.0, 44_100.0);
        assert!(
            (5.0..=7.0).contains(&gain_250),
            "expected ~6 dB boost at 250 Hz, got {gain_250:.2} dB"
        );

        let mut eq_high = TimbreEq::from_gains_db(gains, 44_100.0);
        let gain_4500 = sine_gain_db(&mut eq_high, 4500.0, 44_100.0);
        assert!(
            gain_4500.abs() < 0.5,
            "expected ~0 dB change at 4500 Hz, got {gain_4500:.2} dB"
        );
    }

    #[test]
    fn ltas_is_zero_mean_and_detects_dominant_band() {
        let sr = 44_100.0_f32;
        let samples: Vec<f32> = (0..8_820)
            .map(|i| (std::f32::consts::TAU * 2000.0 * (i as f32) / sr).sin())
            .collect();
        let ltas = measure_ltas_db(&samples, sr);
        let mean: f32 = ltas.iter().sum::<f32>() / 8.0;
        assert!(mean.abs() < 1e-3, "expected zero mean, got {mean}");
        let peak_band = ltas
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        assert_eq!(
            peak_band, 4,
            "expected 2000 Hz (band 4) to dominate: {ltas:?}"
        );
    }

    #[test]
    fn rd_estimate_follows_tilt_and_harmonicity() {
        let bright = [-2.0, -1.0, 0.0, 1.0, 2.0, 2.0, -1.0, -1.0];
        let breathy = [12.0, 10.0, 4.0, 0.0, -6.0, -8.0, -6.0, -6.0];
        let rd_bright = estimate_glottal_rd_from_tilt(bright, 0.9);
        let rd_breathy = estimate_glottal_rd_from_tilt(breathy, 0.4);
        assert!((0.55..=2.1).contains(&rd_bright));
        assert!((0.55..=2.1).contains(&rd_breathy));
        assert!(rd_breathy > rd_bright + 0.5);
    }
}
