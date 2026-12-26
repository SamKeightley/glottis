//! Pure-DSP WORLD-style `CheapTrick` + D4C physical spectral vocoder and non-uniform Fant VTLN sculpter.
//!
//! Strictly zero external dependencies and zero neural networks:
//! - Exact `f64` radix-2 Cooley–Tukey FFT/IFFT ([`fft_in_place`], [`ifft_in_place`]) with
//!   precomputed twiddle lookup tables for both `512`-point (`16 kHz`) and `1024`-point (`32 kHz`).
//! - Zwicker/Traunmüller Bark-warped orthonormal DCT-II spectral envelope representation
//!   ([`log_spectrum_to_mcep`], [`log_spectrum_to_mcep_for_sr`], [`mcep_to_log_spectrum_at_hz`]).
//! - Dual-rate WORLD-style speech analysis ([`analyze_wav_world`], [`analyze_wav_world_for_sr`]):
//!   YIN `CMNDF` pitch tracking on `16 kHz` low-passed audio with median-smoothed voiced islands,
//!   Morise `CheapTrick` pitch-synchronous `F0`-width envelope estimation, calibrated 5-band D4C
//!   harmonic-vs-trough aperiodicity (`0..16 kHz`), and `20 ms` Hann RMS energy.
//! - Non-uniform Fant vocal-tract length normalization ([`warp_fant_vtln_hz`]) mapping any
//!   target [`SpeakerProfile`], [`BiometricState`], and [`ArticulatorySetting`] smoothly onto
//!   the recorded source corpus speaker ([`BankSpeakerMeta`]).
//! - Pitch-synchronous minimum-phase periodic + phase-randomized aperiodic resynthesis
//!   ([`synthesize_world_frames`]) supporting both `16 kHz` wideband and fullband studio `32 kHz`
//!   cores with exact Parseval energy calibration, dynamic per-frame prosodic spectral tilt,
//!   sub-sample GCI placement, Blackman-Harris windowed-sinc studio upsampling, and silky HF air.

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use crate::acoustic_frame::{
    ANALYSIS_SR_HZ, AP_BANDS, AcousticFrame, BankSpeakerMeta, FRAME_HOP_SAMPLES_16K,
    FRAME_HOP_SAMPLES_32K, FULLBAND_ANALYSIS_SR_HZ, MCEP_ORDER,
};
use crate::biometrics::{ArticulatorySetting, BiometricState};
use crate::profile::SpeakerProfile;
use crate::rng::{PinkNoise, Rng};

/// Core vocoder FFT length at `16_000 Hz` (`32.0 ms` minimum-phase impulse response).
pub const VOCODER_FFT_SIZE: usize = 512;

/// Number of non-negative frequency bins (`DC..=Nyquist`) for [`VOCODER_FFT_SIZE`].
pub const VOCODER_SPEC_BINS: usize = VOCODER_FFT_SIZE / 2 + 1;

/// Fullband studio vocoder FFT length at `32_000 Hz` (`32.0 ms` minimum-phase impulse response).
pub const FULLBAND_FFT_SIZE: usize = 1024;
/// Voiced post-processor (`48 kHz`, `30 ms` = `1440`-sample window) linear autocorrelation FFT size.
const AUTOCORR_48K_FFT_SIZE: usize = 4096;

/// Number of non-negative frequency bins (`DC..=Nyquist`) for [`FULLBAND_FFT_SIZE`].
pub const FULLBAND_SPEC_BINS: usize = FULLBAND_FFT_SIZE / 2 + 1;

/// Number of uniformly spaced Bark-scale spectral envelope grid points across `0..=8_000 Hz`.
pub const BARK_BINS: usize = 128;

/// Number of uniformly spaced Bark-scale spectral envelope grid points across `0..=16_000 Hz`.
pub const FULLBAND_BARK_BINS: usize = 160;

/// Canonical `16 kHz` analysis sample rate in `f64`.
const ANALYSIS_SR_F64: f64 = ANALYSIS_SR_HZ as f64;

/// Fullband studio `32 kHz` analysis sample rate in `f64`.
const FULLBAND_SR_F64: f64 = FULLBAND_ANALYSIS_SR_HZ as f64;

/// Nyquist frequency of the `16 kHz` analysis core in Hz.
const NYQUIST_HZ: f64 = ANALYSIS_SR_F64 * 0.5;

/// Nyquist frequency of the fullband `32 kHz` analysis core in Hz.
const FULLBAND_NYQUIST_HZ: f64 = FULLBAND_SR_F64 * 0.5;

/// Linear FFT bin spacing at `16 kHz` (`512`-pt) and `32 kHz` (`1024`-pt): `31.25 Hz`.
const BIN_HZ: f64 = ANALYSIS_SR_F64 / (VOCODER_FFT_SIZE as f64);

/// Pre-cursor sample offset for sub-sample frequency-domain GCI placement (`1.0 ms` at `16 kHz`).
const PULSE_PRE_PAD_16K: usize = 16;

/// Pre-cursor sample offset for sub-sample frequency-domain GCI placement (`1.0 ms` at `32 kHz`).
const PULSE_PRE_PAD_32K: usize = 32;

/// `sqrt(3)` scaling factor turning uniform `[-1, 1]` PRNG samples into exact unit-RMS white noise.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// Band centers in Hz for smooth interpolation of the 5-band D4C aperiodicity profile.
const AP_BAND_CENTERS_HZ: [f64; AP_BANDS] = [500.0, 1750.0, 3500.0, 6250.0, 11_500.0];

/// Band edges in Hz for 5-band D4C aperiodicity analysis (`0..16 kHz`).
const AP_BAND_EDGES_HZ: [(f64, f64); AP_BANDS] = [
    (0.0, 1000.0),
    (1000.0, 2500.0),
    (2500.0, 4500.0),
    (4500.0, 8000.0),
    (8000.0, 16_000.0),
];

/// Reference 8-band LTAS timbre EQ center frequencies in Hz.
const TIMBRE_EQ_CENTERS_HZ: [f64; 8] =
    [125.0, 250.0, 500.0, 1000.0, 2000.0, 3200.0, 4800.0, 6800.0];

/// Precomputed radix-2 FFT twiddle lookup table for size `2 * HALF`.
struct FftTables<const HALF: usize> {
    cos_lut: [f64; HALF],
    sin_lut: [f64; HALF],
}

/// Precomputed Bark frequency grid and orthonormal DCT-II / IDCT-II basis matrix.
struct BarkDctTables {
    nyquist_hz: f64,
    bark_max: f64,
    bins: usize,
    /// Normalized frequency fraction in `0.0..=1.0` (`freq_hz / nyquist_hz`) for each Bark bin.
    norm_freq: Box<[f64]>,
    /// Row-major orthonormal DCT-II basis (`MCEP_ORDER x bins`):
    /// `alpha(m) * cos(pi * m * (b + 0.5) / bins)`.
    basis: Box<[f64]>,
}

impl BarkDctTables {
    #[inline]
    fn basis_row(&self, m: usize) -> &[f64] {
        let start = m * self.bins;
        &self.basis[start..(start + self.bins)]
    }
}

fn build_fft_tables<const HALF: usize>() -> FftTables<HALF> {
    let n_f = (HALF * 2) as f64;
    let mut cos_lut = [0.0_f64; HALF];
    let mut sin_lut = [0.0_f64; HALF];
    for k in 0..HALF {
        let theta = TAU * (k as f64) / n_f;
        let (s, c) = theta.sin_cos();
        cos_lut[k] = c;
        sin_lut[k] = s;
    }
    FftTables { cos_lut, sin_lut }
}

fn fft512_tables() -> &'static FftTables<{ VOCODER_FFT_SIZE / 2 }> {
    static TABLES: OnceLock<FftTables<{ VOCODER_FFT_SIZE / 2 }>> = OnceLock::new();
    TABLES.get_or_init(build_fft_tables)
}

fn fft1024_tables() -> &'static FftTables<{ FULLBAND_FFT_SIZE / 2 }> {
    static TABLES: OnceLock<FftTables<{ FULLBAND_FFT_SIZE / 2 }>> = OnceLock::new();
    TABLES.get_or_init(build_fft_tables)
}

fn fft4096_tables() -> &'static FftTables<{ AUTOCORR_48K_FFT_SIZE / 2 }> {
    static TABLES: OnceLock<FftTables<{ AUTOCORR_48K_FFT_SIZE / 2 }>> = OnceLock::new();
    TABLES.get_or_init(build_fft_tables)
}

fn build_bark_dct_tables(nyquist_hz: f64, bins: usize) -> BarkDctTables {
    let bark_max = hz_to_bark(nyquist_hz);
    let mut norm_freq = vec![0.0_f64; bins].into_boxed_slice();
    for (b, slot) in norm_freq.iter_mut().enumerate() {
        let bark_val = (b as f64) * bark_max / ((bins - 1) as f64);
        let hz = bark_to_hz(bark_val).clamp(0.0, nyquist_hz);
        *slot = hz / nyquist_hz;
    }

    let n_f = bins as f64;
    let dc_norm = (1.0 / n_f).sqrt();
    let ac_norm = (2.0 / n_f).sqrt();
    let mut basis = vec![0.0_f64; MCEP_ORDER * bins].into_boxed_slice();
    for m in 0..MCEP_ORDER {
        let alpha = if m == 0 { dc_norm } else { ac_norm };
        let row_start = m * bins;
        for (b, slot) in basis[row_start..(row_start + bins)].iter_mut().enumerate() {
            let angle = PI * (m as f64) * ((b as f64) + 0.5) / n_f;
            *slot = alpha * angle.cos();
        }
    }

    BarkDctTables {
        nyquist_hz,
        bark_max,
        bins,
        norm_freq,
        basis,
    }
}

fn bark_dct_tables_16k() -> &'static BarkDctTables {
    static TABLES: OnceLock<BarkDctTables> = OnceLock::new();
    TABLES.get_or_init(|| build_bark_dct_tables(NYQUIST_HZ, BARK_BINS))
}

fn bark_dct_tables_32k() -> &'static BarkDctTables {
    static TABLES: OnceLock<BarkDctTables> = OnceLock::new();
    TABLES.get_or_init(|| build_bark_dct_tables(FULLBAND_NYQUIST_HZ, FULLBAND_BARK_BINS))
}

#[inline]
fn bark_dct_tables_for_sr(analysis_sr: u32) -> &'static BarkDctTables {
    if analysis_sr >= 24_000 {
        bark_dct_tables_32k()
    } else {
        bark_dct_tables_16k()
    }
}

/// Core in-place radix-2 Cooley–Tukey FFT engine (`inverse = false` for forward, `true` for inverse).
fn fft_core(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    assert!(
        n > 0 && n.is_power_of_two() && im.len() == n,
        "FFT requires equal, non-zero power-of-two slice lengths (got re={}, im={})",
        re.len(),
        im.len()
    );

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let lut: Option<(&[f64], &[f64])> = match n {
        VOCODER_FFT_SIZE => {
            let t = fft512_tables();
            Some((&t.cos_lut, &t.sin_lut))
        }
        FULLBAND_FFT_SIZE => {
            let t = fft1024_tables();
            Some((&t.cos_lut, &t.sin_lut))
        }
        AUTOCORR_48K_FFT_SIZE => {
            let t = fft4096_tables();
            Some((&t.cos_lut, &t.sin_lut))
        }
        _ => None,
    };

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = n / len;
        if let Some((cos_lut, sin_lut)) = lut {
            for chunk_start in (0..n).step_by(len) {
                let (re_lo, re_hi) = re[chunk_start..chunk_start + len].split_at_mut(half);
                let (im_lo, im_hi) = im[chunk_start..chunk_start + len].split_at_mut(half);
                for k in 0..half {
                    let idx = k * step;
                    let w_re = cos_lut[idx];
                    let w_im = sign * sin_lut[idx];
                    let b_re = re_hi[k];
                    let b_im = im_hi[k];
                    let t_re = w_re * b_re - w_im * b_im;
                    let t_im = w_re * b_im + w_im * b_re;
                    let a_re = re_lo[k];
                    let a_im = im_lo[k];
                    re_lo[k] = a_re + t_re;
                    im_lo[k] = a_im + t_im;
                    re_hi[k] = a_re - t_re;
                    im_hi[k] = a_im - t_im;
                }
            }
        } else {
            let ang_step = sign * TAU / (len as f64);
            for k in 0..half {
                let (w_im, w_re) = (ang_step * (k as f64)).sin_cos();
                let mut base = 0usize;
                while base < n {
                    let idx_a = base + k;
                    let idx_b = idx_a + half;
                    let b_re = re[idx_b];
                    let b_im = im[idx_b];
                    let t_re = w_re * b_re - w_im * b_im;
                    let t_im = w_re * b_im + w_im * b_re;
                    let a_re = re[idx_a];
                    let a_im = im[idx_a];
                    re[idx_a] = a_re + t_re;
                    im[idx_a] = a_im + t_im;
                    re[idx_b] = a_re - t_re;
                    im[idx_b] = a_im - t_im;
                    base += len;
                }
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= inv_n;
            *i *= inv_n;
        }
    }
}

/// Performs an in-place radix-2 Cooley–Tukey forward FFT (`X[k] = sum_n x[n] exp(-i 2pi k n / N)`).
///
/// Supports any power-of-two size (with precomputed exact lookup tables for `512` and `1024`).
///
/// # Panics
/// Panics if `re.len() != im.len()`, if the slices are empty, or if the length is not a power of two.
pub fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
    fft_core(re, im, false);
}

/// Performs an in-place radix-2 inverse FFT (`x[n] = (1/N) sum_k X[k] exp(+i 2pi k n / N)`).
///
/// Supports any power-of-two size (with precomputed exact lookup tables for `512` and `1024`).
///
/// # Panics
/// Panics if `re.len() != im.len()`, if the slices are empty, or if the length is not a power of two.
pub fn ifft_in_place(re: &mut [f64], im: &mut [f64]) {
    fft_core(re, im, true);
}

/// Converts a linear frequency in Hz (`>= 0`) to Zwicker/Traunmüller Bark scale.
#[must_use]
pub fn hz_to_bark(freq_hz: f64) -> f64 {
    let f = if freq_hz.is_finite() {
        freq_hz.max(0.0)
    } else {
        0.0
    };
    let ratio = f / 7500.0;
    13.0 * (0.000_76 * f).atan() + 3.5 * (ratio * ratio).atan()
}

/// Inverts [`hz_to_bark`] to linear frequency in Hz via exact monotonic bisection.
#[must_use]
pub fn bark_to_hz(bark: f64) -> f64 {
    if !bark.is_finite() || bark <= 0.0 {
        return 0.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = 24_000.0_f64;
    while hz_to_bark(hi) < bark && hi < 1_000_000.0 {
        hi *= 2.0;
    }
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if hz_to_bark(mid) < bark {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// Projects a linear-frequency log-magnitude spectrum (`0..=nyquist`) onto [`MCEP_ORDER`] (`40`)
/// Bark-warped orthonormal DCT-II cepstral coefficients for the specified `analysis_sr`.
///
/// - When `analysis_sr >= 24_000`, uses the fullband `16 kHz` Nyquist Bark grid (`160` bins,
///   typically from a `1024`-point FFT at `32 kHz` with `513` bins).
/// - Otherwise uses the classic `8 kHz` Nyquist Bark grid (`128` bins, typically from a
///   `512`-point FFT at `16 kHz` with `257` bins).
///
/// # Panics
/// Panics if `log_mag.len() < 2`.
#[must_use]
pub fn log_spectrum_to_mcep_for_sr(log_mag: &[f64], analysis_sr: u32) -> [f32; MCEP_ORDER] {
    assert!(
        log_mag.len() >= 2,
        "log_spectrum_to_mcep_for_sr requires at least 2 frequency bins (got {})",
        log_mag.len()
    );
    let tables = bark_dct_tables_for_sr(analysis_sr);
    let max_bin = (log_mag.len() - 1) as f64;
    let last_idx = log_mag.len() - 1;

    let mut bark_buf = [0.0_f64; FULLBAND_BARK_BINS];
    let bark_log = &mut bark_buf[..tables.bins];
    for (b, slot) in bark_log.iter_mut().enumerate() {
        let pos = (tables.norm_freq[b] * max_bin).clamp(0.0, max_bin);
        let idx0 = (pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = pos - (idx0 as f64);
        *slot = log_mag[idx0] + (log_mag[idx1] - log_mag[idx0]) * frac;
    }

    let mut mcep = [0.0_f32; MCEP_ORDER];
    for (m, out) in mcep.iter_mut().enumerate() {
        let row = tables.basis_row(m);
        let mut sum = 0.0_f64;
        for (x, w) in bark_log.iter().zip(row.iter()) {
            sum += x * w;
        }
        *out = sum as f32;
    }
    mcep
}

/// Projects a linear-frequency log-magnitude spectrum (`0..=8_000 Hz`, typically `257` bins for
/// a `512`-point FFT at `16 kHz`) onto [`MCEP_ORDER`] (`40`) Bark-warped orthonormal DCT-II
/// cepstral coefficients.
///
/// # Panics
/// Panics if `log_mag.len() < 2`.
#[must_use]
pub fn log_spectrum_to_mcep(log_mag: &[f64]) -> [f32; MCEP_ORDER] {
    log_spectrum_to_mcep_for_sr(log_mag, ANALYSIS_SR_HZ)
}

/// Internal IDCT-II reconstruction into `out` (`tables.bins` entries) for an arbitrary rate table.
fn mcep_to_bark_log_into(mcep: &[f32; MCEP_ORDER], tables: &BarkDctTables, out: &mut [f64]) {
    out.fill(0.0);
    for (m, &coeff) in mcep.iter().enumerate() {
        let c = if coeff.is_finite() {
            f64::from(coeff)
        } else {
            0.0
        };
        if c == 0.0 {
            continue;
        }
        let row = tables.basis_row(m);
        for (slot, &w) in out.iter_mut().zip(row.iter()) {
            *slot += c * w;
        }
    }
}

/// Reconstructs the `128`-point Bark-scale log-magnitude spectral table (`0..=8_000 Hz`) from
/// `mcep` via orthonormal IDCT-II.
#[must_use]
pub fn mcep_to_bark_log_spectrum(mcep: &[f32; MCEP_ORDER]) -> [f64; BARK_BINS] {
    let tables = bark_dct_tables_16k();
    let mut bark_log = [0.0_f64; BARK_BINS];
    mcep_to_bark_log_into(mcep, tables, &mut bark_log);
    bark_log
}

/// Reconstructs the Bark-scale log-magnitude spectral table (`128` bins for `16 kHz` or `160` bins
/// for fullband `32 kHz`) into a zero-allocation stack buffer and returns `(buffer, active_bins)`.
#[inline]
#[must_use]
fn mcep_to_bark_log_spectrum_for_sr(
    mcep: &[f32; MCEP_ORDER],
    analysis_sr: u32,
) -> ([f64; FULLBAND_BARK_BINS], usize) {
    let tables = bark_dct_tables_for_sr(analysis_sr);
    let mut bark_log = [0.0_f64; FULLBAND_BARK_BINS];
    mcep_to_bark_log_into(mcep, tables, &mut bark_log[..tables.bins]);
    (bark_log, tables.bins)
}

/// Evaluates a precomputed Bark log-magnitude table (`128` or `160` bins) at an arbitrary
/// frequency in Hz via exact Bark coordinate lookup and linear interpolation.
#[inline]
#[must_use]
fn sample_bark_log_table_for_sr(bark_log: &[f64], freq_hz: f32, analysis_sr: u32) -> f64 {
    let tables = bark_dct_tables_for_sr(analysis_sr);
    let bins = tables.bins.min(bark_log.len());
    let f = if freq_hz.is_finite() {
        f64::from(freq_hz).clamp(0.0, tables.nyquist_hz)
    } else {
        0.0
    };
    let last_f = (bins - 1) as f64;
    let u = ((hz_to_bark(f) / tables.bark_max) * last_f).clamp(0.0, last_f);
    let idx0 = (u.floor() as usize).min(bins - 1);
    let idx1 = (idx0 + 1).min(bins - 1);
    let frac = u - (idx0 as f64);
    bark_log[idx0] + (bark_log[idx1] - bark_log[idx0]) * frac
}

/// Reconstructs the smooth log-magnitude spectral envelope `ln|H(f)|` from [`MCEP_ORDER`]
/// Bark-cepstral coefficients at any query frequency `freq_hz` for the given `analysis_sr`
/// (`0..=8_000 Hz` for `16 kHz` or `0..=16_000 Hz` for `32 kHz`).
#[must_use]
pub fn mcep_to_log_spectrum_at_hz_for_sr(
    mcep: &[f32; MCEP_ORDER],
    freq_hz: f32,
    analysis_sr: u32,
) -> f64 {
    let tables = bark_dct_tables_for_sr(analysis_sr);
    let bins = tables.bins;
    let f = if freq_hz.is_finite() {
        f64::from(freq_hz).clamp(0.0, tables.nyquist_hz)
    } else {
        0.0
    };
    let last_f = (bins - 1) as f64;
    let u = ((hz_to_bark(f) / tables.bark_max) * last_f).clamp(0.0, last_f);
    let idx0 = (u.floor() as usize).min(bins - 1);
    let idx1 = (idx0 + 1).min(bins - 1);
    let frac = u - (idx0 as f64);

    let mut v0 = 0.0_f64;
    let mut v1 = 0.0_f64;
    for (m, &coeff) in mcep.iter().enumerate() {
        let c = if coeff.is_finite() {
            f64::from(coeff)
        } else {
            0.0
        };
        if c == 0.0 {
            continue;
        }
        let row = tables.basis_row(m);
        v0 += c * row[idx0];
        v1 += c * row[idx1];
    }
    v0 + (v1 - v0) * frac
}

/// Reconstructs the smooth log-magnitude spectral envelope `ln|H(f)|` from [`MCEP_ORDER`]
/// Bark-cepstral coefficients at any query frequency `freq_hz` (`0..=8_000 Hz`).
///
/// Uses the exact `128`-point Bark IDCT-II grid with linear interpolation in Bark space, matching
/// [`mcep_to_bark_log_spectrum`] to machine precision.
#[must_use]
pub fn mcep_to_log_spectrum_at_hz(mcep: &[f32; MCEP_ORDER], freq_hz: f32) -> f64 {
    mcep_to_log_spectrum_at_hz_for_sr(mcep, freq_hz, ANALYSIS_SR_HZ)
}

/// Normalized sinc function `sin(pi * x) / (pi * x)`.
#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// 4-term Blackman–Harris window evaluated for `u` in `[-1.0, 1.0]` (`-92 dB` sidelobes).
#[inline]
fn blackman_harris_sym(u: f64) -> f64 {
    if u.abs() >= 1.0 {
        return 0.0;
    }
    0.358_75
        + 0.488_29 * (PI * u).cos()
        + 0.141_28 * (2.0 * PI * u).cos()
        + 0.011_68 * (3.0 * PI * u).cos()
}

/// Fast exact 3-phase polyphase windowed-sinc upsampler for `16_000 -> 48_000 Hz`.
fn resample_3x_16k_to_48k(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 16;
    const TAPS: usize = HALF * 2;
    let cutoff = 0.94_f64;
    let mut phases = [[0.0_f64; TAPS]; 3];
    for (phase, coeffs) in phases.iter_mut().enumerate() {
        let frac = (phase as f64) / 3.0;
        let mut w_sum = 0.0_f64;
        for (t, slot) in coeffs.iter_mut().enumerate() {
            let d = ((t + 1) as f64 - (HALF as f64)) - frac;
            let u = d / (HALF as f64);
            let c = blackman_harris_sym(u) * sinc(cutoff * d) * cutoff;
            *slot = c;
            w_sum += c;
        }
        if w_sum.abs() > 1e-12 {
            for c in coeffs.iter_mut() {
                *c /= w_sum;
            }
        }
    }

    let in_len = input.len();
    let mut out = vec![0.0_f64; in_len * 3];
    for i in 0..in_len {
        let out_base = i * 3;
        for (phase, coeffs) in phases.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (t, &c) in coeffs.iter().enumerate() {
                let pos = i + t + 1;
                if pos >= HALF {
                    let idx = pos - HALF;
                    if idx < in_len {
                        acc += input[idx] * c;
                    }
                }
            }
            out[out_base + phase] = acc;
        }
    }
    out
}

/// Fast exact 3-phase rational `3/2` polyphase windowed-sinc upsampler for `32_000 -> 48_000 Hz`.
///
/// Uses a `48`-tap Blackman–Harris kernel (`cutoff = 0.96 * 16 kHz = 15.36 kHz`) keeping the
/// `0..14.3 kHz` fullband studio passband flat (`< 0.1 dB`) with `-92 dB` image rejection.
fn resample_3_over_2_32k_to_48k(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 24;
    const TAPS: usize = HALF * 2;
    let cutoff = 0.96_f64;
    let fracs = [0.0_f64, 2.0 / 3.0, 1.0 / 3.0];
    let mut phases = [[0.0_f64; TAPS]; 3];
    for (phase, coeffs) in phases.iter_mut().enumerate() {
        let frac = fracs[phase];
        let mut w_sum = 0.0_f64;
        for (t, slot) in coeffs.iter_mut().enumerate() {
            let d = ((t + 1) as f64 - (HALF as f64)) - frac;
            let u = d / (HALF as f64);
            let c = blackman_harris_sym(u) * sinc(cutoff * d) * cutoff;
            *slot = c;
            w_sum += c;
        }
        if w_sum.abs() > 1e-12 {
            for c in coeffs.iter_mut() {
                *c /= w_sum;
            }
        }
    }

    let in_len = input.len();
    let out_len = ((in_len as f64) * 1.5).round().max(1.0) as usize;
    let mut out = vec![0.0_f64; out_len];
    for (n, slot) in out.iter_mut().enumerate() {
        let q = n / 3;
        let r = n % 3;
        let center = 2 * q + usize::from(r == 2);
        let coeffs = &phases[r];
        let mut acc = 0.0_f64;
        for (t, &c) in coeffs.iter().enumerate() {
            let pos = center + t + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * c;
                }
            }
        }
        *slot = acc;
    }
    out
}

/// Fast exact 2-phase rational `2/3` polyphase windowed-sinc downsampler for `48_000 -> 32_000 Hz`.
fn resample_2_over_3_48k_to_32k(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 36;
    const TAPS: usize = HALF * 2;
    let cutoff = 0.96_f64 * (2.0 / 3.0);
    let fracs = [0.0_f64, 0.5_f64];
    let mut phases = [[0.0_f64; TAPS]; 2];
    for (phase, coeffs) in phases.iter_mut().enumerate() {
        let frac = fracs[phase];
        let mut w_sum = 0.0_f64;
        for (t, slot) in coeffs.iter_mut().enumerate() {
            let d = ((t + 1) as f64 - (HALF as f64)) - frac;
            let u = d / (HALF as f64);
            let c = blackman_harris_sym(u) * sinc(cutoff * d) * cutoff;
            *slot = c;
            w_sum += c;
        }
        if w_sum.abs() > 1e-12 {
            for c in coeffs.iter_mut() {
                *c /= w_sum;
            }
        }
    }

    let in_len = input.len();
    let out_len = ((in_len as f64) * (2.0 / 3.0)).round().max(1.0) as usize;
    let mut out = vec![0.0_f64; out_len];
    for (n, slot) in out.iter_mut().enumerate() {
        let q = n / 2;
        let r = n & 1;
        let center = 3 * q + r;
        let coeffs = &phases[r];
        let mut acc = 0.0_f64;
        for (t, &c) in coeffs.iter().enumerate() {
            let pos = center + t + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * c;
                }
            }
        }
        *slot = acc;
    }
    out
}

/// Fast zero-phase `2:1` Blackman–Harris decimation filter for `32_000 -> 16_000 Hz`.
fn resample_half_32k_to_16k(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 24;
    const TAPS: usize = HALF * 2;
    let cutoff = 0.94_f64 * 0.5;
    let mut coeffs = [0.0_f64; TAPS];
    let mut w_sum = 0.0_f64;
    for (t, slot) in coeffs.iter_mut().enumerate() {
        let d = (t + 1) as f64 - (HALF as f64);
        let u = d / (HALF as f64);
        let c = blackman_harris_sym(u) * sinc(cutoff * d) * cutoff;
        *slot = c;
        w_sum += c;
    }
    if w_sum.abs() > 1e-12 {
        for c in &mut coeffs {
            *c /= w_sum;
        }
    }

    let in_len = input.len();
    let out_len = ((in_len as f64) * 0.5).round().max(1.0) as usize;
    let mut out = vec![0.0_f64; out_len];
    for (n, slot) in out.iter_mut().enumerate() {
        let center = n * 2;
        let mut acc = 0.0_f64;
        for (t, &c) in coeffs.iter().enumerate() {
            let pos = center + t + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * c;
                }
            }
        }
        *slot = acc;
    }
    out
}

/// Anti-aliased Blackman–Harris windowed-sinc resampler (`f64` precision).
///
/// Includes fast exact polyphase paths for canonical studio ratios (`16k -> 48k`, `32k -> 48k`,
/// `48k -> 32k`, and `32k -> 16k`) plus a general high-precision path for arbitrary ratios.
fn resample_windowed_sinc_f64(input: &[f64], in_sr: u32, out_sr: u32) -> Vec<f64> {
    if input.is_empty() || in_sr == 0 || out_sr == 0 {
        return Vec::new();
    }
    if in_sr == out_sr {
        return input.to_vec();
    }
    if in_sr == ANALYSIS_SR_HZ && out_sr == 48_000 {
        return resample_3x_16k_to_48k(input);
    }
    if in_sr == FULLBAND_ANALYSIS_SR_HZ && out_sr == 48_000 {
        return resample_3_over_2_32k_to_48k(input);
    }
    if in_sr == 48_000 && out_sr == FULLBAND_ANALYSIS_SR_HZ {
        return resample_2_over_3_48k_to_32k(input);
    }
    if in_sr == FULLBAND_ANALYSIS_SR_HZ && out_sr == ANALYSIS_SR_HZ {
        return resample_half_32k_to_16k(input);
    }

    let safe_in_sr = in_sr.max(4_000);
    let safe_out_sr = out_sr.clamp(4_000, 384_000);
    let ratio = f64::from(safe_out_sr) / f64::from(safe_in_sr);
    let max_out_len = input.len().saturating_mul(64).max(1);
    let out_len = (((input.len() as f64) * ratio).round().max(1.0) as usize).min(max_out_len);
    let cutoff = 0.94 * ratio.min(1.0);
    let half_taps = if ratio < 1.0 {
        (16.0 / ratio).ceil().clamp(16.0, 64.0) as usize
    } else {
        16usize
    };
    let half_f = half_taps as f64;
    let in_len = input.len();
    let mut out = vec![0.0_f64; out_len];

    for (n, slot) in out.iter_mut().enumerate() {
        let src_pos = (n as f64) / ratio;
        let center = src_pos.floor() as usize;
        let frac = src_pos - (center as f64);
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;

        for t in 0..(half_taps * 2) {
            let d = ((t + 1) as f64 - half_f) - frac;
            let u = d / half_f;
            if u.abs() < 1.0 {
                let coeff = blackman_harris_sym(u) * sinc(cutoff * d) * cutoff;
                w_sum += coeff;
                let pos = center + t + 1;
                if pos >= half_taps {
                    let idx = pos - half_taps;
                    if idx < in_len {
                        acc += input[idx] * coeff;
                    }
                }
            }
        }

        *slot = if w_sum.abs() > 1e-12 {
            acc / w_sum
        } else {
            0.0
        };
    }

    out
}

/// Reads `x[base + offset - shift_back]` with safe zero-padding outside `0..x.len()`.
#[inline]
fn sample_zero_padded(x: &[f64], base: usize, offset: usize, shift_back: usize) -> f64 {
    let num = base + offset;
    if num >= shift_back {
        let idx = num - shift_back;
        if idx < x.len() {
            return x[idx];
        }
    }
    0.0
}

/// Zero-phase 4th-order Butterworth low-pass filter (forward + backward 2nd-order pass) at
/// `cutoff_hz` for `16 kHz` signals, isolating `F0` from upper-formant interference with zero lag.
fn zero_phase_lowpass_16k(x: &[f64], cutoff_hz: f64) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let k = (PI * cutoff_hz / ANALYSIS_SR_F64).tan();
    let k2 = k * k;
    let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k2);
    let b0 = k2 * norm;
    let b1 = 2.0 * b0;
    let b2 = b0;
    let a1 = 2.0 * (k2 - 1.0) * norm;
    let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k2) * norm;

    let mut fwd = vec![0.0_f64; x.len()];
    let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
    for (&s, dst) in x.iter().zip(fwd.iter_mut()) {
        let y = b0 * s + z1;
        z1 = b1 * s - a1 * y + z2;
        z2 = b2 * s - a2 * y;
        *dst = y;
    }

    let mut out = vec![0.0_f64; x.len()];
    z1 = 0.0;
    z2 = 0.0;
    for (&s, dst) in fwd.iter().rev().zip(out.iter_mut().rev()) {
        let y = b0 * s + z1;
        z1 = b1 * s - a1 * y + z2;
        z2 = b2 * s - a2 * y;
        *dst = y;
    }
    out
}

/// Computes a centered `20 ms` Hann-weighted RMS (`320` samples at `16 kHz` or `640` at `32 kHz`).
fn frame_hann_rms(x: &[f64], center: usize, win_len: usize) -> f64 {
    let half = win_len / 2;
    let win_f = win_len as f64;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for n in 0..win_len {
        let w = 0.5 * (1.0 - (TAU * ((n as f64) + 0.5) / win_f).cos());
        let w2 = w * w;
        let s = sample_zero_padded(x, center, n, half);
        num += w2 * s * s;
        den += w2;
    }
    if den > 0.0 { (num / den).sqrt() } else { 0.0 }
}

/// Computes zero-crossing rate on a `32 ms` (`512`-sample) centered raw `16 kHz` frame.
fn frame_zcr_16k(x: &[f64], center: usize) -> f64 {
    const WIN_LEN: usize = 512;
    const HALF: usize = WIN_LEN / 2;
    let mut prev = sample_zero_padded(x, center, 0, HALF);
    let mut crossings = 0usize;
    for n in 1..WIN_LEN {
        let cur = sample_zero_padded(x, center, n, HALF);
        if (cur >= 0.0) != (prev >= 0.0) {
            crossings += 1;
        }
        prev = cur;
    }
    (crossings as f64) / ((WIN_LEN - 1) as f64)
}

/// Runs YIN cumulative mean normalized difference function (`CMNDF`) pitch estimation on a
/// `1.2 kHz` low-passed `16 kHz` signal centered on `center`, returning `(f0_hz, cmndf_min)`.
fn yin_estimate_frame(
    x_lp: &[f64],
    center: usize,
    f0_min_hz: f64,
    f0_max_hz: f64,
    diff_buf: &mut Vec<f64>,
    cmndf_buf: &mut Vec<f64>,
) -> (f64, f64) {
    const INT_WIN: usize = 256;
    const SHIFT_BACK: usize = 192;

    let tau_min = (ANALYSIS_SR_F64 / f0_max_hz).floor().max(16.0) as usize;
    let tau_max = (ANALYSIS_SR_F64 / f0_min_hz)
        .ceil()
        .clamp((tau_min + 2) as f64, 420.0) as usize;

    diff_buf.clear();
    diff_buf.resize(tau_max + 1, 0.0);
    cmndf_buf.clear();
    cmndf_buf.resize(tau_max + 1, 1.0);

    // Difference function d(tau) = sum_{j=0}^{W-1} (x[j] - x[j + tau])^2.
    for (tau, slot) in diff_buf.iter_mut().enumerate().take(tau_max + 1).skip(1) {
        let mut sum = 0.0_f64;
        for j in 0..INT_WIN {
            let a = sample_zero_padded(x_lp, center, j, SHIFT_BACK);
            let b = sample_zero_padded(x_lp, center, j + tau, SHIFT_BACK);
            let d = a - b;
            sum += d * d;
        }
        *slot = sum;
    }

    // Cumulative mean normalized difference function d'(tau).
    let mut running = 0.0_f64;
    for tau in 1..=tau_max {
        running += diff_buf[tau];
        cmndf_buf[tau] = if running > 1e-18 {
            diff_buf[tau] * (tau as f64) / running
        } else {
            1.0
        };
    }

    // YIN absolute-threshold rule: prefer the earliest clear dip below 0.15 to prevent octave errors.
    let mut best_tau = tau_min;
    let mut found_threshold = false;
    let mut tau = tau_min;
    while tau <= tau_max {
        if cmndf_buf[tau] < 0.15 {
            while tau < tau_max && cmndf_buf[tau + 1] <= cmndf_buf[tau] {
                tau += 1;
            }
            best_tau = tau;
            found_threshold = true;
            break;
        }
        tau += 1;
    }

    if !found_threshold {
        let mut best_val = f64::INFINITY;
        for (t, &val) in cmndf_buf.iter().enumerate().take(tau_max + 1).skip(tau_min) {
            if val < best_val {
                best_val = val;
                best_tau = t;
            }
        }
    }

    // Parabolic sub-sample refinement around `best_tau`.
    let (tau_refined, ap_val) = if best_tau > tau_min && best_tau < tau_max {
        let y0 = cmndf_buf[best_tau - 1];
        let y1 = cmndf_buf[best_tau];
        let y2 = cmndf_buf[best_tau + 1];
        let denom = 2.0 * (y0 - 2.0 * y1 + y2);
        if denom.abs() > 1e-12 {
            let delta = ((y0 - y2) / denom).clamp(-0.5, 0.5);
            let refined_val = (y1 - 0.25 * (y0 - y2) * delta).clamp(0.0, 1.0);
            ((best_tau as f64) + delta, refined_val)
        } else {
            (best_tau as f64, y1)
        }
    } else {
        (best_tau as f64, cmndf_buf[best_tau])
    };

    (ANALYSIS_SR_F64 / tau_refined, ap_val)
}

/// Cleans voiced glitches (drops isolated 1-frame voiced islands) and applies 5-frame median
/// smoothing over each contiguous voiced island.
fn smooth_f0_track(voiced: &mut [bool], f0: &mut [f64]) {
    let n = voiced.len();
    if n == 0 {
        return;
    }

    // Drop isolated 1-frame voiced glitches.
    let snapshot = voiced.to_vec();
    for i in 0..n {
        if snapshot[i] {
            let prev = i > 0 && snapshot[i - 1];
            let next = i + 1 < n && snapshot[i + 1];
            if !prev && !next {
                voiced[i] = false;
                f0[i] = 0.0;
            }
        }
    }

    // 5-frame median smoothing within each contiguous voiced island.
    let raw_f0 = f0.to_vec();
    let mut start = 0usize;
    while start < n {
        if !voiced[start] {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < n && voiced[end] {
            end += 1;
        }
        let mut window = [0.0_f64; 5];
        for (i, slot) in f0.iter_mut().enumerate().take(end).skip(start) {
            let lo = i.saturating_sub(2).max(start);
            let hi = (i + 2).min(end - 1);
            let mut count = 0usize;
            for &val in &raw_f0[lo..=hi] {
                window[count] = val;
                count += 1;
            }
            window[..count].sort_by(f64::total_cmp);
            *slot = window[count / 2];
        }
        start = end;
    }
}

/// Reflects an out-of-range bin index cleanly across `[0, max_bin]`.
#[inline]
fn mirror_spec_bin(idx: i32, max_bin: i32) -> usize {
    let mut m = idx;
    while !(0..=max_bin).contains(&m) {
        if m < 0 {
            m = -m;
        }
        if m > max_bin {
            m = 2 * max_bin - m;
        }
    }
    m as usize
}

/// Exact fractional-bin rectangular moving average of `power[0..spec_bins]` over width
/// `2 * half_bins`, written into `out`.
///
/// Used by Morise's `CheapTrick` algorithm (`half_bins = f0 / (2 * bin_hz)`) to annihilate
/// periodic harmonic comb ripples with zero rounding bias across both `257`-bin (`16 kHz`)
/// and `513`-bin (`32 kHz`) spectra.
fn boxcar_smooth_spectrum(power: &[f64], half_bins: f64, out: &mut [f64]) {
    let max_bin = i32::try_from(power.len() - 1).unwrap_or(i32::MAX);
    let hb = half_bins.max(0.5);
    let inv_width = 1.0 / (2.0 * hb);

    for (k, slot) in out.iter_mut().enumerate().take(power.len()) {
        let kf = k as f64;
        let lo = kf - hb;
        let hi = kf + hb;
        let m_start = (lo - 0.5).floor() as i32;
        let m_end = (hi + 0.5).ceil() as i32;
        let mut sum = 0.0_f64;
        for m in m_start..=m_end {
            let mf = f64::from(m);
            let a = lo.max(mf - 0.5);
            let b = hi.min(mf + 0.5);
            if b > a {
                sum += (b - a) * power[mirror_spec_bin(m, max_bin)];
            }
        }
        *slot = (sum * inv_width).max(0.0);
    }
}

/// Linearly interpolates a magnitude spectrum slice (`257` or `513` bins) at fractional bin `pos`.
#[inline]
fn interp_spec_bin(spec: &[f64], pos: f64) -> f64 {
    let last = spec.len() - 1;
    let p = pos.clamp(0.0, last as f64);
    let i0 = (p.floor() as usize).min(last);
    let i1 = (i0 + 1).min(last);
    let frac = p - (i0 as f64);
    spec[i0] + (spec[i1] - spec[i0]) * frac
}

/// Estimates calibrated 5-band D4C aperiodicity from a `3*T0` Hann-windowed magnitude spectrum.
///
/// - At `16 kHz` analysis (`8 kHz` Nyquist): directly measures bands `0..4` (`0..8 kHz`) and
///   extrapolates band 4 (`8–16 kHz`) cleanly via `(ap[3] * 1.15).clamp(0.18, 0.96)`.
/// - At `32 kHz` fullband analysis (`16 kHz` Nyquist): directly measures all 5 bands `0..5`
///   including real recorded `8–16 kHz` vocal-fold air aperiodicity.
fn estimate_d4c_ap_bands(
    mag: &[f64],
    f0_hz: f64,
    win_len: usize,
    analysis_sr: u32,
) -> [f32; AP_BANDS] {
    let is_fullband = analysis_sr >= 24_000;
    let sr_f = if is_fullband {
        FULLBAND_SR_F64
    } else {
        ANALYSIS_SR_F64
    };
    let nyquist_hz = sr_f * 0.5;
    let fft_len_f = ((mag.len() - 1) * 2) as f64;
    let bin_hz = sr_f / fft_len_f;

    // Exact Hann sidelobe magnitude at Δf = 0.5 * F0 for window length `win_len`.
    let u = 0.5 * (f0_hz / sr_f) * (win_len as f64);
    let hann_leakage = if (u - 1.0).abs() < 1e-6 {
        0.5
    } else {
        ((PI * u).sin() / (PI * u * (1.0 - u * u))).abs()
    };
    let sidelobe_floor = (0.75 * hann_leakage).min(0.45);

    let scales = [0.45_f64, 0.65, 0.85, 0.95, 0.98];
    let floors = [0.01_f64, 0.02, 0.05, 0.12, 0.15];
    let ceils = [0.22_f64, 0.45, 0.72, 0.92, 0.96];
    let fallbacks = [0.02_f32, 0.05, 0.12, 0.25, 0.45];

    let measured_bands = if is_fullband { AP_BANDS } else { 4 };
    let mut ap = [1.0_f32; AP_BANDS];
    for band in 0..measured_bands {
        let (f_lo, f_hi) = AP_BAND_EDGES_HZ[band];
        let h_start = ((f_lo / f0_hz).ceil() as usize).max(1);
        let h_end = ((f_hi / f0_hz).floor() as usize).max(h_start);

        let mut sum_peak = 0.0_f64;
        let mut sum_trough = 0.0_f64;

        for h in h_start..=h_end {
            let f_peak = (h as f64) * f0_hz;
            let f_trough = ((h as f64) + 0.5) * f0_hz;
            if f_peak > nyquist_hz - bin_hz {
                break;
            }
            let p_bin = f_peak / bin_hz;
            let peak = interp_spec_bin(mag, p_bin)
                .max(interp_spec_bin(mag, p_bin - 0.35))
                .max(interp_spec_bin(mag, p_bin + 0.35));

            let trough_freq = if f_trough <= nyquist_hz {
                f_trough
            } else {
                ((h as f64) - 0.5) * f0_hz
            };
            let t_bin = trough_freq / bin_hz;
            let trough = interp_spec_bin(mag, t_bin)
                .min(interp_spec_bin(mag, t_bin - 0.35))
                .min(interp_spec_bin(mag, t_bin + 0.35));

            sum_peak += peak;
            sum_trough += trough;
        }

        if sum_peak > 1e-12 {
            let ratio = (sum_trough / sum_peak).clamp(0.0, 1.0);
            let ap_raw = (ratio - sidelobe_floor).clamp(0.0, 1.0);
            ap[band] = (ap_raw * scales[band]).clamp(floors[band], ceils[band]) as f32;
        } else {
            ap[band] = fallbacks[band];
        }
    }

    if !is_fullband {
        ap[4] = (ap[3] * 1.15).clamp(0.18, 0.96);
    }

    ap
}

/// Reusable scratch buffers for zero-allocation frame analysis (`512`-pt or `1024`-pt).
struct AnalysisScratch {
    fft_re: Vec<f64>,
    fft_im: Vec<f64>,
    power: Vec<f64>,
    p_smooth: Vec<f64>,
    mag: Vec<f64>,
    log_mag: Vec<f64>,
}

impl AnalysisScratch {
    fn new(fft_size: usize) -> Self {
        let spec_bins = fft_size / 2 + 1;
        Self {
            fft_re: vec![0.0; fft_size],
            fft_im: vec![0.0; fft_size],
            power: vec![0.0; spec_bins],
            p_smooth: vec![0.0; spec_bins],
            mag: vec![0.0; spec_bins],
            log_mag: vec![0.0; spec_bins],
        }
    }
}

/// Extracts `CheapTrick` `mcep` and calibrated 5-band D4C `ap` for a single `16 kHz` or `32 kHz` frame.
fn analyze_single_frame_world(
    x: &[f64],
    center: usize,
    voiced: bool,
    f0: f64,
    rms: f64,
    analysis_sr: u32,
    scratch: &mut AnalysisScratch,
) -> AcousticFrame {
    let is_fullband = analysis_sr >= 24_000;
    let sr_f = if is_fullband {
        FULLBAND_SR_F64
    } else {
        ANALYSIS_SR_F64
    };
    let fft_size = scratch.fft_re.len();
    let spec_bins = scratch.power.len();
    let bin_hz = sr_f / (fft_size as f64);

    let win_len = if is_fullband {
        if voiced {
            (3.0 * sr_f / f0).round().clamp(256.0, 1024.0) as usize
        } else {
            512usize
        }
    } else if voiced {
        (3.0 * sr_f / f0).round().clamp(128.0, 512.0) as usize
    } else {
        256usize
    };
    let half_win = win_len / 2;

    scratch.fft_re.fill(0.0);
    scratch.fft_im.fill(0.0);
    let mut w_energy = 0.0_f64;
    for (n, slot) in scratch.fft_re.iter_mut().enumerate().take(win_len) {
        let w = 0.5 * (1.0 - (TAU * ((n as f64) + 0.5) / (win_len as f64)).cos());
        w_energy += w * w;
        *slot = sample_zero_padded(x, center, n, half_win) * w;
    }
    let inv_w_energy = if w_energy > 1e-18 {
        1.0 / w_energy
    } else {
        1.0
    };

    fft_in_place(&mut scratch.fft_re, &mut scratch.fft_im);

    for k in 0..spec_bins {
        let p_raw = scratch.fft_re[k] * scratch.fft_re[k] + scratch.fft_im[k] * scratch.fft_im[k];
        scratch.power[k] = p_raw * inv_w_energy;
        scratch.mag[k] = p_raw.sqrt();
    }

    let half_bins = if voiced { f0 / (2.0 * bin_hz) } else { 2.0 };
    boxcar_smooth_spectrum(&scratch.power, half_bins, &mut scratch.p_smooth);
    for k in 0..spec_bins {
        scratch.log_mag[k] = 0.5 * (scratch.p_smooth[k] + 1e-12).ln();
    }

    let mcep = log_spectrum_to_mcep_for_sr(&scratch.log_mag, analysis_sr);
    let ap = if voiced {
        estimate_d4c_ap_bands(&scratch.mag, f0, win_len, analysis_sr)
    } else {
        [1.0_f32; AP_BANDS]
    };

    AcousticFrame {
        mcep,
        ap,
        f0_hz: if voiced { f0 as f32 } else { 0.0 },
        log_energy: rms.max(1e-6).ln() as f32,
        voiced,
        tilt_db: 0.0,
    }
}

/// Internal sample-rate geometry for the dual `16 kHz` (`512`-pt) / `32 kHz` (`1024`-pt) core.
#[derive(Clone, Copy)]
struct CoreConfig {
    sr: u32,
    sr_f64: f64,
    nyquist_hz: f64,
    fft_size: usize,
    spec_bins: usize,
    hop_samples: usize,
    pre_pad: usize,
    bin_hz: f64,
    is_fullband: bool,
}

impl CoreConfig {
    #[inline]
    fn from_sr(sample_rate: u32) -> Self {
        if sample_rate >= 24_000 {
            Self {
                sr: FULLBAND_ANALYSIS_SR_HZ,
                sr_f64: FULLBAND_SR_F64,
                nyquist_hz: FULLBAND_NYQUIST_HZ,
                fft_size: FULLBAND_FFT_SIZE,
                spec_bins: FULLBAND_SPEC_BINS,
                hop_samples: FRAME_HOP_SAMPLES_32K,
                pre_pad: PULSE_PRE_PAD_32K,
                bin_hz: BIN_HZ,
                is_fullband: true,
            }
        } else {
            Self {
                sr: ANALYSIS_SR_HZ,
                sr_f64: ANALYSIS_SR_F64,
                nyquist_hz: NYQUIST_HZ,
                fft_size: VOCODER_FFT_SIZE,
                spec_bins: VOCODER_SPEC_BINS,
                hop_samples: FRAME_HOP_SAMPLES_16K,
                pre_pad: PULSE_PRE_PAD_16K,
                bin_hz: BIN_HZ,
                is_fullband: false,
            }
        }
    }
}

/// Applies gentle 3-frame smoothing of voiced aperiodicity within contiguous voiced islands.
fn smooth_voiced_ap_track(frames: &mut [AcousticFrame]) {
    if frames.len() < 3 {
        return;
    }
    let orig_ap: Vec<[f32; AP_BANDS]> = frames.iter().map(|f| f.ap).collect();
    for i in 1..(frames.len() - 1) {
        if frames[i].voiced && frames[i - 1].voiced && frames[i + 1].voiced {
            for b in 0..AP_BANDS {
                frames[i].ap[b] =
                    0.25 * orig_ap[i - 1][b] + 0.50 * orig_ap[i][b] + 0.25 * orig_ap[i + 1][b];
            }
        }
    }
}

/// Analyzes a mono waveform into `5 ms` physical [`AcousticFrame`]s at `target_analysis_sr`
/// (`16_000 Hz` wideband `512`-pt FFT / `80`-sample hop, OR `32_000 Hz` fullband studio
/// `1024`-pt FFT / `160`-sample hop).
///
/// Always runs YIN `CMNDF` pitch tracking on the `16 kHz` low-passed stream for accuracy and speed,
/// then runs Morise `CheapTrick`, 5-band D4C aperiodicity, and `20 ms` Hann RMS at the target
/// analysis rate.
#[must_use]
pub fn analyze_wav_world_for_sr(
    samples: &[f32],
    sample_rate: u32,
    f0_min_hz: f32,
    f0_max_hz: f32,
    target_analysis_sr: u32,
) -> Vec<AcousticFrame> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }

    let core = CoreConfig::from_sr(target_analysis_sr);
    let rms_win_len = if core.is_fullband { 640usize } else { 320usize };

    let f0_min = f64::from(f0_min_hz.clamp(40.0, 500.0));
    let f0_max = f64::from(f0_max_hz).clamp(f0_min + 10.0, 800.0);

    let raw_f64: Vec<f64> = samples
        .iter()
        .map(|&s| if s.is_finite() { f64::from(s) } else { 0.0 })
        .collect();
    let x_core = if sample_rate == core.sr {
        raw_f64
    } else {
        resample_windowed_sinc_f64(&raw_f64, sample_rate, core.sr)
    };
    if x_core.is_empty() {
        return Vec::new();
    }

    // YIN pitch tracking always runs on the 16 kHz low-passed stream (exact 2:1 alignment with 32 kHz).
    let x_16k_owned = core
        .is_fullband
        .then(|| resample_windowed_sinc_f64(&x_core, FULLBAND_ANALYSIS_SR_HZ, ANALYSIS_SR_HZ));
    let x_16k: &[f64] = x_16k_owned.as_deref().unwrap_or(&x_core);

    let num_frames = ((x_core.len() + core.hop_samples / 2) / core.hop_samples).max(1);
    let x_lp = zero_phase_lowpass_16k(x_16k, 1200.0);

    // Step D (pre-pass): per-frame 20 ms Hann RMS at target analysis rate and peak threshold (-46 dB).
    let mut rms_track = vec![0.0_f64; num_frames];
    let mut peak_rms = 0.0_f64;
    for (i, rms_slot) in rms_track.iter_mut().enumerate() {
        let center_core = i * core.hop_samples + core.hop_samples / 2;
        let rms = frame_hann_rms(&x_core, center_core, rms_win_len);
        *rms_slot = rms;
        if rms > peak_rms {
            peak_rms = rms;
        }
    }
    let rms_floor = (peak_rms * 10.0_f64.powf(-46.0 / 20.0)).max(1e-5);

    // Step A: YIN pitch and voicing detection across all frames on 16 kHz stream.
    let mut voiced_track = vec![false; num_frames];
    let mut f0_track = vec![0.0_f64; num_frames];
    let mut diff_buf = Vec::with_capacity(512);
    let mut cmndf_buf = Vec::with_capacity(512);

    for i in 0..num_frames {
        let center_16k = i * FRAME_HOP_SAMPLES_16K + FRAME_HOP_SAMPLES_16K / 2;
        if rms_track[i] <= rms_floor || frame_zcr_16k(x_16k, center_16k) >= 0.28 {
            continue;
        }
        let (f0_est, ap_yin) = yin_estimate_frame(
            &x_lp,
            center_16k,
            f0_min,
            f0_max,
            &mut diff_buf,
            &mut cmndf_buf,
        );
        if ap_yin < 0.28 && f0_est >= f0_min && f0_est <= f0_max {
            voiced_track[i] = true;
            f0_track[i] = f0_est;
        }
    }

    smooth_f0_track(&mut voiced_track, &mut f0_track);

    // Steps B & C: CheapTrick spectral envelope + 5-band D4C aperiodicity at target analysis rate.
    let mut frames = Vec::with_capacity(num_frames);
    let mut scratch = AnalysisScratch::new(core.fft_size);
    for i in 0..num_frames {
        let center_core = i * core.hop_samples + core.hop_samples / 2;
        let voiced = voiced_track[i] && f0_track[i] >= 40.0;
        let f0 = if voiced { f0_track[i] } else { 0.0 };
        frames.push(analyze_single_frame_world(
            &x_core,
            center_core,
            voiced,
            f0,
            rms_track[i],
            core.sr,
            &mut scratch,
        ));
    }

    smooth_voiced_ap_track(&mut frames);
    frames
}

/// Analyzes a mono waveform into `5 ms` (`80`-sample at `16 kHz`) physical [`AcousticFrame`]s using
/// YIN `CMNDF` pitch tracking, Morise `CheapTrick` pitch-synchronous spectral envelope extraction,
/// and calibrated 5-band D4C aperiodicity estimation.
///
/// Automatically resamples `samples` to `16_000 Hz` via anti-aliased windowed-sinc resampling if
/// `sample_rate != 16_000`.
#[must_use]
pub fn analyze_wav_world(
    samples: &[f32],
    sample_rate: u32,
    f0_min_hz: f32,
    f0_max_hz: f32,
) -> Vec<AcousticFrame> {
    analyze_wav_world_for_sr(samples, sample_rate, f0_min_hz, f0_max_hz, ANALYSIS_SR_HZ)
}

/// Computes physical speaker metadata (median voiced `F0` and mean voiced Bark-cepstrum) from
/// analyzed [`AcousticFrame`]s for an explicit `analysis_sr` (`16_000` or `32_000 Hz`).
#[must_use]
pub fn compute_speaker_meta_for_sr(
    frames: &[AcousticFrame],
    name: &str,
    is_female: bool,
    tract_length_cm: f32,
    analysis_sr: u32,
) -> BankSpeakerMeta {
    let mut voiced_f0 = Vec::new();
    let mut mcep_sum = [0.0_f64; MCEP_ORDER];
    let mut voiced_count = 0usize;

    for frame in frames {
        if frame.voiced && frame.f0_hz.is_finite() && frame.f0_hz > 35.0 {
            voiced_f0.push(frame.f0_hz);
            for (sum, &c) in mcep_sum.iter_mut().zip(frame.mcep.iter()) {
                if c.is_finite() {
                    *sum += f64::from(c);
                }
            }
            voiced_count += 1;
        }
    }

    let base_f0_hz = if voiced_f0.is_empty() {
        if is_female { 195.0 } else { 115.0 }
    } else {
        voiced_f0.sort_by(f32::total_cmp);
        voiced_f0[voiced_f0.len() / 2]
    };

    let mut mean_mcep = [0.0_f32; MCEP_ORDER];
    if voiced_count > 0 {
        let inv = 1.0 / (voiced_count as f64);
        for (dst, &sum) in mean_mcep.iter_mut().zip(mcep_sum.iter()) {
            *dst = (sum * inv) as f32;
        }
    }

    let sample_rate = if analysis_sr >= 24_000 {
        FULLBAND_ANALYSIS_SR_HZ
    } else {
        ANALYSIS_SR_HZ
    };

    BankSpeakerMeta {
        name: String::from(name),
        is_female,
        base_f0_hz,
        tract_length_cm: tract_length_cm.clamp(8.0, 40.0),
        sample_rate,
        mean_mcep,
    }
}

/// Computes physical speaker metadata (median voiced `F0` and mean voiced Bark-cepstrum) from
/// `16 kHz`-analyzed [`AcousticFrame`]s.
#[must_use]
pub fn compute_speaker_meta(
    frames: &[AcousticFrame],
    name: &str,
    is_female: bool,
    tract_length_cm: f32,
) -> BankSpeakerMeta {
    compute_speaker_meta_for_sr(frames, name, is_female, tract_length_cm, ANALYSIS_SR_HZ)
}

/// Smooth cubic Hermite step in `[0.0, 1.0]` with bounded derivative `<= 1.5`.
#[inline]
fn smoothstep(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes the primary uniform vocal-tract length + gas sound-speed + larynx-height scale factor.
#[inline]
fn fant_base_scale(
    source: &BankSpeakerMeta,
    target: &SpeakerProfile,
    accent: ArticulatorySetting,
) -> f64 {
    let src_len = f64::from(source.tract_length_cm.clamp(8.0, 40.0));
    let tgt_len = f64::from(target.anatomy.tract_length_cm.clamp(8.0, 40.0));
    let gas_c = f64::from(
        target
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0),
    );
    let acc = accent.clamped();
    let larynx_eff =
        f64::from((target.anatomy.larynx_height + 0.75 * acc.larynx_bias).clamp(-1.5, 1.5));
    ((src_len / tgt_len) * (gas_c / 35_000.0) * (1.0 + 0.085 * larynx_eff)).clamp(0.25, 3.5)
}

/// Internal non-uniform Fant VTLN frequency warp supporting arbitrary `nyquist_hz`
/// (`8_000 Hz` for `16 kHz` wideband and `16_000 Hz` for `32 kHz` fullband).
fn warp_fant_vtln_hz_nyquist(
    out_freq_hz: f32,
    nyquist_hz: f64,
    source: &BankSpeakerMeta,
    target: &SpeakerProfile,
    bio: BiometricState,
    accent: ArticulatorySetting,
) -> f32 {
    if !out_freq_hz.is_finite() || out_freq_hz <= 0.0 {
        return 0.0;
    }
    let f = f64::from(out_freq_hz).clamp(0.0, nyquist_hz);
    let bio_c = bio.clamped();
    let acc = accent.clamped();

    let base_scale = fant_base_scale(source, target, acc);

    // Smooth log-frequency coordinate guarantees bounded `f * d(ln scale)/df < 0.7 < 1.0`
    // (provably strictly monotonic for all valid anatomical combinations).
    let u = ((f + 200.0) / 200.0).ln();
    let t1 = smoothstep((u - 1.29) / 1.0); // Low -> Mid transition centered around 1.0 kHz
    let t2 = smoothstep((u - 2.50) / 1.0); // Mid -> High transition centered around 3.8 kHz
    let w_low = 1.0 - t1;
    let w_high = t2;
    let w_mid = (t1 - t2).max(0.0);

    let ref_pharynx = if source.is_female { 0.45 } else { 0.50 };
    let delta_pharynx = f64::from(target.anatomy.pharynx_ratio - ref_pharynx);
    let lip_eff = f64::from(target.anatomy.lip_protrusion_bias + acc.lip_rounding_bias);
    let e = target.anatomy.tract_eigenmodes;

    // Low F1 cavity (< 1.0 kHz): pharynx ratio, jaw clench/aperture, lip protrusion.
    let d_low = (-0.25 * delta_pharynx - 0.14 * f64::from(bio_c.jaw_clench)
        + 0.10 * f64::from(acc.jaw_bias)
        - 0.055 * lip_eff
        - 0.05 * f64::from(e[1]))
    .clamp(-0.22, 0.22);

    // Mid F2/F3 cavity (1.0-3.8 kHz): palatal vault, tongue fronting/backing, lips, eigenmodes.
    let d_mid = (0.055 * f64::from(target.anatomy.palatal_vault)
        + 0.09 * f64::from(target.anatomy.tongue_fronting_bias)
        - 0.085 * f64::from(acc.tongue_backing)
        - 0.075 * lip_eff
        + 0.06 * f64::from(e[0])
        - 0.04 * f64::from(e[1])
        + 0.07 * f64::from(e[2])
        + 0.05 * f64::from(e[3]))
    .clamp(-0.22, 0.22);

    // High 3.8+ kHz sibilant/air region: smoothly anchors to base_scale + dentition sharpness.
    let d_high = (0.07 * f64::from(target.anatomy.sibilant_sharpness)).clamp(-0.20, 0.20);

    let log_delta = w_low * d_low + w_mid * d_mid + w_high * d_high;
    let effective_scale = base_scale * log_delta.exp();

    (f / effective_scale).clamp(0.0, nyquist_hz) as f32
}

/// Non-uniform Fant vocal-tract length normalization (VTLN) frequency warp.
///
/// Maps an output frequency `out_freq_hz` (`0..=8_000 Hz`) smoothly and monotonically back to the
/// corresponding source corpus frequency (`0..=8_000 Hz`).
///
/// - Exact identity (`f_src == out_freq_hz`) when `target` matches `source` anatomy and
///   `bio`/`accent` are neutral.
/// - Longer vocal tract or denser gas (e.g. `SF₆`) yields `effective_scale < 1.0` -> `f_src > f_out`
///   -> formants shift **downward**.
/// - Shorter vocal tract or lighter gas (e.g. `Helium`) yields `effective_scale > 1.0` -> `f_src < f_out`
///   -> formants shift **upward**.
#[must_use]
pub fn warp_fant_vtln_hz(
    out_freq_hz: f32,
    source: &BankSpeakerMeta,
    target: &SpeakerProfile,
    bio: BiometricState,
    accent: ArticulatorySetting,
) -> f32 {
    warp_fant_vtln_hz_nyquist(out_freq_hz, NYQUIST_HZ, source, target, bio, accent)
}

/// Configuration options for WORLD-style pitch-synchronous spectral resynthesis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VocoderSynthOptions {
    /// Target output audio sample rate in Hz (e.g., `16_000`, `44_100`, `48_000`).
    pub sample_rate: u32,
    /// Deterministic PRNG seed for aperiodic excitation and biological micro-fluctuations.
    pub seed: u64,
    /// Kargyraa / ventricular-fold subharmonic depth (`0.0..=1.0`, alternating `F0/2` pulse modulation).
    pub kargyraa_depth: f32,
    /// Optional dual-source syrinx secondary oscillator frequency ratio (`0.0` = disabled).
    pub syrinx_ratio: f32,
    /// Optional tri-source syrinx tertiary oscillator frequency ratio (`0.0` = disabled).
    pub syrinx_second_ratio: f32,
    /// Optional Tuvan Sygyt / overtone-lock narrowband resonant peak frequency in Hz.
    pub overtone_lock_hz: Option<f32>,
    /// Resonance boost strength for `overtone_lock_hz` (`0.0..=1.0`).
    pub overtone_lock_strength: f32,
}

impl Default for VocoderSynthOptions {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            seed: 42,
            kargyraa_depth: 0.0,
            syrinx_ratio: 0.0,
            syrinx_second_ratio: 0.0,
            overtone_lock_hz: None,
            overtone_lock_strength: 0.0,
        }
    }
}

/// Samples a slice of `5 ms` [`AcousticFrame`]s cleanly at a continuous core sample position.
#[inline]
fn sample_frame_at_core(
    frames: &[AcousticFrame],
    sample_pos: f64,
    hop_samples: usize,
) -> AcousticFrame {
    if frames.len() == 1 {
        return frames[0];
    }
    let hop_f = hop_samples as f64;
    let u = (sample_pos - hop_f * 0.5) / hop_f;
    if u <= 0.0 {
        return frames[0];
    }
    let max_u = (frames.len() - 1) as f64;
    if u >= max_u {
        return frames[frames.len() - 1];
    }
    let i0 = u.floor() as usize;
    let frac = (u - (i0 as f64)) as f32;
    frames[i0].lerp(&frames[i0 + 1], frac)
}

/// Evaluates smoothly interpolated continuous aperiodicity at `freq_hz` from the 5 D4C bands.
#[inline]
fn eval_smooth_ap(ap: &[f32; AP_BANDS], freq_hz: f64, breath_delta: f64) -> f64 {
    let raw = if freq_hz <= AP_BAND_CENTERS_HZ[0] {
        f64::from(ap[0])
    } else if freq_hz >= AP_BAND_CENTERS_HZ[AP_BANDS - 1] {
        f64::from(ap[AP_BANDS - 1])
    } else {
        let mut val = f64::from(ap[0]);
        for b in 0..(AP_BANDS - 1) {
            let f0 = AP_BAND_CENTERS_HZ[b];
            let f1 = AP_BAND_CENTERS_HZ[b + 1];
            if freq_hz >= f0 && freq_hz <= f1 {
                let w = (freq_hz - f0) / (f1 - f0);
                val = f64::from(ap[b]) * (1.0 - w) + f64::from(ap[b + 1]) * w;
                break;
            }
        }
        val
    };
    let hf_weight = ((freq_hz - 600.0) / 3400.0).clamp(0.15, 1.0);
    (raw + breath_delta * 0.45 * hf_weight).clamp(0.005, 0.98)
}

/// Per-utterance spectral sculpting scalar parameters used to build [`VocoderSculptLut`].
#[derive(Clone, Copy)]
struct SculptParams {
    base_scale: f64,
    eff_delta_rd: f64,
    delta_twang: f64,
    delta_chest: f64,
    cong: f64,
    nasal_bias: f64,
    has_eq: bool,
    lock_hz: Option<f64>,
    lock_strength: f64,
    is_identity_copy: bool,
    hp_knee_hz: f64,
}

impl SculptParams {
    fn eval_bin(&self, f_out: f64, core: CoreConfig, timbre_eq_db: &[f32; 8]) -> f64 {
        let mut delta = 0.0_f64;

        if !self.is_identity_copy {
            if core.is_fullband {
                // Fullband 32 kHz studio banks already contain genuine 8-16 kHz air, but close-mic
                // audiobook recordings still carry mild <140 Hz proximity boom and a ~2.5 dB
                // broadcast-presence dip relative to Neumann U87 studio speech.
                if f_out < self.hp_knee_hz {
                    let t_hp = smoothstep(1.0 - f_out / self.hp_knee_hz);
                    delta -= 0.62 * t_hp;
                }
                let clarity_bell = (-0.5 * ((f_out - 2650.0) / 1150.0).powi(2)).exp();
                delta += 0.26 * clarity_bell;
            } else {
                // Studio de-boom + presence contour for 16 kHz close-mic corpus banks.
                if f_out < self.hp_knee_hz {
                    let t_hp = smoothstep(1.0 - f_out / self.hp_knee_hz);
                    delta -= 0.72 * t_hp;
                }
                let clarity_bell = (-0.5 * ((f_out - 2550.0) / 1100.0).powi(2)).exp();
                delta += 0.30 * clarity_bell;
            }
        }

        // Gentle HF attenuation past warped Nyquist when lengthening tract / using dense gas.
        if self.base_scale < 0.98 && f_out > core.nyquist_hz * self.base_scale {
            delta -= 1.2 * (f_out / (core.nyquist_hz * self.base_scale)).ln();
        }

        // Fant Rd spectral tilt delta above 400 Hz.
        if self.eff_delta_rd != 0.0 {
            let oct = (f_out.max(400.0) / 400.0).log2();
            delta += (-0.28 * self.eff_delta_rd) * oct;
        }

        // Epilarynx twang cluster (2.6-3.4 kHz).
        if self.delta_twang.abs() > 1e-4 {
            let bell = (-0.5 * ((f_out - 3000.0) / 420.0).powi(2)).exp();
            delta += (0.75 * self.delta_twang) * bell;
        }

        // Chest / subglottal warmth shelf (120-240 Hz).
        if self.delta_chest.abs() > 1e-4 {
            let bell = (-0.5 * ((f_out - 175.0) / 70.0).powi(2)).exp();
            delta += (0.60 * self.delta_chest) * bell;
        }

        // Sinus congestion hyponasal damping.
        if self.cong > 1e-4 {
            let low_damp = (-0.5 * ((f_out - 340.0) / 140.0).powi(2)).exp();
            let mid_notch = (-0.5 * ((f_out - 1200.0) / 280.0).powi(2)).exp();
            delta -= (0.45 * low_damp + 0.55 * mid_notch) * self.cong;
        }

        // Mild permanent nasal mask coupling coloration when biased away from zero.
        if self.nasal_bias.abs() > 0.05 {
            let mask_bell = (-0.5 * ((f_out - 280.0) / 110.0).powi(2)).exp();
            let antires = (-0.5 * ((f_out - 950.0) / 190.0).powi(2)).exp();
            delta += (0.30 * mask_bell - 0.25 * antires) * self.nasal_bias;
        }

        // Optional 8-band LTAS timbre EQ profile.
        if self.has_eq {
            let db_to_neper = 10.0_f64.ln() / 20.0;
            for (band, &db) in timbre_eq_db.iter().enumerate() {
                if db.abs() <= 1e-4 {
                    continue;
                }
                let center = TIMBRE_EQ_CENTERS_HZ[band];
                let sigma = (center * 0.42).max(80.0);
                let bell = (-0.5 * ((f_out - center) / sigma).powi(2)).exp();
                delta += f64::from(db) * db_to_neper * bell;
            }
        }

        // Optional Tuvan Sygyt overtone-lock resonant narrowband peak.
        if let Some(lhz) = self.lock_hz
            && self.lock_strength > 1e-4
        {
            let bell = (-0.5 * ((f_out - lhz) / 65.0).powi(2)).exp();
            delta += (1.8 * self.lock_strength) * bell;
        }

        delta
    }
}

/// Precomputed per-utterance VTLN warp map, sculpting contour, and tilt curve across all FFT bins.
struct VocoderSculptLut {
    core: CoreConfig,
    warped_src_hz: Vec<f32>,
    sculpt_log_delta: Vec<f64>,
    unvoiced_hf_tame: Vec<f64>,
    tilt_curve: Vec<f64>,
    breath_delta: f64,
    is_identity_copy: bool,
}

impl VocoderSculptLut {
    fn new(
        core: CoreConfig,
        source: &BankSpeakerMeta,
        target: &SpeakerProfile,
        bio: BiometricState,
        accent: ArticulatorySetting,
        options: VocoderSynthOptions,
    ) -> Self {
        let bio_c = bio.clamped();
        let acc = accent.clamped();

        let ref_rd = if source.is_female { 0.98 } else { 0.72 };
        let delta_rd = f64::from((target.habits.glottal_rd - ref_rd).clamp(-1.5, 1.8));
        // Ignore tiny default male Rd discrepancy (< 0.04) so neutral copy-synthesis stays transparent.
        let eff_delta_rd = if delta_rd.abs() < 0.04 { 0.0 } else { delta_rd };

        let ref_twang = if source.is_female { 0.20 } else { 0.24 };
        let ref_chest = if source.is_female { 0.24 } else { 0.28 };
        let ref_breath = if source.is_female { 0.085 } else { 0.05 };
        let raw_breath_delta =
            f64::from((target.habits.breathiness - ref_breath).clamp(-0.15, 0.6));
        let breath_delta = if raw_breath_delta.abs() < 0.015 {
            0.0
        } else {
            raw_breath_delta
        };

        let is_identity_copy = target.name.starts_with("copy:") || target.name == "copy-ref";
        let is_own_speaker_bank = !target.name.is_empty()
            && !source.name.is_empty()
            && (source.name == target.name
                || target.name.strip_prefix("clone:") == Some(source.name.as_str()));
        let skip_bank_recolor = is_identity_copy || is_own_speaker_bank;
        let params = SculptParams {
            base_scale: fant_base_scale(source, target, acc),
            eff_delta_rd: if is_own_speaker_bank {
                0.0
            } else {
                eff_delta_rd
            },
            delta_twang: if is_own_speaker_bank {
                0.0
            } else {
                f64::from((target.anatomy.epilarynx_twang - ref_twang).clamp(-0.5, 1.0))
            },
            delta_chest: if is_own_speaker_bank {
                0.0
            } else {
                f64::from((target.anatomy.chest_resonance - ref_chest).clamp(-0.5, 0.8))
            },
            cong: f64::from(bio_c.sinus_congestion),
            nasal_bias: f64::from(target.anatomy.nasal_coupling_bias + acc.nasal_bias),
            has_eq: !is_own_speaker_bank
                && target
                    .anatomy
                    .timbre_eq_db
                    .iter()
                    .any(|&db| db.abs() > 1e-4),
            lock_hz: options.overtone_lock_hz.map(f64::from),
            lock_strength: f64::from(options.overtone_lock_strength.clamp(0.0, 1.0)),
            is_identity_copy: skip_bank_recolor,
            hp_knee_hz: f64::from(source.base_f0_hz * 0.82).clamp(68.0, 145.0),
        };
        let eff_breath_delta = if is_own_speaker_bank {
            0.0
        } else {
            breath_delta
        };

        let mut warped_src_hz = vec![0.0_f32; core.spec_bins];
        let mut sculpt_log_delta = vec![0.0_f64; core.spec_bins];
        let mut unvoiced_hf_tame = vec![0.0_f64; core.spec_bins];
        let mut tilt_curve = vec![0.0_f64; core.spec_bins];
        let sib_sharp = f64::from(target.anatomy.sibilant_sharpness.clamp(-1.0, 1.0));

        for k in 0..core.spec_bins {
            let f_out = (k as f64) * core.bin_hz;
            warped_src_hz[k] = warp_fant_vtln_hz_nyquist(
                f_out as f32,
                core.nyquist_hz,
                source,
                target,
                bio_c,
                acc,
            );
            sculpt_log_delta[k] = params.eval_bin(f_out, core, &target.anatomy.timbre_eq_db);
            tilt_curve[k] = (f_out.max(400.0) / 400.0).log2() / 2.9;

            // Fullband 32 kHz studio de-harshing shelf on unvoiced sibilants/fricatives ONLY:
            // tames bright 24 kHz enhancer overshoot above 6.2 kHz while leaving voiced studio
            // air (`0–16 kHz`), own-speaker 48 kHz studio banks, and copy-synthesis untouched.
            if core.is_fullband && !skip_bank_recolor {
                let mut uv_delta = 0.0_f64;
                if f_out > 6200.0 {
                    let oct = (f_out / 6200.0).log2();
                    uv_delta -= 1.05 * oct.powf(1.15);
                }
                if sib_sharp.abs() > 1e-4 && f_out > 4800.0 {
                    uv_delta += 0.25 * sib_sharp * smoothstep((f_out - 4800.0) / 3000.0);
                }
                unvoiced_hf_tame[k] = uv_delta;
            }
        }

        Self {
            core,
            warped_src_hz,
            sculpt_log_delta,
            unvoiced_hf_tame,
            tilt_curve,
            breath_delta: eff_breath_delta,
            is_identity_copy,
        }
    }
}

/// Reconstructs the VTLN-warped, formant-liftered, sculpted, dynamically tilted,
/// Parseval-energy-calibrated log-magnitude spectrum for a frame (`257` or `513` bins).
fn build_calibrated_log_spectrum(
    frame: &AcousticFrame,
    lut: &VocoderSculptLut,
    out_log_h: &mut [f64],
) {
    // Subtle formant-clarity liftering (`mcep[3..15]` boosted 1.05x) strictly on sculpted VOICED
    // frames to compensate for Bark-DCT smoothing so `/i, r, l/` F2/F3 formants remain crisp
    // without sharpening unvoiced sibilant/fricative hiss.
    let liftered_mcep;
    let mcep_ref: &[f32; MCEP_ORDER] = if lut.is_identity_copy || !frame.voiced {
        &frame.mcep
    } else {
        let mut boosted = frame.mcep;
        for coeff in &mut boosted[3..15] {
            *coeff *= 1.05;
        }
        liftered_mcep = boosted;
        &liftered_mcep
    };

    let (bark_buf, bark_bins) = mcep_to_bark_log_spectrum_for_sr(mcep_ref, lut.core.sr);
    let bark_log = &bark_buf[..bark_bins];

    let apply_tilt = frame.tilt_db.is_finite() && frame.tilt_db.abs() > 1e-3;
    let tilt_neper = if apply_tilt {
        f64::from(frame.tilt_db.clamp(-12.0, 12.0)) * (10.0_f64.ln() / 20.0)
    } else {
        0.0
    };

    let spec_bins = lut.core.spec_bins;
    let apply_uv_tame = !frame.voiced && lut.core.is_fullband && !lut.is_identity_copy;
    let mut raw_power_sum = 0.0_f64;
    for k in 0..spec_bins {
        let tilt_delta = if apply_tilt {
            tilt_neper * lut.tilt_curve[k]
        } else {
            0.0
        };
        let uv_delta = if apply_uv_tame {
            lut.unvoiced_hf_tame[k]
        } else {
            0.0
        };
        let val = (sample_bark_log_table_for_sr(bark_log, lut.warped_src_hz[k], lut.core.sr)
            + lut.sculpt_log_delta[k]
            + tilt_delta
            + uv_delta)
            .clamp(-20.0, 12.0);
        out_log_h[k] = val;
        let p = (2.0 * val).exp();
        raw_power_sum += if k == 0 || k == spec_bins - 1 {
            p
        } else {
            2.0 * p
        };
    }

    let raw_mean_power = (raw_power_sum / (lut.core.fft_size as f64)).max(1e-24);
    let target_power = (2.0 * f64::from(frame.log_energy.clamp(-14.0, 1.0))).exp();
    let log_gain = 0.5 * (target_power / raw_mean_power).ln();

    for slot in out_log_h.iter_mut().take(spec_bins) {
        *slot = (*slot + log_gain).clamp(-22.0, 10.0);
    }
}

/// Reusable scratch buffers for zero-allocation pitch-synchronous synthesis (`512` or `1024`-pt).
struct SynthScratch {
    log_h: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    noise_re: Vec<f64>,
    noise_im: Vec<f64>,
}

impl SynthScratch {
    fn new(core: CoreConfig) -> Self {
        Self {
            log_h: vec![0.0; core.spec_bins],
            re: vec![0.0; core.fft_size],
            im: vec![0.0; core.fft_size],
            noise_re: vec![0.0; core.fft_size],
            noise_im: vec![0.0; core.fft_size],
        }
    }
}

/// Instantaneous placement, amplitude, and mixed-phase parameters for a periodic voiced pulse.
#[derive(Clone, Copy)]
struct PeriodicPulseParams {
    t_gci: f64,
    amp_scale: f64,
    breath_delta: f64,
    glottal_disp_rad: f64,
}

/// Synthesizes a sub-sample-accurate periodic pulse via real cepstrum with optional Gilles
/// Degottex mixed-phase glottal opening dispersion (`0..1.65 kHz`) and continuous upper-harmonic
/// phase dispersion (`> 2.1 kHz`), eliminating metallic minimum-phase vocoder buzz while keeping
/// the Parseval magnitude spectrum strictly invariant across both `16 kHz` and `32 kHz` cores.
fn emit_minimum_phase_pulse(
    out_core: &mut [f64],
    scratch: &mut SynthScratch,
    core: CoreConfig,
    ap: &[f32; AP_BANDS],
    params: PeriodicPulseParams,
    hf_disp_phase: Option<&[f64]>,
) {
    let fft_size = core.fft_size;
    let spec_bins = core.spec_bins;
    let nyq = fft_size / 2;

    // 1. Build symmetric periodic log-magnitude spectrum.
    for k in 0..spec_bins {
        let f_hz = (k as f64) * core.bin_hz;
        let ap_val = eval_smooth_ap(ap, f_hz, params.breath_delta);
        let per_sq = (1.0 - ap_val * ap_val).max(1e-4);
        let log_per = scratch.log_h[k] + 0.5 * per_sq.ln();
        scratch.re[k] = log_per;
        if k > 0 && k < spec_bins - 1 {
            scratch.re[fft_size - k] = log_per;
        }
    }
    scratch.im.fill(0.0);

    // 2. Real cepstrum -> minimum-phase causal liftering.
    ifft_in_place(&mut scratch.re, &mut scratch.im);
    for c in &mut scratch.re[1..nyq] {
        *c *= 2.0;
    }
    scratch.re[(nyq + 1)..].fill(0.0);
    scratch.im.fill(0.0);

    // 3. Transform back to complex log-spectrum (log_mag + i * phi_min).
    fft_in_place(&mut scratch.re, &mut scratch.im);

    // 4. Exponentiate and apply exact sub-sample delay + Degottex mixed-phase glottal & HF dispersion.
    let t_floor = params.t_gci.floor() as usize;
    let frac = (params.t_gci - (t_floor as f64)).clamp(0.0, 1.0);
    let delay = (core.pre_pad as f64) + frac;

    let mag_dc = scratch.re[0].exp();
    scratch.re[0] = mag_dc;
    scratch.im[0] = 0.0;

    let mag_nyq = scratch.re[nyq].exp();
    scratch.re[nyq] = mag_nyq * (PI * delay).cos();
    scratch.im[nyq] = 0.0;

    let fft_size_f = fft_size as f64;
    for k in 1..nyq {
        let f_hz = (k as f64) * core.bin_hz;
        let mag = scratch.re[k].exp();
        let mut phase = scratch.im[k] - TAU * (k as f64) * delay / fft_size_f;

        // Low-frequency maximum-phase glottal opening phase curve (softens needle-spike impulse).
        if params.glottal_disp_rad > 1e-4 && f_hz < 1650.0 {
            phase -= params.glottal_disp_rad * (PI * (f_hz / 1650.0)).sin();
        }
        // Continuous upper-harmonic phase dispersion (`> 2.1 kHz`, unitary allpass `|e^{i*phi}| = 1`).
        if let Some(disp) = hf_disp_phase
            && f_hz > 2100.0
        {
            let ap_val = eval_smooth_ap(ap, f_hz, params.breath_delta);
            let w_hi = smoothstep((f_hz - 2100.0) / 3600.0) * (0.35 + 0.55 * ap_val);
            phase += w_hi * disp[k];
        }

        let (s, c) = phase.sin_cos();
        let r_val = mag * c;
        let i_val = mag * s;
        scratch.re[k] = r_val;
        scratch.im[k] = i_val;
        scratch.re[fft_size - k] = r_val;
        scratch.im[fft_size - k] = -i_val;
    }

    // 5. Inverse FFT -> real minimum-phase impulse response shifted to `pre_pad + frac`.
    ifft_in_place(&mut scratch.re, &mut scratch.im);

    // Smooth 0.5 ms lead-in on pre-cursor samples and 2.0 ms tail fade.
    let lead_in = core.pre_pad / 2;
    let lead_in_f = lead_in as f64;
    for (n, slot) in scratch.re.iter_mut().enumerate().take(lead_in) {
        let fade = 0.5 * (1.0 - (PI * ((n as f64) + 0.5) / lead_in_f).cos());
        *slot *= fade;
    }
    let tail_len = if core.is_fullband { 64usize } else { 32usize };
    let tail_start = fft_size - tail_len;
    let tail_len_f = tail_len as f64;
    for i in 0..tail_len {
        let fade = f64::midpoint(1.0, (PI * ((i as f64) + 1.0) / tail_len_f).cos());
        scratch.re[tail_start + i] *= fade;
    }

    // 6. Overlap-add into output buffer centered on `t_floor - pre_pad`.
    let out_len = out_core.len();
    for (n, &sample) in scratch.re.iter().enumerate() {
        let pos = t_floor + n;
        if pos >= core.pre_pad {
            let idx = pos - core.pre_pad;
            if idx < out_len {
                out_core[idx] += sample * params.amp_scale;
            }
        }
    }
}

/// Instantaneous placement and gain parameters for an aperiodic voiced excitation pulse.
#[derive(Clone, Copy)]
struct AperiodicPulseParams {
    t_gci: f64,
    t0_samples: f64,
    gain_mod: f64,
    breath_delta: f64,
}

/// Synthesizes a phase-randomized voiced aperiodic pulse via frequency-domain white-noise
/// convolution, applies a `2*T0` energy-normalized Hann window, and overlap-adds at `t_gci`.
fn emit_voiced_aperiodic_pulse(
    out_core: &mut [f64],
    scratch: &mut SynthScratch,
    core: CoreConfig,
    ap: &[f32; AP_BANDS],
    params: AperiodicPulseParams,
    rng: &mut Rng,
) {
    let fft_size = core.fft_size;
    let nyq = fft_size / 2;

    // Unit-RMS white noise (`uniform [-1, 1]` has std = 1/sqrt(3)).
    for s in &mut scratch.noise_re {
        *s = f64::from(rng.next_bipolar()) * SQRT_3;
    }
    scratch.noise_im.fill(0.0);
    fft_in_place(&mut scratch.noise_re, &mut scratch.noise_im);

    // Multiply by `exp(log_h[k]) * ap(f)` with Hermitian symmetry.
    let mag0 = scratch.log_h[0].exp() * eval_smooth_ap(ap, 0.0, params.breath_delta);
    scratch.noise_re[0] *= mag0;
    scratch.noise_im[0] = 0.0;

    let mag_nyq =
        scratch.log_h[nyq].exp() * eval_smooth_ap(ap, core.nyquist_hz, params.breath_delta);
    scratch.noise_re[nyq] *= mag_nyq;
    scratch.noise_im[nyq] = 0.0;

    for k in 1..nyq {
        let f_hz = (k as f64) * core.bin_hz;
        let mag = scratch.log_h[k].exp() * eval_smooth_ap(ap, f_hz, params.breath_delta);
        scratch.noise_re[k] *= mag;
        scratch.noise_im[k] *= mag;
        scratch.noise_re[fft_size - k] = scratch.noise_re[k];
        scratch.noise_im[fft_size - k] = -scratch.noise_im[k];
    }

    ifft_in_place(&mut scratch.noise_re, &mut scratch.noise_im);

    let (min_win, max_win) = if core.is_fullband {
        (128.0, 640.0)
    } else {
        (64.0, 320.0)
    };
    let win_len = (2.0 * params.t0_samples).round().clamp(min_win, max_win) as usize;
    let half = win_len / 2;
    let win_len_f = win_len as f64;
    let mut w_energy = 0.0_f64;
    for n in 0..win_len {
        let w = 0.5 * (1.0 - (TAU * ((n as f64) + 0.5) / win_len_f).cos());
        w_energy += w * w;
    }
    let norm = (params.t0_samples / w_energy.max(1e-12)).sqrt() * params.gain_mod;

    let center_out = params.t_gci.round() as usize;
    let src_start = nyq - half;
    let out_len = out_core.len();
    for n in 0..win_len {
        let w = 0.5 * (1.0 - (TAU * ((n as f64) + 0.5) / win_len_f).cos());
        let pos = center_out + n;
        if pos >= half {
            let idx = pos - half;
            if idx < out_len {
                out_core[idx] += scratch.noise_re[src_start + n] * w * norm;
            }
        }
    }
}

/// Synthesizes a `10 ms` (`160`-sample at `16 kHz` or `320`-sample at `32 kHz`, 50% overlap
/// exact power-COLA) unvoiced noise frame.
fn emit_unvoiced_frame(
    out_core: &mut [f64],
    scratch: &mut SynthScratch,
    core: CoreConfig,
    center_out: usize,
    rng: &mut Rng,
) {
    let fft_size = core.fft_size;
    let nyq = fft_size / 2;
    let uv_half = core.hop_samples;
    let uv_win = uv_half * 2;
    let uv_win_f = uv_win as f64;

    for s in &mut scratch.noise_re {
        *s = f64::from(rng.next_bipolar()) * SQRT_3;
    }
    scratch.noise_im.fill(0.0);
    fft_in_place(&mut scratch.noise_re, &mut scratch.noise_im);

    let mag0 = scratch.log_h[0].exp();
    scratch.noise_re[0] *= mag0;
    scratch.noise_im[0] = 0.0;

    let mag_nyq = scratch.log_h[nyq].exp();
    scratch.noise_re[nyq] *= mag_nyq;
    scratch.noise_im[nyq] = 0.0;

    for k in 1..nyq {
        let mag = scratch.log_h[k].exp();
        scratch.noise_re[k] *= mag;
        scratch.noise_im[k] *= mag;
        scratch.noise_re[fft_size - k] = scratch.noise_re[k];
        scratch.noise_im[fft_size - k] = -scratch.noise_im[k];
    }

    ifft_in_place(&mut scratch.noise_re, &mut scratch.noise_im);

    // Sqrt-Hann (sine) window satisfies `w(t)^2 + w(t + hop)^2 == 1.0` identically for
    // incoherent noise overlap-add, delivering zero 200 Hz flutter on crisp `/s, f, sh/`.
    let src_start = nyq - uv_half;
    let out_len = out_core.len();
    for n in 0..uv_win {
        let w = (PI * ((n as f64) + 0.5) / uv_win_f).sin();
        let pos = center_out + n;
        if pos >= uv_half {
            let idx = pos - uv_half;
            if idx < out_len {
                out_core[idx] += scratch.noise_re[src_start + n] * w;
            }
        }
    }
}

/// Adds an auxiliary syrinx periodic voice at frequency multiplier `ratio` over voiced islands.
fn render_syrinx_voice(
    out_core: &mut [f64],
    frames: &[AcousticFrame],
    lut: &VocoderSculptLut,
    scratch: &mut SynthScratch,
    ratio: f64,
    gain: f64,
) {
    let core = lut.core;
    let step_unvoiced = if core.is_fullband { 32.0 } else { 16.0 };
    let total = out_core.len() as f64;
    let mut t_pos = 0.0_f64;
    while t_pos < total {
        let frame = sample_frame_at_core(frames, t_pos, core.hop_samples);
        if !frame.voiced || frame.f0_hz < 40.0 || frame.log_energy < -12.5 {
            t_pos += step_unvoiced;
            continue;
        }
        let f0_syr = (f64::from(frame.f0_hz) * ratio).clamp(40.0, 950.0);
        let t0 = core.sr_f64 / f0_syr;
        build_calibrated_log_spectrum(&frame, lut, &mut scratch.log_h);
        emit_minimum_phase_pulse(
            out_core,
            scratch,
            core,
            &frame.ap,
            PeriodicPulseParams {
                t_gci: t_pos,
                amp_scale: t0.sqrt() * gain,
                breath_delta: lut.breath_delta,
                glottal_disp_rad: 0.0,
            },
            None,
        );
        t_pos += t0;
    }
}

/// Adds subtle, energy-matched `8–14 kHz` studio air sheen strictly on high-energy unvoiced
/// sibilants and fricatives when upsampling `16 kHz` banks to `>= 32_000 Hz` (strictly zero
/// energy on vowels!).
fn apply_unvoiced_hf_extension(
    signal: &mut [f64],
    frames: &[AcousticFrame],
    lut: &VocoderSculptLut,
    sibilant_sharpness: f32,
    out_sr: u32,
    rng: &mut Rng,
) {
    if out_sr < 32_000 || signal.is_empty() || frames.is_empty() {
        return;
    }

    let sr_f = f64::from(out_sr);
    let f_center = (10_800.0_f64).min(sr_f * 0.36);
    let q = 1.8_f64;
    let omega = TAU * f_center / sr_f;
    let alpha = omega.sin() / (2.0 * q);
    let cos_w = omega.cos();
    let inv_a0 = 1.0 / (1.0 + alpha);
    let b0 = alpha * inv_a0;
    let b2 = -alpha * inv_a0;
    let a1 = (-2.0 * cos_w) * inv_a0;
    let a2 = (1.0 - alpha) * inv_a0;

    // Normalize bandpass filter noise RMS to unity (`sqrt(fs / (pi * BW))`).
    let bw_hz = f_center / q;
    let bp_rms_comp = (sr_f / (PI * bw_hz)).sqrt();

    let sharpness_gain =
        (1.0 + 0.35 * f64::from(sibilant_sharpness.clamp(-1.0, 1.0))).clamp(0.5, 1.5);
    let mut frame_hf_rms = vec![0.0_f64; frames.len()];
    let mut log_h = vec![0.0_f64; lut.core.spec_bins];

    for (i, frame) in frames.iter().enumerate() {
        if frame.voiced || frame.log_energy < -6.8 {
            continue;
        }
        build_calibrated_log_spectrum(frame, lut, &mut log_h);
        let mut p_total = 0.0_f64;
        let mut p_hi = 0.0_f64;
        for (k, &lh) in log_h.iter().enumerate() {
            let p = (2.0 * lh).exp();
            let w = if k == 0 || k == lut.core.spec_bins - 1 {
                1.0
            } else {
                2.0
            };
            p_total += w * p;
            if (k as f64) * lut.core.bin_hz >= 4500.0 {
                p_hi += w * p;
            }
        }
        let hf_ratio = (p_hi / p_total.max(1e-24)).sqrt();
        if hf_ratio > 0.34 {
            let rms = f64::from(frame.log_energy).exp();
            let gate = ((hf_ratio - 0.34) / 0.66).clamp(0.0, 1.0);
            frame_hf_rms[i] = 0.18 * rms * hf_ratio * gate * sharpness_gain;
        }
    }

    let hop_out = sr_f * 0.005;
    let slew = 1.0 - (-1.0 / (0.003 * sr_f)).exp();
    let mut env = 0.0_f64;
    let (mut z1, mut z2) = (0.0_f64, 0.0_f64);

    for (n, sample) in signal.iter_mut().enumerate() {
        let f_idx = (((n as f64) / hop_out).floor() as usize).min(frame_hf_rms.len() - 1);
        env += (frame_hf_rms[f_idx] - env) * slew;
        if env <= 1e-7 {
            // Keep filter state decayed cleanly to zero.
            z1 *= 0.99;
            z2 *= 0.99;
            continue;
        }
        let white = f64::from(rng.next_bipolar()) * SQRT_3;
        let y = b0 * white + z1;
        z1 = -a1 * y + z2;
        z2 = b2 * white - a2 * y;
        *sample += y * bp_rms_comp * env;
    }
}

/// Pure-DSP phase-locked harmonic studio air extension (`8.2–13.5 kHz`) for voiced speech when
/// upsampling `16 kHz` acoustic banks to studio sample rates (`>= 32 kHz`).
///
/// Uses zero noise injection (strictly deterministic soft nonlinear harmonic generation derived
/// from the voice's own `3.6–7.4 kHz` upper harmonics), eliminating the `8 kHz` Nyquist cliff
/// without introducing static hiss.
fn apply_voiced_harmonic_air(signal: &mut [f64], frames: &[AcousticFrame], out_sr: u32) {
    if out_sr < 32_000 || signal.is_empty() || frames.is_empty() {
        return;
    }
    let sr_f = f64::from(out_sr);
    let make_bp = |fc: f64, q: f64| -> (f64, f64, f64, f64) {
        let w = TAU * fc.min(sr_f * 0.42) / sr_f;
        let alpha = w.sin() / (2.0 * q);
        let inv_a0 = 1.0 / (1.0 + alpha);
        (
            alpha * inv_a0,
            -alpha * inv_a0,
            (-2.0 * w.cos()) * inv_a0,
            (1.0 - alpha) * inv_a0,
        )
    };
    let src_bp = make_bp(5200.0, 1.5);
    let harm_bp = make_bp(10_200.0, 1.6);

    let hop_out = sr_f * 0.005;
    let slew = 1.0 - (-1.0 / (0.004 * sr_f)).exp();
    let mut env_voiced = 0.0_f64;
    let mut rms_src_sq = 1e-10_f64;
    let mut rms_harm_sq = 1e-12_f64;
    let env_alpha = 1.0 - (-1.0 / (0.015 * sr_f)).exp();

    let (mut src_z1, mut src_z2) = (0.0_f64, 0.0_f64);
    let (mut out_z1, mut out_z2) = (0.0_f64, 0.0_f64);

    for (n, sample) in signal.iter_mut().enumerate() {
        let x = *sample;
        let f_idx = (((n as f64) / hop_out).floor() as usize).min(frames.len() - 1);
        let frame = &frames[f_idx];
        let target_v = if frame.voiced && frame.log_energy > -9.5 {
            1.0
        } else {
            0.0
        };
        env_voiced += (target_v - env_voiced) * slew;

        // Extract upper voiced harmonics (`3.6–7.4 kHz`).
        let src_hi = src_bp.0 * x + src_z1;
        src_z1 = -src_bp.2 * src_hi + src_z2;
        src_z2 = src_bp.1 * x - src_bp.3 * src_hi;

        // Smooth phase-locked even+odd harmonic exciter -> shifts energy into `8–14 kHz`.
        let excited = src_hi * src_hi.abs() + 0.30 * src_hi * src_hi;
        let harm = harm_bp.0 * excited + out_z1;
        out_z1 = -harm_bp.2 * harm + out_z2;
        out_z2 = harm_bp.1 * excited - harm_bp.3 * harm;

        rms_src_sq += (x * x - rms_src_sq) * env_alpha;
        rms_harm_sq += (harm * harm - rms_harm_sq) * env_alpha;

        if env_voiced > 1e-4 && rms_harm_sq > 1e-16 && rms_src_sq > 1e-10 {
            let norm_harm = harm / rms_harm_sq.sqrt().max(1e-7);
            // Target ~ -41 dB studio air sheen relative to voiced RMS (matches Neumann U87).
            let target_amp = 0.0095 * rms_src_sq.sqrt() * env_voiced;
            *sample += (norm_harm * target_amp).clamp(-0.04, 0.04);
        }
    }
}

/// Adds an ultra-subtle `-64 dB` pink-shaped studio room-tone floor faded smoothly at the edges
/// so pauses, open-tract breaths, and speech live in one continuous organic microphone space.
fn apply_studio_room_floor(signal: &mut [f64], out_sr: u32, rng: &mut Rng) {
    if signal.is_empty() {
        return;
    }
    let rms = (signal.iter().map(|&s| s * s).sum::<f64>() / (signal.len() as f64)).sqrt();
    if rms < 1e-4 {
        return;
    }
    // ~ -64 dB below active speech RMS (imperceptible as hiss, removes digital-vacuum gating).
    let floor_amp = (rms * 0.000_65).clamp(1e-6, 0.0003);
    let fade_len = ((f64::from(out_sr) * 0.025).round() as usize).min(signal.len() / 2);
    let mut pink = PinkNoise::new();
    let total = signal.len();
    for (n, sample) in signal.iter_mut().enumerate() {
        let env = if n < fade_len {
            (n as f64) / (fade_len as f64)
        } else if n + fade_len >= total {
            ((total - 1 - n) as f64) / (fade_len as f64)
        } else {
            1.0
        };
        *sample += f64::from(pink.next_sample(rng)) * floor_amp * env;
    }
}

/// Applies a clean `30 Hz` 1st-order DC blocker and gentle transparent peak limiter into `[-0.99, 0.99]`.
fn finalize_audio_f32(signal: &[f64], sample_rate: u32) -> Vec<f32> {
    let r = (-TAU * 30.0 / f64::from(sample_rate.max(8_000))).exp();
    let mut prev_x = 0.0_f64;
    let mut prev_y = 0.0_f64;
    let mut out = Vec::with_capacity(signal.len());

    for &x in signal {
        let clean_x = if x.is_finite() { x } else { 0.0 };
        let y = clean_x - prev_x + r * prev_y;
        prev_x = clean_x;
        prev_y = y;

        let bounded = if y.abs() <= 0.92 {
            y
        } else {
            let excess = (y.abs() - 0.92) / 0.07;
            y.signum() * (0.92 + 0.07 * excess.tanh())
        };
        out.push(bounded.clamp(-0.99, 0.99) as f32);
    }

    out
}

/// Biological pitch, phase-dispersion, and amplitude modulation settings for the voiced stream.
#[derive(Clone, Copy)]
struct VoicedModConfig {
    primary_chord_norm: f64,
    kargyraa_eff: f64,
    gravel: f64,
    jitter_base: f64,
    shimmer_base: f64,
    tremor_depth: f64,
    tremor_hz: f64,
    vibrato_st: f64,
    shiver: f64,
    glottal_disp_rad: f64,
    enable_hf_disp: bool,
    base_f0_ref_hz: f64,
    fry_tendency: f64,
}

impl VoicedModConfig {
    fn from_inputs(
        target_profile: &SpeakerProfile,
        bio_c: BiometricState,
        options: VocoderSynthOptions,
        primary_chord_norm: f64,
    ) -> Self {
        let is_identity_copy =
            target_profile.name.starts_with("copy:") || target_profile.name == "copy-ref";
        let rd_scale = (f64::from(target_profile.habits.glottal_rd) / 0.85).clamp(0.55, 1.75);
        Self {
            primary_chord_norm,
            kargyraa_eff: f64::from(
                options
                    .kargyraa_depth
                    .max(target_profile.habits.subharmonic * 0.65)
                    .clamp(0.0, 1.0),
            ),
            gravel: f64::from(target_profile.habits.gravel.clamp(0.0, 1.0)),
            jitter_base: f64::from(target_profile.habits.jitter_amount.clamp(0.0, 0.08)),
            shimmer_base: f64::from(target_profile.habits.shimmer_amount.clamp(0.0, 0.20)),
            tremor_depth: f64::from(target_profile.habits.tremor_amount.clamp(0.0, 1.0)) * 0.035
                + f64::from(bio_c.adrenaline) * 0.025
                + f64::from(bio_c.shiver) * 0.045,
            tremor_hz: 6.2 + 1.8 * f64::from(bio_c.shiver) + 1.2 * f64::from(bio_c.adrenaline),
            vibrato_st: f64::from(target_profile.habits.vibrato_depth.clamp(0.0, 3.0)),
            shiver: f64::from(bio_c.shiver),
            glottal_disp_rad: if is_identity_copy {
                0.0
            } else {
                (0.62 * rd_scale).clamp(0.35, 1.05)
            },
            enable_hf_disp: !is_identity_copy,
            base_f0_ref_hz: f64::from(target_profile.habits.base_f0_hz.max(50.0)),
            fry_tendency: f64::from(target_profile.habits.fry_tendency.clamp(0.0, 0.85)),
        }
    }
}

/// Renders the primary pitch-synchronous voiced stream (Degottex mixed-phase periodic + aperiodic)
/// at either `16 kHz` (`512`-pt) or fullband `32 kHz` (`1024`-pt).
#[allow(clippy::too_many_lines)]
fn render_voiced_stream(
    out_core: &mut [f64],
    frames: &[AcousticFrame],
    lut: &VocoderSculptLut,
    scratch: &mut SynthScratch,
    cfg: VoicedModConfig,
    rng: &mut Rng,
) {
    let core = lut.core;
    let spec_bins = core.spec_bins;
    let step_unvoiced = if core.is_fullband { 32.0 } else { 16.0 };

    let mut pink_jitter = PinkNoise::new();
    let mut pink_shimmer = PinkNoise::new();

    // Locally smooth continuous upper-harmonic dispersion phases (smooth group delay across
    // formant bandwidths eliminates metallic minimum-phase buzz without hollow bin phaseyness).
    let mut raw_disp = vec![0.0_f64; spec_bins];
    for slot in &mut raw_disp {
        *slot = f64::from(rng.next_bipolar()) * 1.45;
    }
    let mut disp_anchor = vec![0.0_f64; spec_bins];
    for (k, slot) in disp_anchor.iter_mut().enumerate() {
        let lo = k.saturating_sub(2);
        let hi = (k + 2).min(spec_bins - 1);
        let sum: f64 = raw_disp[lo..=hi].iter().sum();
        *slot = (sum / ((hi - lo + 1) as f64)).clamp(-0.95, 0.95);
    }
    let mut disp_phase = disp_anchor.clone();

    let total_samples_f = out_core.len() as f64;
    let mut t_pos = 0.0_f64;
    let mut pulse_idx = 0u64;

    while t_pos < total_samples_f {
        let frame = sample_frame_at_core(frames, t_pos, core.hop_samples);
        if !frame.voiced || frame.f0_hz < 40.0 {
            t_pos += step_unvoiced;
            pulse_idx = 0;
            continue;
        }

        if cfg.enable_hf_disp {
            for k in 56..spec_bins {
                let drift = f64::from(rng.next_bipolar()) * 0.055;
                disp_phase[k] =
                    (disp_phase[k] * 0.985 + disp_anchor[k] * 0.015 + drift).clamp(-PI, PI);
            }
        }

        let t_s = t_pos / core.sr_f64;
        let pj = f64::from(pink_jitter.next_sample(rng));
        let ps = f64::from(pink_shimmer.next_sample(rng));
        let gravel_j = if cfg.gravel > 0.02 {
            f64::from(rng.next_bipolar()) * cfg.gravel * 0.035
        } else {
            0.0
        };
        let gravel_s = if cfg.gravel > 0.02 {
            f64::from(rng.next_bipolar()) * cfg.gravel * 0.10
        } else {
            0.0
        };

        let jitter_mod = (pj * cfg.jitter_base * 0.65 + gravel_j).clamp(-0.06, 0.06);
        let tremor_mod = if cfg.tremor_depth > 1e-5 {
            cfg.tremor_depth * (TAU * cfg.tremor_hz * t_s).sin()
        } else {
            0.0
        };
        let vibrato_mod = if cfg.vibrato_st > 1e-4 {
            2.0_f64.powf(cfg.vibrato_st * (TAU * 5.6 * t_s).sin() / 12.0) - 1.0
        } else {
            0.0
        };

        let f0_eff = (f64::from(frame.f0_hz) * (1.0 + jitter_mod + tremor_mod + vibrato_mod))
            .clamp(35.0, 780.0);
        let t0_samples = core.sr_f64 / f0_eff;

        if frame.log_energy >= -12.5 {
            let shimmer_gain = (1.0 + ps * cfg.shimmer_base * 0.65 + gravel_s).clamp(0.82, 1.18);
            let shiver_amp = if cfg.shiver > 1e-4 {
                1.0 - 0.18 * cfg.shiver * (0.5 - 0.5 * (TAU * 8.2 * t_s).cos())
            } else {
                1.0
            };
            let is_odd = (pulse_idx & 1) == 1;

            // Gentle physiological phrase-final creak/laryngealization on low trailing voiced tails.
            let creak_w = if cfg.enable_hf_disp
                && cfg.fry_tendency > 0.05
                && f0_eff < cfg.base_f0_ref_hz * 0.85
                && frame.log_energy < -3.0
            {
                let pitch_drop = ((cfg.base_f0_ref_hz * 0.85 - f0_eff)
                    / (cfg.base_f0_ref_hz * 0.25))
                    .clamp(0.0, 1.0);
                pitch_drop * cfg.fry_tendency
            } else {
                0.0
            };
            let creak_amp = if is_odd && creak_w > 1e-3 {
                1.0 - 0.22 * creak_w
            } else {
                1.0
            };
            let creak_offset = if is_odd && creak_w > 1e-3 {
                0.03 * creak_w * t0_samples
            } else {
                0.0
            };

            let kargyraa_amp = if cfg.kargyraa_eff > 1e-4 && is_odd {
                1.0 - 0.55 * cfg.kargyraa_eff
            } else {
                1.0
            };
            let pulse_timing_offset = if cfg.kargyraa_eff > 1e-4 && is_odd {
                0.05 * cfg.kargyraa_eff * t0_samples
            } else {
                0.0
            };
            let t_gci = (t_pos + pulse_timing_offset + creak_offset).min(total_samples_f - 1.0);

            build_calibrated_log_spectrum(&frame, lut, &mut scratch.log_h);

            let per_gain = t0_samples.sqrt()
                * shimmer_gain
                * shiver_amp
                * kargyraa_amp
                * creak_amp
                * cfg.primary_chord_norm;
            emit_minimum_phase_pulse(
                out_core,
                scratch,
                core,
                &frame.ap,
                PeriodicPulseParams {
                    t_gci,
                    amp_scale: per_gain,
                    breath_delta: lut.breath_delta,
                    glottal_disp_rad: cfg.glottal_disp_rad,
                },
                cfg.enable_hf_disp.then_some(disp_phase.as_slice()),
            );

            emit_voiced_aperiodic_pulse(
                out_core,
                scratch,
                core,
                &frame.ap,
                AperiodicPulseParams {
                    t_gci,
                    t0_samples,
                    gain_mod: shimmer_gain * shiver_amp,
                    breath_delta: lut.breath_delta,
                },
                rng,
            );
        }

        t_pos += t0_samples;
        pulse_idx = pulse_idx.wrapping_add(1);
    }
}

/// Synthesizes studio-grade audio from `5 ms` [`AcousticFrame`]s using pitch-synchronous
/// minimum-phase periodic pulses, phase-randomized aperiodic noise, non-uniform Fant VTLN
/// vocal-tract sculpting, exact Parseval energy calibration, dynamic per-frame prosodic tilt,
/// and windowed-sinc upsampling.
///
/// Automatically selects the `16 kHz` (`512`-pt FFT) or fullband studio `32 kHz` (`1024`-pt FFT)
/// synthesis core based on `source_meta.sample_rate`.
#[must_use]
pub fn synthesize_world_frames(
    frames: &[AcousticFrame],
    source_meta: &BankSpeakerMeta,
    target_profile: &SpeakerProfile,
    biometrics: BiometricState,
    accent: ArticulatorySetting,
    options: VocoderSynthOptions,
) -> Vec<f32> {
    if frames.is_empty() {
        return Vec::new();
    }

    let core = CoreConfig::from_sr(source_meta.sample_rate);
    let out_sr = options.sample_rate.max(8_000);
    let bio_c = biometrics.clamped();
    let num_samples_core = frames.len() * core.hop_samples;
    let mut out_core = vec![0.0_f64; num_samples_core];

    let lut = VocoderSculptLut::new(core, source_meta, target_profile, bio_c, accent, options);
    let mut scratch = SynthScratch::new(core);
    let mut rng = Rng::new(options.seed);

    let syrinx_ratio_primary = if options.syrinx_ratio > 0.05 {
        f64::from(options.syrinx_ratio)
    } else if target_profile.anatomy.syrinx_ratio > 0.05 {
        f64::from(target_profile.anatomy.syrinx_ratio)
    } else {
        0.0
    };
    let syrinx_ratio_secondary = if options.syrinx_second_ratio > 0.05 {
        f64::from(options.syrinx_second_ratio)
    } else {
        0.0
    };
    let syrinx_gain_primary = if syrinx_ratio_primary > 0.05 {
        0.45_f64
    } else {
        0.0
    };
    let syrinx_gain_secondary = if syrinx_ratio_secondary > 0.05 {
        0.32_f64
    } else {
        0.0
    };
    let primary_chord_norm = 1.0
        / (1.0
            + syrinx_gain_primary * syrinx_gain_primary
            + syrinx_gain_secondary * syrinx_gain_secondary)
            .sqrt();

    let mod_cfg = VoicedModConfig::from_inputs(target_profile, bio_c, options, primary_chord_norm);

    // 1. Unvoiced / fricative / burst stream (exact 50%-overlap power-COLA every 5 ms).
    for (i, frame) in frames.iter().enumerate() {
        if (frame.voiced && frame.f0_hz >= 40.0) || frame.log_energy < -12.5 {
            continue;
        }
        let center_out = i * core.hop_samples + core.hop_samples / 2;
        build_calibrated_log_spectrum(frame, &lut, &mut scratch.log_h);
        emit_unvoiced_frame(&mut out_core, &mut scratch, core, center_out, &mut rng);
    }

    // 2. Voiced pitch-synchronous stream.
    render_voiced_stream(&mut out_core, frames, &lut, &mut scratch, mod_cfg, &mut rng);

    // 3. Optional dual/tri-source syrinx parallel GCI clocks.
    if syrinx_ratio_primary > 0.05 {
        render_syrinx_voice(
            &mut out_core,
            frames,
            &lut,
            &mut scratch,
            syrinx_ratio_primary,
            syrinx_gain_primary * primary_chord_norm,
        );
    }
    if syrinx_ratio_secondary > 0.05 {
        render_syrinx_voice(
            &mut out_core,
            frames,
            &lut,
            &mut scratch,
            syrinx_ratio_secondary,
            syrinx_gain_secondary * primary_chord_norm,
        );
    }

    // 4. Studio windowed-sinc resampling + rate-appropriate HF air / room-tone finishing.
    let mut rendered = if out_sr == core.sr {
        out_core
    } else {
        resample_windowed_sinc_f64(&out_core, core.sr, out_sr)
    };

    if core.is_fullband {
        // Real recorded 8-16 kHz human air & sibilants are already natively synthesized by the
        // 1024-pt fullband core: add only subtle studio room-tone floor on non-identity voices.
        if !lut.is_identity_copy {
            apply_studio_room_floor(&mut rendered, out_sr, &mut rng);
        }
    } else if out_sr != ANALYSIS_SR_HZ {
        apply_unvoiced_hf_extension(
            &mut rendered,
            frames,
            &lut,
            target_profile.anatomy.sibilant_sharpness,
            out_sr,
            &mut rng,
        );
        if !lut.is_identity_copy {
            apply_voiced_harmonic_air(&mut rendered, frames, out_sr);
            apply_studio_room_floor(&mut rendered, out_sr, &mut rng);
        }
    }

    let fade_len = ((f64::from(out_sr) * 0.002).round() as usize).min(rendered.len() / 2);
    for n in 0..fade_len {
        let w = 0.5 * (1.0 - (PI * ((n as f64) + 0.5) / (fade_len as f64)).cos());
        rendered[n] *= w;
        let tail = rendered.len() - 1 - n;
        rendered[tail] *= w;
    }

    finalize_audio_f32(&rendered, out_sr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{Anatomy, GasMedium, SpeakingHabits};

    /// Helper: builds a smooth multi-formant log-magnitude transfer function at 16 kHz (257 bins).
    fn synthetic_vowel_log_spectrum(formants: &[(f64, f64)]) -> [f64; VOCODER_SPEC_BINS] {
        let mut log_mag = [0.0_f64; VOCODER_SPEC_BINS];
        for (k, slot) in log_mag.iter_mut().enumerate() {
            let f = (k as f64) * BIN_HZ;
            let mut h_sq = 1.0_f64;
            for &(fc, bw) in formants {
                let r = (-PI * bw / ANALYSIS_SR_F64).exp();
                let w = TAU * f / ANALYSIS_SR_F64;
                let wc = TAU * fc / ANALYSIS_SR_F64;
                let c1 = 1.0 - 2.0 * r * wc.cos() * w.cos() + r * r * (2.0 * w).cos();
                let s1 = 2.0 * r * wc.cos() * w.sin() - r * r * (2.0 * w).sin();
                let denom = (c1 * c1 + s1 * s1).max(1e-8);
                let gain = (1.0 - 2.0 * r * wc.cos() + r * r).powi(2);
                h_sq *= gain / denom;
            }
            // Mild natural glottal spectral tilt (-6 dB/oct above 200 Hz).
            let tilt = 1.0 / (1.0 + (f / 260.0).powi(2));
            *slot = 0.5 * (h_sq * tilt + 1e-12).ln();
        }
        log_mag
    }

    /// Helper: synthesizes a rich multi-phoneme 16 kHz test utterance consisting of:
    /// 1) 0.25 s voiced vowel `/ɑ/` (`F0 = 140 Hz`, F1=730, F2=1090, F3=2440, F4=3500 Hz)
    /// 2) 0.16 s unvoiced crisp sibilant `/s/` (bandpass 4.5-7.2 kHz noise)
    /// 3) 0.25 s voiced vowel `/i/` (`F0 = 165 -> 135 Hz` glide, F1=290, F2=2280, F3=3050, F4=3800 Hz)
    #[allow(clippy::too_many_lines)]
    fn make_rich_test_utterance_16k() -> Vec<f32> {
        let sr = ANALYSIS_SR_F64;
        let n_v1 = (0.25 * sr) as usize;
        let n_sib = (0.16 * sr) as usize;
        let n_v2 = (0.25 * sr) as usize;
        let total = n_v1 + n_sib + n_v2;
        let mut out = vec![0.0_f64; total];

        // Render minimum-phase impulse response for each vowel directly from its transfer function.
        let make_vowel_ir = |formants: &[(f64, f64)]| -> [f64; VOCODER_FFT_SIZE] {
            let log_spec = synthetic_vowel_log_spectrum(formants);
            let mut re = [0.0_f64; VOCODER_FFT_SIZE];
            let mut im = [0.0_f64; VOCODER_FFT_SIZE];
            for k in 0..VOCODER_SPEC_BINS {
                re[k] = log_spec[k];
                if k > 0 && k < VOCODER_SPEC_BINS - 1 {
                    re[VOCODER_FFT_SIZE - k] = log_spec[k];
                }
            }
            ifft_in_place(&mut re, &mut im);
            for c in &mut re[1..(VOCODER_FFT_SIZE / 2)] {
                *c *= 2.0;
            }
            re[(VOCODER_FFT_SIZE / 2 + 1)..].fill(0.0);
            im.fill(0.0);
            fft_in_place(&mut re, &mut im);
            for k in 0..VOCODER_FFT_SIZE {
                let mag = re[k].exp();
                let (s, c) = im[k].sin_cos();
                re[k] = mag * c;
                im[k] = mag * s;
            }
            ifft_in_place(&mut re, &mut im);
            let energy: f64 = re.iter().map(|v| v * v).sum();
            let norm = 1.0 / energy.sqrt().max(1e-12);
            for v in &mut re {
                *v *= norm;
            }
            re
        };

        let ir_aa = make_vowel_ir(&[
            (730.0, 90.0),
            (1090.0, 110.0),
            (2440.0, 140.0),
            (3500.0, 180.0),
        ]);
        let ir_iy = make_vowel_ir(&[
            (290.0, 75.0),
            (2280.0, 115.0),
            (3050.0, 150.0),
            (3800.0, 190.0),
        ]);

        // Segment 1: Vowel /ɑ/ at F0 = 140 Hz.
        let mut t = 160.0_f64;
        while t < (n_v1 as f64) - 80.0 {
            let t0 = sr / 140.0;
            let env = {
                let u = t / (n_v1 as f64);
                let attack = (u / 0.12).min(1.0);
                let release = ((1.0 - u) / 0.12).min(1.0);
                0.28 * attack * release
            };
            let start = t.round() as usize;
            let gain = env * t0.sqrt();
            for (k, &h) in ir_aa.iter().enumerate() {
                if start + k < total {
                    out[start + k] += h * gain;
                }
            }
            t += t0;
        }

        // Segment 2: Unvoiced sibilant /s/ (bandpass 5.6 kHz noise, Q=2.5).
        let mut rng = Rng::new(1337);
        let omega = TAU * 5600.0 / sr;
        let alpha = omega.sin() / (2.0 * 2.5);
        let cos_w = omega.cos();
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b0 = alpha * inv_a0;
        let b2 = -alpha * inv_a0;
        let a1 = (-2.0 * cos_w) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
        for i in 0..n_sib {
            let white = f64::from(rng.next_bipolar());
            let y = b0 * white + z1;
            z1 = -a1 * y + z2;
            z2 = b2 * white - a2 * y;
            let u = (i as f64) / (n_sib as f64);
            let env = (u / 0.15).min(1.0) * ((1.0 - u) / 0.15).min(1.0);
            out[n_v1 + i] += y * 0.55 * env;
        }

        // Segment 3: Vowel /i/ with smooth F0 glide 165 -> 135 Hz.
        let mut t2 = (n_v1 + n_sib) as f64 + 80.0;
        let seg3_end = (total as f64) - 160.0;
        while t2 < seg3_end {
            let u = (t2 - (n_v1 + n_sib) as f64) / (n_v2 as f64);
            let f0 = 165.0 - 30.0 * u.clamp(0.0, 1.0);
            let t0 = sr / f0;
            let env = 0.26 * (u / 0.12).min(1.0) * ((1.0 - u) / 0.14).min(1.0);
            let start = t2.round() as usize;
            let gain = env * t0.sqrt();
            for (k, &h) in ir_iy.iter().enumerate() {
                if start + k < total {
                    out[start + k] += h * gain;
                }
            }
            t2 += t0;
        }

        out.into_iter()
            .map(|v| v.clamp(-0.98, 0.98) as f32)
            .collect()
    }

    /// Computes average log-magnitude spectral envelope across a slice of frames (in dB).
    fn mean_voiced_spectrum_db(frames: &[AcousticFrame]) -> [f64; VOCODER_SPEC_BINS] {
        let mut sum = [0.0_f64; VOCODER_SPEC_BINS];
        let mut count = 0usize;
        for f in frames {
            if f.voiced && f.log_energy > -6.0 {
                let bark = mcep_to_bark_log_spectrum(&f.mcep);
                for (k, slot) in sum.iter_mut().enumerate() {
                    let hz = (k as f32) * (BIN_HZ as f32);
                    let db = sample_bark_log_table_for_sr(&bark, hz, ANALYSIS_SR_HZ)
                        * (20.0 / 10.0_f64.ln());
                    *slot += db;
                }
                count += 1;
            }
        }
        if count > 0 {
            let inv = 1.0 / (count as f64);
            for v in &mut sum {
                *v *= inv;
            }
        }
        sum
    }

    /// Computes average log-magnitude spectral envelope across `513` bins (`0..=16 kHz`, in dB).
    fn mean_voiced_spectrum_db_32k(frames: &[AcousticFrame]) -> Vec<f64> {
        let mut sum = vec![0.0_f64; FULLBAND_SPEC_BINS];
        let mut count = 0usize;
        let neper_to_db = 20.0 / 10.0_f64.ln();
        for f in frames {
            if f.voiced && f.log_energy > -6.0 {
                let (bark_buf, bins) =
                    mcep_to_bark_log_spectrum_for_sr(&f.mcep, FULLBAND_ANALYSIS_SR_HZ);
                let bark = &bark_buf[..bins];
                for (k, slot) in sum.iter_mut().enumerate() {
                    let hz = (k as f32) * (BIN_HZ as f32);
                    *slot += sample_bark_log_table_for_sr(bark, hz, FULLBAND_ANALYSIS_SR_HZ)
                        * neper_to_db;
                }
                count += 1;
            }
        }
        if count > 0 {
            let inv = 1.0 / (count as f64);
            for v in &mut sum {
                *v *= inv;
            }
        }
        sum
    }

    /// Helper: builds a smooth fullband multi-formant + vocal-air log-magnitude spectrum (`513` bins).
    fn synthetic_fullband_vowel_log_spectrum(formants: &[(f64, f64)]) -> Vec<f64> {
        let mut log_mag = vec![0.0_f64; FULLBAND_SPEC_BINS];
        for (k, slot) in log_mag.iter_mut().enumerate() {
            let f = (k as f64) * BIN_HZ;
            let mut h_sq = 1.0_f64;
            for &(fc, bw) in formants {
                let r = (-PI * bw / FULLBAND_SR_F64).exp();
                let w = TAU * f / FULLBAND_SR_F64;
                let wc = TAU * fc / FULLBAND_SR_F64;
                let c1 = 1.0 - 2.0 * r * wc.cos() * w.cos() + r * r * (2.0 * w).cos();
                let s1 = 2.0 * r * wc.cos() * w.sin() - r * r * (2.0 * w).sin();
                let denom = (c1 * c1 + s1 * s1).max(1e-8);
                let gain = (1.0 - 2.0 * r * wc.cos() + r * r).powi(2);
                h_sq *= gain / denom;
            }
            let tilt = 1.0 / (1.0 + (f / 320.0).powi(2));
            let air_shelf = 0.0025 * (-0.5 * ((f - 10_500.0) / 2800.0).powi(2)).exp();
            *slot = 0.5 * (h_sq * tilt + air_shelf + 1e-12).ln();
        }
        log_mag
    }

    /// Builds a unit-energy minimum-phase `1024`-sample vowel impulse response at `32 kHz`.
    fn make_vowel_ir_32k(formants: &[(f64, f64)]) -> Vec<f64> {
        let log_spec = synthetic_fullband_vowel_log_spectrum(formants);
        let mut re = vec![0.0_f64; FULLBAND_FFT_SIZE];
        let mut im = vec![0.0_f64; FULLBAND_FFT_SIZE];
        for k in 0..FULLBAND_SPEC_BINS {
            re[k] = log_spec[k];
            if k > 0 && k < FULLBAND_SPEC_BINS - 1 {
                re[FULLBAND_FFT_SIZE - k] = log_spec[k];
            }
        }
        ifft_in_place(&mut re, &mut im);
        for c in &mut re[1..(FULLBAND_FFT_SIZE / 2)] {
            *c *= 2.0;
        }
        re[(FULLBAND_FFT_SIZE / 2 + 1)..].fill(0.0);
        im.fill(0.0);
        fft_in_place(&mut re, &mut im);
        for k in 0..FULLBAND_FFT_SIZE {
            let mag = re[k].exp();
            let (s, c) = im[k].sin_cos();
            re[k] = mag * c;
            im[k] = mag * s;
        }
        ifft_in_place(&mut re, &mut im);
        let energy: f64 = re.iter().map(|v| v * v).sum();
        let norm = 1.0 / energy.sqrt().max(1e-12);
        for v in &mut re {
            *v *= norm;
        }
        re
    }

    /// Helper: synthesizes a rich fullband `32 kHz` test utterance with genuine `8-14 kHz` air:
    /// 1) 0.25 s voiced `/ɑ/` (`F0 = 145 Hz`) with formants + `8-14 kHz` vocal air
    /// 2) 0.16 s unvoiced fullband sibilant `/s/` (`6.5 kHz` + `10.5 kHz` turbulence)
    /// 3) 0.25 s voiced `/i/` (`F0 = 170 -> 140 Hz` glide) with formants + `8-14 kHz` vocal air
    #[allow(clippy::too_many_lines)]
    fn make_rich_test_utterance_32k() -> Vec<f32> {
        let sr = FULLBAND_SR_F64;
        let n_v1 = (0.25 * sr) as usize;
        let n_sib = (0.16 * sr) as usize;
        let n_v2 = (0.25 * sr) as usize;
        let total = n_v1 + n_sib + n_v2;
        let mut out = vec![0.0_f64; total];

        let make_bp = |fc: f64, q: f64| -> (f64, f64, f64, f64) {
            let omega = TAU * fc / sr;
            let alpha = omega.sin() / (2.0 * q);
            let inv_a0 = 1.0 / (1.0 + alpha);
            (
                alpha * inv_a0,
                -alpha * inv_a0,
                (-2.0 * omega.cos()) * inv_a0,
                (1.0 - alpha) * inv_a0,
            )
        };

        let ir_aa = make_vowel_ir_32k(&[
            (730.0, 90.0),
            (1090.0, 110.0),
            (2440.0, 140.0),
            (3500.0, 180.0),
            (4700.0, 220.0),
        ]);
        let ir_iy = make_vowel_ir_32k(&[
            (290.0, 75.0),
            (2280.0, 115.0),
            (3050.0, 150.0),
            (3800.0, 190.0),
            (4900.0, 230.0),
        ]);

        // Segment 1: Vowel /ɑ/ at F0 = 145 Hz.
        let mut t = 320.0_f64;
        while t < (n_v1 as f64) - 160.0 {
            let t0 = sr / 145.0;
            let u = t / (n_v1 as f64);
            let env = 0.20 * (u / 0.12).min(1.0) * ((1.0 - u) / 0.12).min(1.0);
            let start = t.round() as usize;
            let gain = env * t0.sqrt();
            for (k, &h) in ir_aa.iter().enumerate() {
                if start + k < total {
                    out[start + k] += h * gain;
                }
            }
            t += t0;
        }

        // Add realistic 8-14 kHz glottal air turbulence across both voiced segments.
        let mut rng = Rng::new(7777);
        let bp_air = make_bp(10_800.0, 1.8);
        let (mut az1, mut az2) = (0.0_f64, 0.0_f64);
        for (i, slot) in out.iter_mut().enumerate().take(n_v1) {
            let w = f64::from(rng.next_bipolar());
            let y = bp_air.0 * w + az1;
            az1 = -bp_air.2 * y + az2;
            az2 = bp_air.1 * w - bp_air.3 * y;
            let u = (i as f64) / (n_v1 as f64);
            let env = (u / 0.15).min(1.0) * ((1.0 - u) / 0.15).min(1.0);
            *slot += y * 0.025 * env;
        }

        // Segment 2: Fullband unvoiced sibilant /s/ (6.5 kHz + 10.5 kHz turbulence).
        let bp_s1 = make_bp(6500.0, 2.4);
        let bp_s2 = make_bp(10_500.0, 2.0);
        let (mut z1a, mut z2a) = (0.0_f64, 0.0_f64);
        let (mut z1b, mut z2b) = (0.0_f64, 0.0_f64);
        for i in 0..n_sib {
            let white = f64::from(rng.next_bipolar());
            let ya = bp_s1.0 * white + z1a;
            z1a = -bp_s1.2 * ya + z2a;
            z2a = bp_s1.1 * white - bp_s1.3 * ya;
            let yb = bp_s2.0 * white + z1b;
            z1b = -bp_s2.2 * yb + z2b;
            z2b = bp_s2.1 * white - bp_s2.3 * yb;
            let u = (i as f64) / (n_sib as f64);
            let env = (u / 0.15).min(1.0) * ((1.0 - u) / 0.15).min(1.0);
            out[n_v1 + i] += (0.45 * ya + 0.32 * yb) * env;
        }

        // Segment 3: Vowel /i/ with smooth F0 glide 170 -> 140 Hz + 8-14 kHz glottal air.
        let mut t2 = (n_v1 + n_sib) as f64 + 160.0;
        let seg3_end = (total as f64) - 320.0;
        while t2 < seg3_end {
            let u = (t2 - (n_v1 + n_sib) as f64) / (n_v2 as f64);
            let f0 = 170.0 - 30.0 * u.clamp(0.0, 1.0);
            let t0 = sr / f0;
            let env = 0.18 * (u / 0.12).min(1.0) * ((1.0 - u) / 0.14).min(1.0);
            let start = t2.round() as usize;
            let gain = env * t0.sqrt();
            for (k, &h) in ir_iy.iter().enumerate() {
                if start + k < total {
                    out[start + k] += h * gain;
                }
            }
            t2 += t0;
        }
        for i in 0..n_v2 {
            let w = f64::from(rng.next_bipolar());
            let y = bp_air.0 * w + az1;
            az1 = -bp_air.2 * y + az2;
            az2 = bp_air.1 * w - bp_air.3 * y;
            let u = (i as f64) / (n_v2 as f64);
            let env = (u / 0.15).min(1.0) * ((1.0 - u) / 0.15).min(1.0);
            out[n_v1 + n_sib + i] += y * 0.025 * env;
        }

        out.into_iter()
            .map(|v| v.clamp(-0.98, 0.98) as f32)
            .collect()
    }

    #[test]
    fn fft_roundtrip_is_exact() {
        let mut rng = Rng::new(2025);
        let mut re_orig = [0.0_f64; VOCODER_FFT_SIZE];
        let mut im_orig = [0.0_f64; VOCODER_FFT_SIZE];
        for i in 0..VOCODER_FFT_SIZE {
            re_orig[i] = f64::from(rng.next_bipolar());
            im_orig[i] = f64::from(rng.next_bipolar());
        }

        let mut re = re_orig;
        let mut im = im_orig;
        fft_in_place(&mut re, &mut im);
        ifft_in_place(&mut re, &mut im);

        let mut max_err = 0.0_f64;
        for i in 0..VOCODER_FFT_SIZE {
            let err = ((re[i] - re_orig[i]).powi(2) + (im[i] - im_orig[i]).powi(2)).sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-12,
            "512-pt FFT -> IFFT roundtrip error too large: {max_err:.3e}"
        );

        // Verify 1024-pt precomputed LUT path.
        let mut re1024 = vec![0.0_f64; FULLBAND_FFT_SIZE];
        let mut im1024 = vec![0.0_f64; FULLBAND_FFT_SIZE];
        for i in 0..FULLBAND_FFT_SIZE {
            re1024[i] = (TAU * 7.0 * (i as f64) / 1024.0).sin()
                + 0.4 * (TAU * 53.0 * (i as f64) / 1024.0).cos();
            im1024[i] = 0.25 * (TAU * 19.0 * (i as f64) / 1024.0).sin();
        }
        let orig_re = re1024.clone();
        let orig_im = im1024.clone();
        fft_in_place(&mut re1024, &mut im1024);
        ifft_in_place(&mut re1024, &mut im1024);
        let max_err_1024 = orig_re
            .iter()
            .zip(orig_im.iter())
            .zip(re1024.iter().zip(im1024.iter()))
            .map(|((&r0, &i0), (&r1, &i1))| ((r1 - r0).powi(2) + (i1 - i0).powi(2)).sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err_1024 < 1e-12,
            "1024-pt FFT -> IFFT roundtrip error too large: {max_err_1024:.3e}"
        );

        // Verify 256-pt general non-LUT fallback path.
        let mut re256 = vec![0.0_f64; 256];
        let mut im256 = vec![0.0_f64; 256];
        for i in 0..256 {
            re256[i] = (TAU * 5.0 * (i as f64) / 256.0).cos();
            im256[i] = (TAU * 13.0 * (i as f64) / 256.0).sin();
        }
        let orig256_re = re256.clone();
        let orig256_im = im256.clone();
        fft_in_place(&mut re256, &mut im256);
        ifft_in_place(&mut re256, &mut im256);
        let max_err_256 = orig256_re
            .iter()
            .zip(orig256_im.iter())
            .zip(re256.iter().zip(im256.iter()))
            .map(|((&r0, &i0), (&r1, &i1))| ((r1 - r0).powi(2) + (i1 - i0).powi(2)).sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err_256 < 1e-12,
            "256-pt FFT -> IFFT roundtrip error too large: {max_err_256:.3e}"
        );
    }

    #[test]
    fn bark_mcep_roundtrip_preserves_formant_envelope() {
        let log_spec = synthetic_vowel_log_spectrum(&[
            (720.0, 90.0),
            (1150.0, 110.0),
            (2480.0, 140.0),
            (3550.0, 180.0),
        ]);
        let mcep = log_spectrum_to_mcep(&log_spec);
        let bark_table = mcep_to_bark_log_spectrum(&mcep);

        let neper_to_db = 20.0 / 10.0_f64.ln();
        let mut sq_err_sum = 0.0_f64;
        let mut count = 0usize;
        for (k, &orig_ln) in log_spec.iter().enumerate() {
            let hz = (k as f32) * (BIN_HZ as f32);
            let rec_direct = mcep_to_log_spectrum_at_hz(&mcep, hz);
            let rec_table = sample_bark_log_table_for_sr(&bark_table, hz, ANALYSIS_SR_HZ);
            assert!(
                (rec_direct - rec_table).abs() < 1e-12,
                "mcep_to_log_spectrum_at_hz diverged from Bark table at {hz} Hz"
            );
            let err_db = (rec_direct - orig_ln) * neper_to_db;
            sq_err_sum += err_db * err_db;
            count += 1;
        }

        let rmse_db = (sq_err_sum / (count as f64)).sqrt();
        assert!(
            rmse_db < 1.0,
            "Bark MCEP roundtrip spectral RMSE exceeded 1.0 dB: {rmse_db:.3} dB"
        );

        // Also verify fullband 32 kHz (16 kHz Nyquist, 160 Bark bins, MCEP_ORDER = 40) roundtrip.
        let full_spec = synthetic_fullband_vowel_log_spectrum(&[
            (720.0, 90.0),
            (1150.0, 110.0),
            (2480.0, 140.0),
            (3550.0, 180.0),
            (4700.0, 220.0),
        ]);
        let full_mcep = log_spectrum_to_mcep_for_sr(&full_spec, FULLBAND_ANALYSIS_SR_HZ);
        let (full_bark, full_bins) =
            mcep_to_bark_log_spectrum_for_sr(&full_mcep, FULLBAND_ANALYSIS_SR_HZ);
        assert_eq!(full_bins, FULLBAND_BARK_BINS);

        let mut full_sq_err = 0.0_f64;
        for (k, &orig_ln) in full_spec.iter().enumerate() {
            let hz = (k as f32) * (BIN_HZ as f32);
            let rec_direct =
                mcep_to_log_spectrum_at_hz_for_sr(&full_mcep, hz, FULLBAND_ANALYSIS_SR_HZ);
            let rec_table =
                sample_bark_log_table_for_sr(&full_bark[..full_bins], hz, FULLBAND_ANALYSIS_SR_HZ);
            assert!(
                (rec_direct - rec_table).abs() < 1e-12,
                "fullband mcep_to_log_spectrum_at_hz_for_sr diverged at {hz} Hz"
            );
            let err_db = (rec_direct - orig_ln) * neper_to_db;
            full_sq_err += err_db * err_db;
        }
        let full_rmse_db = (full_sq_err / (full_spec.len() as f64)).sqrt();
        assert!(
            full_rmse_db < 1.0,
            "Fullband 32 kHz Bark MCEP roundtrip RMSE exceeded 1.0 dB: {full_rmse_db:.3} dB"
        );
    }

    /// Helper: builds a neutral anatomy-matching profile for identity copy-synthesis testing.
    fn identity_profile_for(meta: &BankSpeakerMeta) -> SpeakerProfile {
        SpeakerProfile {
            name: String::from("copy-ref"),
            anatomy: Anatomy {
                tract_length_cm: meta.tract_length_cm,
                pharynx_ratio: if meta.is_female { 0.45 } else { 0.50 },
                lip_protrusion_bias: 0.0,
                larynx_height: 0.0,
                epilarynx_twang: if meta.is_female { 0.20 } else { 0.24 },
                chest_resonance: if meta.is_female { 0.24 } else { 0.28 },
                ..Anatomy::default()
            },
            habits: SpeakingHabits {
                base_f0_hz: meta.base_f0_hz,
                glottal_rd: if meta.is_female { 0.98 } else { 0.72 },
                breathiness: if meta.is_female { 0.085 } else { 0.05 },
                jitter_amount: 0.004,
                shimmer_amount: 0.012,
                gravel: 0.0,
                subharmonic: 0.0,
                ..SpeakingHabits::default()
            },
        }
    }

    /// Helper: RMS over a sample slice.
    fn slice_rms(x: &[f32]) -> f64 {
        if x.is_empty() {
            return 0.0;
        }
        (x.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / (x.len() as f64)).sqrt()
    }

    #[test]
    fn copy_synthesis_preserves_f0_ltas_and_stays_pop_free() {
        let orig = make_rich_test_utterance_16k();
        let frames = analyze_wav_world(&orig, ANALYSIS_SR_HZ, 65.0, 380.0);
        assert!(frames.len() >= 100);

        let meta = compute_speaker_meta(&frames, "synthetic-ref", false, 17.4);
        assert!(
            (meta.base_f0_hz - 140.0).abs() < 12.0,
            "expected median F0 near 140 Hz, got {:.2} Hz",
            meta.base_f0_hz
        );
        let profile = identity_profile_for(&meta);

        let synth_16k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions {
                sample_rate: 16_000,
                ..VocoderSynthOptions::default()
            },
        );
        assert_eq!(synth_16k.len(), frames.len() * FRAME_HOP_SAMPLES_16K);
        assert!(synth_16k.iter().all(|s| s.is_finite() && s.abs() <= 0.99));

        let re_frames = analyze_wav_world(&synth_16k, ANALYSIS_SR_HZ, 65.0, 380.0);
        let re_meta = compute_speaker_meta(&re_frames, "re-analyzed", false, 17.4);

        let f0_rel_err = ((re_meta.base_f0_hz - meta.base_f0_hz) / meta.base_f0_hz).abs();
        let orig_ltas = mean_voiced_spectrum_db(&frames);
        let synth_ltas = mean_voiced_spectrum_db(&re_frames);
        let ltas_rmse_db = ((3..=208)
            .map(|k| (synth_ltas[k] - orig_ltas[k]).powi(2))
            .sum::<f64>()
            / 206.0)
            .sqrt();

        let (sib_start, sib_end) = ((0.28 * 16_000.0) as usize, (0.38 * 16_000.0) as usize);
        let sib_ratio_db = 20.0
            * (slice_rms(&synth_16k[sib_start..sib_end])
                / slice_rms(&orig[sib_start..sib_end]).max(1e-9))
            .log10();

        assert!(
            f0_rel_err < 0.03,
            "F0 error {:.2}% >= 3%",
            f0_rel_err * 100.0
        );
        assert!(
            ltas_rmse_db < 2.5,
            "LTAS RMSE {ltas_rmse_db:.3} dB >= 2.5 dB"
        );
        assert!(
            sib_ratio_db.abs() < 3.5,
            "sibilant drift {sib_ratio_db:.2} dB"
        );

        let peak_amp = synth_16k.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        let max_step = synth_16k
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            peak_amp > 0.1 && max_step < 1.35 * peak_amp,
            "pop detected: {max_step:.4}/{peak_amp:.4}"
        );

        let synth_48k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions {
                sample_rate: 48_000,
                ..VocoderSynthOptions::default()
            },
        );
        assert_eq!(synth_48k.len(), synth_16k.len() * 3);
        assert!(synth_48k.iter().all(|s| s.is_finite() && s.abs() <= 0.99));
        let max_step_48k = synth_48k
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_step_48k < 0.75 * peak_amp,
            "48 kHz pop detected: {max_step_48k:.4}"
        );
    }

    #[test]
    fn resynthesis_sculpting_kargyraa_syrinx_overtone_and_48k_analysis_work_cleanly() {
        let orig = make_rich_test_utterance_16k();
        let frames = analyze_wav_world(&orig, ANALYSIS_SR_HZ, 65.0, 380.0);
        let meta = compute_speaker_meta(&frames, "ref", false, 17.4);
        let profile = identity_profile_for(&meta);

        // 1. Verify 48 kHz -> 16 kHz downsampling analysis recovers matching F0.
        let synth_48k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions {
                sample_rate: 48_000,
                ..VocoderSynthOptions::default()
            },
        );
        let from_48k = analyze_wav_world(&synth_48k, 48_000, 65.0, 380.0);
        let meta_48k = compute_speaker_meta(&from_48k, "from-48k", false, 17.4);
        let f0_err_48k = ((meta_48k.base_f0_hz - meta.base_f0_hz) / meta.base_f0_hz).abs();
        assert!(
            f0_err_48k < 0.04,
            "48 kHz analysis F0 error {:.2}% too large ({:.2} vs {:.2} Hz)",
            f0_err_48k * 100.0,
            meta_48k.base_f0_hz,
            meta.base_f0_hz
        );

        // 2. Verify Tuvan overtone-lock boosts narrowband spectral energy at 2200 Hz.
        let base_16k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions {
                sample_rate: 16_000,
                ..VocoderSynthOptions::default()
            },
        );
        let locked_16k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions {
                sample_rate: 16_000,
                overtone_lock_hz: Some(2200.0),
                overtone_lock_strength: 0.9,
                ..VocoderSynthOptions::default()
            },
        );
        let base_ltas = mean_voiced_spectrum_db(&analyze_wav_world(&base_16k, 16_000, 65.0, 380.0));
        let lock_ltas =
            mean_voiced_spectrum_db(&analyze_wav_world(&locked_16k, 16_000, 65.0, 380.0));
        let bin_2200 = (2200.0 / BIN_HZ).round() as usize;
        assert!(
            lock_ltas[bin_2200] > base_ltas[bin_2200] + 5.0,
            "expected overtone lock boost > 5 dB at 2200 Hz (base={:.2} dB, lock={:.2} dB)",
            base_ltas[bin_2200],
            lock_ltas[bin_2200]
        );

        // 3. Verify Kargyraa + dual/tri syrinx chord synthesis stays bounded, finite, and non-silent.
        let chord_16k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::panicked(),
            crate::biometrics::AccentPreset::CrispFrench.setting(),
            VocoderSynthOptions {
                sample_rate: 16_000,
                kargyraa_depth: 0.75,
                syrinx_ratio: 1.5,
                syrinx_second_ratio: 1.25,
                ..VocoderSynthOptions::default()
            },
        );
        assert_eq!(chord_16k.len(), base_16k.len());
        assert!(chord_16k.iter().all(|s| s.is_finite() && s.abs() <= 0.99));
        assert!(slice_rms(&chord_16k) > 0.05);
    }

    #[test]
    fn fant_vtln_warping_is_identity_at_source_and_shifts_formants_physically() {
        let source = BankSpeakerMeta {
            name: String::from("cmu-us-rms"),
            is_female: false,
            base_f0_hz: 105.0,
            tract_length_cm: 17.4,
            sample_rate: ANALYSIS_SR_HZ,
            mean_mcep: [0.0; MCEP_ORDER],
        };

        let matching = SpeakerProfile {
            name: String::from("matching"),
            anatomy: Anatomy {
                tract_length_cm: 17.4,
                pharynx_ratio: 0.50,
                lip_protrusion_bias: 0.0,
                palatal_vault: 0.0,
                tongue_fronting_bias: 0.0,
                larynx_height: 0.0,
                sibilant_sharpness: 0.0,
                tract_eigenmodes: [0.0; 4],
                gas_sound_speed_cm_s: 35_000.0,
                ..Anatomy::default()
            },
            habits: SpeakingHabits::default(),
        };

        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();

        // 1. Exact identity across 0..=8000 Hz when target matches source anatomy.
        for f_int in (0..=8000).step_by(250) {
            let f = f_int as f32;
            let warped = warp_fant_vtln_hz(f, &source, &matching, bio, accent);
            assert!(
                (warped - f).abs() < 1e-4,
                "expected exact identity at {f} Hz, got {warped} Hz"
            );
        }

        // 2. Shorter tract (child / female 13.0 cm) -> f_src < f_out -> formants shift UPWARD.
        let mut shorter = matching.clone();
        shorter.anatomy.tract_length_cm = 13.0;
        let w_short_1500 = warp_fant_vtln_hz(1500.0, &source, &shorter, bio, accent);
        assert!(
            w_short_1500 < 1200.0,
            "shorter tract must map f_out=1500 Hz to lower f_src (shifting formants UP), got {w_short_1500} Hz"
        );

        // 3. Helium gas medium -> dramatic upward formant shift (f_src << f_out).
        let (he_c, he_rho) = GasMedium::Helium.physical_constants();
        let mut helium = matching.clone();
        helium.anatomy.gas_sound_speed_cm_s = he_c;
        helium.anatomy.gas_density_g_cm3 = he_rho;
        let w_he_2000 = warp_fant_vtln_hz(2000.0, &source, &helium, bio, accent);
        assert!(
            w_he_2000 < 850.0,
            "Helium must map f_out=2000 Hz to much lower f_src (shifting formants UP), got {w_he_2000} Hz"
        );

        // 4. Longer tract (Giant Titan 28.0 cm, lowered larynx) -> f_src > f_out -> formants shift DOWNWARD.
        let mut giant = matching.clone();
        giant.anatomy.tract_length_cm = 28.0;
        giant.anatomy.larynx_height = -0.6;
        let w_giant_1000 = warp_fant_vtln_hz(1000.0, &source, &giant, bio, accent);
        assert!(
            w_giant_1000 > 1550.0,
            "Giant Titan must map f_out=1000 Hz to higher f_src (shifting formants DOWN), got {w_giant_1000} Hz"
        );

        // 5. Monotonicity across extreme non-uniform cavity warps (clenched jaw + extreme eigenmodes + Slavic accent).
        let mut extreme = matching;
        extreme.anatomy.tract_length_cm = 15.2;
        extreme.anatomy.pharynx_ratio = 0.41;
        extreme.anatomy.palatal_vault = 1.0;
        extreme.anatomy.tongue_fronting_bias = 1.0;
        extreme.anatomy.tract_eigenmodes = [0.5, -0.5, 0.5, 0.5];
        extreme.anatomy.sibilant_sharpness = -1.0;
        let mut prev = -1.0_f32;
        for f_int in (0..=8000).step_by(50) {
            let w = warp_fant_vtln_hz(
                f_int as f32,
                &source,
                &extreme,
                BiometricState::clenched_grit(),
                crate::biometrics::AccentPreset::DarkSlavic.setting(),
            );
            assert!(
                w >= prev && (0.0..=8000.0).contains(&w),
                "warp_fant_vtln_hz violated monotonicity at {f_int} Hz: prev={prev}, cur={w}"
            );
            prev = w;
        }

        // 6. Fullband 16 kHz Nyquist monotonicity check.
        let mut prev_fb = -1.0_f32;
        for f_int in (0..=16_000).step_by(100) {
            let w = warp_fant_vtln_hz_nyquist(
                f_int as f32,
                FULLBAND_NYQUIST_HZ,
                &source,
                &extreme,
                BiometricState::clenched_grit(),
                crate::biometrics::AccentPreset::DarkSlavic.setting(),
            );
            assert!(
                w >= prev_fb && (0.0..=16_000.0).contains(&w),
                "warp_fant_vtln_hz_nyquist violated monotonicity at {f_int} Hz: prev={prev_fb}, cur={w}"
            );
            prev_fb = w;
        }
    }

    /// Computes mean `8-14 kHz` spectral level (dB) across unvoiced high-energy frames at `32 kHz`.
    fn mean_unvoiced_hf_db_32k(slice: &[AcousticFrame]) -> f64 {
        let mut acc = 0.0_f64;
        let mut n = 0usize;
        let neper_to_db = 20.0 / 10.0_f64.ln();
        for f in slice {
            if !f.voiced && f.log_energy > -6.0 {
                let (bark_buf, bins) =
                    mcep_to_bark_log_spectrum_for_sr(&f.mcep, FULLBAND_ANALYSIS_SR_HZ);
                let bark = &bark_buf[..bins];
                let band_db = (256..=448)
                    .map(|k| {
                        sample_bark_log_table_for_sr(
                            bark,
                            (k as f32) * (BIN_HZ as f32),
                            FULLBAND_ANALYSIS_SR_HZ,
                        ) * neper_to_db
                    })
                    .sum::<f64>()
                    / 193.0;
                acc += band_db;
                n += 1;
            }
        }
        if n > 0 { acc / (n as f64) } else { -120.0 }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn fullband_32k_copy_synthesis_preserves_hf_air_and_f0() {
        let orig = make_rich_test_utterance_32k();
        let frames = analyze_wav_world_for_sr(
            &orig,
            FULLBAND_ANALYSIS_SR_HZ,
            65.0,
            380.0,
            FULLBAND_ANALYSIS_SR_HZ,
        );
        assert!(frames.len() >= 100);

        let meta = compute_speaker_meta_for_sr(
            &frames,
            "fullband-ref",
            false,
            17.4,
            FULLBAND_ANALYSIS_SR_HZ,
        );
        assert_eq!(meta.sample_rate, FULLBAND_ANALYSIS_SR_HZ);
        assert!(
            (meta.base_f0_hz - 145.0).abs() < 12.0,
            "expected median F0 near 145 Hz, got {:.2} Hz",
            meta.base_f0_hz
        );

        let voiced_ap4: Vec<f32> = frames
            .iter()
            .filter(|f| f.voiced && f.log_energy > -6.0)
            .map(|f| f.ap[4])
            .collect();
        assert!(
            voiced_ap4.len() >= 20,
            "expected >= 20 voiced frames with measured band-4 ap"
        );
        assert!(
            voiced_ap4
                .iter()
                .all(|&a| a.is_finite() && (0.15..=0.96).contains(&a)),
            "band 4 D4C aperiodicity out of calibrated range"
        );

        let profile = identity_profile_for(&meta);
        let synth_48k = synthesize_world_frames(
            &frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions {
                sample_rate: 48_000,
                ..VocoderSynthOptions::default()
            },
        );
        assert_eq!(synth_48k.len(), frames.len() * 240);
        assert!(synth_48k.iter().all(|s| s.is_finite() && s.abs() <= 0.99));

        let peak_amp = synth_48k.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        let max_step_48k = synth_48k
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            peak_amp > 0.1 && max_step_48k < 0.75 * peak_amp,
            "48 kHz fullband pop detected: step={max_step_48k:.4}, peak={peak_amp:.4}"
        );

        let re_frames =
            analyze_wav_world_for_sr(&synth_48k, 48_000, 65.0, 380.0, FULLBAND_ANALYSIS_SR_HZ);
        let re_meta = compute_speaker_meta_for_sr(
            &re_frames,
            "re-analyzed-32k",
            false,
            17.4,
            FULLBAND_ANALYSIS_SR_HZ,
        );

        let f0_rel_err = ((re_meta.base_f0_hz - meta.base_f0_hz) / meta.base_f0_hz).abs();
        assert!(
            f0_rel_err < 0.02,
            "fullband 32k -> 48k F0 error {:.2}% >= 2.0% ({:.2} vs {:.2} Hz)",
            f0_rel_err * 100.0,
            re_meta.base_f0_hz,
            meta.base_f0_hz
        );

        let orig_ltas = mean_voiced_spectrum_db_32k(&frames);
        let synth_ltas = mean_voiced_spectrum_db_32k(&re_frames);
        let fullband_rmse_db = ((3..=448)
            .map(|k| (synth_ltas[k] - orig_ltas[k]).powi(2))
            .sum::<f64>()
            / 446.0)
            .sqrt();
        assert!(
            fullband_rmse_db < 2.0,
            "fullband 0-14 kHz LTAS RMSE {fullband_rmse_db:.3} dB >= 2.0 dB"
        );

        let orig_hf_mean = (256..=448).map(|k| orig_ltas[k]).sum::<f64>() / 193.0;
        let synth_hf_mean = (256..=448).map(|k| synth_ltas[k]).sum::<f64>() / 193.0;
        let hf_drift_db = (synth_hf_mean - orig_hf_mean).abs();
        assert!(
            hf_drift_db < 2.0,
            "8-14 kHz HF air level drifted {hf_drift_db:.2} dB (orig={orig_hf_mean:.2}, synth={synth_hf_mean:.2})"
        );

        let sib_hf_orig = mean_unvoiced_hf_db_32k(&frames[56..76]);
        let sib_hf_synth = mean_unvoiced_hf_db_32k(&re_frames[56..76.min(re_frames.len())]);
        assert!(
            (sib_hf_synth - sib_hf_orig).abs() < 3.0,
            "sibilant 8-14 kHz drifted {:.2} dB (orig={sib_hf_orig:.2}, synth={sib_hf_synth:.2})",
            sib_hf_synth - sib_hf_orig
        );
    }

    #[test]
    fn fullband_32k_dynamic_tilt_and_sculpted_synthesis() {
        let orig = make_rich_test_utterance_32k();
        let frames = analyze_wav_world_for_sr(
            &orig,
            FULLBAND_ANALYSIS_SR_HZ,
            65.0,
            380.0,
            FULLBAND_ANALYSIS_SR_HZ,
        );
        let meta = compute_speaker_meta_for_sr(
            &frames,
            "fullband-ref",
            false,
            17.4,
            FULLBAND_ANALYSIS_SR_HZ,
        );
        let profile = identity_profile_for(&meta);

        // Verify per-frame dynamic `tilt_db` visibly shifts 3 kHz brightness relative to 250 Hz.
        let mut bright_frames = frames.clone();
        let mut warm_frames = frames.clone();
        for f in &mut bright_frames {
            f.tilt_db = 2.5;
        }
        for f in &mut warm_frames {
            f.tilt_db = -2.5;
        }
        let bright_48k = synthesize_world_frames(
            &bright_frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions::default(),
        );
        let warm_48k = synthesize_world_frames(
            &warm_frames,
            &meta,
            &profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions::default(),
        );
        let bright_ltas = mean_voiced_spectrum_db_32k(&analyze_wav_world_for_sr(
            &bright_48k,
            48_000,
            65.0,
            380.0,
            FULLBAND_ANALYSIS_SR_HZ,
        ));
        let warm_ltas = mean_voiced_spectrum_db_32k(&analyze_wav_world_for_sr(
            &warm_48k,
            48_000,
            65.0,
            380.0,
            FULLBAND_ANALYSIS_SR_HZ,
        ));
        let bin_250 = (250.0 / BIN_HZ).round() as usize;
        let bin_3000 = (3000.0 / BIN_HZ).round() as usize;
        let bright_slope = bright_ltas[bin_3000] - bright_ltas[bin_250];
        let warm_slope = warm_ltas[bin_3000] - warm_ltas[bin_250];
        assert!(
            bright_slope > warm_slope + 3.0,
            "expected tilt_db +/-2.5 dB to shift 3 kHz slope > 3 dB (bright={bright_slope:.2}, warm={warm_slope:.2})"
        );

        // Verify non-identity sculpted fullband 32 kHz -> 48 kHz path (liftering + 65 Hz cleanup + room floor).
        let mut sculpted_profile = profile;
        sculpted_profile.name = String::from("studio-fullband-sculpt");
        let sculpted_48k = synthesize_world_frames(
            &frames,
            &meta,
            &sculpted_profile,
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            VocoderSynthOptions::default(),
        );
        assert_eq!(sculpted_48k.len(), frames.len() * 240);
        assert!(
            sculpted_48k
                .iter()
                .all(|s| s.is_finite() && s.abs() <= 0.99)
        );
        assert!(slice_rms(&sculpted_48k) > 0.05);
    }
}
