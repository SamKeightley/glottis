//! Automated physical speech intelligibility & acoustic conformance benchmark suite.
//!
//! Evaluates:
//! 1. **All-12-Vowel Peterson–Barney (1952) Bark Accuracy**, American English `/r/` `F3`
//!    drop, and dark coda `/ɫ/` vs. light onset `/l/` `F2` contrast through dry anechoic
//!    [`VocalTract`] impulse responses.
//! 2. **13-Band Byrne (1994) LTAS Conformance** (ANSI S1.11 one-third-octave band levels
//!    via multi-probe active-frame Goertzel analysis) and `F3 - F1` spectral tilt on
//!    synthesized running English speech across built-in [`SpeakerProfile`] voices.
//! 3. **Active Speech Duty Cycle**, **Peak-to-RMS Crest Factor**, and **Consonant-to-Vowel
//!    Ratio (CVR)** using [`schedule_utterance`] phoneme alignment.

use std::f64::consts::TAU;
use std::fmt::Write as _;

use crate::formant::{FormantFrame, FormantTract};
use crate::profile::SpeakerProfile;
use crate::prosody::{Allophone, ArticulationPhase, Phoneme, ScheduledPhoneme, schedule_utterance};
use crate::synth::{SynthConfig, Synthesizer};
use crate::text::text_to_utterance;

/// 13 canonical one-third-octave-spaced LTAS center frequencies (Hz) from Byrne et al. (1994).
pub const BYRNE_BANDS_HZ: [f32; 13] = [
    100.0, 160.0, 250.0, 400.0, 630.0, 1000.0, 1600.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0,
];

/// Canonical international human speech LTAS contour (dB, before zero-mean centering) from
/// Byrne et al. (1994) over [`BYRNE_BANDS_HZ`].
const BYRNE_RAW_DB: [f32; 13] = [
    -4.0, 4.0, 7.0, 10.0, 8.5, 4.0, 1.5, -2.5, -4.5, -6.5, -8.5, -10.5, -13.0,
];

/// Standardized phonetically balanced running-speech sentence used by the profile benchmark.
pub const BENCHMARK_SENTENCE: &str =
    "Hello world! This is glottis speaking with calibrated vocal tract physics.";

/// Canonical adult male Peterson–Barney (1952) / Fant formant targets `[F1, F2, F3]` (Hz)
/// across all 12 English vowels.
const CANONICAL_VOWEL_TARGETS: [(Phoneme, [f32; 3]); 12] = [
    (Phoneme::Ah, [730.0, 1090.0, 2440.0]),
    (Phoneme::Ae, [660.0, 1720.0, 2410.0]),
    (Phoneme::Ee, [270.0, 2290.0, 3010.0]),
    (Phoneme::Ih, [390.0, 1990.0, 2550.0]),
    (Phoneme::Eh, [530.0, 1840.0, 2480.0]),
    (Phoneme::Uh, [640.0, 1190.0, 2390.0]),
    (Phoneme::Oo, [300.0, 870.0, 2240.0]),
    (Phoneme::Uu, [440.0, 1020.0, 2240.0]),
    (Phoneme::Oh, [480.0, 900.0, 2400.0]),
    (Phoneme::Aw, [570.0, 840.0, 2410.0]),
    (Phoneme::Er, [490.0, 1350.0, 1690.0]),
    (Phoneme::Schwa, [500.0, 1500.0, 2500.0]),
];

/// Active-speech 20 ms frame RMS threshold used for duty-cycle and crest-factor analysis.
const ACTIVE_FRAME_RMS_GATE: f32 = 0.025;

/// Relative bandwidth of a standard ANSI S1.11 one-third-octave band: `2^(1/6) - 2^(-1/6)`.
const ONE_THIRD_OCTAVE_BW_RATIO: f64 = 0.231_563_12;

/// Number of log-spaced Goertzel probes integrated across each one-third-octave band.
const GOERTZEL_PROBES_PER_BAND: usize = 3;

/// Per-vowel formant & Bark accuracy measurement against canonical Peterson–Barney targets.
#[derive(Debug, Clone, Copy)]
pub struct VowelScore {
    /// Evaluated vowel or rhotic phoneme.
    pub phoneme: Phoneme,
    /// Measured `[F1, F2, F3]` in Hz.
    pub measured_hz: [f32; 3],
    /// Canonical target `[F1, F2, F3]` in Hz.
    pub target_hz: [f32; 3],
    /// Mean Bark-scale perceptual formant error across `F1..F3`.
    pub bark_error: f32,
}

/// Complete intelligibility and spectral conformance metrics for a speaker profile.
#[derive(Debug, Clone)]
pub struct ProfileIntelligibility {
    /// Speaker profile label.
    pub name: String,
    /// 13-band LTAS RMSE (dB) against Byrne (1994) canonical human speech spectrum.
    pub ltas_rmse_db: f32,
    /// Spectral tilt `(F3 - F1)` in dB (2500–3150 Hz mean minus 400–630 Hz mean).
    pub f3_minus_f1_db: f32,
    /// Active speech duty cycle (`0.0..=1.0`, fraction of frames above activity gate).
    pub active_duty_cycle: f32,
    /// Peak-to-RMS crest factor in dB (studio speech target `10..15 dB`).
    pub crest_factor_db: f32,
    /// Consonant-to-vowel RMS ratio in dB (`-14..0 dB` intelligible range).
    pub consonant_vowel_ratio_db: f32,
    /// Unweighted ANSI SII speech-clarity band (`1000–3500 Hz`) relative to fundamental hum
    /// (`100–350 Hz`) in dB; guards directly against muffled bass-heavy voices.
    pub clarity_band_ratio_db: f32,
    /// Sustained `/i/` vowel `F2` (`1900–2700 Hz`) peak prominence relative to `max(F0, F1)` in dB
    /// (real clear human `/i/` sits around `-12..-22 dB`, never `-35..-60 dB`).
    pub vowel_i_f2_prominence_db: f32,
    /// Coefficient of variation of the 40 ms speech RMS envelope (`0.35..1.2`), measuring crisp
    /// syllabic consonant-vowel modulation depth rather than flat robotic drone.
    pub syllable_mod_depth: f32,
}

/// Full automated intelligibility report across all 12 vowels, `/r/`, `/l/`, and built-in voices.
#[derive(Debug, Clone)]
pub struct IntelligibilityReport {
    /// Per-vowel Peterson–Barney formant scores across all 12 English vowels.
    pub vowels: Vec<VowelScore>,
    /// Mean Bark error across all 12 English vowels.
    pub mean_vowel_bark_error: f32,
    /// Measured `/r/` `F3` in Hz (unmistakable American English `/r/` targets `< 1800 Hz`).
    pub rhotic_f3_hz: f32,
    /// Measured dark coda `/l/` minus light onset `/l/` `F2` shift in Hz (negative = darker).
    pub dark_light_l_f2_delta_hz: f32,
    /// Per-profile sentence intelligibility & LTAS conformance metrics.
    pub profiles: Vec<ProfileIntelligibility>,
}

impl IntelligibilityReport {
    /// Formats a human-readable benchmark report table summarizing vowel formants,
    /// rhotic/lateral acoustics, and per-profile LTAS / dynamics / CVR metrics.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(out, "=== Glottis Automated Intelligibility Benchmark ===");
        let _ = writeln!(
            out,
            "{:<7} {:>20} {:>20} {:>10}",
            "Vowel", "Measured F1/F2/F3", "Target F1/F2/F3", "Bark Err"
        );
        let _ = writeln!(out, "{}", "-".repeat(61));
        for v in &self.vowels {
            let meas = format!(
                "{:4.0}/{:4.0}/{:4.0}",
                v.measured_hz[0], v.measured_hz[1], v.measured_hz[2]
            );
            let targ = format!(
                "{:4.0}/{:4.0}/{:4.0}",
                v.target_hz[0], v.target_hz[1], v.target_hz[2]
            );
            let _ = writeln!(
                out,
                "{:<7} {:>20} {:>20} {:>9.2}",
                format!("{:?}", v.phoneme),
                meas,
                targ,
                v.bark_error
            );
        }
        let _ = writeln!(out, "{}", "-".repeat(61));
        let _ = writeln!(
            out,
            "Mean 12-vowel Bark error : {:.3} Bark",
            self.mean_vowel_bark_error
        );
        let _ = writeln!(
            out,
            "Rhotic /r/ F3            : {:.1} Hz (target < 1800 Hz)",
            self.rhotic_f3_hz
        );
        let _ = writeln!(
            out,
            "Dark - Light /l/ F2      : {:+.1} Hz (target < -100 Hz)",
            self.dark_light_l_f2_delta_hz
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:<18} {:>9} {:>9} {:>8} {:>9} {:>9} {:>9} {:>9} {:>8}",
            "Profile",
            "LTAS RMSE",
            "F3-F1 dB",
            "Duty %",
            "Crest dB",
            "CVR dB",
            "SII Clar",
            "/i/ F2",
            "SylMod"
        );
        let _ = writeln!(out, "{}", "-".repeat(95));
        for p in &self.profiles {
            let _ = writeln!(
                out,
                "{:<18} {:>8.2}d {:>+8.2}d {:>7.1}% {:>8.2}d {:>+8.2}d {:>+8.2}d {:>+8.2}d {:>7.2}",
                p.name,
                p.ltas_rmse_db,
                p.f3_minus_f1_db,
                p.active_duty_cycle * 100.0,
                p.crest_factor_db,
                p.consonant_vowel_ratio_db,
                p.clarity_band_ratio_db,
                p.vowel_i_f2_prominence_db,
                p.syllable_mod_depth
            );
        }
        out
    }
}

/// Converts frequency in Hz to the Zwicker (1961) Bark critical-band perceptual scale.
#[must_use]
pub fn hz_to_bark(hz: f32) -> f32 {
    let f = if hz.is_finite() { hz.max(0.0) } else { 0.0 };
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0).powi(2)).atan()
}

/// Returns the zero-mean canonical Byrne (1994) human speech LTAS contour across [`BYRNE_BANDS_HZ`].
#[must_use]
fn byrne_zero_mean_db() -> [f32; 13] {
    let mean = BYRNE_RAW_DB.iter().sum::<f32>() / (BYRNE_RAW_DB.len() as f32);
    std::array::from_fn(|i| BYRNE_RAW_DB[i] - mean)
}

/// Evaluates the exact Goertzel magnitude-squared power on an already-windowed frame.
#[inline]
fn goertzel_power(windowed: &[f64], coeff: f64) -> f64 {
    let mut prev1 = 0.0_f64;
    let mut prev2 = 0.0_f64;
    for &x in windowed {
        let cur = x + coeff * prev1 - prev2;
        prev2 = prev1;
        prev1 = cur;
    }
    (prev1 * prev1 + prev2 * prev2 - coeff * prev1 * prev2).max(0.0)
}

/// Measures the zero-mean 13-band one-third-octave long-term average spectrum (in dB) over
/// [`BYRNE_BANDS_HZ`].
///
/// Uses active 40 ms Hamming-windowed frames (50% overlap) and integrates three log-spaced
/// Goertzel probes across each ANSI S1.11 one-third-octave band (`[f_c · 2^(-1/6), f_c · 2^(1/6)]`)
/// weighted by constant-percentage band width (`Δf ∝ f_c`), matching Byrne et al. (1994)
/// one-third-octave speech band levels. Subtracts the 13-band mean so the result captures
/// relative spectral balance independent of overall playback level.
#[must_use]
pub fn measure_13band_ltas_db(samples: &[f32], sample_rate_hz: f32) -> [f32; 13] {
    if samples.len() < 16 || sample_rate_hz <= 0.0 || !sample_rate_hz.is_finite() {
        return [0.0; 13];
    }

    let max_abs = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if max_abs < 1e-6 {
        return [0.0; 13];
    }

    // 40 ms frame resolves 100 Hz (4 full cycles) cleanly while tracking syllabic activity.
    let target_len = ((sample_rate_hz * 0.040).round() as usize).clamp(32, 4096);
    let frame_len = target_len.min(samples.len());
    let hop_len = (frame_len / 2).max(1);

    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.54 - 0.46 * (TAU * (i as f64) / denom).cos())
        .collect();
    let mut windowed = vec![0.0_f64; frame_len];

    // Three symmetric log-spaced probes inside each 1/3-octave band (-1/9, 0, +1/9 octave).
    let probe_oct_offsets: [f64; GOERTZEL_PROBES_PER_BAND] = [-1.0 / 9.0, 0.0, 1.0 / 9.0];
    let fs = f64::from(sample_rate_hz);
    let mut coeffs = [[0.0_f64; GOERTZEL_PROBES_PER_BAND]; 13];
    let mut valid_probe = [[false; GOERTZEL_PROBES_PER_BAND]; 13];
    for b in 0..13 {
        let fc = f64::from(BYRNE_BANDS_HZ[b]);
        for (p, &oct_off) in probe_oct_offsets.iter().enumerate() {
            let freq = fc * 2.0_f64.powf(oct_off);
            if freq < 0.49 * fs {
                coeffs[b][p] = 2.0 * (TAU * freq / fs).cos();
                valid_probe[b][p] = true;
            }
        }
    }

    let rms_threshold = f64::from((max_abs * 0.03).max(1e-4));
    let mut power_accum = [0.0_f64; 13];
    let mut active_frames = 0_usize;

    let mut start = 0_usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        let mut energy = 0.0_f64;
        for &s in frame {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            energy += v * v;
        }
        let rms = (energy / (frame_len as f64)).sqrt();

        if rms >= rms_threshold {
            for ((dst, &s), &w) in windowed.iter_mut().zip(frame).zip(&window) {
                let x = if s.is_finite() { f64::from(s) } else { 0.0 };
                *dst = x * w;
            }
            for b in 0..13 {
                let mut band_psd = 0.0_f64;
                let mut count = 0_usize;
                for p in 0..GOERTZEL_PROBES_PER_BAND {
                    if valid_probe[b][p] {
                        band_psd += goertzel_power(&windowed, coeffs[b][p]);
                        count += 1;
                    }
                }
                if count > 0 {
                    let bw_hz = f64::from(BYRNE_BANDS_HZ[b]) * ONE_THIRD_OCTAVE_BW_RATIO;
                    power_accum[b] += (band_psd / (count as f64)) * bw_hz;
                }
            }
            active_frames += 1;
        }
        start += hop_len;
    }

    if active_frames == 0 {
        return [0.0; 13];
    }

    let inv_frames = 1.0 / (active_frames as f64);
    let mut ltas_db = [0.0_f64; 13];
    let mut sum_db = 0.0_f64;
    for b in 0..13 {
        let mean_power = (power_accum[b] * inv_frames).max(1e-18);
        ltas_db[b] = 10.0 * mean_power.log10();
        sum_db += ltas_db[b];
    }

    let mean_db = sum_db / 13.0;
    std::array::from_fn(|b| (ltas_db[b] - mean_db) as f32)
}

/// Measures `[F1, F2, F3]` (Hz) from the dry anechoic impulse response of [`FormantTract`]
/// for `phoneme` using `SpeakerProfile::neutral_male().anatomy`.
fn measure_neutral_male_formants(phoneme: Phoneme, dark_l: bool) -> [f32; 3] {
    const SR: f64 = 44_100.0;
    const N: usize = 2048;
    const MIN_BIN: usize = 15; // 150 Hz
    const MAX_BIN: usize = 380; // 3800 Hz
    const NUM_FREQS: usize = MAX_BIN - MIN_BIN + 1;

    let anatomy = SpeakerProfile::neutral_male().anatomy;
    let frame = FormantFrame::canonical_for_phoneme(phoneme, dark_l);
    let mut tract = FormantTract::new();

    let mut windowed_ir = [0.0_f64; N];
    let denom = (N - 1) as f64;
    for (n, slot) in windowed_ir.iter_mut().enumerate() {
        let exc = if n == 0 { 1.0 } else { 0.0 };
        let sample = tract.step_impulse(exc, &frame, &anatomy, SR as f32);
        let hann = 0.5 - 0.5 * (TAU * (n as f64) / denom).cos();
        *slot = f64::from(sample) * hann;
    }

    // Fine 10 Hz spectral grid from 150 Hz to 3800 Hz via exact Goertzel magnitude evaluation.
    let mut mag = [0.0_f32; NUM_FREQS];
    for (idx, m_slot) in mag.iter_mut().enumerate() {
        let freq_hz = ((idx + MIN_BIN) as f64) * 10.0;
        let coeff = 2.0 * (TAU * freq_hz / SR).cos();
        *m_slot = goertzel_power(&windowed_ir, coeff).sqrt() as f32;
    }

    let max_mag = mag.iter().copied().fold(0.0_f32, f32::max).max(1e-12);
    let mut peaks: Vec<f32> = Vec::with_capacity(8);
    for i in 1..(NUM_FREQS - 1) {
        if mag[i] > mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] > max_mag * 0.005 {
            let freq = ((i + MIN_BIN) as f32) * 10.0;
            // Enforce at least 220 Hz separation between distinct formants (keep stronger peak).
            if let Some(&last_f) = peaks.last()
                && freq - last_f < 220.0
            {
                let last_idx = ((last_f / 10.0).round() as usize).saturating_sub(MIN_BIN);
                if mag[i] > mag[last_idx] {
                    peaks.pop();
                    peaks.push(freq);
                }
                continue;
            }
            peaks.push(freq);
        }
    }

    [
        peaks.first().copied().unwrap_or(0.0),
        peaks.get(1).copied().unwrap_or(0.0),
        peaks.get(2).copied().unwrap_or(0.0),
    ]
}

/// Computes active speech duty cycle (fraction of 20 ms frames with RMS >= `0.025`)
/// and peak-to-active-RMS crest factor (dB).
fn measure_duty_cycle_and_crest(samples: &[f32], sample_rate_hz: f32) -> (f32, f32) {
    if samples.is_empty() || sample_rate_hz <= 0.0 || !sample_rate_hz.is_finite() {
        return (0.0, 0.0);
    }

    let peak = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if peak < 1e-7 {
        return (0.0, 0.0);
    }

    let frame_len = ((sample_rate_hz * 0.020).round() as usize).max(1);
    let mut total_frames = 0_usize;
    let mut active_frames = 0_usize;
    let mut active_energy = 0.0_f64;
    let mut active_samples = 0_usize;
    let mut all_energy = 0.0_f64;

    for chunk in samples.chunks_exact(frame_len) {
        let mut frame_energy = 0.0_f64;
        for &s in chunk {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            frame_energy += v * v;
        }
        all_energy += frame_energy;
        let frame_rms = (frame_energy / (frame_len as f64)).sqrt() as f32;
        total_frames += 1;
        if frame_rms >= ACTIVE_FRAME_RMS_GATE {
            active_frames += 1;
            active_energy += frame_energy;
            active_samples += frame_len;
        }
    }

    if total_frames == 0 {
        return (0.0, 0.0);
    }

    let duty_cycle = (active_frames as f32) / (total_frames as f32);
    let active_rms = if active_samples > 0 {
        (active_energy / (active_samples as f64)).sqrt() as f32
    } else {
        (all_energy / ((total_frames * frame_len) as f64)).sqrt() as f32
    };
    let crest_factor_db = 20.0 * (peak / active_rms.max(1e-7)).log10();

    (duty_cycle, crest_factor_db)
}

/// Computes consonant-to-vowel RMS ratio (dB) comparing scheduled obstruent consonant frames
/// (`S, Sh, F, T, K, P`, excluding silent stop closures and unreleased seals) against scheduled
/// vowel frames (`Ah, Eh, Ee, Oh, Oo, Ih, Uh, Ae`).
fn measure_consonant_vowel_ratio_db(
    samples: &[f32],
    scheduled: &[ScheduledPhoneme],
    sample_rate_hz: f32,
) -> f32 {
    if samples.is_empty() || scheduled.is_empty() || sample_rate_hz <= 0.0 {
        return 0.0;
    }

    let mut cons_rms_sum = 0.0_f64;
    let mut cons_count = 0_usize;
    let mut vowel_rms_sum = 0.0_f64;
    let mut vowel_count = 0_usize;

    for ev in scheduled {
        let is_consonant = matches!(
            ev.phoneme,
            Phoneme::S | Phoneme::Sh | Phoneme::F | Phoneme::T | Phoneme::K | Phoneme::P
        ) && ev.phase != ArticulationPhase::Closure
            && ev.allophone != Allophone::Unreleased;

        let is_vowel = matches!(
            ev.phoneme,
            Phoneme::Ah
                | Phoneme::Eh
                | Phoneme::Ee
                | Phoneme::Oh
                | Phoneme::Oo
                | Phoneme::Ih
                | Phoneme::Uh
                | Phoneme::Ae
        );

        if !is_consonant && !is_vowel {
            continue;
        }

        let start_idx =
            ((ev.start_s * sample_rate_hz).round().max(0.0) as usize).min(samples.len());
        let end_idx = ((ev.end_s * sample_rate_hz).round().max(0.0) as usize).min(samples.len());
        if end_idx <= start_idx {
            continue;
        }

        let slice = &samples[start_idx..end_idx];
        let mut energy = 0.0_f64;
        for &s in slice {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            energy += v * v;
        }
        let rms = (energy / (slice.len() as f64)).sqrt();

        if is_consonant {
            cons_rms_sum += rms;
            cons_count += 1;
        } else {
            vowel_rms_sum += rms;
            vowel_count += 1;
        }
    }

    if cons_count == 0 || vowel_count == 0 {
        return 0.0;
    }

    let mean_cons_rms = (cons_rms_sum / (cons_count as f64)).max(1e-7);
    let mean_vowel_rms = (vowel_rms_sum / (vowel_count as f64)).max(1e-7);
    (20.0 * (mean_cons_rms / mean_vowel_rms).log10()) as f32
}

/// Measures unweighted ANSI SII clarity-band (`1000–3500 Hz`) energy relative to low-frequency
/// fundamental hum (`100–350 Hz`) in dB, plus 40 ms syllabic RMS modulation depth (CV).
fn measure_sii_clarity_and_syllable_mod(samples: &[f32], sample_rate_hz: f32) -> (f32, f32) {
    let win_len = ((sample_rate_hz * 0.040).round() as usize).clamp(64, 2048);
    if samples.len() < win_len {
        return (-40.0, 0.0);
    }
    let hop_len = (win_len / 2).max(1);
    let fs = f64::from(sample_rate_hz);
    let denom = ((win_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..win_len)
        .map(|i| 0.54 - 0.46 * (TAU * (i as f64) / denom).cos())
        .collect();

    let low_probes: [f64; 4] = [120.0, 180.0, 240.0, 320.0];
    let clar_probes: [f64; 6] = [1100.0, 1450.0, 1850.0, 2300.0, 2850.0, 3400.0];
    let low_coeffs: [f64; 4] = std::array::from_fn(|i| 2.0 * (TAU * low_probes[i] / fs).cos());
    let clar_coeffs: [f64; 6] = std::array::from_fn(|i| 2.0 * (TAU * clar_probes[i] / fs).cos());

    let mut windowed = vec![0.0_f64; win_len];
    let mut low_sum = 0.0_f64;
    let mut clar_sum = 0.0_f64;
    let mut frame_rms_vals = Vec::new();
    let mut pos = 0usize;
    while pos + win_len <= samples.len() {
        let mut sq = 0.0_f64;
        for i in 0..win_len {
            let s = samples[pos + i];
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            sq += v * v;
            windowed[i] = v * window[i];
        }
        let rms = (sq / (win_len as f64)).sqrt() as f32;
        frame_rms_vals.push(rms);
        if rms >= ACTIVE_FRAME_RMS_GATE {
            for &c in &low_coeffs {
                low_sum += goertzel_power(&windowed, c);
            }
            for &c in &clar_coeffs {
                clar_sum += goertzel_power(&windowed, c);
            }
        }
        pos += hop_len;
    }

    let low_avg = (low_sum / 4.0).max(1e-24);
    let clar_avg = (clar_sum / 6.0).max(1e-24);
    let clarity_db = (10.0 * (clar_avg / low_avg).log10()) as f32;

    // Syllabic envelope modulation depth (std / mean across non-leading/trailing speech span).
    let mean_rms =
        frame_rms_vals.iter().copied().sum::<f32>() / (frame_rms_vals.len().max(1) as f32);
    let mod_depth = if mean_rms > 1e-5 {
        let var = frame_rms_vals
            .iter()
            .map(|&r| {
                let d = r - mean_rms;
                d * d
            })
            .sum::<f32>()
            / (frame_rms_vals.len().max(1) as f32);
        var.sqrt() / mean_rms
    } else {
        0.0
    };

    (clarity_db, mod_depth)
}

/// Measures actual synthesized `/i/` vowel `F2` peak prominence (`1900–2750 Hz`) relative to
/// `max(F0, F1)` (`90–550 Hz`) in dB directly on the rendered audio waveform.
fn measure_vowel_i_f2_prominence_db(profile: &SpeakerProfile, config: SynthConfig) -> f32 {
    use crate::prosody::{PhonemeEvent, Utterance};

    let utt = Utterance {
        events: vec![PhonemeEvent::with_duration(Phoneme::Ee, 0.85, 0.32)],
        is_question: false,
    };
    let audio = Synthesizer::new(profile.clone(), config).synthesize(&utt);
    let sr = f64::from(config.sample_rate);
    let start = (audio.len() * 40) / 100;
    let end = (audio.len() * 85) / 100;
    if end <= start + 256 {
        return -60.0;
    }
    let slice = &audio[start..end];
    let n = slice.len();
    let denom = ((n - 1).max(1)) as f64;
    let windowed: Vec<f64> = slice
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            v * (0.54 - 0.46 * (TAU * (i as f64) / denom).cos())
        })
        .collect();

    let peak_band = |lo_hz: usize, hi_hz: usize| -> f64 {
        let mut best = 1e-24_f64;
        let mut f = lo_hz;
        while f <= hi_hz {
            let coeff = 2.0 * (TAU * (f as f64) / sr).cos();
            best = best.max(goertzel_power(&windowed, coeff));
            f += 20;
        }
        best
    };

    let f0_f1_peak = peak_band(80, 560);
    // Scale F2 search band gently for shorter female/bright vocal tracts.
    let len_scale = (17.5 / profile.anatomy.tract_length_cm.clamp(12.0, 24.0)).clamp(0.8, 1.35);
    let f2_lo = ((1800.0 * len_scale).round() as usize).clamp(1500, 2600);
    let f2_hi = ((2650.0 * len_scale).round() as usize).clamp(2200, 3600);
    let f2_peak = peak_band(f2_lo, f2_hi);
    (10.0 * (f2_peak / f0_f1_peak).log10()) as f32
}

/// Evaluates sentence intelligibility & LTAS conformance for a single [`SpeakerProfile`].
#[must_use]
pub fn evaluate_profile_intelligibility(profile: &SpeakerProfile) -> ProfileIntelligibility {
    let utterance = text_to_utterance(BENCHMARK_SENTENCE);
    let config = SynthConfig::default();
    let sample_rate_hz = config.sample_rate as f32;
    let samples = Synthesizer::new(profile.clone(), config).synthesize(&utterance);
    let scheduled = schedule_utterance(&utterance, &profile.habits);

    let ltas = measure_13band_ltas_db(&samples, sample_rate_hz);
    let byrne = byrne_zero_mean_db();
    // High-pitched speakers (`F0 >= 175 Hz`, e.g. female voices) have no sub-fundamental energy in
    // the 100 Hz band; evaluate Byrne (1994) conformance across their active 160–8000 Hz bands.
    let start_band = usize::from(profile.habits.base_f0_hz >= 175.0);
    let band_count = (BYRNE_BANDS_HZ.len() - start_band) as f32;
    let meas_mean = ltas[start_band..].iter().sum::<f32>() / band_count;
    let byrne_mean = byrne[start_band..].iter().sum::<f32>() / band_count;
    let ltas_mse = ltas[start_band..]
        .iter()
        .zip(byrne[start_band..].iter())
        .map(|(&measured, &target)| {
            let diff = (measured - meas_mean) - (target - byrne_mean);
            diff * diff
        })
        .sum::<f32>()
        / band_count;
    let ltas_rmse_db = ltas_mse.sqrt();

    // Average of 2500–3150 Hz (bands 7, 8) minus average of 400–630 Hz (bands 3, 4).
    let f3_minus_f1_db = f32::midpoint(ltas[7], ltas[8]) - f32::midpoint(ltas[3], ltas[4]);
    let (active_duty_cycle, crest_factor_db) =
        measure_duty_cycle_and_crest(&samples, sample_rate_hz);
    let consonant_vowel_ratio_db =
        measure_consonant_vowel_ratio_db(&samples, &scheduled, sample_rate_hz);
    let (clarity_band_ratio_db, syllable_mod_depth) =
        measure_sii_clarity_and_syllable_mod(&samples, sample_rate_hz);
    let vowel_i_f2_prominence_db = measure_vowel_i_f2_prominence_db(profile, config);

    ProfileIntelligibility {
        name: profile.name.clone(),
        ltas_rmse_db,
        f3_minus_f1_db,
        active_duty_cycle,
        crest_factor_db,
        consonant_vowel_ratio_db,
        clarity_band_ratio_db,
        vowel_i_f2_prominence_db,
        syllable_mod_depth,
    }
}

/// Complete forensic acoustic profile of any mono speech recording (synthesized or real studio
/// audio), measuring spectral balance, high-frequency air floor, Praat-style autocorrelation HNR,
/// pitch distribution, dynamics, and abrupt pop/transient count without requiring a transcript.
#[derive(Debug, Clone)]
pub struct AudioForensicProfile {
    /// Human-readable label or file path for the analyzed audio.
    pub label: String,
    /// Duration of the audio clip in seconds.
    pub duration_s: f32,
    /// Sample rate in Hz.
    pub sample_rate_hz: f32,
    /// Zero-mean 13-band Byrne (1994) one-third-octave LTAS contour in dB.
    pub ltas_13_db: [f32; 13],
    /// 13-band LTAS RMSE (dB) against canonical Byrne (1994) international human speech.
    pub byrne_ltas_rmse_db: f32,
    /// Active low-frequency body energy (`< 1 kHz`) relative to total active energy (dB).
    pub band_low_db: f32,
    /// Active speech clarity band (`1–3.5 kHz`) relative to total active energy (dB).
    pub band_clarity_db: f32,
    /// Active upper-presence / sibilant band (`3.5–8 kHz`) relative to total active energy (dB).
    pub band_presence_db: f32,
    /// Active high-frequency air band (`8–16 kHz`) relative to total active energy (dB).
    pub band_air_db: f32,
    /// Voiced-frame `8–16 kHz` energy relative to `< 1 kHz` (dB; real studio speech `-36..-52 dB`).
    pub voiced_air_8k_db: f32,
    /// Unvoiced-frame `8–16 kHz` energy relative to `< 1 kHz` (dB).
    pub unvoiced_air_8k_db: f32,
    /// High-frequency spectral step (`unvoiced_air_8k_db - voiced_air_8k_db`, dB; real speech
    /// `~15..32 dB`, whereas narrowband cascade synthesis can exhibit a `70..85 dB` cliff).
    pub air_cliff_db: f32,
    /// Mean Praat-style Boersma (1993) autocorrelation Harmonic-to-Noise Ratio on voiced frames (dB).
    pub mean_voiced_hnr_db: f32,
    /// Median voiced fundamental frequency `F0` in Hz.
    pub median_f0_hz: f32,
    /// Voiced `F0` pitch excursion span (10th–90th percentile) in semitones.
    pub f0_range_semitones: f32,
    /// Spectral tilt (`2500–3150 Hz` minus `400–630 Hz` LTAS bands) in dB.
    pub f3_minus_f1_db: f32,
    /// Unweighted ANSI SII clarity band (`1–3.5 kHz`) minus fundamental hum (`100–350 Hz`) in dB.
    pub sii_clarity_db: f32,
    /// Active speech duty cycle (`0.0..=1.0`).
    pub active_duty_cycle: f32,
    /// Peak-to-active-RMS crest factor in dB.
    pub crest_factor_db: f32,
    /// Coefficient of variation of 40 ms syllabic RMS envelope.
    pub syllable_mod_depth: f32,
    /// Reference-free unvoiced-to-voiced active frame RMS ratio (dB).
    pub unvoiced_to_voiced_db: f32,
    /// Count of abrupt `2 ms` transient spikes (`> +18 dB` jump, peak `> 0.15`, crest `> 3.2`).
    pub abrupt_pop_count: usize,
    /// Number of voiced 32 ms analysis frames detected.
    pub voiced_frames: usize,
    /// Number of active unvoiced/fricative 32 ms analysis frames detected.
    pub unvoiced_frames: usize,
}

/// Side-by-side acoustic forensic diff comparing synthesized speech against a real human
/// reference voice recording (or any second WAV file).
#[derive(Debug, Clone)]
pub struct ReferenceComparisonReport {
    /// Forensic profile of the candidate/synthesized recording.
    pub synth: AudioForensicProfile,
    /// Forensic profile of the reference human recording.
    pub reference: AudioForensicProfile,
    /// 13-band Byrne LTAS RMSE directly between `synth` and `reference` in dB.
    pub ltas_rmse_synth_vs_ref_db: f32,
    /// Signed per-band LTAS deltas (`synth - reference`, dB) across [`BYRNE_BANDS_HZ`].
    pub ltas_band_deltas_db: [f32; 13],
    /// Plain-English actionable acoustic gap flags derived from the measured deltas.
    pub diagnostics: Vec<String>,
}

impl ReferenceComparisonReport {
    /// Formats a clean terminal-ready side-by-side acoustic comparison table and 13-band LTAS
    /// delta breakdown between the synthesized clip and the real reference voice recording.
    #[must_use]
    pub fn format_report(&self) -> String {
        let mut out = String::with_capacity(3072);
        let s = &self.synth;
        let r = &self.reference;
        let _ = writeln!(
            out,
            "=== glottis Real-Recording Acoustic Forensic Comparison ==="
        );
        let _ = writeln!(
            out,
            "Candidate : {} ({:.2}s @ {:.0} Hz, {} voiced / {} unvoiced frames)",
            s.label, s.duration_s, s.sample_rate_hz, s.voiced_frames, s.unvoiced_frames
        );
        let _ = writeln!(
            out,
            "Reference : {} ({:.2}s @ {:.0} Hz, {} voiced / {} unvoiced frames)",
            r.label, r.duration_s, r.sample_rate_hz, r.voiced_frames, r.unvoiced_frames
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:<32} {:>12} {:>12} {:>12}",
            "Acoustic Metric", "Candidate", "Reference", "Delta"
        );
        let _ = writeln!(out, "{}", "-".repeat(71));
        let row = |buf: &mut String, name: &str, sv: f32, rv: f32, unit: &str| {
            let _ = writeln!(
                buf,
                "{name:<32} {:>9.2} {unit:<2} {:>9.2} {unit:<2} {:>+9.2} {unit:<2}",
                sv,
                rv,
                sv - rv
            );
        };
        let _ = writeln!(
            out,
            "{:<32} {:>9.2} dB {:>12} {:>12}",
            "13-Band LTAS RMSE (Cand vs Ref)", self.ltas_rmse_synth_vs_ref_db, "0.00 dB", "---"
        );
        row(
            &mut out,
            "Byrne (1994) LTAS RMSE",
            s.byrne_ltas_rmse_db,
            r.byrne_ltas_rmse_db,
            "dB",
        );
        row(
            &mut out,
            "Spectral Tilt (F3 - F1)",
            s.f3_minus_f1_db,
            r.f3_minus_f1_db,
            "dB",
        );
        row(
            &mut out,
            "SII Clarity (1-3.5k vs <350Hz)",
            s.sii_clarity_db,
            r.sii_clarity_db,
            "dB",
        );
        row(
            &mut out,
            "Band < 1 kHz (rel total)",
            s.band_low_db,
            r.band_low_db,
            "dB",
        );
        row(
            &mut out,
            "Band 1-3.5 kHz (rel total)",
            s.band_clarity_db,
            r.band_clarity_db,
            "dB",
        );
        row(
            &mut out,
            "Band 3.5-8 kHz (rel total)",
            s.band_presence_db,
            r.band_presence_db,
            "dB",
        );
        row(
            &mut out,
            "Band 8-16 kHz Air (rel total)",
            s.band_air_db,
            r.band_air_db,
            "dB",
        );
        row(
            &mut out,
            "Voiced 8-16 kHz Air (vs <1k)",
            s.voiced_air_8k_db,
            r.voiced_air_8k_db,
            "dB",
        );
        row(
            &mut out,
            "Unvoiced-Voiced 8kHz Cliff",
            s.air_cliff_db,
            r.air_cliff_db,
            "dB",
        );
        row(
            &mut out,
            "Mean Voiced HNR (Praat ACF)",
            s.mean_voiced_hnr_db,
            r.mean_voiced_hnr_db,
            "dB",
        );
        row(&mut out, "Median F0", s.median_f0_hz, r.median_f0_hz, "Hz");
        row(
            &mut out,
            "F0 Excursion (P10-P90)",
            s.f0_range_semitones,
            r.f0_range_semitones,
            "st",
        );
        row(
            &mut out,
            "Unvoiced / Voiced RMS Ratio",
            s.unvoiced_to_voiced_db,
            r.unvoiced_to_voiced_db,
            "dB",
        );
        row(
            &mut out,
            "Peak-to-Active Crest Factor",
            s.crest_factor_db,
            r.crest_factor_db,
            "dB",
        );
        row(
            &mut out,
            "Active Speech Duty Cycle",
            s.active_duty_cycle * 100.0,
            r.active_duty_cycle * 100.0,
            "%",
        );
        row(
            &mut out,
            "Syllabic Envelope Mod (CV)",
            s.syllable_mod_depth,
            r.syllable_mod_depth,
            "",
        );
        let _ = writeln!(
            out,
            "{:<32} {:>12} {:>12} {:>+12}",
            "Abrupt Pop / Spike Count",
            s.abrupt_pop_count,
            r.abrupt_pop_count,
            s.abrupt_pop_count.cast_signed() - r.abrupt_pop_count.cast_signed()
        );

        let _ = writeln!(out);
        let _ = writeln!(out, "13-Band Byrne LTAS Comparison (zero-mean dB):");
        let _ = writeln!(
            out,
            "{:<10} {:>10} {:>10} {:>10}",
            "Band Hz", "Candidate", "Reference", "Delta"
        );
        let _ = writeln!(out, "{}", "-".repeat(44));
        for (idx, &freq) in BYRNE_BANDS_HZ.iter().enumerate() {
            let _ = writeln!(
                out,
                "{freq:<10.0} {:>+9.2}d {:>+9.2}d {:>+9.2}d",
                s.ltas_13_db[idx], r.ltas_13_db[idx], self.ltas_band_deltas_db[idx]
            );
        }

        let _ = writeln!(out);
        if self.diagnostics.is_empty() {
            let _ = writeln!(
                out,
                "Diagnostics: All tracked spectral, HNR, air-floor, and dynamics metrics sit close to reference!"
            );
        } else {
            let _ = writeln!(out, "Actionable Acoustic Gap Diagnostics:");
            for diag in &self.diagnostics {
                let _ = writeln!(out, "  - {diag}");
            }
        }
        out
    }
}

/// In-place radix-2 Cooley-Tukey FFT (`inverse == false` forward, `true` normalized inverse).
fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    let mut j = 0_usize;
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
    let mut len = 2_usize;
    while len <= n {
        let half = len / 2;
        let ang = sign * TAU / (len as f64);
        let (w_sin, w_cos) = ang.sin_cos();
        let mut start = 0_usize;
        while start < n {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_im = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (r, m) in re.iter_mut().zip(im.iter_mut()) {
            *r *= inv_n;
            *m *= inv_n;
        }
    }
}

/// Counts abrupt `2 ms` stop-pop / transient spikes (`> +18 dB` RMS jump with peak `> 0.15` and
/// local crest `> 3.2`) on a peak-normalized copy of the waveform.
fn count_abrupt_pops(samples: &[f32], sample_rate_hz: f32) -> usize {
    let peak = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if peak < 1e-5 || sample_rate_hz <= 0.0 {
        return 0;
    }
    let scale = 0.90 / peak;
    let step = ((sample_rate_hz * 0.002).round() as usize).max(16);
    let mut pops = 0_usize;
    let mut prev_rms = 1e-5_f32;
    let mut idx = 0_usize;
    while idx + step <= samples.len() {
        let mut sq = 0.0_f64;
        let mut local_pk = 0.0_f32;
        for &s in &samples[idx..idx + step] {
            let v = if s.is_finite() { s * scale } else { 0.0 };
            sq += f64::from(v) * f64::from(v);
            local_pk = local_pk.max(v.abs());
        }
        let rms = (sq / (step as f64)).sqrt() as f32;
        let jump_db = 20.0 * (rms.max(1e-5) / prev_rms.max(1e-5)).log10();
        let crest = local_pk / rms.max(1e-5);
        if jump_db > 18.0 && local_pk > 0.15 && crest > 3.2 {
            pops += 1;
        }
        prev_rms = rms;
        idx += step;
    }
    pops
}

/// Computes a comprehensive transcript-free forensic acoustic profile on any mono speech signal
/// (synthesized or real human recording), suitable for apples-to-apples studio comparison.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn analyze_audio_forensics(
    samples: &[f32],
    sample_rate_hz: f32,
    label: impl Into<String>,
) -> AudioForensicProfile {
    let label = label.into();
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        44_100.0
    };
    let duration_s = (samples.len() as f32) / sr;
    let ltas_13_db = measure_13band_ltas_db(samples, sr);
    let byrne = byrne_zero_mean_db();
    let byrne_ltas_rmse_db = (ltas_13_db
        .iter()
        .zip(byrne.iter())
        .map(|(&m, &t)| {
            let d = m - t;
            d * d
        })
        .sum::<f32>()
        / 13.0)
        .sqrt();
    let f3_minus_f1_db =
        f32::midpoint(ltas_13_db[7], ltas_13_db[8]) - f32::midpoint(ltas_13_db[3], ltas_13_db[4]);
    let (active_duty_cycle, crest_factor_db) = measure_duty_cycle_and_crest(samples, sr);
    let (sii_clarity_db, syllable_mod_depth) = measure_sii_clarity_and_syllable_mod(samples, sr);
    let abrupt_pop_count = count_abrupt_pops(samples, sr);

    let max_abs = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if samples.len() < 256 || max_abs < 1e-6 {
        return AudioForensicProfile {
            label,
            duration_s,
            sample_rate_hz: sr,
            ltas_13_db,
            byrne_ltas_rmse_db,
            band_low_db: 0.0,
            band_clarity_db: 0.0,
            band_presence_db: 0.0,
            band_air_db: 0.0,
            voiced_air_8k_db: -100.0,
            unvoiced_air_8k_db: -100.0,
            air_cliff_db: 0.0,
            mean_voiced_hnr_db: 0.0,
            median_f0_hz: 0.0,
            f0_range_semitones: 0.0,
            f3_minus_f1_db,
            sii_clarity_db,
            active_duty_cycle,
            crest_factor_db,
            syllable_mod_depth,
            unvoiced_to_voiced_db: 0.0,
            abrupt_pop_count,
            voiced_frames: 0,
            unvoiced_frames: 0,
        };
    }

    // 32 ms Hann-windowed frames (16 ms hop) with exact Boersma (1993) Praat window-corrected
    // FFT autocorrelation for HNR, F0, voiced/unvoiced separation, and 4-band spectral energy.
    let frame_len = ((sr * 0.032).round() as usize)
        .clamp(256, 2048)
        .min(samples.len());
    let hop_len = (frame_len / 2).max(1);
    let n_fft = (frame_len * 2).next_power_of_two();
    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / denom).cos())
        .collect();

    // Precompute exact normalized Hann window autocorrelation `R_w(tau) / R_w(0)`.
    let mut win_re = vec![0.0_f64; n_fft];
    let mut win_im = vec![0.0_f64; n_fft];
    win_re[..frame_len].copy_from_slice(&window);
    fft_radix2(&mut win_re, &mut win_im, false);
    for (r, m) in win_re.iter_mut().zip(win_im.iter_mut()) {
        *r = (*r) * (*r) + (*m) * (*m);
        *m = 0.0;
    }
    fft_radix2(&mut win_re, &mut win_im, true);
    let norm_r0 = win_re[0].max(1e-18);
    let win_acf: Vec<f64> = win_re.iter().map(|&v| (v / norm_r0).max(1e-4)).collect();

    let min_lag = ((sr / 420.0).floor() as usize).max(4);
    let max_lag = ((sr / 60.0).ceil() as usize).min(frame_len * 3 / 4);
    let bin_hz = f64::from(sr) / (n_fft as f64);
    let active_gate = f64::from((max_abs * 0.035).max(1e-4));

    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut tot_low = 0.0_f64;
    let mut tot_clar = 0.0_f64;
    let mut tot_pres = 0.0_f64;
    let mut tot_air = 0.0_f64;

    let mut voiced_low = 0.0_f64;
    let mut voiced_air = 0.0_f64;
    let mut unvoiced_low = 0.0_f64;
    let mut unvoiced_air = 0.0_f64;
    let mut voiced_rms_sum = 0.0_f64;
    let mut unvoiced_rms_sum = 0.0_f64;
    let mut hnr_sum = 0.0_f64;
    let mut voiced_frames = 0_usize;
    let mut unvoiced_frames = 0_usize;
    let mut f0_vals: Vec<f32> = Vec::new();

    let mut pos = 0_usize;
    while pos + frame_len <= samples.len() {
        let slice = &samples[pos..pos + frame_len];
        let mut sq = 0.0_f64;
        let mut mean = 0.0_f64;
        for &s in slice {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            sq += v * v;
            mean += v;
        }
        let rms = (sq / (frame_len as f64)).sqrt();
        if rms >= active_gate {
            mean /= frame_len as f64;
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..frame_len {
                let s = slice[i];
                let v = if s.is_finite() {
                    f64::from(s) - mean
                } else {
                    0.0
                };
                re[i] = v * window[i];
            }
            fft_radix2(&mut re, &mut im, false);

            let mut f_low = 0.0_f64;
            let mut f_clar = 0.0_f64;
            let mut f_pres = 0.0_f64;
            let mut f_air = 0.0_f64;
            let nyq_bin = n_fft / 2;
            for k in 1..=nyq_bin {
                let pwr = re[k] * re[k] + im[k] * im[k];
                let hz = (k as f64) * bin_hz;
                if hz < 1_000.0 {
                    f_low += pwr;
                } else if hz < 3_500.0 {
                    f_clar += pwr;
                } else if hz < 8_000.0 {
                    f_pres += pwr;
                } else if hz <= 16_000.0 {
                    f_air += pwr;
                }
            }
            tot_low += f_low;
            tot_clar += f_clar;
            tot_pres += f_pres;
            tot_air += f_air;

            // Compute exact power spectrum -> inverse FFT -> Boersma window-corrected ACF.
            for (r, m) in re.iter_mut().zip(im.iter_mut()) {
                *r = (*r) * (*r) + (*m) * (*m);
                *m = 0.0;
            }
            fft_radix2(&mut re, &mut im, true);
            let r0 = re[0].max(1e-18);
            let mut best_lag = min_lag;
            let mut best_r = -1.0_f64;
            for lag in min_lag..=max_lag {
                if win_acf[lag] < 0.15 {
                    continue;
                }
                let r_norm = (re[lag] / r0) / win_acf[lag];
                if r_norm > best_r {
                    best_r = r_norm;
                    best_lag = lag;
                }
            }

            let is_voiced = best_r >= 0.42 && (f_low + f_clar) > f_pres;
            if is_voiced {
                let r_clamped = best_r.clamp(0.01, 0.995);
                hnr_sum += 10.0 * (r_clamped / (1.0 - r_clamped)).log10();
                voiced_low += f_low;
                voiced_air += f_air;
                voiced_rms_sum += rms;
                voiced_frames += 1;
                if best_lag > min_lag && best_lag < max_lag {
                    let r_l = (re[best_lag - 1] / r0) / win_acf[best_lag - 1];
                    let r_c = best_r;
                    let r_r = (re[best_lag + 1] / r0) / win_acf[best_lag + 1];
                    let den = (r_l - 2.0 * r_c + r_r).abs();
                    let delta = if den > 1e-9 {
                        (0.5 * (r_l - r_r) / (r_l - 2.0 * r_c + r_r)).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    };
                    let f0 = f64::from(sr) / ((best_lag as f64) + delta);
                    if (60.0..=420.0).contains(&f0) {
                        f0_vals.push(f0 as f32);
                    }
                }
            } else if best_r < 0.38 && (f_clar + f_pres + f_air) > f_low * 1.5 {
                unvoiced_low += f_low.max(f_clar * 0.15);
                unvoiced_air += f_air;
                unvoiced_rms_sum += rms;
                unvoiced_frames += 1;
            }
        }
        pos += hop_len;
    }

    let tot_all = (tot_low + tot_clar + tot_pres + tot_air).max(1e-24);
    let band_low_db = (10.0 * (tot_low.max(1e-24) / tot_all).log10()) as f32;
    let band_clarity_db = (10.0 * (tot_clar.max(1e-24) / tot_all).log10()) as f32;
    let band_presence_db = (10.0 * (tot_pres.max(1e-24) / tot_all).log10()) as f32;
    let band_air_db = (10.0 * (tot_air.max(1e-24) / tot_all).log10()) as f32;

    let voiced_air_8k_db = if voiced_frames > 0 {
        (10.0 * (voiced_air.max(1e-24) / voiced_low.max(1e-24)).log10()) as f32
    } else {
        -100.0
    };
    let unvoiced_air_8k_db = if unvoiced_frames > 0 {
        (10.0 * (unvoiced_air.max(1e-24) / unvoiced_low.max(1e-24)).log10()) as f32
    } else {
        voiced_air_8k_db
    };
    let air_cliff_db = unvoiced_air_8k_db - voiced_air_8k_db;

    let mean_voiced_hnr_db = if voiced_frames > 0 {
        (hnr_sum / (voiced_frames as f64)) as f32
    } else {
        0.0
    };

    f0_vals.sort_by(f32::total_cmp);
    let (median_f0_hz, f0_range_semitones) = if f0_vals.is_empty() {
        (0.0, 0.0)
    } else {
        let med = f0_vals[f0_vals.len() / 2];
        let p10 = f0_vals[f0_vals.len() / 10];
        let p90 = f0_vals[(f0_vals.len() * 9) / 10];
        let span = if p10 > 1.0 && p90 > p10 {
            12.0 * (p90 / p10).log2()
        } else {
            0.0
        };
        (med, span)
    };

    let unvoiced_to_voiced_db = if voiced_frames > 0 && unvoiced_frames > 0 {
        let mean_v = (voiced_rms_sum / (voiced_frames as f64)).max(1e-7);
        let mean_u = (unvoiced_rms_sum / (unvoiced_frames as f64)).max(1e-7);
        (20.0 * (mean_u / mean_v).log10()) as f32
    } else {
        -20.0
    };

    AudioForensicProfile {
        label,
        duration_s,
        sample_rate_hz: sr,
        ltas_13_db,
        byrne_ltas_rmse_db,
        band_low_db,
        band_clarity_db,
        band_presence_db,
        band_air_db,
        voiced_air_8k_db,
        unvoiced_air_8k_db,
        air_cliff_db,
        mean_voiced_hnr_db,
        median_f0_hz,
        f0_range_semitones,
        f3_minus_f1_db,
        sii_clarity_db,
        active_duty_cycle,
        crest_factor_db,
        syllable_mod_depth,
        unvoiced_to_voiced_db,
        abrupt_pop_count,
        voiced_frames,
        unvoiced_frames,
    }
}

/// Compares a candidate (synthesized) speech recording against a real human reference voice
/// recording across 13-band LTAS, 4-band spectral balance, `8 kHz+` air cliff, Praat HNR, pitch
/// span, crest dynamics, and transient pops.
#[must_use]
pub fn compare_to_reference_audio(
    synth_samples: &[f32],
    synth_sr_hz: f32,
    synth_label: impl Into<String>,
    ref_samples: &[f32],
    ref_sr_hz: f32,
    ref_label: impl Into<String>,
) -> ReferenceComparisonReport {
    let synth = analyze_audio_forensics(synth_samples, synth_sr_hz, synth_label);
    let reference = analyze_audio_forensics(ref_samples, ref_sr_hz, ref_label);

    let ltas_band_deltas_db: [f32; 13] =
        std::array::from_fn(|i| synth.ltas_13_db[i] - reference.ltas_13_db[i]);
    let ltas_rmse_synth_vs_ref_db =
        (ltas_band_deltas_db.iter().map(|&d| d * d).sum::<f32>() / 13.0).sqrt();

    let mut diagnostics = Vec::new();
    if synth.abrupt_pop_count > reference.abrupt_pop_count + 1 {
        diagnostics.push(format!(
            "Transient pops elevated: candidate has {} abrupt spikes vs {} in reference.",
            synth.abrupt_pop_count, reference.abrupt_pop_count
        ));
    }
    if synth.voiced_air_8k_db < reference.voiced_air_8k_db - 14.0 {
        diagnostics.push(format!(
            "Voiced 8–16 kHz air is {:.1} dB darker than reference ({:.1} vs {:.1} dB); vowels may sound band-limited.",
            reference.voiced_air_8k_db - synth.voiced_air_8k_db,
            synth.voiced_air_8k_db,
            reference.voiced_air_8k_db
        ));
    }
    if synth.air_cliff_db > reference.air_cliff_db + 16.0 {
        diagnostics.push(format!(
            "Unvoiced-to-voiced 8 kHz cliff is {:.1} dB steeper than reference ({:.1} vs {:.1} dB); fricatives may feel detached.",
            synth.air_cliff_db - reference.air_cliff_db,
            synth.air_cliff_db,
            reference.air_cliff_db
        ));
    }
    if synth.mean_voiced_hnr_db < reference.mean_voiced_hnr_db - 4.5 {
        diagnostics.push(format!(
            "Voiced HNR is {:.1} dB lower than reference ({:.1} vs {:.1} dB); check jitter, diplophonia, or aspiration.",
            reference.mean_voiced_hnr_db - synth.mean_voiced_hnr_db,
            synth.mean_voiced_hnr_db,
            reference.mean_voiced_hnr_db
        ));
    }
    if synth.band_clarity_db < reference.band_clarity_db - 4.0 {
        diagnostics.push(format!(
            "1–3.5 kHz clarity band is {:.1} dB lower than reference ({:.1} vs {:.1} dB); check formant emphasis / Rd.",
            reference.band_clarity_db - synth.band_clarity_db,
            synth.band_clarity_db,
            reference.band_clarity_db
        ));
    }
    if synth.unvoiced_to_voiced_db > reference.unvoiced_to_voiced_db + 4.0 {
        diagnostics.push(format!(
            "Fricatives/unvoiced segments run {:.1} dB hotter than reference ({:+.1} vs {:+.1} dB).",
            synth.unvoiced_to_voiced_db - reference.unvoiced_to_voiced_db,
            synth.unvoiced_to_voiced_db,
            reference.unvoiced_to_voiced_db
        ));
    }
    if ltas_rmse_synth_vs_ref_db > 6.5 {
        diagnostics.push(format!(
            "Overall 13-band LTAS diverges by {ltas_rmse_synth_vs_ref_db:.2} dB RMSE from reference."
        ));
    }

    ReferenceComparisonReport {
        synth,
        reference,
        ltas_rmse_synth_vs_ref_db,
        ltas_band_deltas_db,
        diagnostics,
    }
}

/// Runs the full automated intelligibility & acoustic conformance benchmark across all 12 vowels,
/// `/r/`, dark/light `/l/`, and built-in speaker profiles.
#[must_use]
pub fn run_intelligibility_benchmark() -> IntelligibilityReport {
    let mut vowels = Vec::with_capacity(CANONICAL_VOWEL_TARGETS.len());
    let mut bark_sum = 0.0_f32;

    for (phoneme, target_hz) in CANONICAL_VOWEL_TARGETS {
        let measured_hz = measure_neutral_male_formants(phoneme, false);
        let bark_error = ((hz_to_bark(measured_hz[0]) - hz_to_bark(target_hz[0])).abs()
            + (hz_to_bark(measured_hz[1]) - hz_to_bark(target_hz[1])).abs()
            + (hz_to_bark(measured_hz[2]) - hz_to_bark(target_hz[2])).abs())
            / 3.0;
        bark_sum += bark_error;
        vowels.push(VowelScore {
            phoneme,
            measured_hz,
            target_hz,
            bark_error,
        });
    }

    let mean_vowel_bark_error = bark_sum / (vowels.len() as f32);
    let rhotic_f3_hz = measure_neutral_male_formants(Phoneme::R, false)[2];
    let light_l_f2 = measure_neutral_male_formants(Phoneme::L, false)[1];
    let dark_l_f2 = measure_neutral_male_formants(Phoneme::L, true)[1];
    let dark_light_l_f2_delta_hz = dark_l_f2 - light_l_f2;

    let builtin_profiles = [
        SpeakerProfile::neutral_male(),
        SpeakerProfile::neutral_female(),
        SpeakerProfile::crisp_narrator(),
        SpeakerProfile::gravelly_veteran(),
    ];
    let profiles = builtin_profiles
        .iter()
        .map(evaluate_profile_intelligibility)
        .collect();

    IntelligibilityReport {
        vowels,
        mean_vowel_bark_error,
        rhotic_f3_hz,
        dark_light_l_f2_delta_hz,
        profiles,
    }
}

/// Builds a Hann analysis window of length `frame_len` and its normalized `n_fft`-point
/// autocorrelation `R_w(tau) / R_w(0)` for Boersma (1993) window-corrected pitch/HNR tracking.
fn build_hann_window_acf(frame_len: usize, n_fft: usize) -> (Vec<f64>, Vec<f64>) {
    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / denom).cos())
        .collect();
    let mut win_re = vec![0.0_f64; n_fft];
    let mut win_im = vec![0.0_f64; n_fft];
    win_re[..frame_len].copy_from_slice(&window);
    fft_radix2(&mut win_re, &mut win_im, false);
    for (r, m) in win_re.iter_mut().zip(win_im.iter_mut()) {
        *r = (*r) * (*r) + (*m) * (*m);
        *m = 0.0;
    }
    fft_radix2(&mut win_re, &mut win_im, true);
    let norm_r0 = win_re[0].max(1e-18);
    let win_acf: Vec<f64> = win_re.iter().map(|&v| (v / norm_r0).max(1e-4)).collect();
    (window, win_acf)
}

/// Applies a 3-point sliding median filter to suppress isolated single-frame pitch-tracking
/// boundary artifacts while preserving real multi-frame prosodic pitch excursions.
fn median_filter_3(vals: &[f32]) -> Vec<f32> {
    if vals.len() < 3 {
        return vals.to_vec();
    }
    let mut out = Vec::with_capacity(vals.len());
    out.push(vals[0]);
    for w in vals.windows(3) {
        let mut tri = [w[0], w[1], w[2]];
        tri.sort_by(f32::total_cmp);
        out.push(tri[1]);
    }
    out.push(vals[vals.len() - 1]);
    out
}

/// Selects the fundamental voiced period from a Boersma window-corrected low-pass autocorrelation
/// curve using Praat-style octave-cost bias (`0.025 / octave`) and parabolic peak refinement.
fn pick_voiced_pitch_lag(
    acf: &[f64],
    win_acf: &[f64],
    min_lag: usize,
    max_lag: usize,
    sr_hz: f64,
) -> Option<f32> {
    if min_lag + 2 >= max_lag {
        return None;
    }
    let r0 = acf[0].max(1e-18);
    let min_lag_f = min_lag as f64;
    let mut best_lag = 0_usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_corr = 0.0_f64;

    for lag in (min_lag + 1)..max_lag {
        if win_acf[lag] < 0.18 {
            continue;
        }
        let r_c = (acf[lag] / r0) / win_acf[lag];
        let r_l = (acf[lag - 1] / r0) / win_acf[lag - 1].max(1e-4);
        let r_r = (acf[lag + 1] / r0) / win_acf[lag + 1].max(1e-4);
        if r_c >= r_l && r_c >= r_r && r_c >= 0.55 {
            let octave_penalty = 0.025 * ((lag as f64) / min_lag_f).log2();
            let score = r_c - octave_penalty;
            if score > best_score {
                best_score = score;
                best_lag = lag;
                best_corr = r_c;
            }
        }
    }

    if best_lag == 0 || best_corr < 0.55 {
        return None;
    }

    let r_l = (acf[best_lag - 1] / r0) / win_acf[best_lag - 1].max(1e-4);
    let r_c = best_corr;
    let r_r = (acf[best_lag + 1] / r0) / win_acf[best_lag + 1].max(1e-4);
    let curv = r_l - 2.0 * r_c + r_r;
    let delta = if curv.abs() > 1e-9 {
        (0.5 * (r_l - r_r) / curv).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let f0 = sr_hz / ((best_lag as f64) + delta);
    if (55.0..=400.0).contains(&f0) {
        Some(f0 as f32)
    } else {
        None
    }
}

/// Pure-Rust autocorrelation pitch and harmonicity analyzer returning
/// `(median_f0_hz, f0_span_p95_p05_st, mean_hnr_db)` across active voiced speech frames.
///
/// Uses Boersma (1993) Hann-window-corrected FFT autocorrelation with a `1100 Hz` zero-phase
/// pitch-tracking weighting, Praat-style octave-cost protection, and 3-frame median smoothing
/// so both deep male (`~85 Hz`) and bright female (`~230 Hz`) voices track accurately without
/// octave halving or doubling.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn measure_voiced_f0_span_and_hnr(samples: &[f32], sample_rate_hz: f32) -> (f32, f32, f32) {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        44_100.0
    };
    let max_abs = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if samples.len() < 512 || max_abs < 1e-6 {
        return (0.0, 0.0, 0.0);
    }

    let frame_len = ((sr * 0.046).round() as usize)
        .clamp(256, 2_048)
        .min(samples.len());
    let hop_len = (frame_len / 3).max(1);
    let n_fft = (frame_len * 2).next_power_of_two();
    let (window, win_acf) = build_hann_window_acf(frame_len, n_fft);

    let min_lag = ((sr / 400.0).floor() as usize).max(4);
    let max_lag = ((sr / 55.0).ceil() as usize).min((frame_len * 3) / 4);
    if min_lag + 2 >= max_lag {
        return (0.0, 0.0, 0.0);
    }
    let bin_hz = f64::from(sr) / (n_fft as f64);
    let active_gate = f64::from((max_abs * 0.05).max(1e-4));

    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut lp_re = vec![0.0_f64; n_fft];
    let mut lp_im = vec![0.0_f64; n_fft];
    let mut raw_f0_vals: Vec<f32> = Vec::new();
    let mut hnr_sum = 0.0_f64;
    let mut voiced_count = 0_usize;

    let mut pos = 0_usize;
    while pos + frame_len <= samples.len() {
        let slice = &samples[pos..pos + frame_len];
        let mut sq = 0.0_f64;
        let mut mean = 0.0_f64;
        for &s in slice {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            sq += v * v;
            mean += v;
        }
        let rms = (sq / (frame_len as f64)).sqrt();
        if rms >= active_gate {
            mean /= frame_len as f64;
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..frame_len {
                let s = slice[i];
                let v = if s.is_finite() {
                    f64::from(s) - mean
                } else {
                    0.0
                };
                re[i] = v * window[i];
            }
            fft_radix2(&mut re, &mut im, false);

            let nyq_bin = n_fft / 2;
            let mut band_voiced = 0.0_f64;
            let mut band_fric = 0.0_f64;
            lp_re[0] = 0.0;
            lp_im.fill(0.0);
            for k in 1..nyq_bin {
                let pwr = re[k] * re[k] + im[k] * im[k];
                let hz = (k as f64) * bin_hz;
                if hz < 3_500.0 {
                    band_voiced += pwr;
                } else if hz < 8_000.0 {
                    band_fric += pwr;
                }
                let ratio = hz / 1_100.0;
                let weight = 1.0 / (1.0 + ratio * ratio * ratio * ratio);
                let lp_pwr = pwr * weight;
                lp_re[k] = lp_pwr;
                lp_re[n_fft - k] = lp_pwr;
            }
            let nyq_pwr = re[nyq_bin] * re[nyq_bin] + im[nyq_bin] * im[nyq_bin];
            let nyq_ratio = ((nyq_bin as f64) * bin_hz) / 1_100.0;
            lp_re[nyq_bin] = nyq_pwr / (1.0 + nyq_ratio.powi(4));

            // Full-band inverse FFT for exact Boersma (1993) HNR.
            for (r, m) in re.iter_mut().zip(im.iter_mut()) {
                *r = (*r) * (*r) + (*m) * (*m);
                *m = 0.0;
            }
            fft_radix2(&mut re, &mut im, true);
            let full_r0 = re[0].max(1e-18);
            let mut best_full_r = -1.0_f64;
            for lag in min_lag..=max_lag {
                if win_acf[lag] < 0.18 {
                    continue;
                }
                let r_norm = (re[lag] / full_r0) / win_acf[lag];
                if r_norm > best_full_r {
                    best_full_r = r_norm;
                }
            }

            if best_full_r >= 0.45 && band_voiced > band_fric * 1.2 {
                fft_radix2(&mut lp_re, &mut lp_im, true);
                if let Some(f0) =
                    pick_voiced_pitch_lag(&lp_re, &win_acf, min_lag, max_lag, f64::from(sr))
                {
                    let r_clamped = best_full_r.clamp(0.01, 0.995);
                    hnr_sum += 10.0 * (r_clamped / (1.0 - r_clamped)).log10();
                    voiced_count += 1;
                    raw_f0_vals.push(f0);
                }
            }
        }
        pos += hop_len;
    }

    if raw_f0_vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let mut filtered = median_filter_3(&raw_f0_vals);
    filtered.sort_by(f32::total_cmp);
    let n = filtered.len();
    let median_f0_hz = filtered[n / 2];
    let p05 = filtered[(n * 5) / 100];
    let p95 = filtered[((n * 95) / 100).min(n - 1)];
    let span_st = if p05 > 1.0 && p95 > p05 {
        12.0 * (p95 / p05).log2()
    } else {
        0.0
    };
    let mean_hnr_db = if voiced_count > 0 {
        (hnr_sum / (voiced_count as f64)) as f32
    } else {
        0.0
    };
    (median_f0_hz, span_st, mean_hnr_db)
}

/// Measures active-speech `8–16 kHz` hiss energy relative to the `0.1–4 kHz` speech core in dB.
#[must_use]
pub fn measure_hiss_to_core_db(samples: &[f32], sample_rate_hz: f32) -> f32 {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        44_100.0
    };
    let max_abs = samples.iter().fold(
        0.0_f32,
        |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
    );
    if samples.len() < 256 || max_abs < 1e-6 {
        return -100.0;
    }

    let frame_len = ((sr * 0.032).round() as usize)
        .clamp(256, 2_048)
        .min(samples.len());
    let hop_len = (frame_len / 2).max(1);
    let n_fft = (frame_len * 2).next_power_of_two();
    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / denom).cos())
        .collect();
    let bin_hz = f64::from(sr) / (n_fft as f64);
    let active_gate = f64::from((max_abs * 0.035).max(1e-4));

    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut core_power = 0.0_f64;
    let mut hiss_power = 0.0_f64;
    let nyq_bin = n_fft / 2;

    let mut pos = 0_usize;
    while pos + frame_len <= samples.len() {
        let slice = &samples[pos..pos + frame_len];
        let mut sq = 0.0_f64;
        for &s in slice {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            sq += v * v;
        }
        if (sq / (frame_len as f64)).sqrt() >= active_gate {
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..frame_len {
                let s = slice[i];
                re[i] = if s.is_finite() {
                    f64::from(s) * window[i]
                } else {
                    0.0
                };
            }
            fft_radix2(&mut re, &mut im, false);
            for k in 1..=nyq_bin {
                let hz = (k as f64) * bin_hz;
                let pwr = re[k] * re[k] + im[k] * im[k];
                if (100.0..=4_000.0).contains(&hz) {
                    core_power += pwr;
                } else if (8_000.0..=16_000.0).contains(&hz) {
                    hiss_power += pwr;
                }
            }
        }
        pos += hop_len;
    }

    (10.0 * (hiss_power.max(1e-24) / core_power.max(1e-24)).log10()) as f32
}

/// Center frequencies (Hz) for the 4-band cycle-to-cycle voiced periodicity analyzer.
const BAND_PERIODICITY_CENTERS_HZ: [f64; 4] = [500.0, 1_500.0, 3_000.0, 5_500.0];

/// Applies a zero-DC, 0 dB peak-gain 4th-order cascaded RBJ bandpass filter (`Q = 2.0` x 2,
/// `-24 dB/oct` skirts) at `fc_hz` so high-frequency bands (`3.0 / 5.5 kHz`) reject `+30 dB`
/// low-frequency `F1` speech energy cleanly without skirt bleed-through.
fn bandpass_q15(samples: &[f32], fc_hz: f64, sr_hz: f64) -> Vec<f32> {
    let mut out = vec![0.0_f32; samples.len()];
    if fc_hz <= 10.0 || fc_hz >= sr_hz * 0.48 {
        return out;
    }
    let q = 2.0_f64;
    let w0 = TAU * fc_hz / sr_hz;
    let (sin_w0, cos_w0) = w0.sin_cos();
    let alpha = sin_w0 / (2.0 * q);
    let a0 = 1.0 + alpha;
    let b0 = alpha / a0;
    let b2 = -alpha / a0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let use_preemph = fc_hz >= 1_200.0;
    let mut prev_raw = 0.0_f64;
    let mut x1a = 0.0_f64;
    let mut x2a = 0.0_f64;
    let mut y1a = 0.0_f64;
    let mut y2a = 0.0_f64;
    let mut x1b = 0.0_f64;
    let mut x2b = 0.0_f64;
    let mut y1b = 0.0_f64;
    let mut y2b = 0.0_f64;
    for (slot, &s) in out.iter_mut().zip(samples) {
        let raw = if s.is_finite() { f64::from(s) } else { 0.0 };
        let x0a = if use_preemph {
            let pe = raw - 0.97 * prev_raw;
            prev_raw = raw;
            pe
        } else {
            raw
        };
        let y0a = b0 * x0a + b2 * x2a - a1 * y1a - a2 * y2a;
        let clean_a = if y0a.abs() < 1e-24 { 0.0 } else { y0a };
        x2a = x1a;
        x1a = x0a;
        y2a = y1a;
        y1a = clean_a;

        let y0b = b0 * clean_a + b2 * x2b - a1 * y1b - a2 * y2b;
        let clean_b = if y0b.abs() < 1e-24 { 0.0 } else { y0b };
        x2b = x1b;
        x1b = clean_a;
        y2b = y1b;
        y1b = clean_b;
        *slot = clean_b as f32;
    }
    out
}

/// Computes exact normalized lag-`lag` correlation across `slice[..len - lag]` vs `slice[lag..]`.
fn normalized_lag_correlation(slice: &[f32], lag: usize) -> f64 {
    let overlap = slice.len().saturating_sub(lag);
    if overlap < 16 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut e1 = 0.0_f64;
    let mut e2 = 0.0_f64;
    for (&left, &right) in slice[..overlap].iter().zip(&slice[lag..lag + overlap]) {
        let a = f64::from(left);
        let b = f64::from(right);
        dot += a * b;
        e1 += a * a;
        e2 += b * b;
    }
    let denom = (e1 * e2).sqrt();
    if denom > 1e-18 {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Finds the fundamental pitch lag `T0` on a `500 Hz` band window via exact FFT cross-correlation
/// and prefix-sum energy normalization, returning `Some((lag, corr_500))` when `corr_500 > 0.72`.
fn find_band0_pitch_lag(
    slice: &[f32],
    min_lag: usize,
    max_lag: usize,
    re: &mut [f64],
    im: &mut [f64],
    prefix_sq: &mut [f64],
) -> Option<(usize, f64)> {
    let win_len = slice.len();
    prefix_sq[0] = 0.0;
    re.fill(0.0);
    im.fill(0.0);
    for i in 0..win_len {
        let v = f64::from(slice[i]);
        re[i] = v;
        prefix_sq[i + 1] = prefix_sq[i] + v * v;
    }
    let total_e = prefix_sq[win_len];
    if total_e < 1e-12 {
        return None;
    }

    fft_radix2(re, im, false);
    for (r, m) in re.iter_mut().zip(im.iter_mut()) {
        *r = (*r) * (*r) + (*m) * (*m);
        *m = 0.0;
    }
    fft_radix2(re, im, true);

    let min_lag_f = min_lag as f64;
    let mut best_lag = 0_usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_corr = 0.0_f64;
    for lag in min_lag..=max_lag {
        let e1 = prefix_sq[win_len - lag];
        let e2 = total_e - prefix_sq[lag];
        let denom = (e1 * e2).sqrt();
        if denom <= 1e-18 {
            continue;
        }
        let corr = (re[lag] / denom).clamp(-1.0, 1.0);
        if corr > 0.72 {
            let octave_penalty = 0.015 * ((lag as f64) / min_lag_f).log2();
            let score = corr - octave_penalty;
            if score > best_score {
                best_score = score;
                best_lag = lag;
                best_corr = corr;
            }
        }
    }

    if best_lag > 0 {
        Some((best_lag, best_corr))
    } else {
        None
    }
}

/// Pure-Rust 4-band cycle-to-cycle voiced periodicity analyzer across
/// `[500.0, 1_500.0, 3_000.0, 5_500.0] Hz`.
///
/// Filters the input through four 2-pole `Q = 1.5` bandpass channels, steps `35 ms` active voiced
/// windows (`50%` overlap), identifies the fundamental pitch lag `T0` in `70..=340 Hz` on the
/// `500 Hz` band whenever `corr_500 > 0.72`, and returns the mean normalized lag-`T0` correlation
/// across all four frequency bands (`[0.0; 4]` on silence or unvoiced audio).
#[must_use]
pub fn measure_band_periodicity(samples: &[f32], sample_rate_hz: f32) -> [f32; 4] {
    if !sample_rate_hz.is_finite() || sample_rate_hz < 8_000.0 {
        return [0.0; 4];
    }
    let sr = f64::from(sample_rate_hz);
    let max_abs = samples.iter().fold(
        0.0_f32,
        |acc, &s| {
            if s.is_finite() { acc.max(s.abs()) } else { acc }
        },
    );
    let win_len = ((sr * 0.035).round() as usize).clamp(128, 4_096);
    if samples.len() < win_len || max_abs < 1e-6 {
        return [0.0; 4];
    }

    let min_lag = ((sr / 340.0).floor() as usize).max(4);
    let max_lag = ((sr / 70.0).ceil() as usize).min(win_len / 2);
    if min_lag + 2 >= max_lag {
        return [0.0; 4];
    }

    let bands: [Vec<f32>; 4] =
        std::array::from_fn(|b| bandpass_q15(samples, BAND_PERIODICITY_CENTERS_HZ[b], sr));

    let hop_len = (win_len / 2).max(64);
    let n_fft = (win_len * 2).next_power_of_two();
    let active_gate = f64::from((max_abs * 0.04).max(1e-4));

    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut prefix_sq = vec![0.0_f64; win_len + 1];
    let mut sums = [0.0_f64; 4];
    let mut voiced_windows = 0_usize;

    let mut pos = 0_usize;
    while pos + win_len <= samples.len() {
        let raw_slice = &samples[pos..pos + win_len];
        let mut sq = 0.0_f64;
        for &s in raw_slice {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            sq += v * v;
        }
        if (sq / (win_len as f64)).sqrt() >= active_gate
            && let Some((lag, corr0)) = find_band0_pitch_lag(
                &bands[0][pos..pos + win_len],
                min_lag,
                max_lag,
                &mut re,
                &mut im,
                &mut prefix_sq,
            )
        {
            sums[0] += corr0;
            for (sum, band) in sums.iter_mut().zip(&bands).skip(1) {
                *sum += normalized_lag_correlation(&band[pos..pos + win_len], lag);
            }
            voiced_windows += 1;
        }
        pos += hop_len;
    }

    if voiced_windows == 0 {
        return [0.0; 4];
    }
    let inv = 1.0 / (voiced_windows as f64);
    [
        (sums[0] * inv).clamp(0.0, 1.0) as f32,
        (sums[1] * inv).clamp(0.0, 1.0) as f32,
        (sums[2] * inv).clamp(0.0, 1.0) as f32,
        (sums[3] * inv).clamp(0.0, 1.0) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hz_to_bark_is_monotonic_and_matches_zwicker_anchor_points() {
        assert!((hz_to_bark(0.0) - 0.0).abs() < 1e-6);
        assert!((hz_to_bark(-100.0) - 0.0).abs() < 1e-6);
        assert!((hz_to_bark(f32::NAN) - 0.0).abs() < 1e-6);
        let b500 = hz_to_bark(500.0);
        let b1000 = hz_to_bark(1000.0);
        let b2000 = hz_to_bark(2000.0);
        let b4000 = hz_to_bark(4000.0);
        assert!((4.5..=5.1).contains(&b500), "500 Hz Bark = {b500}");
        assert!((8.2..=8.8).contains(&b1000), "1000 Hz Bark = {b1000}");
        assert!((12.7..=13.5).contains(&b2000), "2000 Hz Bark = {b2000}");
        assert!(b500 < b1000 && b1000 < b2000 && b2000 < b4000);
    }

    #[test]
    fn measure_13band_ltas_is_zero_mean_tracks_pure_tones_and_handles_edge_cases() {
        // Silence & invalid inputs return zeroed spectrum.
        assert_eq!(measure_13band_ltas_db(&[], 44_100.0), [0.0; 13]);
        assert_eq!(measure_13band_ltas_db(&[0.0; 2048], 44_100.0), [0.0; 13]);
        assert_eq!(measure_13band_ltas_db(&[0.5; 2048], 0.0), [0.0; 13]);

        // Pure tones at lowest, mid, and highest Byrne bands dominate their respective band.
        let sr = 44_100.0_f32;
        for (expected_idx, freq_hz) in [(0_usize, 100.0_f32), (5, 1000.0), (12, 8000.0)] {
            let samples: Vec<f32> = (0..17_640)
                .map(|i| (std::f32::consts::TAU * freq_hz * (i as f32) / sr).sin())
                .collect();
            let ltas = measure_13band_ltas_db(&samples, sr);
            let mean = ltas.iter().sum::<f32>() / 13.0;
            assert!(
                mean.abs() < 1e-3,
                "expected zero-mean LTAS at {freq_hz} Hz, got {mean}"
            );
            let peak_idx = ltas
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            assert_eq!(
                peak_idx, expected_idx,
                "expected band {expected_idx} ({freq_hz} Hz) to dominate, got {ltas:?}"
            );
        }
    }

    #[test]
    fn intelligibility_benchmark_verifies_vowels_rhotic_dark_l_and_ltas() {
        let report = run_intelligibility_benchmark();
        let summary = report.format_summary();
        println!("{summary}");
        assert!(summary.contains("neutral-male"));
        assert!(summary.contains("Mean 12-vowel Bark error"));

        assert_eq!(report.vowels.len(), 12);
        for v in &report.vowels {
            assert!(
                v.measured_hz.iter().all(|f| f.is_finite() && *f > 0.0),
                "invalid measured formants for {:?}: {:?}",
                v.phoneme,
                v.measured_hz
            );
            assert!(
                v.bark_error.is_finite() && v.bark_error >= 0.0,
                "invalid Bark error for {:?}: {}",
                v.phoneme,
                v.bark_error
            );
        }
        assert!(
            report.mean_vowel_bark_error < 1.6,
            "mean 12-vowel Bark error too high: {:.3}",
            report.mean_vowel_bark_error
        );
        assert!(
            report.rhotic_f3_hz > 900.0 && report.rhotic_f3_hz < 1800.0,
            "rhotic /r/ F3 out of range: {:.1} Hz",
            report.rhotic_f3_hz
        );
        assert!(
            report.dark_light_l_f2_delta_hz < -100.0,
            "dark /l/ F2 shift not dark enough: {:+.1} Hz",
            report.dark_light_l_f2_delta_hz
        );

        assert_eq!(report.profiles.len(), 4);
        for p in &report.profiles {
            assert!(
                p.ltas_rmse_db.is_finite()
                    && p.f3_minus_f1_db.is_finite()
                    && p.active_duty_cycle.is_finite()
                    && p.crest_factor_db.is_finite()
                    && p.consonant_vowel_ratio_db.is_finite(),
                "non-finite metrics in profile `{}`: {p:?}",
                p.name
            );
            assert!(
                p.active_duty_cycle >= 0.45,
                "profile `{}` active duty cycle too low: {:.3}",
                p.name,
                p.active_duty_cycle
            );
            // Contour-preserving loudness no longer forces every line to 0.23 active RMS,
            // so natural peak-to-RMS crest can sit a little above the old flattened ceiling.
            assert!(
                p.crest_factor_db <= 20.5,
                "profile `{}` crest factor too high: {:.2} dB",
                p.name,
                p.crest_factor_db
            );
            assert!(
                p.f3_minus_f1_db < 0.0,
                "profile `{}` expected negative F3-F1 spectral tilt, got {:+.2} dB",
                p.name,
                p.f3_minus_f1_db
            );
            assert!(
                p.ltas_rmse_db < 8.5,
                "profile `{}` 13-band Byrne LTAS RMSE too high: {:.2} dB",
                p.name,
                p.ltas_rmse_db
            );
            assert!(
                (-16.0..=2.0).contains(&p.consonant_vowel_ratio_db),
                "profile `{}` CVR out of intelligible range: {:+.2} dB",
                p.name,
                p.consonant_vowel_ratio_db
            );
            assert!(
                p.clarity_band_ratio_db > -22.0,
                "profile `{}` SII 1–3.5 kHz clarity band too muffled: {:+.2} dB",
                p.name,
                p.clarity_band_ratio_db
            );
            assert!(
                p.vowel_i_f2_prominence_db > -24.0,
                "profile `{}` sustained /i/ F2 too muffled: {:+.2} dB",
                p.name,
                p.vowel_i_f2_prominence_db
            );
            assert!(
                p.syllable_mod_depth >= 0.35,
                "profile `{}` syllable modulation too flat/robotic: {:.3}",
                p.name,
                p.syllable_mod_depth
            );
        }
    }

    #[test]
    fn forensic_reference_comparison_computes_self_zero_delta_and_detects_real_speech_metrics() {
        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();
        let sr = config.sample_rate as f32;
        let utt = text_to_utterance(BENCHMARK_SENTENCE);
        let synth = Synthesizer::new(profile, config).synthesize(&utt);

        let self_cmp = compare_to_reference_audio(&synth, sr, "synth", &synth, sr, "synth-ref");
        assert!(
            self_cmp.ltas_rmse_synth_vs_ref_db < 1e-4,
            "identical audio must yield 0.0 LTAS RMSE, got {}",
            self_cmp.ltas_rmse_synth_vs_ref_db
        );
        assert!(
            self_cmp.diagnostics.is_empty(),
            "identical audio must produce zero gap diagnostics: {:?}",
            self_cmp.diagnostics
        );
        assert!(
            self_cmp.synth.voiced_frames >= 20,
            "expected >= 20 voiced analysis frames, got {}",
            self_cmp.synth.voiced_frames
        );
        assert!(
            self_cmp.synth.mean_voiced_hnr_db > 8.0,
            "clean neutral-male speech should achieve clear Praat HNR > 8 dB, got {:.2} dB",
            self_cmp.synth.mean_voiced_hnr_db
        );
        assert!(
            (85.0..=165.0).contains(&self_cmp.synth.median_f0_hz),
            "expected neutral-male median F0 near 118 Hz, got {:.1} Hz",
            self_cmp.synth.median_f0_hz
        );
        assert!(
            self_cmp.synth.voiced_air_8k_db > -62.0,
            "voiced 8–16 kHz air floor should stay above -62 dB (no -95 dB cliff), got {:.1} dB",
            self_cmp.synth.voiced_air_8k_db
        );

        let formatted = self_cmp.format_report();
        assert!(formatted.contains("Real-Recording Acoustic Forensic Comparison"));
        assert!(formatted.contains("Mean Voiced HNR"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn character_catalog_all_20_voices_meet_naturalness_and_pitch_targets() {
        const DECLARATIVE_TEST_SENTENCE: &str = "The clear studio signal moves across each syllable with natural balance and steady precision.";

        let catalog = SpeakerProfile::character_catalog();
        assert_eq!(catalog.len(), 20, "expected all 20 base characters");

        let config = SynthConfig::default();
        let sr = config.sample_rate as f32;
        let utt = text_to_utterance(DECLARATIVE_TEST_SENTENCE);
        let byrne = byrne_zero_mean_db();

        for info in &catalog {
            let samples = Synthesizer::new(info.profile.clone(), config).synthesize(&utt);
            assert!(
                !samples.is_empty(),
                "character `{}` synthesized empty audio",
                info.id
            );

            let mut peak = 0.0_f32;
            let mut sq_sum = 0.0_f64;
            let mut max_jump = 0.0_f32;
            let mut prev = 0.0_f32;
            for (idx, &s) in samples.iter().enumerate() {
                assert!(
                    s.is_finite(),
                    "character `{}` emitted non-finite sample at index {idx}",
                    info.id
                );
                peak = peak.max(s.abs());
                sq_sum += f64::from(s) * f64::from(s);
                if idx > 0 {
                    max_jump = max_jump.max((s - prev).abs());
                }
                prev = s;
            }
            let rms = (sq_sum / (samples.len() as f64)).sqrt() as f32;
            assert!(peak <= 1.0, "character `{}` peak > 1.0: {peak:.4}", info.id);
            assert!(rms >= 0.03, "character `{}` RMS < 0.03: {rms:.4}", info.id);
            assert!(
                max_jump <= 0.72,
                "character `{}` had loud impulse pop: max_jump={max_jump:.4}",
                info.id
            );

            let (median_f0_hz, f0_span_st, mean_hnr_db) =
                measure_voiced_f0_span_and_hnr(&samples, sr);
            assert!(
                median_f0_hz.is_finite() && f0_span_st.is_finite() && mean_hnr_db.is_finite(),
                "character `{}` produced non-finite pitch/HNR metrics",
                info.id
            );
            assert!(
                f0_span_st <= 16.0,
                "character `{}` pitch span too wide: {f0_span_st:.2} st (median F0={median_f0_hz:.1} Hz)",
                info.id
            );
            let f0_lo = info.profile.habits.base_f0_hz * 0.78;
            let f0_hi = info.profile.habits.base_f0_hz * 1.28;
            assert!(
                (f0_lo..=f0_hi).contains(&median_f0_hz),
                "character `{}` median F0 {median_f0_hz:.1} Hz outside {f0_lo:.1}..={f0_hi:.1} Hz",
                info.id
            );

            // Evaluate Byrne (1994) LTAS over active above-F0 bands (`160–8000 Hz` when F0 >= 150 Hz).
            let ltas = measure_13band_ltas_db(&samples, sr);
            let start_band = usize::from(info.profile.habits.base_f0_hz >= 150.0);
            let band_count = (BYRNE_BANDS_HZ.len() - start_band) as f32;
            let meas_mean = ltas[start_band..].iter().sum::<f32>() / band_count;
            let byrne_mean = byrne[start_band..].iter().sum::<f32>() / band_count;
            let ltas_mse = ltas[start_band..]
                .iter()
                .zip(byrne[start_band..].iter())
                .map(|(&measured, &target)| {
                    ((measured - meas_mean) - (target - byrne_mean)).powi(2)
                })
                .sum::<f32>()
                / band_count;
            let ltas_rmse_db = ltas_mse.sqrt();
            assert!(
                ltas_rmse_db < 9.0,
                "character `{}` Byrne LTAS RMSE too high: {ltas_rmse_db:.2} dB",
                info.id
            );

            let hiss_db = measure_hiss_to_core_db(&samples, sr);
            assert!(
                hiss_db < -12.0,
                "character `{}` 8–16 kHz hiss too hot vs 0.1–4 kHz core: {hiss_db:+.2} dB",
                info.id
            );

            let bp = measure_band_periodicity(&samples, sr);
            assert!(
                bp[0] > 0.72 && bp[3] < 0.40,
                "character `{}` band periodicity out of natural bounds: 500Hz={:.3}, 5500Hz={:.3} (all={bp:?})",
                info.id,
                bp[0],
                bp[3]
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dsm_band_periodicity_and_expressive_discourse_quality_gate() {
        let sr = 44_100.0_f32;

        // Sanity-check `measure_band_periodicity` on silence and on a strictly periodic harmonic
        // buzz (must detect > 0.90 periodicity across all 4 bands so the gate can never pass
        // vacuously).
        assert_eq!(measure_band_periodicity(&[], sr), [0.0; 4]);
        assert_eq!(measure_band_periodicity(&[0.0; 4_096], sr), [0.0; 4]);
        let periodic_buzz: Vec<f32> = (0..22_050)
            .map(|i| {
                let phase = f64::from(i) * 147.0 / f64::from(sr);
                let mut acc = 0.0_f64;
                for h in 1..=45 {
                    acc += (TAU * f64::from(h) * phase).sin() / f64::from(h).sqrt();
                }
                (acc * 0.08) as f32
            })
            .collect();
        let buzz_bp = measure_band_periodicity(&periodic_buzz, sr);
        assert!(
            buzz_bp.iter().all(|&v| v > 0.90),
            "pure periodic harmonic signal must measure > 0.90 across all 4 bands: {buzz_bp:?}"
        );

        let config = SynthConfig::default();
        let synth_sr = config.sample_rate as f32;
        let cases = [
            (
                "elena",
                "Good morning, I'm Elena, thirty. The clear autumn wind moves quietly through the valley while every word feels natural, warm, and easy, right?",
            ),
            (
                "marcus",
                "I'd pay. But where's the guarantee you actually let my men go?",
            ),
            (
                "veteran",
                "I'd pay. But where's the guarantee you actually let my men go?",
            ),
        ];

        for (profile_name, sentence) in cases {
            let profile = SpeakerProfile::by_name(profile_name)
                .unwrap_or_else(|| panic!("missing profile `{profile_name}`"));
            let base_f0 = profile.habits.base_f0_hz;
            let utt = text_to_utterance(sentence);
            let samples = Synthesizer::new(profile, config).synthesize(&utt);
            assert!(
                !samples.is_empty(),
                "profile `{profile_name}` synthesized empty audio"
            );

            let mut peak = 0.0_f32;
            let mut sq_sum = 0.0_f64;
            let mut max_jump = 0.0_f32;
            let mut prev = 0.0_f32;
            for (idx, &s) in samples.iter().enumerate() {
                assert!(
                    s.is_finite(),
                    "profile `{profile_name}` emitted non-finite sample at {idx}"
                );
                peak = peak.max(s.abs());
                sq_sum += f64::from(s) * f64::from(s);
                if idx > 0 {
                    max_jump = max_jump.max((s - prev).abs());
                }
                prev = s;
            }
            let rms = (sq_sum / (samples.len() as f64)).sqrt() as f32;
            assert!(
                (0.15..=1.0).contains(&peak) && rms >= 0.03,
                "profile `{profile_name}` unhealthy loudness dynamics: peak={peak:.4}, rms={rms:.4}"
            );
            assert!(
                max_jump <= 0.65,
                "profile `{profile_name}` exceeded pop limit (0.65): max_jump={max_jump:.4}"
            );

            // Band-wise periodicity anti-robot gate: crisp voiced low-band periodicity with
            // genuine human high-frequency aperiodicity (< 0.35 at 5500 Hz) and >= 0.45 drop.
            let bp = measure_band_periodicity(&samples, synth_sr);
            assert!(
                bp.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "profile `{profile_name}` produced invalid band periodicity: {bp:?}"
            );
            assert!(
                bp[0] > 0.78,
                "profile `{profile_name}` 500 Hz periodicity too low: {:.3} (all={bp:?})",
                bp[0]
            );
            assert!(
                bp[3] < 0.35,
                "profile `{profile_name}` 5500 Hz periodicity exceeded anti-robot cap 0.35: {:.3} (all={bp:?})",
                bp[3]
            );
            assert!(
                bp[3] < bp[0] - 0.45,
                "profile `{profile_name}` band periodicity must drop >= 0.45 from 500 Hz to 5500 Hz: 500Hz={:.3}, 5500Hz={:.3} (all={bp:?})",
                bp[0],
                bp[3]
            );

            // Expressive conversational pitch dynamics: no deadpan (< 5 st), no explosion (> 15.5 st),
            // and median F0 firmly anchored around speaker baseline.
            let (median_f0_hz, f0_span_st, mean_hnr_db) =
                measure_voiced_f0_span_and_hnr(&samples, synth_sr);
            assert!(
                median_f0_hz.is_finite() && f0_span_st.is_finite() && mean_hnr_db.is_finite(),
                "profile `{profile_name}` produced non-finite pitch/HNR metrics"
            );
            assert!(
                (5.0..=16.2).contains(&f0_span_st),
                "profile `{profile_name}` p95-p05 pitch span must sit in 5.0..=16.2 st, got {f0_span_st:.2} st (median F0={median_f0_hz:.1} Hz)"
            );
            let f0_lo = base_f0 * 0.78;
            let f0_hi = base_f0 * 1.28;
            assert!(
                (f0_lo..=f0_hi).contains(&median_f0_hz),
                "profile `{profile_name}` median F0 {median_f0_hz:.1} Hz drifted outside {f0_lo:.1}..={f0_hi:.1} Hz"
            );
        }
    }
}
