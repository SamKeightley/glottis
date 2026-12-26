//! Objective, transcript-aware voice quality auditor.
//!
//! Long-term average spectra, HNR, and median pitch can all look "close to reference" while a
//! voice still sounds robotic, smeared, or hard to understand. This module measures the things
//! listeners actually notice, frame by frame:
//!
//! 1. **Reference resynthesis distance** (when the real recording of the same line is known):
//!    dynamic-time-warped mel-cepstral distortion (`MCD`), `F0` RMSE in cents, voiced/unvoiced
//!    disagreement, median pitch offset, duration ratio, and the timestamps of the worst-matching
//!    stretches so they can be listened to directly.
//! 2. **Reference-free defects**: abrupt in-vowel spectral jumps (concatenation splices),
//!    frame-to-frame pitch instability and octave breaks, 2–5 kHz spectral flatness (vocoder
//!    haze), and formant peak-to-valley contrast (muffled vowels).
//!
//! Everything is computed with plain `std` DSP: Hann-windowed FFT frames (`32 ms`, `10 ms` hop),
//! a 26-band mel filterbank with a 13-coefficient DCT, and window-corrected autocorrelation pitch.

use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

/// Analysis frame length in seconds.
const FRAME_S: f64 = 0.032;
/// Analysis hop in seconds.
const HOP_S: f64 = 0.010;
/// Number of mel filterbank bands.
const MEL_BANDS: usize = 26;
/// Number of mel-cepstral coefficients kept (`c0..c12`).
const N_CEPS: usize = 13;
/// `10 / ln(10)` scaling used by the standard mel-cepstral distortion formula.
const MCD_K: f64 = 4.342_944_819_032_518;
/// Typical MCD of a second real take of the same sentence by the same actor (calibrated).
pub const MCD_ALT_TAKE_DB: f32 = 18.0;
/// Typical MCD between two unrelated sentences by the same actor (calibrated).
pub const MCD_UNRELATED_DB: f32 = 28.0;

/// Where an MCD value sits between "a second real take" (`100 %`) and "unrelated words" (`0 %`).
#[must_use]
pub fn intelligibility_position_pct(mcd_db: f32) -> f32 {
    ((MCD_UNRELATED_DB - mcd_db) / (MCD_UNRELATED_DB - MCD_ALT_TAKE_DB) * 100.0).clamp(0.0, 100.0)
}

/// Overall verdict for an audited clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditGrade {
    /// No significant defects detected.
    Pass,
    /// Audible but non-severe defects detected.
    Warn,
    /// Severe defects detected that a listener will clearly notice.
    Fail,
}

impl AuditGrade {
    /// Short uppercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
        }
    }
}

/// One abrupt in-voicing spectral discontinuity (typical concatenation splice signature).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpliceSpike {
    /// Time of the jump in seconds from the start of the clip.
    pub time_s: f32,
    /// Spectral flux across the jump in dB (RMS over `200–6000 Hz`).
    pub flux_db: f32,
    /// Frame energy change across the jump in dB.
    pub energy_jump_db: f32,
}

/// Distance between a candidate clip and a real recording of the same line.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceMatch {
    /// Mean DTW-aligned mel-cepstral distortion (`c1..c12`) in dB.
    pub mcd_db: f32,
    /// 90th-percentile per-frame mel-cepstral distortion in dB.
    pub mcd_p90_db: f32,
    /// `F0` RMSE in cents over aligned frames voiced in both clips.
    pub f0_rmse_cents: f32,
    /// Percentage of aligned frames whose voicing decision disagrees.
    pub vuv_error_pct: f32,
    /// Median candidate pitch relative to the reference in semitones.
    pub median_f0_delta_st: f32,
    /// Candidate active-speech duration divided by the reference active-speech duration.
    pub duration_ratio: f32,
    /// Worst-matching `250 ms` stretches as `(candidate_time_s, mean_mcd_db)`.
    pub worst_segments: Vec<(f32, f32)>,
}

/// Complete audit of one clip.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceQualityAudit {
    /// Human-readable clip label.
    pub label: String,
    /// Clip duration in seconds.
    pub duration_s: f32,
    /// Active (non-silent) speech duration in seconds.
    pub speech_s: f32,
    /// Median voiced `F0` in Hz.
    pub median_f0_hz: f32,
    /// Mean absolute frame-to-frame pitch change in semitones on consecutive voiced frames.
    pub f0_jitter_st: f32,
    /// Pitch jumps larger than 4 semitones per second of voiced speech.
    pub octave_breaks_per_s: f32,
    /// Mean smoothed `300–3500 Hz` formant peak-to-valley contrast in dB on voiced frames.
    pub formant_p2v_db: f32,
    /// Mean `2–5 kHz` spectral flatness on voiced frames (`0` tonal .. `1` white noise).
    pub flatness_2_5k: f32,
    /// Mean spectral flux between consecutive active frames in dB.
    pub flux_mean_db: f32,
    /// Detected in-voicing splice jumps, worst first (at most 8 kept).
    pub splice_spikes: Vec<SpliceSpike>,
    /// Total in-voicing splice jumps per second of voiced speech.
    pub splices_per_s: f32,
    /// Distance to the real recording of the same line, when one was supplied.
    pub reference: Option<ReferenceMatch>,
    /// Reference-free metrics of the real recording, when one was supplied.
    pub reference_profile: Option<(f32, f32, f32, f32)>,
    /// Overall score `0..=100`.
    pub score: f32,
    /// Overall verdict.
    pub grade: AuditGrade,
    /// Every detected defect, in plain language.
    pub issues: Vec<String>,
}

struct FrameFeatures {
    ceps: Vec<[f32; N_CEPS]>,
    f0: Vec<f32>,
    energy_db: Vec<f32>,
    flatness: Vec<f32>,
    p2v_db: Vec<f32>,
    log_spec_db: Vec<Vec<f32>>,
    active: Vec<bool>,
    hop_s: f64,
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

fn build_mel_bank(n_fft: usize, sr: f64) -> Vec<Vec<(usize, f64)>> {
    let f_lo = 80.0;
    let f_hi = 7_600.0_f64.min(sr * 0.48);
    let m_lo = hz_to_mel(f_lo);
    let m_hi = hz_to_mel(f_hi);
    let edges: Vec<f64> = (0..MEL_BANDS + 2)
        .map(|i| mel_to_hz(m_lo + (m_hi - m_lo) * (i as f64) / ((MEL_BANDS + 1) as f64)))
        .collect();
    let bin_hz = sr / (n_fft as f64);
    let nyq = n_fft / 2;
    (0..MEL_BANDS)
        .map(|b| {
            let (lo, mid, hi) = (edges[b], edges[b + 1], edges[b + 2]);
            let mut taps = Vec::new();
            for k in 1..nyq {
                let f = (k as f64) * bin_hz;
                let w = if f > lo && f <= mid {
                    (f - lo) / (mid - lo)
                } else if f > mid && f < hi {
                    (hi - f) / (hi - mid)
                } else {
                    0.0
                };
                if w > 0.0 {
                    taps.push((k, w));
                }
            }
            taps
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
fn extract_features(samples: &[f32], sr: f64) -> FrameFeatures {
    let win = ((sr * FRAME_S).round() as usize).max(64);
    let hop = ((sr * HOP_S).round() as usize).max(1);
    let n_fft = (win * 2).next_power_of_two();
    let nyq = n_fft / 2;
    let bin_hz = sr / (n_fft as f64);
    let hann: Vec<f64> = (0..win)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / ((win - 1) as f64)).cos())
        .collect();

    // Exact normalized Hann window autocorrelation for unbiased pitch correlation.
    let mut wre = vec![0.0_f64; n_fft];
    let mut wim = vec![0.0_f64; n_fft];
    wre[..win].copy_from_slice(&hann);
    crate::vocoder::fft_in_place(&mut wre, &mut wim);
    for (r, i) in wre.iter_mut().zip(wim.iter_mut()) {
        *r = *r * *r + *i * *i;
        *i = 0.0;
    }
    crate::vocoder::ifft_in_place(&mut wre, &mut wim);
    let w0 = wre[0].max(1e-18);
    let win_acf: Vec<f64> = wre.iter().map(|v| (v / w0).max(1e-4)).collect();

    let mel_bank = build_mel_bank(n_fft, sr);
    let min_lag = ((sr / 420.0).floor() as usize).max(4);
    let max_lag = ((sr / 55.0).ceil() as usize).min(win * 3 / 4);
    let k_p2v_lo = ((300.0 / bin_hz) as usize).max(1);
    let k_p2v_hi = ((3_500.0 / bin_hz) as usize).min(nyq - 1);
    let k_fl_lo = ((2_000.0 / bin_hz) as usize).max(1);
    let k_fl_hi = ((5_000.0 / bin_hz) as usize).min(nyq - 1);
    let k_flux_lo = ((200.0 / bin_hz) as usize).max(1);
    let k_flux_hi = ((6_000.0 / bin_hz) as usize).min(nyq - 1);
    let smooth_half = ((90.0 / bin_hz).round() as usize).max(1);

    let mut feats = FrameFeatures {
        ceps: Vec::new(),
        f0: Vec::new(),
        energy_db: Vec::new(),
        flatness: Vec::new(),
        p2v_db: Vec::new(),
        log_spec_db: Vec::new(),
        active: Vec::new(),
        hop_s: (hop as f64) / sr,
    };

    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut mel_energies: Vec<[f64; MEL_BANDS]> = Vec::new();
    let mut pos = 0usize;
    while pos + win <= samples.len() {
        let seg = &samples[pos..pos + win];
        let mean = seg.iter().map(|&v| f64::from(v)).sum::<f64>() / (win as f64);
        let mut sq = 0.0_f64;
        re.fill(0.0);
        im.fill(0.0);
        for (i, &v) in seg.iter().enumerate() {
            let x = if v.is_finite() {
                f64::from(v) - mean
            } else {
                0.0
            };
            sq += x * x;
            re[i] = x * hann[i];
        }
        let energy_db = (10.0 * (sq / (win as f64) + 1e-12).log10()) as f32;
        crate::vocoder::fft_in_place(&mut re, &mut im);
        let power: Vec<f64> = (0..=nyq).map(|k| re[k] * re[k] + im[k] * im[k]).collect();

        // Mel cepstrum (log amplitude; floor applied after all frames are known).
        let mut log_mel = [0.0_f64; MEL_BANDS];
        for (b, taps) in mel_bank.iter().enumerate() {
            let e: f64 = taps.iter().map(|&(k, w)| power[k] * w).sum();
            log_mel[b] = e.max(1e-20);
        }
        mel_energies.push(log_mel);
        let ceps = [0.0_f32; N_CEPS];

        // Log spectrum (dB) smoothed across ~180 Hz for formant contrast and flux.
        let log_db: Vec<f64> = power.iter().map(|&p| 10.0 * (p + 1e-14).log10()).collect();
        let mut smooth = vec![0.0_f32; nyq + 1];
        for (bin, slot) in smooth.iter_mut().enumerate().take(nyq).skip(1) {
            let lo = bin.saturating_sub(smooth_half).max(1);
            let hi = (bin + smooth_half).min(nyq - 1);
            let s: f64 = log_db[lo..=hi].iter().sum();
            *slot = (s / ((hi - lo + 1) as f64)) as f32;
        }
        let mut band: Vec<f32> = smooth[k_p2v_lo..=k_p2v_hi].to_vec();
        band.sort_by(f32::total_cmp);
        let p2v = if band.len() > 8 {
            band[band.len() * 9 / 10] - band[band.len() / 4]
        } else {
            0.0
        };

        let fl_slice = &power[k_fl_lo..=k_fl_hi];
        let geo = (fl_slice.iter().map(|&p| (p + 1e-20).ln()).sum::<f64>()
            / (fl_slice.len() as f64))
            .exp();
        let arith = fl_slice.iter().sum::<f64>() / (fl_slice.len() as f64);
        let flatness = (geo / arith.max(1e-20)) as f32;

        // Window-corrected autocorrelation pitch.
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r = *r * *r + *i * *i;
            *i = 0.0;
        }
        crate::vocoder::ifft_in_place(&mut re, &mut im);
        let r0 = re[0].max(1e-18);
        let mut best = (0usize, -1.0_f64, f64::NEG_INFINITY);
        for lag in min_lag..=max_lag {
            if win_acf[lag] < 0.2 {
                continue;
            }
            let r = (re[lag] / r0) / win_acf[lag];
            if r > 0.5 {
                let score = r - 0.02 * ((lag as f64) / (min_lag as f64)).log2();
                if score > best.2 {
                    best = (lag, r, score);
                }
            }
        }
        let f0 = if best.0 > 0 && best.1 >= 0.55 {
            let l = best.0;
            let refined = if l > min_lag && l < max_lag {
                let (y0, y1, y2) = (re[l - 1], re[l], re[l + 1]);
                let d = 2.0 * (y0 - 2.0 * y1 + y2);
                if d.abs() > 1e-18 {
                    (l as f64) + ((y0 - y2) / d).clamp(-0.5, 0.5)
                } else {
                    l as f64
                }
            } else {
                l as f64
            };
            (sr / refined) as f32
        } else {
            0.0
        };

        feats.ceps.push(ceps);
        feats.f0.push(f0);
        feats.energy_db.push(energy_db);
        feats.flatness.push(flatness);
        feats.p2v_db.push(p2v);
        feats
            .log_spec_db
            .push(smooth[k_flux_lo..=k_flux_hi].to_vec());
        pos += hop;
    }

    // Mel cepstra with a -60 dB floor relative to the loudest band energy in the clip, so
    // digital silence vs. room tone never dominates the distance.
    let peak_mel = mel_energies
        .iter()
        .flat_map(|row| row.iter().copied())
        .fold(1e-20_f64, f64::max);
    let floor = peak_mel * 1e-6;
    let m = MEL_BANDS as f64;
    for (row, ceps) in mel_energies.iter().zip(feats.ceps.iter_mut()) {
        let log_amp: Vec<f64> = row.iter().map(|&e| 0.5 * e.max(floor).ln()).collect();
        for (n, slot) in ceps.iter_mut().enumerate() {
            let scale = if n == 0 {
                (1.0 / m).sqrt()
            } else {
                (2.0 / m).sqrt()
            };
            let mut acc = 0.0_f64;
            for (b, &lm) in log_amp.iter().enumerate() {
                acc += lm * (PI * (n as f64) * ((b as f64) + 0.5) / m).cos();
            }
            *slot = (scale * acc) as f32;
        }
    }

    let mut sorted = feats.energy_db.clone();
    sorted.sort_by(f32::total_cmp);
    let p95 = sorted
        .get(sorted.len() * 95 / 100)
        .copied()
        .unwrap_or(-100.0);
    let gate = (p95 - 32.0).max(-65.0);
    feats.active = feats.energy_db.iter().map(|&e| e > gate).collect();
    for (f0, &act) in feats.f0.iter_mut().zip(&feats.active) {
        if !act {
            *f0 = 0.0;
        }
    }
    feats
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f32>() / (v.len() as f32)
    }
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

struct RefFreeStats {
    speech_s: f32,
    voiced_s: f32,
    median_f0: f32,
    f0_jitter_st: f32,
    octave_breaks: usize,
    p2v: f32,
    flatness: f32,
    flux_mean: f32,
    spikes: Vec<SpliceSpike>,
}

fn reference_free_stats(f: &FrameFeatures) -> RefFreeStats {
    let n = f.f0.len();
    let mut voiced_f0: Vec<f32> = f.f0.iter().copied().filter(|&v| v > 0.0).collect();
    let speech_frames = f.active.iter().filter(|&&a| a).count();
    let voiced_frames = voiced_f0.len();
    let mut jumps = Vec::new();
    let mut octave_breaks = 0usize;
    let mut p2v = Vec::new();
    let mut flat = Vec::new();
    let mut flux = Vec::new();
    let mut spikes = Vec::new();
    for t in 0..n {
        if f.f0[t] > 0.0 {
            p2v.push(f.p2v_db[t]);
            flat.push(f.flatness[t]);
        }
        if t == 0 || !f.active[t] || !f.active[t - 1] {
            continue;
        }
        let a = &f.log_spec_db[t - 1];
        let b = &f.log_spec_db[t];
        let sq: f32 = a.iter().zip(b).map(|(x, y)| (y - x) * (y - x)).sum();
        let fl = (sq / (a.len().max(1) as f32)).sqrt();
        flux.push(fl);
        if f.f0[t] > 0.0 && f.f0[t - 1] > 0.0 {
            let st = (12.0 * (f.f0[t] / f.f0[t - 1]).log2()).abs();
            jumps.push(st.min(12.0));
            if st > 4.0 {
                octave_breaks += 1;
            }
            let de = f.energy_db[t] - f.energy_db[t - 1];
            if fl > 10.5 && de.abs() < 6.0 {
                spikes.push(SpliceSpike {
                    time_s: ((t as f64) * f.hop_s) as f32,
                    flux_db: fl,
                    energy_jump_db: de,
                });
            }
        }
    }
    spikes.sort_by(|x, y| y.flux_db.total_cmp(&x.flux_db));
    RefFreeStats {
        speech_s: ((speech_frames as f64) * f.hop_s) as f32,
        voiced_s: ((voiced_frames as f64) * f.hop_s) as f32,
        median_f0: median(&mut voiced_f0),
        f0_jitter_st: mean(&jumps),
        octave_breaks,
        p2v: mean(&p2v),
        flatness: mean(&flat),
        flux_mean: mean(&flux),
        spikes,
    }
}

fn active_span(f: &FrameFeatures) -> (usize, usize) {
    let first = f.active.iter().position(|&a| a).unwrap_or(0);
    let last = f.active.iter().rposition(|&a| a).map_or(first, |p| p + 1);
    (first, last.max(first + 1).min(f.active.len()))
}

#[allow(clippy::too_many_lines)]
fn match_reference(cand: &FrameFeatures, refr: &FrameFeatures) -> Option<ReferenceMatch> {
    let (cs, ce) = active_span(cand);
    let (rs, re_) = active_span(refr);
    let mut c_idx: Vec<usize> = (cs..ce).collect();
    let mut r_idx: Vec<usize> = (rs..re_).collect();
    if c_idx.len() < 5 || r_idx.len() < 5 {
        return None;
    }
    let duration_ratio = (c_idx.len() as f32) / (r_idx.len() as f32);
    // Keep the DTW lattice bounded for very long clips.
    while c_idx.len() * r_idx.len() > 9_000_000 {
        c_idx = c_idx.into_iter().step_by(2).collect();
        r_idx = r_idx.into_iter().step_by(2).collect();
    }
    let cand_len = c_idx.len();
    let ref_len = r_idx.len();
    let dist = |ci: usize, rj: usize| -> f32 {
        let ca = &cand.ceps[c_idx[ci]];
        let rb = &refr.ceps[r_idx[rj]];
        let mut sum_sq = 0.0_f32;
        for dim in 1..N_CEPS {
            let diff = ca[dim] - rb[dim];
            sum_sq += diff * diff;
        }
        sum_sq.sqrt()
    };

    let mut acc = vec![f32::INFINITY; cand_len * ref_len];
    let mut back = vec![0u8; cand_len * ref_len];
    for ci in 0..cand_len {
        for rj in 0..ref_len {
            let step_cost = dist(ci, rj);
            let (best, bp) = if ci == 0 && rj == 0 {
                (0.0, 0u8)
            } else {
                let diag = if ci > 0 && rj > 0 {
                    acc[(ci - 1) * ref_len + rj - 1]
                } else {
                    f32::INFINITY
                };
                let up = if ci > 0 {
                    acc[(ci - 1) * ref_len + rj]
                } else {
                    f32::INFINITY
                };
                let left = if rj > 0 {
                    acc[ci * ref_len + rj - 1]
                } else {
                    f32::INFINITY
                };
                if diag <= up && diag <= left {
                    (diag, 0)
                } else if up <= left {
                    (up, 1)
                } else {
                    (left, 2)
                }
            };
            acc[ci * ref_len + rj] = best + step_cost;
            back[ci * ref_len + rj] = bp;
        }
    }
    let mut path = Vec::with_capacity(cand_len + ref_len);
    let (mut ci, mut rj) = (cand_len - 1, ref_len - 1);
    loop {
        path.push((ci, rj));
        if ci == 0 && rj == 0 {
            break;
        }
        match back[ci * ref_len + rj] {
            0 if ci > 0 && rj > 0 => {
                ci -= 1;
                rj -= 1;
            }
            1 if ci > 0 => ci -= 1,
            _ if rj > 0 => rj -= 1,
            _ => ci -= 1,
        }
    }
    path.reverse();

    let mut mcds = Vec::with_capacity(path.len());
    let mut per_cand = vec![(0.0_f32, 0usize); cand_len];
    let mut f0_sq = 0.0_f64;
    let mut f0_cnt = 0usize;
    let mut vuv_err = 0usize;
    let mut vuv_total = 0usize;
    for &(pi, pj) in &path {
        let ca = cand.active[c_idx[pi]];
        let ra = refr.active[r_idx[pj]];
        let fc = cand.f0[c_idx[pi]];
        let fr = refr.f0[r_idx[pj]];
        if ca || ra {
            if (fc > 0.0) != (fr > 0.0) {
                vuv_err += 1;
            } else if fc > 0.0 {
                let cents = 1200.0 * f64::from(fc / fr).log2();
                f0_sq += cents * cents;
                f0_cnt += 1;
            }
            vuv_total += 1;
        }
        if !(ca && ra) {
            continue;
        }
        let cand_cep = &cand.ceps[c_idx[pi]];
        let ref_cep = &refr.ceps[r_idx[pj]];
        let mut sum_sq = 0.0_f64;
        for dim in 1..N_CEPS {
            let diff = f64::from(cand_cep[dim] - ref_cep[dim]);
            sum_sq += diff * diff;
        }
        let mcd = (MCD_K * (2.0 * sum_sq).sqrt()) as f32;
        mcds.push(mcd);
        per_cand[pi].0 += mcd;
        per_cand[pi].1 += 1;
    }
    if mcds.is_empty() {
        return None;
    }
    let mcd_mean = mean(&mcds);
    let mut sorted = mcds.clone();
    sorted.sort_by(f32::total_cmp);
    let mcd_p90 = sorted[(sorted.len() * 9 / 10).min(sorted.len() - 1)];

    let local: Vec<f32> = per_cand
        .iter()
        .map(|&(s, c)| if c > 0 { s / (c as f32) } else { 0.0 })
        .collect();
    let win = 25usize.min(cand_len);
    let mut windows: Vec<(usize, f32)> = (0..=cand_len - win)
        .map(|s| (s, mean(&local[s..s + win])))
        .collect();
    windows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut worst: Vec<(usize, f32)> = Vec::new();
    for (s, v) in windows {
        if worst.iter().all(|&(w, _)| s.abs_diff(w) >= win) {
            worst.push((s, v));
            if worst.len() == 3 {
                break;
            }
        }
    }
    let worst_segments = worst
        .into_iter()
        .map(|(s, v)| (((c_idx[s] as f64) * cand.hop_s) as f32, v))
        .collect();

    let mut cf: Vec<f32> = c_idx
        .iter()
        .map(|&k| cand.f0[k])
        .filter(|&v| v > 0.0)
        .collect();
    let mut rf: Vec<f32> = r_idx
        .iter()
        .map(|&k| refr.f0[k])
        .filter(|&v| v > 0.0)
        .collect();
    let mc = median(&mut cf);
    let mr = median(&mut rf);
    let median_f0_delta_st = if mc > 0.0 && mr > 0.0 {
        12.0 * (mc / mr).log2()
    } else {
        0.0
    };

    Some(ReferenceMatch {
        mcd_db: mcd_mean,
        mcd_p90_db: mcd_p90,
        f0_rmse_cents: if f0_cnt > 0 {
            (f0_sq / (f0_cnt as f64)).sqrt() as f32
        } else {
            0.0
        },
        vuv_error_pct: 100.0 * (vuv_err as f32) / (vuv_total.max(1) as f32),
        median_f0_delta_st,
        duration_ratio,
        worst_segments,
    })
}

/// Audits a synthesized (or real) clip, optionally against the real recording of the same line.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn audit_voice_quality(
    samples: &[f32],
    sample_rate_hz: f32,
    label: impl Into<String>,
    reference: Option<(&[f32], f32)>,
) -> VoiceQualityAudit {
    let sr = f64::from(sample_rate_hz.max(8_000.0));
    let feats = extract_features(samples, sr);
    let stats = reference_free_stats(&feats);

    let (reference_match, reference_profile, ref_stats) = match reference {
        Some((ref_samples, ref_sr)) => {
            let rf = extract_features(ref_samples, f64::from(ref_sr.max(8_000.0)));
            let rs = reference_free_stats(&rf);
            let profile = (
                rs.flatness,
                rs.p2v,
                rs.f0_jitter_st,
                rs.spikes.len() as f32 / rs.voiced_s.max(0.1),
            );
            (match_reference(&feats, &rf), Some(profile), Some(rs))
        }
        None => (None, None, None),
    };

    let voiced_s = stats.voiced_s.max(0.1);
    let splices_per_s = (stats.spikes.len() as f32) / voiced_s;
    let octave_breaks_per_s = (stats.octave_breaks as f32) / voiced_s;

    let mut issues = Vec::new();
    let mut score = 100.0_f32;
    let mut severe = false;

    if let Some(ref m) = reference_match {
        // Empirical calibration of this MCD implementation (log-amplitude mel cepstra, -60 dB
        // floor, speech frames only) on a 48 kHz studio corpus: WORLD copy-synthesis 5-7 dB,
        // a second real take of the same sentence by the same actor ~18 dB, unrelated sentences
        // 26-30 dB. A bare MCD therefore only says where a clip sits between "another real take"
        // and "different words"; it is never treated as an absolute naturalness score.
        if m.mcd_db > MCD_UNRELATED_DB - 3.0 {
            issues.push(format!(
                "Spectral envelope is almost as far from the real line as an unrelated sentence (MCD {:.2} dB, unrelated ~{MCD_UNRELATED_DB:.0} dB): words likely unintelligible",
                m.mcd_db
            ));
            score -= 30.0;
            severe = true;
        } else if m.mcd_db > MCD_ALT_TAKE_DB + 3.0 {
            issues.push(format!(
                "Spectral envelope further from the real line than a second real take (MCD {:.2} dB vs ~{MCD_ALT_TAKE_DB:.0} dB): smeared phonemes",
                m.mcd_db
            ));
            score -= 15.0;
        }
        if m.median_f0_delta_st.abs() > 2.0 {
            issues.push(format!(
                "Median pitch is {:+.2} st away from the actor: audible register shift",
                m.median_f0_delta_st
            ));
            score -= 15.0;
            severe = severe || m.median_f0_delta_st.abs() > 3.0;
        }
        if m.vuv_error_pct > 32.0 {
            issues.push(format!(
                "Voicing disagrees with the real recording on {:.1}% of frames: consonants/vowels misplaced",
                m.vuv_error_pct
            ));
            score -= 20.0;
            severe = true;
        } else if m.vuv_error_pct > 22.0 {
            issues.push(format!(
                "Voicing disagreement {:.1}% of frames (a second real take: ~17%)",
                m.vuv_error_pct
            ));
            score -= 8.0;
        }
        if m.f0_rmse_cents > 420.0 {
            issues.push(format!(
                "Intonation diverges from the actor more than a second real take would (F0 RMSE {:.0} cents, real take ~340)",
                m.f0_rmse_cents
            ));
            score -= 8.0;
        }
        if !(0.80..=1.25).contains(&m.duration_ratio) {
            issues.push(format!(
                "Speaking duration is {:.2}x the real line: pacing is off",
                m.duration_ratio
            ));
            score -= 8.0;
        }
        if !m.worst_segments.is_empty() {
            let spots: Vec<String> = m
                .worst_segments
                .iter()
                .map(|&(t, v)| format!("{t:.2}s ({v:.1} dB)"))
                .collect();
            issues.push(format!("Listen first at: {}", spots.join(", ")));
        }
    }

    // Reference-free defects, judged relative to the real recording when available.
    let (flat_limit, p2v_floor, jitter_limit, splice_limit) = match ref_stats {
        Some(ref rs) => (
            rs.flatness + 0.05,
            rs.p2v - 2.5,
            rs.f0_jitter_st + 0.45,
            rs.spikes.len() as f32 / rs.voiced_s.max(0.1) + 0.8,
        ),
        None => (0.62, 16.5, 1.4, 1.5),
    };
    if stats.flatness > flat_limit {
        issues.push(format!(
            "2-5 kHz spectral flatness {:.3} (limit {flat_limit:.3}): buzzy/hazy vocoder texture",
            stats.flatness
        ));
        score -= 10.0;
    }
    if stats.p2v < p2v_floor {
        issues.push(format!(
            "Formant contrast {:.1} dB (floor {p2v_floor:.1} dB): muffled vowels",
            stats.p2v
        ));
        score -= 10.0;
    }
    if stats.f0_jitter_st > jitter_limit {
        issues.push(format!(
            "Pitch unsteady frame to frame ({:.2} st, limit {jitter_limit:.2} st): rough or warbling",
            stats.f0_jitter_st
        ));
        score -= 8.0;
    }
    if octave_breaks_per_s > 4.0 {
        issues.push(format!("{octave_breaks_per_s:.1} pitch breaks per second"));
        score -= 6.0;
    }
    if splices_per_s > splice_limit {
        let spots: Vec<String> = stats
            .spikes
            .iter()
            .take(4)
            .map(|s| format!("{:.2}s", s.time_s))
            .collect();
        issues.push(format!(
            "{splices_per_s:.2} abrupt in-vowel spectral jumps per second (limit {splice_limit:.2}): audible splices at {}",
            spots.join(", ")
        ));
        score -= if splices_per_s > splice_limit * 2.0 {
            15.0
        } else {
            8.0
        };
        severe = severe || splices_per_s > splice_limit * 2.5;
    }

    let score = score.clamp(0.0, 100.0);
    let grade = if severe || score < 60.0 {
        AuditGrade::Fail
    } else if score < 85.0 || !issues.iter().all(|i| i.starts_with("Listen first")) {
        AuditGrade::Warn
    } else {
        AuditGrade::Pass
    };

    let mut spikes = stats.spikes;
    spikes.truncate(8);
    VoiceQualityAudit {
        label: label.into(),
        duration_s: (samples.len() as f64 / sr) as f32,
        speech_s: stats.speech_s,
        median_f0_hz: stats.median_f0,
        f0_jitter_st: stats.f0_jitter_st,
        octave_breaks_per_s,
        formant_p2v_db: stats.p2v,
        flatness_2_5k: stats.flatness,
        flux_mean_db: stats.flux_mean,
        splice_spikes: spikes,
        splices_per_s,
        reference: reference_match,
        reference_profile,
        score,
        grade,
        issues,
    }
}

impl VoiceQualityAudit {
    /// Formats a human-readable audit report.
    #[must_use]
    pub fn format_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== Phonate Voice Quality Audit: {} ===", self.label);
        let _ = writeln!(
            out,
            "Verdict: {}  (score {:.0}/100)   duration {:.2}s, active speech {:.2}s",
            self.grade.label(),
            self.score,
            self.duration_s,
            self.speech_s
        );
        if let Some(ref m) = self.reference {
            let _ = writeln!(out, "-- vs. real recording of the same line --");
            let _ = writeln!(
                out,
                "  Mel-cepstral distortion (DTW)   {:6.2} dB  (p90 {:.2} dB)",
                m.mcd_db, m.mcd_p90_db
            );
            let _ = writeln!(
                out,
                "  F0 RMSE                         {:6.0} cents",
                m.f0_rmse_cents
            );
            let _ = writeln!(
                out,
                "  Voiced/unvoiced disagreement    {:6.1} %",
                m.vuv_error_pct
            );
            let _ = writeln!(
                out,
                "  Median pitch offset             {:+6.2} st",
                m.median_f0_delta_st
            );
            let _ = writeln!(
                out,
                "  Duration ratio                  {:6.2} x",
                m.duration_ratio
            );
        }
        let _ = writeln!(out, "-- clip defects --");
        let ref_txt = |idx: usize| -> String {
            self.reference_profile.map_or_else(String::new, |p| {
                let v = [p.0, p.1, p.2, p.3][idx];
                format!("   (real: {v:.3})")
            })
        };
        let _ = writeln!(
            out,
            "  2-5 kHz flatness (voiced)       {:6.3}{}",
            self.flatness_2_5k,
            ref_txt(0)
        );
        let _ = writeln!(
            out,
            "  Formant peak-to-valley          {:6.2} dB{}",
            self.formant_p2v_db,
            ref_txt(1)
        );
        let _ = writeln!(
            out,
            "  Frame-to-frame pitch change     {:6.2} st{}",
            self.f0_jitter_st,
            ref_txt(2)
        );
        let _ = writeln!(
            out,
            "  In-vowel splice jumps           {:6.2} /s{}",
            self.splices_per_s,
            ref_txt(3)
        );
        let _ = writeln!(
            out,
            "  Pitch breaks (>4 st)            {:6.2} /s",
            self.octave_breaks_per_s
        );
        let _ = writeln!(
            out,
            "  Median F0                       {:6.1} Hz",
            self.median_f0_hz
        );
        if self.issues.is_empty() {
            let _ = writeln!(out, "No defects detected.");
        } else {
            let _ = writeln!(out, "Issues:");
            for issue in &self.issues {
                let _ = writeln!(out, "  - {issue}");
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vowel(sr: f32, secs: f32, f0: f32) -> Vec<f32> {
        let n = (sr * secs) as usize;
        let mut phase = 0.0_f32;
        (0..n)
            .map(|i| {
                let t = i as f32 / sr;
                let f = f0 * (1.0 + 0.03 * (TAU as f32 * 4.0 * t).sin());
                phase += f / sr;
                let mut s = 0.0_f32;
                for h in 1..30 {
                    let hf = f * h as f32;
                    let amp = 1.0 / (1.0 + ((hf - 700.0) / 150.0).powi(2))
                        + 0.6 / (1.0 + ((hf - 1200.0) / 180.0).powi(2))
                        + 0.3 / (1.0 + ((hf - 2500.0) / 250.0).powi(2));
                    s += amp * (TAU as f32 * h as f32 * phase).sin();
                }
                0.1 * s
            })
            .collect()
    }

    #[test]
    fn identical_clip_matches_reference_and_shifted_clip_is_flagged() {
        let sr = 16_000.0;
        let clean = vowel(sr, 1.5, 110.0);
        let same = audit_voice_quality(&clean, sr, "same", Some((&clean, sr)));
        let m = same.reference.as_ref().expect("reference match");
        assert!(m.mcd_db < 0.5, "identical clip MCD {}", m.mcd_db);
        assert!(m.median_f0_delta_st.abs() < 0.2);
        assert!((m.duration_ratio - 1.0).abs() < 0.05);

        let low = vowel(sr, 1.5, 110.0 * 2.0_f32.powf(-3.5 / 12.0));
        let shifted = audit_voice_quality(&low, sr, "low", Some((&clean, sr)));
        let ms = shifted.reference.as_ref().expect("reference match");
        assert!(
            ms.median_f0_delta_st < -3.0,
            "shift {}",
            ms.median_f0_delta_st
        );
        assert!(shifted.issues.iter().any(|i| i.contains("Median pitch")));
        assert!(shifted.score < same.score);
    }

    #[test]
    fn spliced_vowels_raise_splice_rate() {
        let sr = 16_000.0;
        let a = vowel(sr, 1.2, 110.0);
        let mut spliced = Vec::new();
        for k in 0..6 {
            let f0 = if k % 2 == 0 { 110.0 } else { 150.0 };
            let mut seg = vowel(sr, 0.2, f0);
            if k % 2 == 1 {
                for (i, s) in seg.iter_mut().enumerate() {
                    *s *= 1.0 + 0.8 * ((i as f32) * 0.37).sin();
                }
            }
            spliced.extend(seg);
        }
        let clean = audit_voice_quality(&a, sr, "clean", None);
        let bad = audit_voice_quality(&spliced, sr, "spliced", None);
        assert!(
            bad.splices_per_s + bad.octave_breaks_per_s
                > clean.splices_per_s + clean.octave_breaks_per_s
        );
    }
}
