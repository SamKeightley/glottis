//! Pure-Rust DSP acoustic voice analyzer and anatomical [`SpeakerProfile`] cloner.
//!
//! Extracts physical vocal-tract and motor-habit parameters directly from a reference voice
//! recording (YIN pitch tracking, jitter/shimmer, harmonicity, Levinson–Durbin LPC formants,
//! vocal-tract length estimation, and syllable speaking rate) with zero external dependencies.

use std::f32::consts::TAU;

use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{Phoneme, PhonemeEvent, Utterance};
use crate::rng::Rng;
use crate::synth::{SynthConfig, Synthesizer};

/// Speed of sound in warm humid vocal-tract air (cm/s).
const SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Internal analysis sample rate (Hz) for clean LPC formant separation (Nyquist = 5.5 kHz).
pub(crate) const LPC_TARGET_SR: f32 = 11_025.0;

/// Diagnostic summary returned alongside a cloned [`SpeakerProfile`].
#[derive(Debug, Clone)]
pub struct CloneReport {
    /// Fitted physical speaker profile ready to drive [`crate::Synthesizer`].
    pub profile: SpeakerProfile,
    /// Number of voiced analysis frames detected.
    pub voiced_frames: usize,
    /// Median measured fundamental frequency (`F0`) in Hz.
    pub median_f0_hz: f32,
    /// Measured 10th–90th percentile pitch range in semitones.
    pub f0_range_semitones: f32,
    /// Median estimated formants `[F1, F2, F3]` in Hz.
    pub formants_hz: [f32; 3],
    /// Mean harmonicity (0.0 = pure noise, 1.0 = purely periodic).
    pub harmonicity: f32,
    /// Estimated speaking rate multiplier relative to nominal speech.
    pub speaking_rate: f32,
}

/// Analyzes a mono voice recording and fits an anatomical [`SpeakerProfile`].
///
/// Works best on 3–30 seconds of clean speech (minimum ~0.2 seconds). Falls back smoothly to
/// neutral defaults if the input contains mostly silence.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn clone_voice_from_samples(
    samples: &[f32],
    sample_rate: u32,
    profile_name: impl Into<String>,
) -> CloneReport {
    let name = profile_name.into();
    let sr = sample_rate.max(8_000) as f32;
    let fallback = SpeakerProfile::neutral_male();

    if samples.len() < (sr * 0.08) as usize {
        return CloneReport {
            profile: SpeakerProfile { name, ..fallback },
            voiced_frames: 0,
            median_f0_hz: fallback.habits.base_f0_hz,
            f0_range_semitones: fallback.habits.f0_range_semitones,
            formants_hz: [500.0, 1500.0, 2500.0],
            harmonicity: 0.75,
            speaking_rate: 1.0,
        };
    }

    // Frame geometry: 32 ms window, 10 ms hop.
    let frame_len = ((sr * 0.032).round() as usize).clamp(256, 2048);
    let hop_len = ((sr * 0.010).round() as usize).max(80);

    // Global peak energy for adaptive voice-activity threshold.
    let mut frame_rms_all = Vec::new();
    let mut pos = 0usize;
    while pos + frame_len <= samples.len() {
        let rms = compute_rms(&samples[pos..pos + frame_len]);
        frame_rms_all.push(rms);
        pos += hop_len;
    }

    let max_rms = frame_rms_all
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    let vad_threshold = max_rms * 0.12;

    // Estimate syllable rate from smoothed RMS envelope peaks.
    let speaking_rate = estimate_speaking_rate(&frame_rms_all, vad_threshold, (hop_len as f32) / sr);

    // Downsample copy to ~11.025 kHz for clean YIN pitch tracking and 12th-order LPC formants.
    let (lpc_audio, lpc_sr) = downsample_linear(samples, sr, LPC_TARGET_SR);
    let lpc_frame_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let lpc_hop_len = ((lpc_sr * 0.010).round() as usize).max(32);

    let mut f0_values = Vec::new();
    let mut rms_voiced = Vec::new();
    let mut harmonicities = Vec::new();
    let mut f1_vals = Vec::new();
    let mut f2_vals = Vec::new();
    let mut f3_vals = Vec::new();
    let mut centroid_flux_vals = Vec::new();
    let mut prev_centroid: Option<f32> = None;

    for (frame_idx, &rms) in frame_rms_all.iter().enumerate() {
        if rms < vad_threshold {
            prev_centroid = None;
            continue;
        }

        // YIN pitch tracking & LPC formant extraction on the downsampled (~11 kHz) frame.
        let lpc_start = frame_idx * lpc_hop_len;
        if lpc_start + lpc_frame_len <= lpc_audio.len() {
            let lpc_frame = &lpc_audio[lpc_start..lpc_start + lpc_frame_len];
            if let Some((f0, aperiodicity)) = estimate_pitch_yin(lpc_frame, lpc_sr, 60.0, 420.0) {
                f0_values.push(f0);
                rms_voiced.push(rms);
                harmonicities.push((1.0 - aperiodicity).clamp(0.0, 1.0));
            }
            if let Some([f1, f2, f3]) = estimate_formants_lpc(lpc_frame, lpc_sr) {
                f1_vals.push(f1);
                f2_vals.push(f2);
                f3_vals.push(f3);
                let centroid = (f1 + f2 + f3) / 3.0;
                if let Some(prev) = prev_centroid {
                    centroid_flux_vals.push((centroid - prev).abs());
                }
                prev_centroid = Some(centroid);
            }
        }
    }

    let voiced_frames = f0_values.len();
    let median_f0 = median(&mut f0_values.clone()).unwrap_or(fallback.habits.base_f0_hz);

    // Pitch range (10th to 90th percentile in semitones).
    let f0_range_semitones = if f0_values.len() >= 5 {
        let mut sorted = f0_values.clone();
        sorted.sort_by(f32::total_cmp);
        let p10 = sorted[sorted.len() / 10].max(45.0);
        let p90 = sorted[(sorted.len() * 9) / 10].max(p10);
        (12.0 * (p90 / p10).log2()).clamp(3.0, 14.0)
    } else {
        fallback.habits.f0_range_semitones
    };

    // Local jitter (relative frame-to-frame F0 perturbation).
    let jitter_amount = compute_relative_perturbation(&f0_values, 0.25)
        .unwrap_or(fallback.habits.jitter_amount)
        .clamp(0.002, 0.020);

    // Local shimmer (relative frame-to-frame amplitude perturbation).
    let shimmer_amount = compute_relative_perturbation(&rms_voiced, 0.45)
        .unwrap_or(fallback.habits.shimmer_amount)
        .clamp(0.005, 0.040);

    // Mean harmonicity -> breathiness & glottal rest chink.
    let mean_harm = if harmonicities.is_empty() {
        0.78
    } else {
        harmonicities.iter().sum::<f32>() / (harmonicities.len() as f32)
    };
    let breathiness = ((1.0 - mean_harm) * 0.45).clamp(0.03, 0.36);
    let glottal_rest_area_cm2 = (0.008 + breathiness * 0.11).clamp(0.006, 0.055);

    // Formants -> vocal tract length (F3 is the strongest anatomical length cue: L ≈ 5c / 4F3).
    let med_f1 = median(&mut f1_vals).unwrap_or(520.0);
    let med_f2 = median(&mut f2_vals).unwrap_or(1550.0);
    let med_f3 = median(&mut f3_vals).unwrap_or(2550.0);

    let tract_from_f3 = (5.0 * SOUND_SPEED_CM_S) / (4.0 * med_f3.max(1800.0));
    // Blend mildly with pitch-correlated anatomical prior for robustness on noisy clips.
    let pitch_prior_tract = (17.5 * (120.0 / median_f0.clamp(75.0, 280.0)).powf(0.24)).clamp(13.5, 19.2);
    let tract_length_cm = if f3_vals.len() >= 4 {
        (0.65 * tract_from_f3 + 0.35 * pitch_prior_tract).clamp(13.2, 19.5)
    } else {
        pitch_prior_tract
    };

    let nasal_length_cm = (tract_length_cm * 0.70).clamp(9.8, 13.8);
    let pharynx_ratio = (0.40 + ((tract_length_cm - 13.5) / 6.0) * 0.12).clamp(0.40, 0.54);

    // Vocal fold mass & stiffness scales inferred from habitual F0.
    let f0_ratio = (120.0 / median_f0.clamp(70.0, 320.0)).clamp(0.4, 1.8);
    let fold_mass_scale = f0_ratio.powf(0.85).clamp(0.55, 1.65);
    let fold_stiffness_scale = (1.0 / f0_ratio).powf(0.25).clamp(0.75, 1.40);

    // Articulator crispness from formant movement flux.
    let mean_flux = if centroid_flux_vals.is_empty() {
        110.0
    } else {
        centroid_flux_vals.iter().sum::<f32>() / (centroid_flux_vals.len() as f32)
    };
    let articulator_stiffness_hz = (13.0 + (mean_flux / 160.0) * 14.0).clamp(12.0, 34.0);

    let wall_damping = (0.010 + breathiness * 0.035).clamp(0.008, 0.032);
    let fry_tendency = if median_f0 < 140.0 { 0.14 } else { 0.08 };

    let profile = SpeakerProfile {
        name,
        anatomy: Anatomy {
            tract_length_cm,
            pharynx_ratio,
            nasal_length_cm,
            fold_mass_scale,
            fold_stiffness_scale,
            glottal_rest_area_cm2,
            wall_damping,
        },
        habits: SpeakingHabits {
            base_f0_hz: median_f0.clamp(70.0, 320.0),
            f0_range_semitones,
            speaking_rate,
            articulator_stiffness_hz,
            jitter_amount,
            shimmer_amount,
            breathiness,
            fry_tendency,
        },
    };

    CloneReport {
        profile,
        voiced_frames,
        median_f0_hz: median_f0,
        f0_range_semitones,
        formants_hz: [med_f1, med_f2, med_f3],
        harmonicity: mean_harm,
        speaking_rate,
    }
}

/// Refines a cloned [`SpeakerProfile`] via deterministic synthesis-by-analysis optimization.
///
/// Perturbs vocal-tract anatomy (`tract_length_cm`, `pharynx_ratio`, `wall_damping`,
/// `glottal_rest_area_cm2`) and speaking habits (`base_f0_hz`, `breathiness`), synthesizes
/// a short `/a/-/i/-/u/` vowel probe for each candidate, and keeps parameter updates that
/// reduce the acoustic mismatch against `initial`'s measured `(F0, F1, F2, F3, harmonicity)`.
#[must_use]
pub fn optimize_cloned_profile(
    initial: CloneReport,
    reference_samples: &[f32],
    sample_rate: u32,
    iterations: usize,
) -> CloneReport {
    let target = if initial.voiced_frames == 0 && !reference_samples.is_empty() {
        clone_voice_from_samples(reference_samples, sample_rate, initial.profile.name.clone())
    } else {
        initial
    };

    if iterations == 0 || target.voiced_frames == 0 {
        return target;
    }

    let sr = sample_rate.max(8_000);
    let probe = vowel_probe_utterance();
    let mut best_profile = target.profile.clone();
    let mut best_loss = evaluate_profile_loss(&best_profile, &target, &probe, sr);
    let mut rng = Rng::new(0x676C_6F74_7469_7355);

    for iter in 0..iterations {
        let scale = 1.0 - 0.65 * ((iter as f32) / (iterations as f32));
        let mut candidate = best_profile.clone();

        // Coordinate-descent cycle across the 6 primary acoustic parameters, with occasional
        // coupled evolutionary mutations to escape local valleys.
        let mode = iter % 7;
        match mode {
            0 => {
                candidate.anatomy.tract_length_cm = (candidate.anatomy.tract_length_cm
                    + rng.next_bipolar() * 0.9 * scale)
                    .clamp(13.2, 19.5);
                candidate.anatomy.nasal_length_cm =
                    (candidate.anatomy.tract_length_cm * 0.70).clamp(9.8, 13.8);
            }
            1 => {
                candidate.anatomy.pharynx_ratio = (candidate.anatomy.pharynx_ratio
                    + rng.next_bipolar() * 0.04 * scale)
                    .clamp(0.40, 0.54);
            }
            2 => {
                candidate.anatomy.wall_damping = (candidate.anatomy.wall_damping
                    + rng.next_bipolar() * 0.006 * scale)
                    .clamp(0.008, 0.032);
            }
            3 => {
                candidate.anatomy.glottal_rest_area_cm2 = (candidate.anatomy.glottal_rest_area_cm2
                    + rng.next_bipolar() * 0.010 * scale)
                    .clamp(0.006, 0.055);
            }
            4 => {
                candidate.habits.base_f0_hz = (candidate.habits.base_f0_hz
                    + rng.next_bipolar() * 12.0 * scale)
                    .clamp(70.0, 320.0);
            }
            5 => {
                candidate.habits.breathiness = (candidate.habits.breathiness
                    + rng.next_bipolar() * 0.06 * scale)
                    .clamp(0.03, 0.36);
            }
            _ => {
                candidate.anatomy.tract_length_cm = (candidate.anatomy.tract_length_cm
                    + rng.next_bipolar() * 0.55 * scale)
                    .clamp(13.2, 19.5);
                candidate.anatomy.nasal_length_cm =
                    (candidate.anatomy.tract_length_cm * 0.70).clamp(9.8, 13.8);
                candidate.anatomy.pharynx_ratio = (candidate.anatomy.pharynx_ratio
                    + rng.next_bipolar() * 0.025 * scale)
                    .clamp(0.40, 0.54);
                candidate.anatomy.wall_damping = (candidate.anatomy.wall_damping
                    + rng.next_bipolar() * 0.004 * scale)
                    .clamp(0.008, 0.032);
                candidate.anatomy.glottal_rest_area_cm2 = (candidate.anatomy.glottal_rest_area_cm2
                    + rng.next_bipolar() * 0.006 * scale)
                    .clamp(0.006, 0.055);
                candidate.habits.base_f0_hz = (candidate.habits.base_f0_hz
                    + rng.next_bipolar() * 8.0 * scale)
                    .clamp(70.0, 320.0);
                candidate.habits.breathiness = (candidate.habits.breathiness
                    + rng.next_bipolar() * 0.04 * scale)
                    .clamp(0.03, 0.36);
            }
        }

        let cand_loss = evaluate_profile_loss(&candidate, &target, &probe, sr);
        if cand_loss < best_loss {
            best_profile = candidate;
            best_loss = cand_loss;
        }
    }

    CloneReport {
        profile: best_profile,
        ..target
    }
}

/// Short `/a/-/i/-/u/` vowel probe utterance for synthesis-by-analysis profile evaluation.
fn vowel_probe_utterance() -> Utterance {
    Utterance {
        events: vec![
            PhonemeEvent::with_duration(Phoneme::Ah, 0.7, 0.09),
            PhonemeEvent::with_duration(Phoneme::Ee, 0.7, 0.09),
            PhonemeEvent::with_duration(Phoneme::Oo, 0.7, 0.09),
        ],
        is_question: false,
    }
}

/// Synthesizes the vowel probe with `candidate` and computes acoustic loss against `target`.
fn evaluate_profile_loss(
    candidate: &SpeakerProfile,
    target: &CloneReport,
    probe: &Utterance,
    sample_rate: u32,
) -> f32 {
    let config = SynthConfig {
        sample_rate,
        seed: 0x676C_6F74_7469_7301,
    };
    let audio = Synthesizer::new(candidate.clone(), config).synthesize(probe);
    let measured = clone_voice_from_samples(&audio, sample_rate, "");
    acoustic_loss(&measured, target)
}

/// Weighted relative acoustic distance across `(F0, F1, F2, F3, harmonicity)`.
fn acoustic_loss(measured: &CloneReport, target: &CloneReport) -> f32 {
    if measured.voiced_frames == 0 {
        return 1e6;
    }
    let f0_err =
        ((measured.median_f0_hz - target.median_f0_hz) / target.median_f0_hz.max(50.0)).abs();
    let f1_err =
        ((measured.formants_hz[0] - target.formants_hz[0]) / target.formants_hz[0].max(200.0))
            .abs();
    let f2_err =
        ((measured.formants_hz[1] - target.formants_hz[1]) / target.formants_hz[1].max(600.0))
            .abs();
    let f3_err =
        ((measured.formants_hz[2] - target.formants_hz[2]) / target.formants_hz[2].max(1500.0))
            .abs();
    let harm_err = (measured.harmonicity - target.harmonicity).abs();

    2.5 * f0_err + 1.2 * f1_err + 1.4 * f2_err + 1.8 * f3_err + 1.5 * harm_err
}

/// Computes root-mean-square energy of a frame.
pub(crate) fn compute_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
    (sum_sq / (frame.len() as f32)).sqrt()
}

/// Estimates speaking rate multiplier from syllable-like energy envelope peaks (~4.2 syl/s = 1.0).
fn estimate_speaking_rate(frame_rms: &[f32], threshold: f32, hop_s: f32) -> f32 {
    if frame_rms.len() < 10 {
        return 1.0;
    }
    // Smooth RMS envelope over ~50 ms.
    let mut smooth = vec![0.0_f32; frame_rms.len()];
    for (i, slot) in smooth.iter_mut().enumerate() {
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(frame_rms.len());
        *slot = frame_rms[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
    }

    let mut voiced_count = 0usize;
    let mut peaks = 0usize;
    let mut last_peak: Option<usize> = None;
    let min_gap = ((0.11 / hop_s).round() as usize).max(3);

    for i in 1..(smooth.len() - 1) {
        if smooth[i] >= threshold {
            voiced_count += 1;
            if smooth[i] > smooth[i - 1] && smooth[i] >= smooth[i + 1] {
                let far_enough = last_peak.is_none_or(|p| i - p >= min_gap);
                if far_enough {
                    peaks += 1;
                    last_peak = Some(i);
                }
            }
        }
    }

    let voiced_dur_s = (voiced_count as f32) * hop_s;
    if voiced_dur_s < 0.35 || peaks < 2 {
        return 1.0;
    }
    let syllables_per_sec = (peaks as f32) / voiced_dur_s;
    (syllables_per_sec / 4.2).clamp(0.75, 1.35)
}

/// YIN cumulative mean normalized difference pitch estimator.
/// Returns `Some((f0_hz, cmnd_dip))` when a clear periodic voiced pitch is found.
pub(crate) fn estimate_pitch_yin(frame: &[f32], sr: f32, min_f0: f32, max_f0: f32) -> Option<(f32, f32)> {
    let half = frame.len() / 2;
    let min_lag = ((sr / max_f0).floor() as usize).max(2);
    let max_lag = ((sr / min_f0).ceil() as usize).min(half.saturating_sub(2));
    if min_lag >= max_lag {
        return None;
    }

    let mut diff = vec![0.0_f32; max_lag + 1];
    for tau in 1..=max_lag {
        let mut sum = 0.0_f32;
        for j in 0..half {
            let d = frame[j] - frame[j + tau];
            sum += d * d;
        }
        diff[tau] = sum;
    }

    // Cumulative mean normalized difference function (CMNDF).
    let mut cmnd = vec![1.0_f32; max_lag + 1];
    let mut running_sum = 0.0_f32;
    for tau in 1..=max_lag {
        running_sum += diff[tau];
        if running_sum > 1e-12 {
            cmnd[tau] = diff[tau] * (tau as f32) / running_sum;
        }
    }

    // Find first local minimum below threshold, or global minimum if reasonably periodic.
    let threshold = 0.22_f32;
    let mut best_tau: Option<usize> = None;
    for tau in min_lag..max_lag {
        if cmnd[tau] < threshold && cmnd[tau] <= cmnd[tau - 1] && cmnd[tau] <= cmnd[tau + 1] {
            best_tau = Some(tau);
            break;
        }
    }

    let tau = best_tau.or_else(|| {
        let mut min_idx = min_lag;
        let mut min_val = cmnd[min_lag];
        for (t, &val) in cmnd.iter().enumerate().take(max_lag + 1).skip(min_lag + 1) {
            if val < min_val {
                min_val = val;
                min_idx = t;
            }
        }
        (min_val < 0.35).then_some(min_idx)
    })?;

    // Parabolic interpolation around `tau` for sub-sample frequency precision.
    let refined_tau = if tau > 1 && tau < max_lag {
        let s0 = cmnd[tau - 1];
        let s1 = cmnd[tau];
        let s2 = cmnd[tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-9 {
            (tau as f32) + (s2 - s0) / denom
        } else {
            tau as f32
        }
    } else {
        tau as f32
    };

    if refined_tau <= 0.0 {
        return None;
    }
    Some((sr / refined_tau, cmnd[tau]))
}

/// Estimates `[F1, F2, F3]` in Hz via 12th-order autocorrelation LPC (Levinson–Durbin).
pub(crate) fn estimate_formants_lpc(frame: &[f32], sr: f32) -> Option<[f32; 3]> {
    let n = frame.len();
    let order = 12usize;
    if n <= order + 4 {
        return None;
    }

    // Pre-emphasis + Hamming window to flatten glottal spectral tilt.
    let mut windowed = vec![0.0_f32; n];
    let n_minus_1 = (n - 1) as f32;
    for i in 0..n {
        let pre = if i == 0 {
            frame[0]
        } else {
            frame[i] - 0.97 * frame[i - 1]
        };
        let win = 0.54 - 0.46 * (TAU * (i as f32) / n_minus_1).cos();
        windowed[i] = pre * win;
    }

    // Autocorrelation lags r[0..=order].
    let mut r = [0.0_f32; 13];
    for lag in 0..=order {
        let mut sum = 0.0_f32;
        for i in 0..(n - lag) {
            sum += windowed[i] * windowed[i + lag];
        }
        r[lag] = sum;
    }
    if r[0] < 1e-9 {
        return None;
    }

    // Levinson–Durbin recursion for LPC polynomial A(z) = 1 + sum_{k=1..p} a[k] z^{-k}.
    let mut a = [0.0_f32; 13];
    let mut a_prev = [0.0_f32; 13];
    let mut err = r[0];

    for m in 1..=order {
        let mut acc = r[m];
        for j in 1..m {
            acc += a_prev[j] * r[m - j];
        }
        let k = -acc / err.max(1e-12);
        if k.abs() >= 0.999 {
            return None;
        }
        a[m] = k;
        for j in 1..m {
            a[j] = a_prev[j] + k * a_prev[m - j];
        }
        err *= 1.0 - k * k;
        if err <= 1e-12 {
            return None;
        }
        a_prev = a;
    }

    // Evaluate LPC magnitude spectrum |1 / A(e^{jw})| from 200 Hz to 4200 Hz in 25 Hz steps.
    let step_hz = 25.0_f32;
    let bins = ((4200.0 - 200.0) / step_hz) as usize;
    let mut spec = Vec::with_capacity(bins);
    for b in 0..bins {
        let freq = 200.0 + (b as f32) * step_hz;
        let omega = TAU * freq / sr;
        let mut re = 1.0_f32;
        let mut im = 0.0_f32;
        for (k, &ak) in a.iter().enumerate().skip(1) {
            let angle = omega * (k as f32);
            re += ak * angle.cos();
            im -= ak * angle.sin();
        }
        let mag_sq = (re * re + im * im).max(1e-12);
        spec.push(1.0 / mag_sq);
    }

    // Collect spectral peaks (formant candidates).
    let mut peaks = Vec::new();
    for b in 1..(spec.len() - 1) {
        if spec[b] > spec[b - 1] && spec[b] > spec[b + 1] {
            let freq = 200.0 + (b as f32) * step_hz;
            peaks.push(freq);
        }
    }

    if peaks.len() >= 3 {
        Some([peaks[0], peaks[1], peaks[2]])
    } else {
        None
    }
}

/// Anti-aliased boxcar downsampling of mono audio to `target_sr` if `src_sr > target_sr`.
pub(crate) fn downsample_linear(samples: &[f32], src_sr: f32, target_sr: f32) -> (Vec<f32>, f32) {
    if src_sr <= target_sr * 1.05 {
        return (samples.to_vec(), src_sr);
    }
    let ratio = src_sr / target_sr;
    let window = (ratio.ceil() as usize).max(1);
    let out_len = ((samples.len() as f32) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = ((i as f32) * ratio) as usize;
        let end = (start + window).min(samples.len());
        let avg = samples[start..end].iter().sum::<f32>() / ((end - start).max(1) as f32);
        out.push(avg);
    }
    (out, target_sr)
}

/// Computes mean relative cycle/frame perturbation (ignoring large jumps like pitch octave skips).
fn compute_relative_perturbation(values: &[f32], max_jump_ratio: f32) -> Option<f32> {
    if values.len() < 3 {
        return None;
    }
    let mut sum = 0.0_f32;
    let mut count = 0usize;
    for pair in values.windows(2) {
        let avg = f32::midpoint(pair[0], pair[1]).max(1e-6);
        let rel = (pair[1] - pair[0]).abs() / avg;
        if rel <= max_jump_ratio {
            sum += rel;
            count += 1;
        }
    }
    (count > 0).then(|| sum / (count as f32))
}

/// Computes the median of a slice (mutating its order).
pub(crate) fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some(f32::midpoint(values[mid - 1], values[mid]))
    } else {
        Some(values[mid])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::Utterance;
    use crate::synth::{SynthConfig, Synthesizer};

    #[test]
    fn clones_distinct_male_and_female_anatomies() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();

        let male_audio = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);
        let female_audio =
            Synthesizer::new(SpeakerProfile::neutral_female(), config).synthesize(&utt);

        let male_clone = clone_voice_from_samples(&male_audio, config.sample_rate, "cloned-male");
        let female_clone =
            clone_voice_from_samples(&female_audio, config.sample_rate, "cloned-female");

        assert!(male_clone.voiced_frames > 15);
        assert!(female_clone.voiced_frames > 15);
        assert!(
            female_clone.median_f0_hz > male_clone.median_f0_hz + 30.0,
            "expected higher cloned F0 for female ({}) vs male ({})",
            female_clone.median_f0_hz,
            male_clone.median_f0_hz
        );
        assert!(
            female_clone.profile.anatomy.tract_length_cm
                < male_clone.profile.anatomy.tract_length_cm,
            "expected shorter tract for female ({}) vs male ({})",
            female_clone.profile.anatomy.tract_length_cm,
            male_clone.profile.anatomy.tract_length_cm
        );
    }

    #[test]
    fn optimize_cloned_profile_keeps_loss_non_increasing() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let reference = Synthesizer::new(SpeakerProfile::neutral_female(), config).synthesize(&utt);

        let initial = clone_voice_from_samples(&reference, config.sample_rate, "opt-female");
        let probe = vowel_probe_utterance();
        let initial_loss =
            evaluate_profile_loss(&initial.profile, &initial, &probe, config.sample_rate);

        let optimized =
            optimize_cloned_profile(initial.clone(), &reference, config.sample_rate, 10);
        let optimized_loss =
            evaluate_profile_loss(&optimized.profile, &initial, &probe, config.sample_rate);

        assert!(optimized_loss.is_finite());
        assert!(
            optimized_loss <= initial_loss + 1e-6,
            "expected non-increasing loss: initial={initial_loss}, optimized={optimized_loss}"
        );
        assert!(optimized.profile.anatomy.tract_length_cm.is_finite());
        assert!(optimized.profile.habits.base_f0_hz.is_finite());
    }
}
