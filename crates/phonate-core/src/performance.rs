//! Inverse muscle-score performance capture, directorial post-editing, and physical re-performance.
//!
//! Inverts a mono speech recording directly into a compact chronological sequence of physical
//! vocal-tract and aerodynamic muscle controls ([`MuscleScore`] / [`MuscleFrame`]) — fundamental
//! frequency, voicing confidence, subglottal lung pressure, velopharyngeal opening, larynx height,
//! unvoiced/mixed frication dipole cues, vocal-fold gravel, and a smooth 44-segment MRI vocal-tract
//! cross-sectional area trajectory — which can be saved/edited in compact text format, directed in
//! arbitrary time regions via [`MuscleScore::direct_region`], and physically re-performed through
//! any target [`SpeakerProfile`].

use std::fmt::Write as _;

use crate::area_tables::{AreaSpringBank, mri_area_table};
use crate::clone::{
    LPC_TARGET_SR, compute_rms, downsample_linear, estimate_formants_qcp, estimate_pitch_yin,
    median,
};
use crate::convert::{
    CANONICAL_F3_HZ, MIN_AREA_CM2, SpectralSummary, analyze_frame_spectrum, classify_frication,
    estimate_nasal_velum, fricative_mri_template, invert_formants_to_mri_areas, lerp_log_areas,
    median_filter_formants, median_filter_option_f32, normalize_studio_loudness,
    resample_areas_with_anatomy, smooth_areas_log,
};
use crate::glottis::GlottalControl;
use crate::profile::SpeakerProfile;
use crate::prosody::Phoneme;
use crate::rng::Rng;
use crate::spatial::{SpatialConfig, SpatialRadiator};
use crate::synth::{GlottisSource, SynthConfig};
use crate::timbre::TimbreEq;
use crate::tract::{
    DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, TractNoiseInjection, VocalTract,
};

/// Default analysis frame hop duration in seconds (`10 ms`).
const DEFAULT_FRAME_HOP_S: f32 = 0.010;

/// Single time-aligned physical vocal-tract and aerodynamic control frame inverted from audio.
#[derive(Debug, Clone, PartialEq)]
pub struct MuscleFrame {
    /// Timestamp of this frame in seconds from utterance start.
    pub time_s: f32,
    /// Tracked fundamental frequency (`F0`) in Hz.
    pub f0_hz: f32,
    /// Voicing confidence / glottal adduction in `0.0..=1.0`.
    pub voicing: f32,
    /// Subglottal lung pressure envelope in Pascals (`0.0..=2200.0`).
    pub lung_pressure_pa: f32,
    /// Velopharyngeal port opening for nasalization in `0.0..=0.5`.
    pub velum_open: f32,
    /// Vertical larynx height offset in `-1.0..=1.0` (`-1.0` = lowered/dark, `+1.0` = raised).
    pub larynx_height: f32,
    /// Unvoiced or mixed frication turbulence gain in `0.0..=1.5`.
    pub frication_gain: f32,
    /// Frication bandpass center frequency in Hz (`800.0..=9000.0`).
    pub frication_hz: f32,
    /// Frication bandpass quality factor (`1.0..=6.0`).
    pub frication_q: f32,
    /// Normalized place of articulation along the vocal tract (`0.4..=0.98`).
    pub frication_place: f32,
    /// Vocal-fold roughness / false-fold gravel intensity in `0.0..=1.0`.
    pub gravel: f32,
    /// Anatomical 44-segment cross-sectional area trajectory (cm², glottis -> lips).
    pub target_areas: [f32; DEFAULT_TRACT_SEGMENTS],
}

/// Complete captured physical muscle-score performance ready for editing and re-performance.
#[derive(Debug, Clone)]
pub struct MuscleScore {
    /// Original capture sample rate in Hz.
    pub sample_rate: u32,
    /// Nominal analysis frame hop duration in seconds (default `0.010` s = `10 ms`).
    pub frame_hop_s: f32,
    /// Median voiced fundamental frequency (`F0`) of the source speaker in Hz.
    pub source_f0_mean_hz: f32,
    /// Chronological sequence of inverted [`MuscleFrame`] control states.
    pub frames: Vec<MuscleFrame>,
}

impl MuscleScore {
    /// Returns the total performance duration in seconds (including the final frame span).
    #[must_use]
    pub fn duration_s(&self) -> f32 {
        let Some(last) = self.frames.last() else {
            return 0.0;
        };
        let hop = if self.frame_hop_s.is_finite() && self.frame_hop_s > 0.0 {
            self.frame_hop_s
        } else {
            DEFAULT_FRAME_HOP_S
        };
        (last.time_s.max(0.0) + hop).max(0.0)
    }

    /// Post-directs a time region `start_s..=end_s` of the captured performance in place.
    ///
    /// - `f0_shift_st`: pitch shift in semitones (`-24.0..=24.0`) applied inside the region.
    /// - `larynx_delta`: additive vertical larynx height shift (`-1.0` darker, `+1.0` brighter).
    /// - `gravel_delta`: additive false-fold vocal gravel adjustment.
    /// - `pressure_scale`: multiplicative subglottal breath-intensity scale (`1.0` = unchanged).
    /// - `rate_scale`: local speaking-rate multiplier (`> 1.0` compresses/accelerates the region,
    ///   `< 1.0` stretches/slows dramatic pauses; `1.0` = unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn direct_region(
        &mut self,
        start_s: f32,
        end_s: f32,
        f0_shift_st: f32,
        larynx_delta: f32,
        gravel_delta: f32,
        pressure_scale: f32,
        rate_scale: f32,
    ) {
        if self.frames.is_empty() || !start_s.is_finite() || !end_s.is_finite() {
            return;
        }
        let lo = start_s.min(end_s).max(0.0);
        let hi = start_s.max(end_s);
        if hi <= lo {
            return;
        }

        let shift_st = if f0_shift_st.is_finite() {
            f0_shift_st.clamp(-24.0, 24.0)
        } else {
            0.0
        };
        let pitch_mul = 2.0_f32.powf(shift_st / 12.0);
        let lar_d = if larynx_delta.is_finite() {
            larynx_delta.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let grav_d = if gravel_delta.is_finite() {
            gravel_delta.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let p_scale = if pressure_scale.is_finite() {
            pressure_scale.clamp(0.0, 4.0)
        } else {
            1.0
        };
        let fric_scale = p_scale.sqrt().clamp(0.2, 2.0);
        let safe_rate = if rate_scale.is_finite() {
            rate_scale.clamp(0.25, 4.0)
        } else {
            1.0
        };

        let orig_span = hi - lo;
        let new_span = orig_span / safe_rate;
        let delta_t = new_span - orig_span;

        for frame in &mut self.frames {
            let orig_t = frame.time_s;
            if orig_t >= lo && orig_t <= hi {
                frame.f0_hz = (frame.f0_hz * pitch_mul).clamp(40.0, 800.0);
                frame.larynx_height = (frame.larynx_height + lar_d).clamp(-1.0, 1.0);
                frame.gravel = (frame.gravel + grav_d).clamp(0.0, 1.0);
                frame.lung_pressure_pa = (frame.lung_pressure_pa * p_scale).clamp(0.0, 2200.0);
                frame.frication_gain = (frame.frication_gain * fric_scale).clamp(0.0, 1.5);
                frame.time_s = lo + (orig_t - lo) / safe_rate;
            } else if orig_t > hi {
                frame.time_s = (orig_t + delta_t).max(lo + new_span);
            }
        }
    }

    /// Serializes this [`MuscleScore`] into a compact, human-readable `.mscore` text format.
    #[must_use]
    pub fn to_score_text(&self) -> String {
        let mut out = String::with_capacity(256 + self.frames.len() * 320);
        let _ = writeln!(out, "# Phonate MuscleScore v1");
        let _ = writeln!(out, "sample_rate={}", self.sample_rate);
        let _ = writeln!(out, "frame_hop_s={:.6}", self.frame_hop_s);
        let _ = writeln!(out, "source_f0_mean_hz={:.3}", self.source_f0_mean_hz);
        let _ = writeln!(out, "frames={}", self.frames.len());
        let _ = writeln!(
            out,
            "# time_s f0_hz voicing lung_pa velum larynx fric_gain fric_hz fric_q fric_place gravel | a0..a43"
        );

        for frame in &self.frames {
            let _ = write!(
                out,
                "{:.5} {:.2} {:.4} {:.2} {:.4} {:.4} {:.4} {:.2} {:.3} {:.4} {:.4} | ",
                frame.time_s,
                frame.f0_hz,
                frame.voicing,
                frame.lung_pressure_pa,
                frame.velum_open,
                frame.larynx_height,
                frame.frication_gain,
                frame.frication_hz,
                frame.frication_q,
                frame.frication_place,
                frame.gravel,
            );
            for (idx, &area) in frame.target_areas.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{area:.4}");
            }
            out.push('\n');
        }

        out
    }

    /// Parses a [`MuscleScore`] from the compact `.mscore` text representation produced by
    /// [`Self::to_score_text`].
    ///
    /// # Errors
    /// Returns an error message describing the offending line if any header or frame row is
    /// malformed, missing required fields, or contains non-finite numeric values.
    #[allow(clippy::too_many_lines)]
    pub fn from_score_text(text: &str) -> Result<Self, String> {
        let mut sample_rate = 44_100_u32;
        let mut frame_hop_s = DEFAULT_FRAME_HOP_S;
        let mut source_f0_mean_hz = 120.0_f32;
        let mut frames = Vec::new();

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line_no = line_idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            if let Some((left, right)) = line.split_once('|') {
                let scalars: Vec<&str> = left.split_whitespace().collect();
                if scalars.len() != 11 {
                    return Err(format!(
                        "line {line_no}: expected 11 scalar columns before `|`, got {}",
                        scalars.len()
                    ));
                }
                let parse_finite = |tok: &str, name: &str| -> Result<f32, String> {
                    let val = tok
                        .parse::<f32>()
                        .map_err(|err| format!("line {line_no}: invalid `{name}`: {err}"))?;
                    if !val.is_finite() {
                        return Err(format!("line {line_no}: non-finite `{name}`"));
                    }
                    Ok(val)
                };

                let area_tokens: Vec<&str> = right.trim().split(',').collect();
                if area_tokens.len() != DEFAULT_TRACT_SEGMENTS {
                    return Err(format!(
                        "line {line_no}: expected {DEFAULT_TRACT_SEGMENTS} area values, got {}",
                        area_tokens.len()
                    ));
                }
                let mut target_areas = [2.0_f32; DEFAULT_TRACT_SEGMENTS];
                for (seg, (&tok, slot)) in
                    area_tokens.iter().zip(target_areas.iter_mut()).enumerate()
                {
                    let val = tok
                        .trim()
                        .parse::<f32>()
                        .map_err(|err| format!("line {line_no}: invalid area[{seg}]: {err}"))?;
                    if !val.is_finite() {
                        return Err(format!("line {line_no}: non-finite area[{seg}]"));
                    }
                    *slot = val.clamp(MIN_AREA_CM2, 14.0);
                }

                let time_s = parse_finite(scalars[0], "time_s")?;
                if !(0.0..=3600.0).contains(&time_s) {
                    return Err(format!(
                        "line {line_no}: `time_s` must be in 0.0..=3600.0 seconds"
                    ));
                }

                frames.push(MuscleFrame {
                    time_s,
                    f0_hz: parse_finite(scalars[1], "f0_hz")?.clamp(40.0, 800.0),
                    voicing: parse_finite(scalars[2], "voicing")?.clamp(0.0, 1.0),
                    lung_pressure_pa: parse_finite(scalars[3], "lung_pressure_pa")?
                        .clamp(0.0, 2200.0),
                    velum_open: parse_finite(scalars[4], "velum_open")?.clamp(0.0, 0.5),
                    larynx_height: parse_finite(scalars[5], "larynx_height")?.clamp(-1.0, 1.0),
                    frication_gain: parse_finite(scalars[6], "frication_gain")?.clamp(0.0, 1.5),
                    frication_hz: parse_finite(scalars[7], "frication_hz")?.clamp(800.0, 9000.0),
                    frication_q: parse_finite(scalars[8], "frication_q")?.clamp(1.0, 6.0),
                    frication_place: parse_finite(scalars[9], "frication_place")?.clamp(0.4, 0.98),
                    gravel: parse_finite(scalars[10], "gravel")?.clamp(0.0, 1.0),
                    target_areas,
                });
            } else if let Some((key, val)) = line.split_once('=') {
                let key = key.trim();
                let val = val.trim();
                match key {
                    "sample_rate" => {
                        sample_rate = val.parse::<u32>().map_err(|err| {
                            format!("line {line_no}: invalid `sample_rate`: {err}")
                        })?;
                    }
                    "frame_hop_s" => {
                        let parsed = val.parse::<f32>().map_err(|err| {
                            format!("line {line_no}: invalid `frame_hop_s`: {err}")
                        })?;
                        if !parsed.is_finite() || parsed <= 0.0 || parsed > 0.1 {
                            return Err(format!(
                                "line {line_no}: `frame_hop_s` must be in (0.0, 0.1]"
                            ));
                        }
                        frame_hop_s = parsed;
                    }
                    "source_f0_mean_hz" => {
                        let parsed = val.parse::<f32>().map_err(|err| {
                            format!("line {line_no}: invalid `source_f0_mean_hz`: {err}")
                        })?;
                        if !parsed.is_finite() || parsed <= 0.0 {
                            return Err(format!(
                                "line {line_no}: `source_f0_mean_hz` must be positive"
                            ));
                        }
                        source_f0_mean_hz = parsed.clamp(40.0, 800.0);
                    }
                    "frames" => {
                        let expected = val
                            .parse::<usize>()
                            .map_err(|err| format!("line {line_no}: invalid `frames`: {err}"))?;
                        frames.reserve(expected.min(120_000));
                    }
                    _ => {}
                }
            } else {
                return Err(format!(
                    "line {line_no}: expected `key=value` header or frame row containing `|`"
                ));
            }
        }

        Ok(Self {
            sample_rate: sample_rate.max(8_000),
            frame_hop_s,
            source_f0_mean_hz,
            frames,
        })
    }
}

/// Captures a complete physical [`MuscleScore`] directly from mono input audio via acoustic-to-
/// articulatory inversion in 25 ms Hann windows stepped at 10 ms hops.
///
/// Tracks YIN fundamental frequency and voicing confidence, subglottal lung pressure envelope,
/// unvoiced/mixed fricative spectral cues, `QCP-WLP` formants mapped via tract-length-normalized
/// Bark-space inverse-distance weighting onto the 12 calibrated MRI vowel area prototypes, subtle
/// nasalization (`velum_open`), dynamic larynx height, and frame-to-frame vocal gravel.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn capture_muscle_score(samples: &[f32], sample_rate: u32) -> MuscleScore {
    let sr = sample_rate.max(8_000);
    let sr_f = sr as f32;
    let frame_hop_s = DEFAULT_FRAME_HOP_S;

    if samples.is_empty() {
        return MuscleScore {
            sample_rate: sr,
            frame_hop_s,
            source_f0_mean_hz: 120.0,
            frames: Vec::new(),
        };
    }

    let win_len = ((sr_f * 0.025).round() as usize).clamp(160, 2048);
    let hop_len = ((sr_f * frame_hop_s).round() as usize).max(64);
    let num_frames = samples.len().div_ceil(hop_len).max(1);

    // Downsample to ~11.025 kHz for clean YIN pitch tracking and QCP-WLP formant inversion.
    let (lpc_audio, lpc_sr) = downsample_linear(samples, sr_f, LPC_TARGET_SR);
    let lpc_win_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let lpc_hop_len = ((lpc_sr * frame_hop_s).round() as usize).max(32);

    // Downsample to <= 22.05 kHz for fast full-band spectral probes (Nyquist >= 11 kHz).
    let (spec_audio, spec_sr) = if sr_f > 24_000.0 {
        downsample_linear(samples, sr_f, 22_050.0)
    } else {
        (samples.to_vec(), sr_f)
    };
    let spec_win_len = ((spec_sr * 0.025).round() as usize).clamp(128, 1024);
    let spec_hop_len = ((spec_sr * frame_hop_s).round() as usize).max(32);

    // Pass 1: Frame-centered 25 ms RMS energy envelope and adaptive noise-floor gate.
    let mut frame_rms = Vec::with_capacity(num_frames);
    let half_win = win_len / 2;
    for idx in 0..num_frames {
        let center = (idx * hop_len + hop_len / 2).min(samples.len());
        let start = center.saturating_sub(half_win);
        let end = (start + win_len).min(samples.len());
        frame_rms.push(compute_rms(&samples[start..end]));
    }
    let max_rms = frame_rms.iter().copied().fold(0.0_f32, f32::max).max(1e-6);
    let mut sorted_rms = frame_rms.clone();
    sorted_rms.sort_by(f32::total_cmp);
    let noise_floor = sorted_rms[sorted_rms.len() / 10];
    let vad_gate = (max_rms * 0.025)
        .max((noise_floor * 1.2).min(max_rms * 0.045))
        .max(1e-4);

    // Pass 2: Extract YIN F0, voicing confidence, spectral frication descriptors, and QCP formants.
    let mut raw_f0: Vec<Option<f32>> = vec![None; num_frames];
    let mut raw_aperiodicity = vec![1.0_f32; num_frames];
    let mut raw_voicing = vec![0.0_f32; num_frames];
    let mut raw_formants: Vec<Option<[f32; 3]>> = vec![None; num_frames];
    let mut spectra: Vec<SpectralSummary> = Vec::with_capacity(num_frames);
    let mut voiced_f0s = Vec::new();
    let mut voiced_f3s = Vec::new();

    let spec_half = spec_win_len / 2;
    let lpc_half = lpc_win_len / 2;

    for idx in 0..num_frames {
        let rms = frame_rms[idx];
        let spec_center = (idx * spec_hop_len + spec_hop_len / 2).min(spec_audio.len());
        let spec_start = spec_center.saturating_sub(spec_half);
        let spec_end = (spec_start + spec_win_len).min(spec_audio.len());
        let spec = if rms >= vad_gate && spec_end > spec_start + 8 {
            analyze_frame_spectrum(&spec_audio[spec_start..spec_end], spec_sr)
        } else {
            SpectralSummary {
                centroid_hz: 1500.0,
                spread_q: 2.0,
                hf_lf_ratio: 0.0,
                hf_peak_hz: 3500.0,
                nasal_low_ratio: 0.0,
                zcr_hz: 0.0,
            }
        };
        spectra.push(spec);

        if !rms.is_finite() || rms < vad_gate {
            continue;
        }

        let is_clear_sibilant = spec.hf_lf_ratio > 2.2 && spec.zcr_hz > 2200.0;
        let lpc_center = (idx * lpc_hop_len + lpc_hop_len / 2).min(lpc_audio.len());
        let lpc_start = lpc_center
            .saturating_sub(lpc_half)
            .min(lpc_audio.len().saturating_sub(lpc_win_len));
        let lpc_end = (lpc_start + lpc_win_len).min(lpc_audio.len());

        if !is_clear_sibilant && lpc_end.saturating_sub(lpc_start) >= 128 {
            let lpc_frame = &lpc_audio[lpc_start..lpc_end];
            if let Some((f0, aperiodicity)) = estimate_pitch_yin(lpc_frame, lpc_sr, 55.0, 460.0) {
                let voic = (1.0 - aperiodicity * 1.45).clamp(0.25, 1.0);
                raw_f0[idx] = Some(f0);
                raw_aperiodicity[idx] = aperiodicity;
                raw_voicing[idx] = voic;
                if voic >= 0.40 {
                    voiced_f0s.push(f0);
                }
                let lpc_order = if f0 > 190.0 { 12 } else { 14 };
                let min_f1 = (f0 * 1.15).clamp(210.0, 320.0);
                if let Some(formants) =
                    estimate_formants_qcp(lpc_frame, lpc_sr, Some(f0), lpc_order, min_f1)
                {
                    raw_formants[idx] = Some(formants);
                    if voic >= 0.45 {
                        voiced_f3s.push(formants[2]);
                    }
                }
            } else if spec.hf_lf_ratio < 0.55 && spec.centroid_hz < 1950.0 && spec.zcr_hz < 1750.0 {
                // Strongly gravelly, diplophonic, or vocal-fry voiced frame where YIN periodicity
                // dipped: preserve voicing and extract LPC formants instead of misclassifying the
                // vowel as unvoiced frication noise.
                raw_aperiodicity[idx] = 0.28;
                raw_voicing[idx] = 0.68;
                if let Some(formants) = estimate_formants_qcp(lpc_frame, lpc_sr, None, 14, 210.0) {
                    raw_formants[idx] = Some(formants);
                    voiced_f3s.push(formants[2]);
                }
            }
        }
    }

    // 3-tap median filtering strips isolated octave jumps & single-frame LPC root glitches.
    let smooth_f0_track = median_filter_option_f32(&raw_f0);
    let smooth_formants = median_filter_formants(&raw_formants);

    let source_f0_mean_hz = median(&mut voiced_f0s).unwrap_or(120.0).clamp(55.0, 460.0);
    let source_median_f3 = median(&mut voiced_f3s).unwrap_or(CANONICAL_F3_HZ);
    let vtln_scale = (CANONICAL_F3_HZ / source_median_f3.clamp(1750.0, 3600.0)).clamp(0.72, 1.32);

    // Pass 3: Assemble chronological MuscleFrames.
    let schwa_mri = *mri_area_table(Phoneme::Schwa);
    let mut frames = Vec::with_capacity(num_frames);
    let mut prev_f0 = source_f0_mean_hz;
    let mut prev_raw_voiced_f0: Option<f32> = None;
    let mut prev_larynx = 0.0_f32;
    let mut prev_gravel = 0.0_f32;
    let mut prev_areas = schwa_mri;

    for idx in 0..num_frames {
        let time_s = (idx as f32) * frame_hop_s;
        let rms = frame_rms[idx];
        let spec = spectra[idx];
        let voicing = raw_voicing[idx];

        let f0_hz = if let Some(f0) = smooth_f0_track[idx] {
            prev_f0 * 0.20 + f0 * 0.80
        } else {
            prev_f0 * 0.88 + source_f0_mean_hz * 0.12
        };
        prev_f0 = f0_hz;

        // Estimate frame-to-frame pitch perturbation + aperiodicity -> vocal-fold gravel.
        let inst_gravel = if let Some(cur_f0) = raw_f0[idx] {
            let jitter_cue = if let Some(pf0) = prev_raw_voiced_f0 {
                let rel = (cur_f0 - pf0).abs() / f32::midpoint(cur_f0, pf0).max(40.0);
                if rel < 0.25 {
                    ((rel - 0.012).max(0.0) * 6.5).clamp(0.0, 0.75)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            prev_raw_voiced_f0 = Some(cur_f0);
            let aperiodic_cue = ((raw_aperiodicity[idx] - 0.11).max(0.0) * 1.4).clamp(0.0, 0.65);
            (jitter_cue + aperiodic_cue).clamp(0.0, 1.0)
        } else {
            prev_raw_voiced_f0 = None;
            0.0
        };
        let gravel = (prev_gravel * 0.60 + inst_gravel * 0.40).clamp(0.0, 1.0);
        prev_gravel = gravel;

        let (
            lung_pressure_pa,
            velum_open,
            larynx_height,
            frication_gain,
            frication_hz,
            frication_q,
            frication_place,
            target_areas,
        ) = if !rms.is_finite() || rms < vad_gate {
            let mut relaxed = [2.0_f32; DEFAULT_TRACT_SEGMENTS];
            lerp_log_areas(&prev_areas, &schwa_mri, 0.18, &mut relaxed);
            let lar = prev_larynx * 0.85;
            (0.0, 0.0, lar, 0.0, 3500.0, 2.0, 0.84, relaxed)
        } else {
            let norm = ((rms - vad_gate) / (max_rms - vad_gate).max(1e-5)).clamp(0.0, 1.0);
            let pressure = if voicing >= 0.25 {
                (520.0 + norm.powf(0.58) * 780.0).clamp(0.0, 2200.0)
            } else {
                (420.0 + norm.powf(0.60) * 560.0).clamp(0.0, 1600.0)
            };
            let (fg, fhz, fq, fpl) = classify_frication(spec, voicing, norm);

            let (velum, lar, areas) = if let Some([f1, f2, f3]) = smooth_formants[idx] {
                let norm_f = [f1 * vtln_scale, f2 * vtln_scale, f3 * vtln_scale];
                let inv = invert_formants_to_mri_areas(norm_f);
                let vel = estimate_nasal_velum(norm_f[0], spec.nasal_low_ratio);
                let f3_dev = ((f3 - source_median_f3) / source_median_f3.max(1500.0)) * 2.2;
                let lar_target = f3_dev.clamp(-0.65, 0.65);
                let smooth_lar = (prev_larynx * 0.65 + lar_target * 0.35).clamp(-1.0, 1.0);
                (vel, smooth_lar, inv)
            } else if voicing < 0.25 && fg > 0.05 {
                (0.0, prev_larynx * 0.90, *fricative_mri_template(fhz, fpl))
            } else {
                let mut held = [2.0_f32; DEFAULT_TRACT_SEGMENTS];
                lerp_log_areas(&prev_areas, &schwa_mri, 0.12, &mut held);
                (0.0, prev_larynx * 0.90, held)
            };

            (pressure, velum, lar, fg, fhz, fq, fpl, areas)
        };

        prev_larynx = larynx_height;
        prev_areas = target_areas;

        frames.push(MuscleFrame {
            time_s,
            f0_hz,
            voicing,
            lung_pressure_pa,
            velum_open,
            larynx_height,
            frication_gain,
            frication_hz,
            frication_q,
            frication_place,
            gravel,
            target_areas,
        });
    }

    // Zero-phase 3-tap log-area temporal smoothing across matching voicing spans.
    smooth_areas_log(
        &mut frames,
        |f| f.voicing,
        |f| &f.target_areas,
        |f| &mut f.target_areas,
    );

    MuscleScore {
        sample_rate: sr,
        frame_hop_s,
        source_f0_mean_hz,
        frames,
    }
}

/// Physically re-performs a captured (and optionally directed) [`MuscleScore`] through
/// `target_profile`'s vocal tract, glottis, gas medium, wall acoustics, spatial radiator, and
/// timbre equalizer.
///
/// Preserves the exact relative expressive pitch contour by scaling captured `F0` by
/// `target_profile.habits.base_f0_hz / score.source_f0_mean_hz`, warps the 44-segment area
/// trajectory to `target_profile`'s anatomy (`tract_length_cm`, `pharynx_ratio`, `larynx_height`,
/// `epilarynx_twang`, `tract_eigenmodes`), injects unvoiced/mixed frication dipoles, and returns
/// studio-normalized mono audio (`~0.16–0.20` active RMS, peak `< 0.95`, zero NaN/Inf).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn reperform_muscle_score(
    score: &MuscleScore,
    target_profile: &SpeakerProfile,
    config: SynthConfig,
) -> Vec<f32> {
    if score.frames.is_empty() {
        return Vec::new();
    }

    let out_sr = config.sample_rate.clamp(8_000, 192_000);
    let out_sr_f = out_sr as f32;
    let dt = 1.0 / out_sr_f;
    let raw_dur_s = score.duration_s();
    if !raw_dur_s.is_finite() || raw_dur_s > 3600.0 {
        return Vec::new();
    }
    let total_dur_s = raw_dur_s.max(DEFAULT_FRAME_HOP_S);
    let max_samples = (out_sr as usize).saturating_mul(3600);
    let total_samples = ((total_dur_s * out_sr_f).ceil().max(1.0) as usize).min(max_samples);

    // Scale waveguide segments with both tract length and gas sound speed.
    let gas_c = target_profile
        .anatomy
        .gas_sound_speed_cm_s
        .clamp(8_000.0, 150_000.0);
    let gas_len_scale = 35_000.0 / gas_c;
    let exact_segments = ((target_profile.anatomy.tract_length_cm * gas_len_scale / 17.5)
        * (DEFAULT_TRACT_SEGMENTS as f32))
        .clamp(16.0, 120.0);
    let tract_segments = exact_segments.floor() as usize;
    let tract_frac = exact_segments - (tract_segments as f32);
    let nasal_segments = ((target_profile.anatomy.nasal_length_cm * gas_len_scale / 12.2)
        * (DEFAULT_NASAL_SEGMENTS as f32))
        .round()
        .clamp(12.0, 72.0) as usize;

    let mut rng = Rng::new(config.seed);
    let mut glottis = GlottisSource::new(config.glottis);
    let mut tract = VocalTract::new(tract_segments, nasal_segments);
    tract.set_fractional_delay(tract_frac);
    tract.set_gas_sound_speed(gas_c);
    tract.set_wall_material(target_profile.anatomy.wall_material);
    tract.set_acoustic_env(
        target_profile.anatomy.piriform_length_cm,
        target_profile.anatomy.chest_resonance,
        target_profile.anatomy.room_mix,
    );
    let mut spatial_radiator = SpatialRadiator::new();
    let mut timbre_eq = TimbreEq::from_gains_db(target_profile.anatomy.timbre_eq_db, out_sr_f);

    let first = &score.frames[0];
    let mut target_areas_seg = vec![2.0_f32; tract_segments];
    resample_areas_with_anatomy(
        &first.target_areas,
        &target_profile.anatomy,
        first.larynx_height,
        &mut target_areas_seg,
    );
    tract.areas_mut().copy_from_slice(&target_areas_seg);
    let mut area_springs = AreaSpringBank::new(tract_segments);
    area_springs.reset(&target_areas_seg);

    let source_f0_ref = if score.source_f0_mean_hz.is_finite() {
        score.source_f0_mean_hz.clamp(45.0, 500.0)
    } else {
        120.0
    };
    let target_f0_ref = target_profile.habits.base_f0_hz.clamp(45.0, 500.0);
    let pitch_ratio = (target_f0_ref / source_f0_ref).clamp(0.25, 4.0);

    let effort_scale = 0.78 + 0.44 * target_profile.habits.vocal_effort.clamp(0.0, 1.0);
    let f0_alpha = 1.0 - (-dt / 0.018).exp();
    let env_alpha = 1.0 - (-dt / 0.006).exp();
    let velum_alpha = 1.0 - (-dt / 0.015).exp();

    let mut smooth_f0 = (first.f0_hz * pitch_ratio).clamp(40.0, 650.0);
    let mut smooth_pressure = (first.lung_pressure_pa * effort_scale).clamp(0.0, 2200.0);
    let mut smooth_voicing = first.voicing.clamp(0.0, 1.0);
    let mut smooth_velum = first.velum_open.clamp(0.0, 0.5);
    let mut last_supraglottal_bwd = 0.0_f32;
    let mut blended_mri = first.target_areas;

    let spatial_cfg = SpatialConfig {
        oral_micro_transients: false,
        ..SpatialConfig::default()
    };

    let mut output = Vec::with_capacity(total_samples);
    let mut cursor = 0_usize;
    let last_frame_idx = score.frames.len() - 1;

    for sample_idx in 0..total_samples {
        let t_s = (sample_idx as f32) * dt;
        while cursor < last_frame_idx && t_s >= score.frames[cursor + 1].time_s {
            cursor += 1;
        }
        let next_idx = (cursor + 1).min(last_frame_idx);
        let f_a = &score.frames[cursor];
        let f_b = &score.frames[next_idx];
        let span = f_b.time_s - f_a.time_s;
        let frac = if span > 1e-6 {
            ((t_s - f_a.time_s) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Semitone-linear F0 interpolation preserves smooth expressive intonation glides.
        let interp_src_f0 =
            (f_a.f0_hz.max(40.0).ln() * (1.0 - frac) + f_b.f0_hz.max(40.0).ln() * frac).exp();
        let raw_f0 = (interp_src_f0 * pitch_ratio).clamp(40.0, 650.0);
        let raw_pressure = (f_a.lung_pressure_pa
            + (f_b.lung_pressure_pa - f_a.lung_pressure_pa) * frac)
            * effort_scale;
        let raw_voicing = (f_a.voicing + (f_b.voicing - f_a.voicing) * frac).clamp(0.0, 1.0);
        let raw_velum = (f_a.velum_open + (f_b.velum_open - f_a.velum_open) * frac).clamp(0.0, 0.5);
        let interp_larynx =
            (f_a.larynx_height + (f_b.larynx_height - f_a.larynx_height) * frac).clamp(-1.0, 1.0);
        let interp_gravel = (f_a.gravel + (f_b.gravel - f_a.gravel) * frac).clamp(0.0, 1.0);

        smooth_f0 += (raw_f0 - smooth_f0) * f0_alpha;
        smooth_pressure += (raw_pressure - smooth_pressure) * env_alpha;
        smooth_voicing += (raw_voicing - smooth_voicing) * env_alpha;
        smooth_velum += (raw_velum - smooth_velum) * velum_alpha;

        lerp_log_areas(&f_a.target_areas, &f_b.target_areas, frac, &mut blended_mri);
        resample_areas_with_anatomy(
            &blended_mri,
            &target_profile.anatomy,
            interp_larynx,
            &mut target_areas_seg,
        );
        let stiffness = if raw_voicing < 0.35 {
            target_profile.habits.articulator_stiffness_hz * 1.45
        } else {
            target_profile.habits.articulator_stiffness_hz
        };
        area_springs.step_toward_gestural(&target_areas_seg, stiffness, dt, tract.areas_mut());

        let mut sample_habits = target_profile.habits;
        sample_habits.gravel =
            (target_profile.habits.gravel + interp_gravel * 0.40).clamp(0.0, 0.85);
        let phrase_end_factor = ((t_s / total_dur_s.max(1e-4)) - 0.80).clamp(0.0, 0.20) * 5.0;

        let glottal = glottis.step(
            GlottalControl {
                target_f0_hz: smooth_f0,
                lung_pressure_pa: smooth_pressure.clamp(0.0, 2200.0),
                voicing: smooth_voicing,
                phrase_end_factor,
                supraglottal_pressure_pa: (last_supraglottal_bwd * 380.0).clamp(-450.0, 450.0),
            },
            &target_profile.anatomy,
            &sample_habits,
            &mut rng,
            dt,
        );

        let fric_gain = f_a.frication_gain + (f_b.frication_gain - f_a.frication_gain) * frac;
        let fric_hz = f_a.frication_hz + (f_b.frication_hz - f_a.frication_hz) * frac;
        let fric_q = f_a.frication_q + (f_b.frication_q - f_a.frication_q) * frac;
        let fric_place = f_a.frication_place + (f_b.frication_place - f_a.frication_place) * frac;

        let noise = (fric_gain > 0.02).then_some(TractNoiseInjection {
            center_hz: fric_hz.clamp(800.0, 9000.0),
            q: fric_q.clamp(1.0, 6.0),
            gain: (fric_gain * 0.65).clamp(0.0, 1.25),
            segment_norm: fric_place.clamp(0.40, 0.98),
            in_tract_mix: if fric_hz > 4500.0 { 0.40 } else { 0.65 },
        });

        tract.set_glottal_area_cm2((glottal.volume_velocity_cm3_s / 1800.0).clamp(0.0, 0.45));
        let rad = tract.step_audio_coupled(
            glottal.excitation,
            glottal.volume_velocity_cm3_s,
            smooth_velum,
            target_profile.anatomy.wall_damping,
            noise,
            out_sr_f,
            &mut rng,
        );
        last_supraglottal_bwd = rad.supraglottal_bwd;

        let spatial_sample = spatial_radiator.process(rad, spatial_cfg, out_sr_f);
        output.push(timbre_eq.process_sample(spatial_sample));
    }

    normalize_studio_loudness(&mut output);
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::{PhonemeEvent, Utterance};
    use crate::synth::Synthesizer;

    #[test]
    fn capture_muscle_score_recovers_f0_voicing_unvoiced_frication_and_pressure() {
        let config = SynthConfig::default();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::S, 0.6, 0.14),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.8, 0.22),
                PhonemeEvent::with_duration(Phoneme::Ee, 0.8, 0.22),
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.12),
                PhonemeEvent::with_duration(Phoneme::Sh, 0.6, 0.14),
                PhonemeEvent::with_duration(Phoneme::Oo, 0.8, 0.22),
            ],
            is_question: false,
        };
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);
        let score = capture_muscle_score(&audio, config.sample_rate);

        assert!(score.frames.len() > 1);
        assert_eq!(score.sample_rate, config.sample_rate);
        assert!(
            (score.source_f0_mean_hz - 118.0).abs() < 35.0,
            "expected source_f0_mean_hz near neutral male (~118 Hz), got {}",
            score.source_f0_mean_hz
        );

        let voiced_count = score
            .frames
            .iter()
            .filter(|f| f.voicing > 0.45 && f.lung_pressure_pa > 400.0)
            .count();
        let unvoiced_fric_count = score
            .frames
            .iter()
            .filter(|f| f.voicing < 0.25 && f.frication_gain > 0.05)
            .count();
        let max_pa = score
            .frames
            .iter()
            .map(|f| f.lung_pressure_pa)
            .fold(0.0_f32, f32::max);

        assert!(
            voiced_count >= 15,
            "expected voiced frames, got {voiced_count}"
        );
        assert!(
            unvoiced_fric_count >= 4,
            "expected unvoiced fricative frames, got {unvoiced_fric_count}"
        );
        assert!(
            (500.0..=2200.0).contains(&max_pa),
            "expected realistic peak lung pressure (500..2200 Pa), got {max_pa}"
        );
        for frame in &score.frames {
            assert!(frame.target_areas.iter().all(|&a| a.is_finite() && a > 0.0));
        }
    }

    #[test]
    fn direct_region_shifts_pitch_larynx_gravel_pressure_and_timing() {
        let config = SynthConfig::default();
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&Utterance::demo_phrase());
        let orig = capture_muscle_score(&audio, config.sample_rate);
        let mut edited = orig.clone();

        let orig_dur = orig.duration_s();
        let region_start = 0.15_f32;
        let region_end = 0.45_f32;
        edited.direct_region(region_start, region_end, 5.0, -0.45, 0.35, 1.25, 0.50);

        // Rate scale 0.50 doubles the 0.30 s region -> total duration grows by +0.30 s.
        let expected_dur = orig_dur + (region_end - region_start);
        assert!(
            (edited.duration_s() - expected_dur).abs() < 0.025,
            "expected stretched duration ~{expected_dur:.3} s, got {:.3} s",
            edited.duration_s()
        );

        let expected_pitch_mul = 2.0_f32.powf(5.0 / 12.0);
        let mut checked_inside = 0_usize;
        for (before, after) in orig.frames.iter().zip(edited.frames.iter()) {
            if before.time_s >= region_start && before.time_s <= region_end {
                checked_inside += 1;
                assert!(
                    (after.f0_hz - (before.f0_hz * expected_pitch_mul).clamp(40.0, 800.0)).abs()
                        < 0.5,
                    "pitch shift mismatch: before={} after={}",
                    before.f0_hz,
                    after.f0_hz
                );
                assert!(
                    after.larynx_height <= before.larynx_height - 0.1
                        || (after.larynx_height + 1.0).abs() < 1e-4
                );
                assert!(after.gravel >= before.gravel + 0.1 || (after.gravel - 1.0).abs() < 1e-4);
                if before.lung_pressure_pa > 50.0 {
                    assert!(after.lung_pressure_pa > before.lung_pressure_pa * 1.15);
                }
            } else if before.time_s < region_start {
                assert!((after.time_s - before.time_s).abs() < 1e-5);
                assert!((after.f0_hz - before.f0_hz).abs() < 1e-5);
            }
        }
        assert!(
            checked_inside >= 10,
            "expected frames inside directed region"
        );
    }

    #[test]
    fn score_text_serialization_roundtrips_accurately() {
        let config = SynthConfig::default();
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&Utterance::demo_phrase());
        let score = capture_muscle_score(&audio, config.sample_rate);

        let text = score.to_score_text();
        let parsed = MuscleScore::from_score_text(&text)
            .expect("expected valid .mscore text to parse cleanly");

        assert_eq!(parsed.sample_rate, score.sample_rate);
        assert!((parsed.frame_hop_s - score.frame_hop_s).abs() < 1e-5);
        assert!((parsed.source_f0_mean_hz - score.source_f0_mean_hz).abs() < 1e-2);
        assert_eq!(parsed.frames.len(), score.frames.len());

        for (orig, rt) in score.frames.iter().zip(parsed.frames.iter()) {
            assert!((orig.time_s - rt.time_s).abs() < 1e-4);
            assert!((orig.f0_hz - rt.f0_hz).abs() < 0.05);
            assert!((orig.voicing - rt.voicing).abs() < 1e-3);
            assert!((orig.lung_pressure_pa - rt.lung_pressure_pa).abs() < 0.05);
            assert!((orig.velum_open - rt.velum_open).abs() < 1e-3);
            assert!((orig.larynx_height - rt.larynx_height).abs() < 1e-3);
            assert!((orig.frication_gain - rt.frication_gain).abs() < 1e-3);
            assert!((orig.frication_hz - rt.frication_hz).abs() < 0.05);
            assert!((orig.frication_q - rt.frication_q).abs() < 1e-2);
            assert!((orig.frication_place - rt.frication_place).abs() < 1e-3);
            assert!((orig.gravel - rt.gravel).abs() < 1e-3);
            for (a, b) in orig.target_areas.iter().zip(rt.target_areas.iter()) {
                assert!((a - b).abs() < 1e-3);
            }
        }

        // Malformed row returns an explicit error instead of panicking.
        assert!(MuscleScore::from_score_text("not_a_valid_row").is_err());
        assert!(MuscleScore::from_score_text("0.0 120.0 | 1.0,2.0").is_err());
    }

    #[test]
    fn reperform_muscle_score_renders_distinct_profiles_cleanly() {
        let config = SynthConfig::default();
        let source = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&Utterance::demo_phrase());
        let score = capture_muscle_score(&source, config.sample_rate);
        let expected_samples = (score.duration_s() * (config.sample_rate as f32)).ceil() as usize;

        for profile in [
            SpeakerProfile::neutral_female(),
            SpeakerProfile::gravelly_veteran(),
            SpeakerProfile::giant_titan(),
        ] {
            let rendered = reperform_muscle_score(&score, &profile, config);
            assert!(
                rendered.len().abs_diff(expected_samples) <= 2,
                "duration mismatch for {}: got {} samples, expected {expected_samples}",
                profile.name,
                rendered.len()
            );
            assert!(
                rendered.iter().all(|s| s.is_finite() && s.abs() < 0.95),
                "non-finite or clipping sample for {}",
                profile.name
            );
            let rms = compute_rms(&rendered);
            assert!(
                rms > 0.03,
                "expected audible re-performance for {}, got RMS {rms}",
                profile.name
            );
        }
    }

    #[test]
    fn muscle_score_rejects_unbounded_time_and_sanitizes_nan_audio() {
        let areas = vec!["2.0"; DEFAULT_TRACT_SEGMENTS].join(",");
        let huge_time = format!(
            "sample_rate=44100\nframe_hop_s=0.01\n1e15 120 1 800 0 0 0 3500 2 0.84 0 | {areas}\n"
        );
        assert!(MuscleScore::from_score_text(&huge_time).is_err());

        let huge_hop = format!(
            "sample_rate=44100\nframe_hop_s=1e15\n0.0 120 1 800 0 0 0 3500 2 0.84 0 | {areas}\n"
        );
        assert!(MuscleScore::from_score_text(&huge_hop).is_err());

        let mut audio = vec![0.0_f32; 4_410];
        audio[100] = f32::NAN;
        let score = capture_muscle_score(&audio, 44_100);
        let text = score.to_score_text();
        assert!(!text.contains("NaN"));
        assert!(MuscleScore::from_score_text(&text).is_ok());
    }
}
