//! Real-waveform GCI-synchronous `TD-PSOLA` + phase-aligned `WSOLA` synthesis engine backed
//! by a binary companion `.gwav` waveform pool synchronized 1:1 with [`DiphoneBank::frame_pool`].
//!
//! Eliminates the minimum-phase spectral-vocoder sheen on speaker-owned `.gbank` voices by
//! rendering recorded human speech directly from lossless 16-bit PCM waveforms:
//! - Companion binary `.gwav` waveform pool ([`WaveformPool`]) aligned frame-for-frame with
//!   `DiphoneBank::frame_pool` (`160` samples/frame at `32_000 Hz`, `80` at `16_000 Hz`).
//! - Zero-phase low-pass consistent-polarity Glottal Closure Instant (`GCI`) pitch-mark
//!   extractor ([`extract_gci_marks`]).
//! - Hybrid voiced `TD-PSOLA` + unvoiced `WSOLA` run renderer ([`render_run_psola`]) with a
//!   transparent fast path preserving copy-synthesis waveforms to `< 0.5 dB` LSD.
//! - Phase-locked `WSOLA` splice joiner ([`wsola_append`]) with bounded edge-RMS matching and
//!   raised-cosine crossfading.
//! - Full utterance synthesizer ([`synthesize_diphone_psola`]) with zero-meaned `QTA` pitch
//!   anchoring, gentle contiguous-run timing elasticity, open-tract inhalation breaths, 48-tap
//!   Blackman–Harris windowed-sinc resampling, `30 Hz` DC blocking, and soft peak limiting.

use std::f64::consts::{PI, SQRT_2, TAU};

use crate::acoustic_frame::{ANALYSIS_SR_HZ, AcousticFrame, FRAME_HOP_S, FULLBAND_ANALYSIS_SR_HZ};
use crate::diphone::{DiphoneBank, DiphoneSymbol, SelectedDiphone, TargetSegment};
use crate::profile::SpeakerProfile;
use crate::qta::QtaContour;
use crate::rng::{PinkNoise, Rng};

/// Binary magic header bytes identifying a `.xwav` XOVOX companion waveform pool file.
pub const XWAV_MAGIC: &[u8; 8] = b"XOVXWAVE";

/// Legacy binary magic header bytes accepted when reading `.pwav` files.
pub const LEGACY_PWAV_MAGIC: &[u8; 8] = b"PHONWAVE";

/// Legacy binary magic header bytes accepted when reading pre-rename `.gwav` files.
pub const LEGACY_GWAV_MAGIC: &[u8; 8] = b"GLOTWAVE";

/// Compatibility alias for [`XWAV_MAGIC`].
pub const PWAV_MAGIC: &[u8; 8] = XWAV_MAGIC;

/// Compatibility alias for [`XWAV_MAGIC`].
pub const GWAV_MAGIC: &[u8; 8] = XWAV_MAGIC;

/// Current binary format version for `.xwav` / `.pwav` / `.gwav` companion waveform pool files.
pub const XWAV_VERSION: u16 = 1;

/// Compatibility alias for [`XWAV_VERSION`].
pub const PWAV_VERSION: u16 = XWAV_VERSION;

/// Compatibility alias for [`XWAV_VERSION`].
pub const GWAV_VERSION: u16 = XWAV_VERSION;

/// Exact byte length of a `.gwav` v1 binary header (`8 + 2 + 4 + 4 + 8 = 26` bytes).
const GWAV_HEADER_BYTES: usize = 26;

/// Normalization scale between signed 16-bit PCM and `[-1.0, 1.0]` floating-point samples.
const PCM_I16_SCALE: f64 = 32_768.0;

/// Minimum fundamental frequency in Hz accepted for voiced speech and `GCI` tracking.
const MIN_VOICED_F0_HZ: f32 = 45.0;

/// Maximum fundamental frequency in Hz accepted for voiced speech and `GCI` tracking.
const MAX_VOICED_F0_HZ: f32 = 600.0;

/// Minimum frame `log_energy` threshold for active voiced `GCI` extraction.
const MIN_VOICED_LOG_ENERGY: f32 = -11.5;

/// Companion raw PCM waveform pool synchronized 1:1 with [`DiphoneBank::frame_pool`].
///
/// Invariant for matching banks: `pcm.len() == bank.frame_pool.len() * hop_samples` where
/// `hop_samples == (sample_rate / 200) as usize` (`160` at `32_000 Hz`, `80` at `16_000 Hz`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveformPool {
    /// Waveform sample rate in Hz (typically `16_000` or `32_000`, matching the `.gbank`).
    pub sample_rate: u32,
    /// Exact number of PCM samples per `5 ms` acoustic frame (`(sample_rate / 200) as usize`).
    pub hop_samples: usize,
    /// Contiguous signed 16-bit PCM audio aligned 1:1 with [`DiphoneBank::frame_pool`].
    pub pcm: Vec<i16>,
}

impl WaveformPool {
    /// Creates a new [`WaveformPool`] at `sample_rate` Hz with `hop_samples = sample_rate / 200`.
    #[must_use]
    pub const fn new(sample_rate: u32, pcm: Vec<i16>) -> Self {
        let raw_hop = (sample_rate / 200) as usize;
        let hop_samples = if raw_hop > 0 { raw_hop } else { 1 };
        Self {
            sample_rate,
            hop_samples,
            pcm,
        }
    }

    /// Serializes this [`WaveformPool`] into the compact binary `.gwav` v1 format.
    #[must_use]
    pub fn save_to_bytes(&self) -> Vec<u8> {
        let payload_bytes = self.pcm.len().saturating_mul(2);
        let mut out = Vec::with_capacity(GWAV_HEADER_BYTES.saturating_add(payload_bytes));
        out.extend_from_slice(PWAV_MAGIC);
        out.extend_from_slice(&PWAV_VERSION.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        let hop_u32 = u32::try_from(self.hop_samples).unwrap_or(u32::MAX);
        out.extend_from_slice(&hop_u32.to_le_bytes());
        let count_u64 = self.pcm.len() as u64;
        out.extend_from_slice(&count_u64.to_le_bytes());
        for &sample in &self.pcm {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    /// Deserializes a [`WaveformPool`] from binary `.gwav` v1 bytes.
    ///
    /// # Errors
    /// Returns a descriptive error string when the header is truncated, the magic or version
    /// is unsupported, the sample rate or hop size is invalid, or the PCM payload is truncated.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < GWAV_HEADER_BYTES {
            return Err(format!(
                "corrupt .gwav: file too small ({} bytes, need at least {GWAV_HEADER_BYTES})",
                bytes.len()
            ));
        }
        if &bytes[..8] != XWAV_MAGIC
            && &bytes[..8] != LEGACY_PWAV_MAGIC
            && &bytes[..8] != LEGACY_GWAV_MAGIC
        {
            return Err(String::from(
                "invalid .xwav/.pwav/.gwav magic header (expected XOVXWAVE, PHONWAVE, or GLOTWAVE)",
            ));
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != GWAV_VERSION {
            return Err(format!(
                "unsupported .gwav version {version} (expected {GWAV_VERSION})"
            ));
        }
        let sample_rate = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
        let hop_u32 = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        if sample_rate < 200 {
            return Err(format!(
                "invalid .gwav sample rate {sample_rate} Hz (must be >= 200 Hz)"
            ));
        }
        let expected_hop = (sample_rate / 200) as usize;
        let hop_samples = hop_u32 as usize;
        if hop_samples == 0 || hop_samples != expected_hop {
            return Err(format!(
                "invalid .gwav hop_samples {hop_samples} for {sample_rate} Hz (expected {expected_hop})"
            ));
        }
        let sample_count_u64 = u64::from_le_bytes([
            bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25],
        ]);
        let sample_count = usize::try_from(sample_count_u64).map_err(|_| {
            format!("corrupt .gwav: sample count {sample_count_u64} exceeds platform usize")
        })?;
        let payload_bytes = sample_count.checked_mul(2).ok_or_else(|| {
            format!("corrupt .gwav: byte length overflow for {sample_count} samples")
        })?;
        let remaining = bytes.len() - GWAV_HEADER_BYTES;
        if payload_bytes != remaining {
            return Err(format!(
                "corrupt .gwav: declared {sample_count} samples ({payload_bytes} bytes) does not match remaining {remaining} bytes"
            ));
        }

        let raw = &bytes[GWAV_HEADER_BYTES..(GWAV_HEADER_BYTES + payload_bytes)];
        let mut pcm = Vec::with_capacity(sample_count);
        for &pair in raw.as_chunks::<2>().0 {
            pcm.push(i16::from_le_bytes(pair));
        }
        Ok(Self {
            sample_rate,
            hop_samples,
            pcm,
        })
    }

    /// Writes this [`WaveformPool`] to a `.gwav` file on disk.
    ///
    /// # Errors
    /// Returns a formatted I/O error message if writing the file fails.
    pub fn save_to_file(&self, path: &str) -> Result<(), String> {
        let bytes = self.save_to_bytes();
        std::fs::write(path, bytes)
            .map_err(|err| format!("failed to write .gwav file '{path}': {err}"))
    }

    /// Loads a [`WaveformPool`] from a `.gwav` file on disk.
    ///
    /// # Errors
    /// Returns a formatted error message if reading or decoding the `.gwav` file fails.
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|err| format!("failed to read .gwav file '{path}': {err}"))?;
        Self::load_from_bytes(&bytes)
    }

    /// Returns `true` when this pool matches `bank`'s sample rate, `5 ms` hop invariant, and
    /// exact frame-pool length (`pcm.len() == bank.frame_pool.len() * hop_samples`).
    #[must_use]
    pub fn matches_bank(&self, bank: &DiphoneBank) -> bool {
        if self.sample_rate < 200 || self.sample_rate != bank.meta.sample_rate {
            return false;
        }
        let expected_hop = (self.sample_rate / 200) as usize;
        if self.hop_samples != expected_hop || self.hop_samples == 0 {
            return false;
        }
        bank.frame_pool
            .len()
            .checked_mul(self.hop_samples)
            .is_some_and(|expected_len| self.pcm.len() == expected_len)
    }

    /// Returns the borrowed PCM slice corresponding to `frame_start..frame_start + frame_len`
    /// inside [`Self::pcm`], clamped safely to bounds so out-of-range slices never panic.
    #[must_use]
    pub fn slice_for_frames(&self, frame_start: usize, frame_len: usize) -> &[i16] {
        let start = frame_start.saturating_mul(self.hop_samples);
        let end = frame_start
            .saturating_add(frame_len)
            .saturating_mul(self.hop_samples)
            .min(self.pcm.len());
        if start >= end || start >= self.pcm.len() {
            &[]
        } else {
            &self.pcm[start..end]
        }
    }
}

fn strip_bank_ext(bank_path: &str) -> Option<&str> {
    let bytes = bank_path.as_bytes();
    if bytes.len() >= 6
        && (bytes[bytes.len() - 6..].eq_ignore_ascii_case(b".xbank")
            || bytes[bytes.len() - 6..].eq_ignore_ascii_case(b".pbank")
            || bytes[bytes.len() - 6..].eq_ignore_ascii_case(b".gbank"))
    {
        Some(&bank_path[..bank_path.len() - 6])
    } else {
        None
    }
}

/// Derives the companion `.xwav` path for a `.xbank` (or `.pbank`/`.gbank`) file path by replacing
/// a trailing bank extension (case-insensitively) with `.xwav`, or appending `.xwav`.
#[must_use]
pub fn companion_xwav_path(bank_path: &str) -> String {
    if let Some(stem) = strip_bank_ext(bank_path) {
        format!("{stem}.xwav")
    } else {
        format!("{bank_path}.xwav")
    }
}

/// Derives the legacy companion `.pwav` path for a bank file path.
#[must_use]
pub fn companion_pwav_path(bank_path: &str) -> String {
    if let Some(stem) = strip_bank_ext(bank_path) {
        format!("{stem}.pwav")
    } else {
        format!("{bank_path}.pwav")
    }
}

/// Derives the legacy companion `.gwav` path for a bank file path.
#[must_use]
pub fn companion_gwav_path(bank_path: &str) -> String {
    if let Some(stem) = strip_bank_ext(bank_path) {
        format!("{stem}.gwav")
    } else {
        format!("{bank_path}.gwav")
    }
}

/// Resolves an existing companion waveform pool path on disk, preferring `.xwav` and
/// transparently falling back to legacy `.pwav` or `.gwav` when present.
#[must_use]
pub fn resolve_companion_waveform_path(bank_path: &str) -> String {
    let xwav = companion_xwav_path(bank_path);
    if std::path::Path::new(&xwav).is_file() {
        return xwav;
    }
    let pwav = companion_pwav_path(bank_path);
    if std::path::Path::new(&pwav).is_file() {
        return pwav;
    }
    let gwav = companion_gwav_path(bank_path);
    if std::path::Path::new(&gwav).is_file() {
        return gwav;
    }
    xwav
}

/// Anti-aliased 4-term Blackman–Harris windowed-sinc resampler converting floating-point audio
/// from `src_sr` Hz to signed 16-bit PCM at `dst_sr` Hz (`f64` internal precision).
#[must_use]
pub fn resample_pcm_to_i16(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<i16> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    let input_f64: Vec<f64> = samples
        .iter()
        .map(|&s| if s.is_finite() { f64::from(s) } else { 0.0 })
        .collect();
    let resampled = resample_windowed_sinc_f64(&input_f64, src_sr, dst_sr);
    resampled
        .into_iter()
        .map(|s| {
            let scaled = if s.is_finite() {
                (s * PCM_I16_SCALE).round()
            } else {
                0.0
            };
            scaled.clamp(-32_768.0, 32_767.0) as i16
        })
        .collect()
}

/// Extracts strictly sorted Glottal Closure Instant (`GCI`) pitch-mark sample indices across all
/// contiguous voiced islands of `pcm`.
///
/// Uses a zero-phase 2nd-order Butterworth low-pass filter (`~900 Hz`) to determine a single
/// consistent dominant polarity across the run, anchors on the strongest voiced closure peak in
/// each voiced island, and marches both forward and backward within `[0.72 * T0, 1.28 * T0]`
/// maximizing waveform correlation, consistent-polarity peak, and negative-derivative closure
/// energy.
#[must_use]
pub fn extract_gci_marks(
    pcm: &[f64],
    frames: &[AcousticFrame],
    sr: u32,
    hop_samples: usize,
) -> Vec<usize> {
    if pcm.is_empty() || frames.is_empty() || sr < 200 || hop_samples == 0 {
        return Vec::new();
    }

    let voiced_islands = collect_voiced_islands(frames, pcm.len(), hop_samples);
    if voiced_islands.is_empty() {
        return Vec::new();
    }

    let mean_dc = mean_over_islands(pcm, &voiced_islands);
    let pcm_dc: Vec<f64> = pcm
        .iter()
        .map(|&s| if s.is_finite() { s - mean_dc } else { 0.0 })
        .collect();

    let cutoff_hz = 900.0_f64.min(0.42 * f64::from(sr));
    let lp = zero_phase_lowpass_butterworth(&pcm_dc, sr, cutoff_hz);
    let polarity = detect_dominant_polarity(&lp, &voiced_islands);
    let salience = compute_gci_salience(&pcm_dc, &lp, polarity, sr);

    let signals = GciSignals {
        pcm_dc: &pcm_dc,
        lp: &lp,
        salience: &salience,
        frames,
        sr,
        hop_samples,
    };

    let mut marks = Vec::new();
    for &(start_s, end_s) in &voiced_islands {
        extract_island_gci_marks(&signals, start_s, end_s, &mut marks);
    }

    marks.sort_unstable();
    let min_gap = ((f64::from(sr) / f64::from(MAX_VOICED_F0_HZ)).floor() as usize).max(4);
    let mut cleaned: Vec<usize> = Vec::with_capacity(marks.len());
    for mark in marks {
        if let Some(&prev) = cleaned.last()
            && mark < prev.saturating_add(min_gap)
        {
            if salience[mark] > salience[prev]
                && let Some(last) = cleaned.last_mut()
            {
                *last = mark;
            }
            continue;
        }
        cleaned.push(mark);
    }
    cleaned
}

/// Renders a contiguous recorded speech run via GCI-synchronous `TD-PSOLA` on voiced spans and
/// phase-aligned `WSOLA` (or bit-exact copy) on unvoiced spans, crossfaded smoothly (`8 ms`)
/// across voiced/unvoiced boundaries.
///
/// Uses a fast transparent path when `target_len_samples` is within `±3%` of `run_pcm.len()`
/// and mean voiced `F0` shift is within `±4%`, preserving real human waveforms nearly verbatim
/// (`< 0.5 dB` copy-synthesis LSD).
#[must_use]
pub fn render_run_psola(
    run_pcm: &[i16],
    run_frames: &[AcousticFrame],
    target_f0_hz: &[f32],
    target_len_samples: usize,
    sr: u32,
    hop_samples: usize,
) -> Vec<f64> {
    if target_len_samples == 0 {
        return Vec::new();
    }
    if run_pcm.is_empty() || sr < 200 || hop_samples == 0 {
        return vec![0.0_f64; target_len_samples];
    }

    let run_f64: Vec<f64> = run_pcm
        .iter()
        .map(|&s| f64::from(s) * (1.0 / PCM_I16_SCALE))
        .collect();
    let src_len = run_f64.len();
    let len_ratio = (target_len_samples as f64) / (src_len as f64);

    if run_frames.is_empty() {
        return render_unvoiced_wsola(&run_f64, target_len_samples, sr);
    }

    let mean_f0_dev = mean_voiced_f0_relative_shift(run_frames, target_f0_hz);
    if (0.97..=1.03).contains(&len_ratio) && mean_f0_dev <= 0.04 {
        if target_len_samples == src_len {
            return run_f64;
        }
        return render_unvoiced_wsola(&run_f64, target_len_samples, sr);
    }

    let all_marks = extract_gci_marks(&run_f64, run_frames, sr, hop_samples);
    let spans = build_vuv_spans(run_frames, &all_marks, src_len, hop_samples);
    if spans.is_empty() {
        return render_unvoiced_wsola(&run_f64, target_len_samples, sr);
    }

    let xfade_half = ((f64::from(sr) * 0.004).round() as usize).max(1);
    let mut out = vec![0.0_f64; target_len_samples];
    let mut out_w = vec![0.0_f64; target_len_samples];

    for (span_idx, &span) in spans.iter().enumerate() {
        let is_first = span_idx == 0;
        let is_last = span_idx + 1 == spans.len();
        let Some(bounds) = compute_span_blend_bounds(
            span,
            src_len,
            target_len_samples,
            xfade_half,
            is_first,
            is_last,
        ) else {
            continue;
        };

        let seg = if span.is_voiced {
            let psola_ctx = VoicedSpanParams {
                ext_src_start: bounds.ext_src_start,
                ext_src_end: bounds.ext_src_end,
                ext_tgt_start: bounds.ext_tgt_start,
                ext_tgt_len: bounds.ext_tgt_len,
                total_tgt_len: target_len_samples,
                sr,
                hop_samples,
            };
            render_voiced_span_psola(&run_f64, run_frames, &all_marks, target_f0_hz, psola_ctx)
        } else {
            render_unvoiced_wsola(
                &run_f64[bounds.ext_src_start..bounds.ext_src_end],
                bounds.ext_tgt_len,
                sr,
            )
        };

        accumulate_crossfaded_span(&seg, bounds, &mut out, &mut out_w);
    }

    for (sample, &weight) in out.iter_mut().zip(out_w.iter()) {
        if weight > 1e-6 {
            *sample /= weight;
        }
    }
    out
}

/// Appends `src` onto `dst` using phase-aligned `WSOLA` overlap-add with raised-cosine
/// crossfading over `xfade_samples` and optional bounded edge-RMS equalization.
///
/// Searches signed lag offsets in `-search_samples..=search_samples` to maximize the normalized
/// dot product between `dst`'s tail window and `src`'s leading window before blending. When
/// `match_rms` is `true` and both splice edges exceed `0.005` RMS, applies a bounded gain ratio
/// (`0.65..=1.55`) that decays linearly back to unity over `~40 ms` into `src`.
pub fn wsola_append(
    dst: &mut Vec<f64>,
    src: &[f64],
    xfade_samples: usize,
    search_samples: usize,
    match_rms: bool,
) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() || xfade_samples == 0 {
        dst.extend_from_slice(src);
        return;
    }

    let xfade = xfade_samples.min(dst.len()).min(src.len());
    if xfade == 0 {
        dst.extend_from_slice(src);
        return;
    }

    let (best_dst_start, best_src_start) =
        find_best_splice_alignment(dst, src, xfade, search_samples);

    let edge_gain = if match_rms {
        let rms_dst = slice_rms(&dst[best_dst_start..(best_dst_start + xfade)]);
        let rms_src = slice_rms(&src[best_src_start..(best_src_start + xfade)]);
        if rms_dst > 0.005 && rms_src > 0.005 {
            (rms_dst / rms_src).clamp(0.65, 1.55)
        } else {
            1.0
        }
    } else {
        1.0
    };

    // Linearly decay the bounded edge-RMS gain back to 1.0 over ~40 ms (`10 * 4 ms search`).
    let ramp_samples = search_samples
        .saturating_mul(10)
        .max(xfade.saturating_mul(3))
        .max(256);
    let ramp_f = ramp_samples as f64;
    let gain_at = |offset: usize| -> f64 {
        if (edge_gain - 1.0).abs() <= 1e-6 || offset >= ramp_samples {
            1.0
        } else {
            let frac = (offset as f64) / ramp_f;
            edge_gain + (1.0 - edge_gain) * frac
        }
    };

    dst.truncate(best_dst_start + xfade);
    let xfade_f = xfade as f64;
    for idx in 0..xfade {
        let phase = (idx as f64 + 0.5) / xfade_f;
        let w_src = 0.5 * (1.0 - (PI * phase).cos());
        let w_dst = 1.0 - w_src;
        let s_val = src[best_src_start + idx] * gain_at(idx);
        dst[best_dst_start + idx] = w_dst * dst[best_dst_start + idx] + w_src * s_val;
    }

    let remaining = src.len() - best_src_start;
    dst.reserve(remaining.saturating_sub(xfade));
    for idx in xfade..remaining {
        dst.push(src[best_src_start + idx] * gain_at(idx));
    }
}

/// Synthesizes a full utterance directly from a [`DiphoneBank`] and its synchronized
/// [`WaveformPool`] using Viterbi multi-phone contiguous run selection, GCI-synchronous
/// `TD-PSOLA`, phase-aligned `WSOLA` splicing, zero-meaned `QTA` pitch anchoring, open-tract
/// inhalation breaths, 48-tap Blackman–Harris windowed-sinc resampling, `30 Hz` DC blocking,
/// and gentle soft peak limiting (`<= 0.96`).
#[must_use]
pub fn synthesize_diphone_psola(
    bank: &DiphoneBank,
    pool: &WaveformPool,
    targets: &[TargetSegment],
    qta_contour: &QtaContour,
    profile: &SpeakerProfile,
    out_sr: u32,
    seed: u64,
) -> Vec<f32> {
    if targets.is_empty() || out_sr == 0 || pool.sample_rate < 200 || pool.hop_samples == 0 {
        return Vec::new();
    }

    let pool_sr = pool.sample_rate;
    let pool_sr_f = f64::from(pool_sr);
    let total_dur_s = targets.last().map_or(0.0_f32, |seg| seg.end_s).max(0.0);
    let f0_anchor = build_f0_anchor_config(bank, targets, qta_contour, profile);
    let (selected, _stats) =
        bank.select_units_viterbi_with_qta(targets, qta_contour, f0_anchor.ref_f0);
    if selected.is_empty() {
        let n_out = ((f64::from(total_dur_s) * f64::from(out_sr)).round() as usize).max(1);
        return vec![0.0_f32; n_out];
    }
    let pause_cfg = PauseSynthesisConfig {
        ref_voiced_rms: estimate_selected_voiced_rms(bank, pool, &selected),
        breath_level: if profile.habits.breath_intake_level.is_finite() {
            profile.habits.breath_intake_level.clamp(0.0, 1.0)
        } else {
            0.35
        },
        sr: pool_sr,
    };
    let mut rng = Rng::new(seed);
    let mut out_core: Vec<f64> =
        Vec::with_capacity(((f64::from(total_dur_s) * pool_sr_f) as usize).saturating_add(1_024));

    emit_leading_pause(
        &mut out_core,
        targets,
        &selected[0],
        total_dur_s,
        pause_cfg,
        &mut rng,
    );

    let mut speech_since_breath_s = 0.0_f32;
    let mut run_start = 0usize;
    while run_start < selected.len() {
        let run_end = find_contiguous_run_end(bank, &selected, run_start);
        let run = &selected[run_start..=run_end];
        let first_sel = &run[0];

        let has_gap_before =
            run_start > 0 && first_sel.start_s > selected[run_start - 1].end_s + 0.5 * FRAME_HOP_S;
        if has_gap_before {
            let gap_start_s = selected[run_start - 1].end_s;
            let breathed = emit_inter_clause_pause(
                &mut out_core,
                targets,
                gap_start_s,
                first_sel.start_s,
                speech_since_breath_s,
                pause_cfg,
                &mut rng,
            );
            if breathed {
                speech_since_breath_s = 0.0;
            }
        }

        speech_since_breath_s += run_speech_duration_s(run);
        if let Some(rendered) = render_selected_run(bank, pool, run, qta_contour, f0_anchor) {
            append_rendered_run(
                &mut out_core,
                &rendered,
                first_sel,
                run_start,
                has_gap_before,
                pool_sr,
            );
        }

        run_start = run_end + 1;
    }

    emit_trailing_pause(&mut out_core, &selected, total_dur_s, pool_sr);
    if out_core.is_empty() {
        return Vec::new();
    }

    apply_edge_tapers(&mut out_core, pool_sr);
    let resampled = resample_windowed_sinc_f64(&out_core, pool_sr, out_sr);
    finalize_dc_and_limit(&resampled, out_sr)
}

// ---------------------------------------------------------------------------
// Internal GCI pitch-mark helpers
// ---------------------------------------------------------------------------

struct GciSignals<'a> {
    pcm_dc: &'a [f64],
    lp: &'a [f64],
    salience: &'a [f64],
    frames: &'a [AcousticFrame],
    sr: u32,
    hop_samples: usize,
}

#[inline]
fn is_voiced_frame(frame: &AcousticFrame) -> bool {
    frame.voiced
        && frame.f0_hz.is_finite()
        && frame.f0_hz >= MIN_VOICED_F0_HZ
        && frame.log_energy.is_finite()
        && frame.log_energy > MIN_VOICED_LOG_ENERGY
}

fn collect_voiced_islands(
    frames: &[AcousticFrame],
    pcm_len: usize,
    hop_samples: usize,
) -> Vec<(usize, usize)> {
    let mut islands = Vec::new();
    let mut idx = 0usize;
    while idx < frames.len() {
        if !is_voiced_frame(&frames[idx]) {
            idx += 1;
            continue;
        }
        let f_start = idx;
        while idx < frames.len() && is_voiced_frame(&frames[idx]) {
            idx += 1;
        }
        let s_start = f_start.saturating_mul(hop_samples).min(pcm_len);
        let s_end = idx.saturating_mul(hop_samples).min(pcm_len);
        if s_end > s_start.saturating_add(4) {
            islands.push((s_start, s_end));
        }
    }
    islands
}

fn mean_over_islands(pcm: &[f64], islands: &[(usize, usize)]) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &(start, end) in islands {
        for &val in &pcm[start..end] {
            if val.is_finite() {
                sum += val;
                count += 1;
            }
        }
    }
    if count > 0 { sum / (count as f64) } else { 0.0 }
}

/// Zero-phase 2nd-order Butterworth low-pass filter (forward + backward biquad pass) at
/// `cutoff_hz`, eliminating upper-formant ringing with strictly zero phase lag.
fn zero_phase_lowpass_butterworth(input: &[f64], sr: u32, cutoff_hz: f64) -> Vec<f64> {
    if input.is_empty() {
        return Vec::new();
    }
    let warp = (PI * cutoff_hz / f64::from(sr)).tan();
    let warp2 = warp * warp;
    let norm = 1.0 / (1.0 + SQRT_2 * warp + warp2);
    let b0 = warp2 * norm;
    let b1 = 2.0 * b0;
    let b2 = b0;
    let a1 = 2.0 * (warp2 - 1.0) * norm;
    let a2 = (1.0 - SQRT_2 * warp + warp2) * norm;

    let mut fwd = vec![0.0_f64; input.len()];
    let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
    for (&sample, dst) in input.iter().zip(fwd.iter_mut()) {
        let out_val = b0 * sample + z1;
        z1 = b1 * sample - a1 * out_val + z2;
        z2 = b2 * sample - a2 * out_val;
        *dst = out_val;
    }

    let mut out = vec![0.0_f64; input.len()];
    z1 = 0.0;
    z2 = 0.0;
    for (&sample, dst) in fwd.iter().rev().zip(out.iter_mut().rev()) {
        let out_val = b0 * sample + z1;
        z1 = b1 * sample - a1 * out_val + z2;
        z2 = b2 * sample - a2 * out_val;
        *dst = out_val;
    }
    out
}

/// Determines one consistent fundamental peak polarity (`+1.0` or `-1.0`) across all voiced
/// islands via third-moment peak skewness so adjacent pitch marks never invert polarity.
fn detect_dominant_polarity(lp: &[f64], islands: &[(usize, usize)]) -> f64 {
    let mut pos_skew = 0.0_f64;
    let mut neg_skew = 0.0_f64;
    for &(start, end) in islands {
        for &val in &lp[start..end] {
            if val > 0.0 {
                pos_skew += val * val * val;
            } else {
                let mag = -val;
                neg_skew += mag * mag * mag;
            }
        }
    }
    if neg_skew > pos_skew * 1.02 {
        -1.0
    } else {
        1.0
    }
}

/// Computes consistent-polarity `GCI` closure salience combining low-pass fundamental peak,
/// sharp raw polarity peak, and gated negative-derivative closure energy.
fn compute_gci_salience(pcm_dc: &[f64], lp: &[f64], polarity: f64, sr: u32) -> Vec<f64> {
    let len = pcm_dc.len();
    let deriv_step = ((f64::from(sr) / 16_000.0).round() as usize).max(1);
    let lp_rms = slice_rms(lp).max(1e-6);
    let raw_rms = slice_rms(pcm_dc).max(1e-6);

    let mut neg_deriv = vec![0.0_f64; len];
    for (idx, slot) in neg_deriv.iter_mut().enumerate() {
        let next_idx = (idx + deriv_step).min(len - 1);
        let lp_cur = polarity * lp[idx];
        let raw_cur = polarity * pcm_dc[idx];
        let raw_next = polarity * pcm_dc[next_idx];
        if lp_cur > 0.0 {
            let drop_lp = (lp_cur - polarity * lp[next_idx]).max(0.0);
            let drop_raw = (raw_cur - raw_next).max(0.0);
            *slot = drop_lp / lp_rms + 0.5 * (drop_raw / raw_rms);
        }
    }
    let deriv_rms = slice_rms(&neg_deriv).max(1e-6);

    let mut salience = vec![0.0_f64; len];
    for (idx, slot) in salience.iter_mut().enumerate() {
        let lp_term = (polarity * lp[idx]) / lp_rms;
        let raw_term = (polarity * pcm_dc[idx]) / raw_rms;
        let deriv_term = neg_deriv[idx] / deriv_rms;
        *slot = 0.65 * lp_term + 0.23 * raw_term + 0.12 * deriv_term;
    }
    salience
}

fn local_f0_at_sample(
    frames: &[AcousticFrame],
    sample_idx: usize,
    hop_samples: usize,
    fallback_f0: f64,
) -> f64 {
    let f_idx = (sample_idx / hop_samples).min(frames.len().saturating_sub(1));
    let cur = &frames[f_idx];
    if is_voiced_frame(cur) {
        return f64::from(cur.f0_hz.clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ));
    }
    for radius in 1..=3usize {
        if let Some(prev_i) = f_idx.checked_sub(radius)
            && is_voiced_frame(&frames[prev_i])
        {
            return f64::from(
                frames[prev_i]
                    .f0_hz
                    .clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ),
            );
        }
        if f_idx + radius < frames.len() && is_voiced_frame(&frames[f_idx + radius]) {
            return f64::from(
                frames[f_idx + radius]
                    .f0_hz
                    .clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ),
            );
        }
    }
    fallback_f0.clamp(f64::from(MIN_VOICED_F0_HZ), f64::from(MAX_VOICED_F0_HZ))
}

fn extract_island_gci_marks(
    sig: &GciSignals<'_>,
    island_start: usize,
    island_end: usize,
    out_marks: &mut Vec<usize>,
) {
    let f_start = (island_start / sig.hop_samples).min(sig.frames.len().saturating_sub(1));
    let f_end = island_end.div_ceil(sig.hop_samples).min(sig.frames.len());
    let fallback_f0 = median_voiced_f0(&sig.frames[f_start..f_end]).unwrap_or(130.0);

    let margin =
        ((f64::from(sig.sr) * 0.004).round() as usize).min((island_end - island_start) / 4);
    let anchor_lo = island_start + margin;
    let anchor_hi = island_end.saturating_sub(margin).max(anchor_lo + 1);
    let mut anchor = anchor_lo;
    let mut best_sal = f64::NEG_INFINITY;
    for (idx, &val) in sig
        .salience
        .iter()
        .enumerate()
        .take(anchor_hi)
        .skip(anchor_lo)
    {
        if val > best_sal {
            best_sal = val;
            anchor = idx;
        }
    }
    out_marks.push(anchor);

    march_gci_direction(
        sig,
        anchor,
        island_start,
        island_end,
        fallback_f0,
        true,
        out_marks,
    );
    march_gci_direction(
        sig,
        anchor,
        island_start,
        island_end,
        fallback_f0,
        false,
        out_marks,
    );
}

fn march_gci_direction(
    sig: &GciSignals<'_>,
    anchor: usize,
    island_start: usize,
    island_end: usize,
    fallback_f0: f64,
    forward: bool,
    out_marks: &mut Vec<usize>,
) {
    let mut cur = anchor;
    loop {
        let f0 = local_f0_at_sample(sig.frames, cur, sig.hop_samples, fallback_f0);
        let t0 = f64::from(sig.sr) / f0;
        let step_min = (0.72 * t0).floor().max(4.0) as usize;
        let step_max = (1.28 * t0).ceil().max((step_min + 2) as f64) as usize;

        let (lo, hi, expected) = if forward {
            let low = cur.saturating_add(step_min);
            if low >= island_end {
                break;
            }
            (
                low,
                cur.saturating_add(step_max).min(island_end - 1),
                (cur as f64) + t0,
            )
        } else {
            if cur < island_start.saturating_add(step_min) {
                break;
            }
            let high = cur - step_min;
            let low = cur.saturating_sub(step_max).max(island_start);
            if low > high {
                break;
            }
            (low, high, (cur as f64) - t0)
        };

        let next = search_next_gci_mark(sig, cur, lo, hi, expected, t0);
        if (forward && next <= cur) || (!forward && next >= cur) {
            break;
        }
        out_marks.push(next);
        cur = next;
    }
}

fn search_next_gci_mark(
    sig: &GciSignals<'_>,
    ref_mark: usize,
    lo: usize,
    hi: usize,
    expected: f64,
    t0: f64,
) -> usize {
    if lo >= hi {
        return lo;
    }

    let half_w = (0.30 * t0).round().clamp(6.0, 128.0) as usize;
    let coarse_stride = (half_w / 16).max(1);

    let mut sal_max = 1e-6_f64;
    for &val in &sig.salience[lo..=hi] {
        if val > sal_max {
            sal_max = val;
        }
    }

    let mut best_coarse = lo;
    let mut best_score = f64::NEG_INFINITY;
    for cand in lo..=hi {
        let corr = window_corr(sig.lp, ref_mark, cand, half_w, coarse_stride);
        let sal_norm = (sig.salience[cand] / sal_max).clamp(-1.0, 1.0);
        let dev = ((cand as f64) - expected) / t0;
        let score = 0.58 * corr + 0.42 * sal_norm - 0.14 * dev * dev;
        if score > best_score {
            best_score = score;
            best_coarse = cand;
        }
    }

    let fine_lo = best_coarse.saturating_sub(4).max(lo);
    let fine_hi = best_coarse.saturating_add(4).min(hi);
    let fine_half = half_w.min(48);
    let mut best_fine = best_coarse;
    let mut best_fine_score = f64::NEG_INFINITY;
    for cand in fine_lo..=fine_hi {
        let corr_lp = window_corr(sig.lp, ref_mark, cand, fine_half, 1);
        let corr_raw = window_corr(sig.pcm_dc, ref_mark, cand, fine_half, 1);
        let sal_norm = (sig.salience[cand] / sal_max).clamp(-1.0, 1.0);
        let dev = ((cand as f64) - expected) / t0;
        let score = 0.35 * corr_lp + 0.25 * corr_raw + 0.40 * sal_norm - 0.10 * dev * dev;
        if score > best_fine_score {
            best_fine_score = score;
            best_fine = cand;
        }
    }
    best_fine
}

fn window_corr(sig: &[f64], center_a: usize, center_b: usize, half_w: usize, stride: usize) -> f64 {
    let len = sig.len();
    let max_left = half_w.min(center_a).min(center_b);
    let max_right = half_w
        .min(len.saturating_sub(1).saturating_sub(center_a))
        .min(len.saturating_sub(1).saturating_sub(center_b));
    if max_left + max_right < 2 {
        return 0.0;
    }

    let step = stride.max(1);
    let mut dot = 0.0_f64;
    let mut ea = 0.0_f64;
    let mut eb = 0.0_f64;

    let mut offset = 0usize;
    while offset <= max_left {
        let left_v = sig[center_a - offset];
        let right_v = sig[center_b - offset];
        dot += left_v * right_v;
        ea += left_v * left_v;
        eb += right_v * right_v;
        offset += step;
    }
    offset = step;
    while offset <= max_right {
        let left_v = sig[center_a + offset];
        let right_v = sig[center_b + offset];
        dot += left_v * right_v;
        ea += left_v * left_v;
        eb += right_v * right_v;
        offset += step;
    }

    let denom = (ea * eb).sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

// ---------------------------------------------------------------------------
// Internal TD-PSOLA & WSOLA span renderers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct RunSpan {
    is_voiced: bool,
    src_start: usize,
    src_end: usize,
}

#[derive(Debug, Clone, Copy)]
struct SpanBlendBounds {
    ext_src_start: usize,
    ext_src_end: usize,
    ext_tgt_start: usize,
    ext_tgt_len: usize,
    pad_left: usize,
    pad_right: usize,
}

#[derive(Debug, Clone, Copy)]
struct VoicedSpanParams {
    ext_src_start: usize,
    ext_src_end: usize,
    ext_tgt_start: usize,
    ext_tgt_len: usize,
    total_tgt_len: usize,
    sr: u32,
    hop_samples: usize,
}

fn compute_span_blend_bounds(
    span: RunSpan,
    src_len: usize,
    target_len_samples: usize,
    xfade_half: usize,
    is_first: bool,
    is_last: bool,
) -> Option<SpanBlendBounds> {
    let tgt_start =
        ((span.src_start as f64 / src_len as f64) * target_len_samples as f64).round() as usize;
    let tgt_end = if is_last {
        target_len_samples
    } else {
        ((span.src_end as f64 / src_len as f64) * target_len_samples as f64).round() as usize
    }
    .min(target_len_samples);
    if tgt_end <= tgt_start {
        return None;
    }

    let pad_left = if is_first {
        0
    } else {
        xfade_half.min(tgt_start)
    };
    let pad_right = if is_last {
        0
    } else {
        xfade_half.min(target_len_samples.saturating_sub(tgt_end))
    };

    let ext_tgt_start = tgt_start - pad_left;
    let ext_tgt_end = tgt_end + pad_right;
    let ext_tgt_len = ext_tgt_end - ext_tgt_start;
    let ext_src_start =
        ((ext_tgt_start as f64 / target_len_samples as f64) * src_len as f64).floor() as usize;
    let ext_src_end = (((ext_tgt_end as f64 / target_len_samples as f64) * src_len as f64).ceil()
        as usize)
        .clamp(ext_src_start.saturating_add(1), src_len);

    Some(SpanBlendBounds {
        ext_src_start,
        ext_src_end,
        ext_tgt_start,
        ext_tgt_len,
        pad_left,
        pad_right,
    })
}

fn accumulate_crossfaded_span(
    seg: &[f64],
    bounds: SpanBlendBounds,
    out: &mut [f64],
    out_w: &mut [f64],
) {
    let fade_in_len = (bounds.pad_left * 2).min(bounds.ext_tgt_len);
    let fade_out_len = (bounds.pad_right * 2).min(bounds.ext_tgt_len);
    for (idx, &sample) in seg.iter().enumerate() {
        let mut weight = 1.0_f64;
        if fade_in_len > 0 && idx < fade_in_len {
            let phase = (idx as f64 + 0.5) / (fade_in_len as f64);
            weight *= 0.5 * (1.0 - (PI * phase).cos());
        }
        if fade_out_len > 0 && idx + fade_out_len >= bounds.ext_tgt_len {
            let tail_pos = idx + fade_out_len - bounds.ext_tgt_len;
            let phase = (tail_pos as f64 + 0.5) / (fade_out_len as f64);
            weight *= f64::midpoint(1.0, (PI * phase).cos());
        }
        let out_idx = bounds.ext_tgt_start + idx;
        out[out_idx] += weight * sample;
        out_w[out_idx] += weight;
    }
}

fn mean_voiced_f0_relative_shift(run_frames: &[AcousticFrame], target_f0_hz: &[f32]) -> f64 {
    if run_frames.is_empty() || target_f0_hz.is_empty() {
        return 0.0;
    }
    let n_frames = run_frames.len() as f64;
    let mut sum_dev = 0.0_f64;
    let mut count = 0usize;
    for (idx, frame) in run_frames.iter().enumerate() {
        if !is_voiced_frame(frame) {
            continue;
        }
        let frac = ((idx as f64) + 0.5) / n_frames;
        let tgt = sample_target_f0_frac(target_f0_hz, frac, f64::from(frame.f0_hz));
        sum_dev += ((tgt / f64::from(frame.f0_hz)) - 1.0).abs();
        count += 1;
    }
    if count > 0 {
        sum_dev / (count as f64)
    } else {
        0.0
    }
}

fn sample_target_f0_frac(target_f0_hz: &[f32], frac: f64, fallback_hz: f64) -> f64 {
    if target_f0_hz.is_empty() {
        return fallback_hz;
    }
    if target_f0_hz.len() == 1 {
        let val = target_f0_hz[0];
        return if val.is_finite() && val >= MIN_VOICED_F0_HZ {
            f64::from(val.clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ))
        } else {
            fallback_hz
        };
    }
    let max_idx = (target_f0_hz.len() - 1) as f64;
    let pos = (frac.clamp(0.0, 1.0) * (target_f0_hz.len() as f64) - 0.5).clamp(0.0, max_idx);
    let lo = (pos.floor() as usize).min(target_f0_hz.len() - 1);
    let hi = (lo + 1).min(target_f0_hz.len() - 1);
    let blend = pos - (lo as f64);
    let v0 = target_f0_hz[lo];
    let v1 = target_f0_hz[hi];
    let ok0 = v0.is_finite() && v0 >= MIN_VOICED_F0_HZ;
    let ok1 = v1.is_finite() && v1 >= MIN_VOICED_F0_HZ;
    let raw = match (ok0, ok1) {
        (true, true) => f64::from(v0) * (1.0 - blend) + f64::from(v1) * blend,
        (true, false) => f64::from(v0),
        (false, true) => f64::from(v1),
        (false, false) => fallback_hz,
    };
    raw.clamp(f64::from(MIN_VOICED_F0_HZ), f64::from(MAX_VOICED_F0_HZ))
}

fn build_vuv_spans(
    run_frames: &[AcousticFrame],
    all_marks: &[usize],
    src_len: usize,
    hop_samples: usize,
) -> Vec<RunSpan> {
    let mut raw_spans: Vec<RunSpan> = Vec::new();
    let mut idx = 0usize;
    while idx < run_frames.len() {
        let voiced = is_voiced_frame(&run_frames[idx]);
        let f_start = idx;
        while idx < run_frames.len() && is_voiced_frame(&run_frames[idx]) == voiced {
            idx += 1;
        }
        let s_start = f_start.saturating_mul(hop_samples).min(src_len);
        let s_end = if idx == run_frames.len() {
            src_len
        } else {
            idx.saturating_mul(hop_samples).min(src_len)
        };
        if s_end <= s_start {
            continue;
        }
        let has_enough_marks = if voiced {
            let m_lo = all_marks.partition_point(|&m| m < s_start);
            let m_hi = all_marks.partition_point(|&m| m < s_end);
            m_hi.saturating_sub(m_lo) >= 2
        } else {
            false
        };
        raw_spans.push(RunSpan {
            is_voiced: has_enough_marks,
            src_start: s_start,
            src_end: s_end,
        });
    }

    let mut merged: Vec<RunSpan> = Vec::with_capacity(raw_spans.len());
    for span in raw_spans {
        if let Some(last) = merged.last_mut()
            && last.is_voiced == span.is_voiced
        {
            last.src_end = span.src_end;
        } else {
            merged.push(span);
        }
    }
    merged
}

fn compute_local_periods(span_marks: &[usize], sr_f: f64) -> Vec<f64> {
    let min_t0 = sr_f / f64::from(MAX_VOICED_F0_HZ);
    let max_t0 = sr_f / f64::from(MIN_VOICED_F0_HZ);
    let k_marks = span_marks.len();
    let mut span_t0 = vec![0.0_f64; k_marks];
    for (idx, slot) in span_t0.iter_mut().enumerate() {
        let raw_t0 = if idx > 0 && idx + 1 < k_marks {
            f64::midpoint(
                (span_marks[idx + 1] - span_marks[idx]) as f64,
                (span_marks[idx] - span_marks[idx - 1]) as f64,
            )
        } else if idx + 1 < k_marks {
            (span_marks[idx + 1] - span_marks[idx]) as f64
        } else {
            (span_marks[idx] - span_marks[idx - 1]) as f64
        };
        *slot = raw_t0.clamp(min_t0, max_t0);
    }
    span_t0
}

fn render_voiced_span_psola(
    run_f64: &[f64],
    run_frames: &[AcousticFrame],
    all_marks: &[usize],
    target_f0_hz: &[f32],
    params: VoicedSpanParams,
) -> Vec<f64> {
    let out_len = params.ext_tgt_len;
    if out_len == 0 {
        return Vec::new();
    }

    let sr_f = f64::from(params.sr);
    let m_lo = all_marks.partition_point(|&m| m < params.ext_src_start);
    let m_hi = all_marks.partition_point(|&m| m <= params.ext_src_end);
    let span_marks = &all_marks[m_lo..m_hi];
    if span_marks.len() < 2 {
        return render_unvoiced_wsola(
            &run_f64[params.ext_src_start..params.ext_src_end],
            out_len,
            params.sr,
        );
    }

    let span_t0 = compute_local_periods(span_marks, sr_f);
    let mean_shift_st =
        estimate_span_pitch_shift_st(span_marks, &span_t0, run_frames, target_f0_hz, params, sr_f);

    if mean_shift_st <= 2.20 {
        return overlap_add_voiced_grains(
            run_f64,
            0,
            span_marks,
            &span_t0,
            run_frames,
            target_f0_hz,
            params,
        );
    }

    let lpc_out = render_voiced_span_lpc_psola(
        run_f64,
        span_marks,
        &span_t0,
        run_frames,
        target_f0_hz,
        params,
    );
    if mean_shift_st >= 3.00 {
        return lpc_out;
    }

    let direct_out = overlap_add_voiced_grains(
        run_f64,
        0,
        span_marks,
        &span_t0,
        run_frames,
        target_f0_hz,
        params,
    );
    let alpha = ((mean_shift_st - 2.20) / 0.80).clamp(0.0, 1.0);
    direct_out
        .into_iter()
        .zip(lpc_out)
        .map(|(d, l)| d * (1.0 - alpha) + l * alpha)
        .collect()
}

fn estimate_span_pitch_shift_st(
    span_marks: &[usize],
    span_t0: &[f64],
    run_frames: &[AcousticFrame],
    target_f0_hz: &[f32],
    params: VoicedSpanParams,
    sr_f: f64,
) -> f64 {
    let src_span_f = (params.ext_src_end - params.ext_src_start).max(1) as f64;
    let tgt_span_f = params.ext_tgt_len.max(1) as f64;
    let total_tgt_f = params.total_tgt_len.max(1) as f64;
    let mut sum_st = 0.0_f64;
    for (&mark, &t0_src) in span_marks.iter().zip(span_t0) {
        let u_span =
            ((mark.saturating_sub(params.ext_src_start) as f64) / src_span_f).clamp(0.0, 1.0);
        let t_syn = u_span * tgt_span_f;
        let global_frac = (((params.ext_tgt_start as f64) + t_syn) / total_tgt_f).clamp(0.0, 1.0);
        let frame_f0 = local_f0_at_sample(run_frames, mark, params.hop_samples, sr_f / t0_src);
        let syn_period =
            compute_clamped_syn_period(t0_src, sr_f, target_f0_hz, global_frac, frame_f0);
        sum_st += (12.0 * (t0_src / syn_period.max(1.0)).log2()).abs();
    }
    sum_st / (span_marks.len().max(1) as f64)
}

fn overlap_add_voiced_grains(
    signal: &[f64],
    signal_offset: usize,
    span_marks: &[usize],
    span_t0: &[f64],
    run_frames: &[AcousticFrame],
    target_f0_hz: &[f32],
    params: VoicedSpanParams,
) -> Vec<f64> {
    let out_len = params.ext_tgt_len;
    let sr_f = f64::from(params.sr);
    let src_span_f = (params.ext_src_end - params.ext_src_start).max(1) as f64;
    let tgt_span_f = out_len as f64;
    let total_tgt_f = params.total_tgt_len.max(1) as f64;
    let sig_off_f = signal_offset as f64;

    let mut acc = vec![0.0_f64; out_len];
    let mut win_sum = vec![0.0_f64; out_len];

    let first_t_syn =
        ((span_marks[0] as f64) - (params.ext_src_start as f64)) * (tgt_span_f / src_span_f);
    let init_t0_syn = compute_clamped_syn_period(
        span_t0[0],
        sr_f,
        target_f0_hz,
        (params.ext_tgt_start as f64) / total_tgt_f,
        sr_f / span_t0[0],
    );
    emit_pre_boundary_ghosts(
        signal,
        (span_marks[0] as f64) - sig_off_f,
        span_t0[0],
        first_t_syn,
        init_t0_syn,
        &mut acc,
        &mut win_sum,
    );

    let mut t_syn = first_t_syn;
    let mut last_mark_pos = (span_marks[0] as f64) - sig_off_f;
    let mut last_t0_src = span_t0[0];
    let mut prev_syn_period = init_t0_syn;
    let max_iters = (out_len / 4).saturating_add(64);
    for _ in 0..max_iters {
        if t_syn >= tgt_span_f {
            break;
        }
        let u_span = (t_syn / tgt_span_f).clamp(0.0, 1.0);
        let t_src = (params.ext_src_start as f64) + u_span * src_span_f;
        let idx = nearest_mark_index(span_marks, t_src);
        let mark_pos = (span_marks[idx] as f64) - sig_off_f;
        let src_period = span_t0[idx];
        let frame_f0 = local_f0_at_sample(
            run_frames,
            span_marks[idx],
            params.hop_samples,
            sr_f / src_period,
        );
        let global_frac = (((params.ext_tgt_start as f64) + t_syn) / total_tgt_f).clamp(0.0, 1.0);
        let syn_period =
            compute_clamped_syn_period(src_period, sr_f, target_f0_hz, global_frac, frame_f0);
        let half_w = src_period.clamp(0.5 * syn_period, 1.4 * src_period);

        overlap_add_grain(signal, mark_pos, t_syn, half_w, &mut acc, &mut win_sum);

        last_mark_pos = mark_pos;
        last_t0_src = src_period;
        prev_syn_period = syn_period;
        t_syn += syn_period;
    }

    let post_half_w = last_t0_src.clamp(0.5 * prev_syn_period, 1.4 * last_t0_src);
    let mut post_src = last_mark_pos + last_t0_src;
    let mut post_syn = t_syn;
    for _ in 0..3 {
        if post_syn - post_half_w >= tgt_span_f {
            break;
        }
        overlap_add_grain(
            signal,
            post_src,
            post_syn,
            post_half_w,
            &mut acc,
            &mut win_sum,
        );
        post_src += last_t0_src;
        post_syn += prev_syn_period;
    }

    for (sample, &weight) in acc.iter_mut().zip(win_sum.iter()) {
        if weight > 1e-6 {
            *sample /= weight.max(0.25);
        }
    }
    acc
}

const MAX_LPC_ORDER: usize = 36;
const LPC_PRE_EMPH: f64 = 0.94;

/// Formant-preserving PARCOR lattice LPC-residual `TD-PSOLA` for voiced pitch shifts `> 1.5 st`.
///
/// Whitens the pre-emphasized voiced waveform into its glottal excitation residual via a
/// bandwidth-expanded (`|k_m| <= 0.992`) time-varying PARCOR lattice analysis filter `A(z)`,
/// executes GCI-synchronous `TD-PSOLA` on the whitened residual, and re-excites the time-aligned
/// all-pole PARCOR synthesis lattice `1 / A(z)` so vocal-tract formants remain locked to the
/// speaker's true anatomy instead of shifting proportionally with fundamental frequency.
fn render_voiced_span_lpc_psola(
    run_f64: &[f64],
    span_marks: &[usize],
    span_t0: &[f64],
    run_frames: &[AcousticFrame],
    target_f0_hz: &[f32],
    params: VoicedSpanParams,
) -> Vec<f64> {
    let out_len = params.ext_tgt_len;
    let order = ((params.sr as usize) / 1_000 + 4).clamp(16, MAX_LPC_ORDER);
    let margin = ((f64::from(params.sr) / f64::from(MIN_VOICED_F0_HZ)).ceil() as usize)
        .saturating_mul(2)
        .max(64);
    let ctx_start = params.ext_src_start.saturating_sub(margin);
    let ctx_end = params.ext_src_end.saturating_add(margin).min(run_f64.len());
    let ctx_len = ctx_end.saturating_sub(ctx_start);
    if ctx_len <= order + 4 {
        return overlap_add_voiced_grains(
            run_f64,
            0,
            span_marks,
            span_t0,
            run_frames,
            target_f0_hz,
            params,
        );
    }

    // 1. Pre-emphasize source context window `ctx_start..ctx_end`.
    let mut pre = vec![0.0_f64; ctx_len];
    let mut prev_x = if ctx_start > 0 {
        run_f64[ctx_start - 1]
    } else {
        0.0
    };
    for (dst, &x) in pre.iter_mut().zip(&run_f64[ctx_start..ctx_end]) {
        *dst = x - LPC_PRE_EMPH * prev_x;
        prev_x = x;
    }

    // 2. Estimate PARCOR reflection vectors `k_frames` every `hop` samples across `pre`.
    let hop = params.hop_samples.max(32);
    let win_len = ((f64::from(params.sr) * 0.025).round() as usize)
        .clamp(order + 8, 1_024)
        .min(ctx_len);
    let hann: Vec<f64> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (TAU * (i as f64 + 0.5) / win_len as f64).cos()))
        .collect();
    let n_k_frames = (ctx_len / hop).saturating_add(2).max(2);
    let mut k_frames: Vec<[f64; MAX_LPC_ORDER]> = Vec::with_capacity(n_k_frames);
    for fi in 0..n_k_frames {
        let center = (fi * hop).min(ctx_len - 1);
        k_frames.push(estimate_parcor_frame(&pre, center, &hann, order));
    }

    // 3. Time-varying PARCOR lattice inverse filter `A(z)` -> whitened glottal residual.
    let mut residual = vec![0.0_f64; ctx_len];
    let mut ana_state = [0.0_f64; MAX_LPC_ORDER];
    let hop_f = hop as f64;
    for (idx, &x_pre) in pre.iter().enumerate() {
        let k = interp_parcor(&k_frames, (idx as f64) / hop_f, order);
        residual[idx] = lattice_analysis_step(x_pre, &k, &mut ana_state, order);
    }

    // 4. GCI-synchronous TD-PSOLA on the whitened glottal excitation residual.
    let e_syn = overlap_add_voiced_grains(
        &residual,
        ctx_start,
        span_marks,
        span_t0,
        run_frames,
        target_f0_hz,
        params,
    );

    // 5. All-pole PARCOR lattice synthesis `1 / A(z)` at time-aligned vocal-tract coordinates,
    //    warmed up over leading context `ctx_start..ext_src_start` for click-free entry.
    let mut syn_state = [0.0_f64; MAX_LPC_ORDER];
    let lead_len = params.ext_src_start.saturating_sub(ctx_start);
    let mut prev_deemph = if ctx_start > 0 {
        run_f64[ctx_start - 1]
    } else {
        0.0
    };
    for (idx, &res_val) in residual[..lead_len].iter().enumerate() {
        let k = interp_parcor(&k_frames, (idx as f64) / hop_f, order);
        let pre_hat = lattice_synthesis_step(res_val, &k, &mut syn_state, order);
        prev_deemph = pre_hat + LPC_PRE_EMPH * prev_deemph;
    }

    let src_span_offset = lead_len as f64;
    let src_span_len_f = (params.ext_src_end - params.ext_src_start).max(1) as f64;
    let out_denom = out_len.max(1) as f64;
    let mut synth = vec![0.0_f64; out_len];

    for (out_idx, (&e_val, dst)) in e_syn.iter().zip(synth.iter_mut()).enumerate() {
        let u_span = ((out_idx as f64) + 0.5) / out_denom;
        let ctx_pos = src_span_offset + u_span * src_span_len_f;
        let k = interp_parcor(&k_frames, ctx_pos / hop_f, order);
        let pre_hat = lattice_synthesis_step(e_val, &k, &mut syn_state, order);
        prev_deemph = pre_hat + LPC_PRE_EMPH * prev_deemph;
        *dst = prev_deemph;
    }

    // Zero-phase mean subtraction + multi-period (90 ms window) envelope gain alignment so
    // intra-cycle glottal pulses are never modulated at F0.
    let mean_dc = synth.iter().sum::<f64>() / (synth.len().max(1) as f64);
    for sample in &mut synth {
        *sample -= mean_dc;
    }
    match_local_rms_envelope(
        &mut synth,
        &run_f64[params.ext_src_start..params.ext_src_end],
        params.sr,
    );
    synth
}

fn estimate_parcor_frame(
    pre: &[f64],
    center: usize,
    hann: &[f64],
    order: usize,
) -> [f64; MAX_LPC_ORDER] {
    let win_len = hann.len();
    let half = win_len / 2;
    let mut win_buf = vec![0.0_f64; win_len];
    for (i, &w) in hann.iter().enumerate() {
        if let Some(src_i) = (center + i).checked_sub(half)
            && src_i < pre.len()
        {
            win_buf[i] = pre[src_i] * w;
        }
    }

    let mut r = [0.0_f64; MAX_LPC_ORDER + 1];
    for lag in 0..=order {
        let mut sum = 0.0_f64;
        for i in 0..(win_len - lag) {
            sum += win_buf[i] * win_buf[i + lag];
        }
        r[lag] = sum;
    }
    if !r[0].is_finite() || r[0] <= 1e-11 {
        return [0.0; MAX_LPC_ORDER];
    }

    // Diagonal white-noise floor + gentle 0.994^m lag-window bandwidth expansion.
    r[0] *= 1.000_2;
    let mut gamma = 0.994_f64;
    for item in r.iter_mut().take(order + 1).skip(1) {
        *item *= gamma;
        gamma *= 0.994;
    }

    let mut a = [0.0_f64; MAX_LPC_ORDER + 1];
    let mut a_prev = [0.0_f64; MAX_LPC_ORDER + 1];
    let mut k_out = [0.0_f64; MAX_LPC_ORDER];
    let mut err = r[0];

    for m in 1..=order {
        let mut num = r[m];
        for i in 1..m {
            num += a_prev[i] * r[m - i];
        }
        if err <= 1e-13 {
            break;
        }
        let km = (-num / err).clamp(-0.992, 0.992);
        k_out[m - 1] = km;
        a[m] = km;
        for i in 1..m {
            a[i] = a_prev[i] + km * a_prev[m - i];
        }
        err *= 1.0 - km * km;
        a_prev[1..=m].copy_from_slice(&a[1..=m]);
    }
    k_out
}

#[inline]
fn interp_parcor(
    k_frames: &[[f64; MAX_LPC_ORDER]],
    frame_pos: f64,
    order: usize,
) -> [f64; MAX_LPC_ORDER] {
    let max_idx = (k_frames.len() - 1) as f64;
    let pos = frame_pos.clamp(0.0, max_idx);
    let lo = (pos.floor() as usize).min(k_frames.len() - 1);
    let hi = (lo + 1).min(k_frames.len() - 1);
    let frac = pos - (lo as f64);
    let mut out = [0.0_f64; MAX_LPC_ORDER];
    for (m, slot) in out.iter_mut().enumerate().take(order) {
        *slot = (k_frames[lo][m] * (1.0 - frac) + k_frames[hi][m] * frac).clamp(-0.992, 0.992);
    }
    out
}

#[inline]
fn lattice_analysis_step(
    x_in: f64,
    k: &[f64; MAX_LPC_ORDER],
    state: &mut [f64; MAX_LPC_ORDER],
    order: usize,
) -> f64 {
    let mut f_cur = x_in;
    let mut b_next = [0.0_f64; MAX_LPC_ORDER];
    let mut b_in = x_in;
    for m in 0..order {
        let b_del = state[m];
        let km = k[m];
        let f_next = f_cur + km * b_del;
        let b_out = b_del + km * f_cur;
        b_next[m] = b_in;
        b_in = b_out;
        f_cur = f_next;
    }
    state[..order].copy_from_slice(&b_next[..order]);
    f_cur
}

#[inline]
fn lattice_synthesis_step(
    res_in: f64,
    k: &[f64; MAX_LPC_ORDER],
    state: &mut [f64; MAX_LPC_ORDER],
    order: usize,
) -> f64 {
    let mut f_cur = res_in;
    let mut b_cur = [0.0_f64; MAX_LPC_ORDER + 1];
    for m in (0..order).rev() {
        let b_del = state[m];
        let km = k[m];
        f_cur -= km * b_del;
        b_cur[m + 1] = b_del + km * f_cur;
    }
    b_cur[0] = f_cur;
    state[..order].copy_from_slice(&b_cur[..order]);
    f_cur
}

fn match_local_rms_envelope(synth: &mut [f64], src_span: &[f64], sr: u32) {
    if synth.is_empty() || src_span.is_empty() {
        return;
    }
    // 45 ms half-window (90 ms full window >= 4-10 pitch periods) prevents intra-cycle pumping.
    let half_w = ((f64::from(sr) * 0.045).round() as usize).max(64);
    let src_env = moving_rms(src_span, half_w);
    let syn_env = moving_rms(synth, half_w);
    let src_max = (src_env.len() - 1) as f64;
    let syn_denom = synth.len().max(1) as f64;

    for (idx, (sample, &s_rms)) in synth.iter_mut().zip(&syn_env).enumerate() {
        if s_rms <= 1e-5 {
            continue;
        }
        let pos = (((idx as f64) + 0.5) / syn_denom * src_max).clamp(0.0, src_max);
        let lo = (pos.floor() as usize).min(src_env.len() - 1);
        let hi = (lo + 1).min(src_env.len() - 1);
        let frac = pos - (lo as f64);
        let ref_rms = src_env[lo] * (1.0 - frac) + src_env[hi] * frac;
        let gain = (ref_rms / s_rms).clamp(0.60, 1.65);
        *sample *= gain;
    }
}

fn moving_rms(buf: &[f64], half_w: usize) -> Vec<f64> {
    let n = buf.len();
    let mut prefix = vec![0.0_f64; n + 1];
    for (i, &v) in buf.iter().enumerate() {
        prefix[i + 1] = prefix[i] + v * v;
    }
    (0..n)
        .map(|i| {
            let lo = i.saturating_sub(half_w);
            let hi = (i + half_w + 1).min(n);
            let mean_sq = (prefix[hi] - prefix[lo]).max(0.0) / ((hi - lo).max(1) as f64);
            mean_sq.sqrt()
        })
        .collect()
}

fn compute_clamped_syn_period(
    t0_src: f64,
    sr_f: f64,
    target_f0_hz: &[f32],
    global_frac: f64,
    fallback_f0: f64,
) -> f64 {
    let min_f0 = f64::from(MIN_VOICED_F0_HZ);
    let max_f0 = f64::from(MAX_VOICED_F0_HZ);
    let f0_src = (sr_f / t0_src).clamp(min_f0, max_f0);
    let raw_f0_tgt = sample_target_f0_frac(target_f0_hz, global_frac, fallback_f0);
    let pitch_ratio = (raw_f0_tgt / f0_src).clamp(0.66, 1.52);
    let f0_eff = (f0_src * pitch_ratio).clamp(min_f0, max_f0);
    sr_f / f0_eff
}

fn emit_pre_boundary_ghosts(
    run_f64: &[f64],
    first_mark: f64,
    first_t0_src: f64,
    first_t_syn: f64,
    init_t0_syn: f64,
    acc: &mut [f64],
    win_sum: &mut [f64],
) {
    let half_w = first_t0_src.clamp(0.5 * init_t0_syn, 1.4 * first_t0_src);
    let mut ghost_syn = first_t_syn - init_t0_syn;
    let mut ghost_src = first_mark - first_t0_src;
    for _ in 0..3 {
        if ghost_syn + half_w <= 0.0 {
            break;
        }
        overlap_add_grain(run_f64, ghost_src, ghost_syn, half_w, acc, win_sum);
        ghost_syn -= init_t0_syn;
        ghost_src -= first_t0_src;
    }
}

fn nearest_mark_index(marks: &[usize], target: f64) -> usize {
    let pos = marks.partition_point(|&m| (m as f64) < target);
    if pos == 0 {
        0
    } else if pos >= marks.len() {
        marks.len() - 1
    } else {
        let d_left = (target - (marks[pos - 1] as f64)).abs();
        let d_right = ((marks[pos] as f64) - target).abs();
        if d_left <= d_right { pos - 1 } else { pos }
    }
}

fn overlap_add_grain(
    src: &[f64],
    src_center: f64,
    syn_center: f64,
    half_w: f64,
    acc: &mut [f64],
    win_sum: &mut [f64],
) {
    let out_len = acc.len();
    let n_start = (syn_center - half_w).ceil().max(0.0) as usize;
    let n_end = ((syn_center + half_w).floor() + 1.0)
        .max(0.0)
        .min(out_len as f64) as usize;
    if n_end <= n_start || half_w <= 1.0 {
        return;
    }

    for out_idx in n_start..n_end {
        let delta = (out_idx as f64) - syn_center;
        if delta.abs() >= half_w {
            continue;
        }
        let weight = f64::midpoint(1.0, (PI * delta / half_w).cos());
        let sample = sample_linear_zero_padded(src, src_center + delta);
        acc[out_idx] += weight * sample;
        win_sum[out_idx] += weight;
    }
}

#[inline]
fn sample_linear_zero_padded(src: &[f64], pos: f64) -> f64 {
    if pos < 0.0 || src.is_empty() {
        return 0.0;
    }
    let idx = pos.floor() as usize;
    if idx >= src.len() {
        return 0.0;
    }
    let frac = pos - (idx as f64);
    let s0 = src[idx];
    let s1 = if idx + 1 < src.len() {
        src[idx + 1]
    } else {
        0.0
    };
    s0 + (s1 - s0) * frac
}

/// Renders an unvoiced span via bit-exact PCM copy when ratio is within `0.92..=1.08`, or via
/// `WSOLA` (`16 ms` Hann window, `8 ms` hop, `±4 ms` max-cross-correlation lag search) otherwise.
fn render_unvoiced_wsola(src: &[f64], target_len: usize, sr: u32) -> Vec<f64> {
    if target_len == 0 {
        return Vec::new();
    }
    if src.is_empty() {
        return vec![0.0_f64; target_len];
    }
    if target_len == src.len() {
        return src.to_vec();
    }

    let ratio = (target_len as f64) / (src.len() as f64);
    if (0.92..=1.08).contains(&ratio) {
        if target_len < src.len() {
            let skip = (src.len() - target_len) / 2;
            return src[skip..(skip + target_len)].to_vec();
        }
        let extra = target_len - src.len();
        let xfade = extra.min(src.len() / 2).max(1);
        let tail_start = src.len().saturating_sub(extra + xfade);
        let mut out = src.to_vec();
        let search = ((f64::from(sr) * 0.002).round() as usize).min(src.len() / 4);
        wsola_append(&mut out, &src[tail_start..], xfade, search, false);
        out.resize(target_len, 0.0);
        return out;
    }

    if src.len() < 8 {
        return linear_stretch_f64(src, target_len);
    }

    let nominal_win = ((f64::from(sr) * 0.016).round() as usize) & !1;
    let win_len = nominal_win.min(src.len() & !1).max(8);
    let hop_syn = (win_len / 2).max(4);
    let search_max =
        ((f64::from(sr) * 0.004).round() as usize).min(src.len().saturating_sub(win_len) / 2);

    let hann: Vec<f64> = (0..win_len)
        .map(|idx| 0.5 * (1.0 - (TAU * ((idx as f64) + 0.5) / (win_len as f64)).cos()))
        .collect();

    let mut out = vec![0.0_f64; target_len];
    let mut win_sum = vec![0.0_f64; target_len];
    let max_src_start = src.len().saturating_sub(win_len);
    let mut prev_src_pos = 0usize;
    let mut out_pos = 0usize;
    let mut frame_idx = 0usize;

    while out_pos < target_len {
        let nom_src = if target_len > win_len && max_src_start > 0 {
            (((out_pos as f64) / ((target_len - win_len) as f64)) * (max_src_start as f64)).round()
                as usize
        } else {
            0
        }
        .min(max_src_start);

        let best_src = if frame_idx == 0 || search_max == 0 || max_src_start == 0 {
            nom_src
        } else {
            let nat_pos = prev_src_pos.saturating_add(hop_syn);
            if nat_pos + hop_syn <= src.len() {
                find_best_wsola_offset(
                    src,
                    &src[nat_pos..(nat_pos + hop_syn)],
                    nom_src,
                    search_max,
                    max_src_start,
                )
            } else {
                nom_src
            }
        };

        let copy_len = win_len.min(target_len - out_pos).min(src.len() - best_src);
        for offset in 0..copy_len {
            let weight = hann[offset];
            out[out_pos + offset] += weight * src[best_src + offset];
            win_sum[out_pos + offset] += weight;
        }

        prev_src_pos = best_src;
        out_pos = out_pos.saturating_add(hop_syn);
        frame_idx += 1;
    }

    for (sample, &weight) in out.iter_mut().zip(win_sum.iter()) {
        if weight > 1e-6 {
            *sample /= weight;
        }
    }
    out
}

fn find_best_wsola_offset(
    src: &[f64],
    template: &[f64],
    nom_src: usize,
    search_max: usize,
    max_src_start: usize,
) -> usize {
    let tpl_len = template.len();
    if tpl_len == 0 {
        return nom_src;
    }
    let lo = nom_src.saturating_sub(search_max);
    let hi = nom_src.saturating_add(search_max).min(max_src_start);
    let stride = (tpl_len / 32).max(1);

    let mut best_pos = nom_src;
    let mut best_corr = f64::NEG_INFINITY;
    for cand in lo..=hi {
        if cand + tpl_len > src.len() {
            break;
        }
        let corr = strided_normalized_dot(template, &src[cand..(cand + tpl_len)], stride);
        if corr > best_corr {
            best_corr = corr;
            best_pos = cand;
        }
    }

    let fine_lo = best_pos.saturating_sub(2).max(lo);
    let fine_hi = best_pos.saturating_add(2).min(hi);
    let mut refined_pos = best_pos;
    let mut refined_corr = f64::NEG_INFINITY;
    for cand in fine_lo..=fine_hi {
        if cand + tpl_len > src.len() {
            break;
        }
        let corr = normalized_dot(template, &src[cand..(cand + tpl_len)]);
        if corr > refined_corr {
            refined_corr = corr;
            refined_pos = cand;
        }
    }
    refined_pos
}

fn find_best_splice_alignment(
    dst: &[f64],
    src: &[f64],
    xfade: usize,
    search_samples: usize,
) -> (usize, usize) {
    let base_dst = dst.len() - xfade;
    let neg_max = search_samples.min(base_dst);
    let pos_max = search_samples.min(src.len().saturating_sub(xfade));
    let norm_denom = search_samples.max(1) as f64;

    let mut best_dst_start = base_dst;
    let mut best_src_start = 0usize;
    let mut best_score = normalized_dot(&dst[base_dst..(base_dst + xfade)], &src[..xfade]);

    let dst_tail_rms = slice_rms(&dst[base_dst..(base_dst + xfade)]);
    let src_head_rms = slice_rms(&src[..xfade]);
    if dst_tail_rms > 1e-5 && src_head_rms > 1e-5 {
        for neg_lag in 1..=neg_max {
            let dst_cand = base_dst - neg_lag;
            let score = normalized_dot(&dst[dst_cand..(dst_cand + xfade)], &src[..xfade])
                - 1e-4 * (neg_lag as f64 / norm_denom);
            if score > best_score {
                best_score = score;
                best_dst_start = dst_cand;
                best_src_start = 0;
            }
        }
        for pos_lag in 1..=pos_max {
            let score = normalized_dot(
                &dst[base_dst..(base_dst + xfade)],
                &src[pos_lag..(pos_lag + xfade)],
            ) - 1e-4 * (pos_lag as f64 / norm_denom);
            if score > best_score {
                best_score = score;
                best_dst_start = base_dst;
                best_src_start = pos_lag;
            }
        }
    }
    (best_dst_start, best_src_start)
}

fn linear_stretch_f64(src: &[f64], target_len: usize) -> Vec<f64> {
    if src.is_empty() || target_len == 0 {
        return vec![0.0_f64; target_len];
    }
    if src.len() == 1 {
        return vec![src[0]; target_len];
    }
    let max_pos = (src.len() - 1) as f64;
    let denom = (target_len - 1).max(1) as f64;
    (0..target_len)
        .map(|idx| {
            let pos = ((idx as f64) * max_pos / denom).clamp(0.0, max_pos);
            let lo = (pos.floor() as usize).min(src.len() - 1);
            let hi = (lo + 1).min(src.len() - 1);
            let frac = pos - (lo as f64);
            src[lo] + (src[hi] - src[lo]) * frac
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Utterance-level run stitching, F0 anchoring, breath & output finishing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct F0AnchorConfig {
    ref_f0: f32,
    bank_base_f0: f32,
    mean_qta_st: f32,
}

#[derive(Debug, Clone, Copy)]
struct PauseSynthesisConfig {
    ref_voiced_rms: f64,
    breath_level: f32,
    sr: u32,
}

fn build_f0_anchor_config(
    bank: &DiphoneBank,
    targets: &[TargetSegment],
    qta_contour: &QtaContour,
    profile: &SpeakerProfile,
) -> F0AnchorConfig {
    let ref_f0 = resolve_reference_f0_hz(bank, profile);
    let bank_base_f0 =
        if bank.meta.base_f0_hz.is_finite() && bank.meta.base_f0_hz >= MIN_VOICED_F0_HZ {
            bank.meta
                .base_f0_hz
                .clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ)
        } else {
            ref_f0
        };
    let mean_qta_st = compute_mean_voiced_qta_st(targets, qta_contour);
    F0AnchorConfig {
        ref_f0,
        bank_base_f0,
        mean_qta_st,
    }
}

fn resolve_reference_f0_hz(bank: &DiphoneBank, profile: &SpeakerProfile) -> f32 {
    let is_native_speaker = bank.meta.name == profile.name
        || profile.name.strip_prefix("clone:") == Some(bank.meta.name.as_str());
    let chosen = if is_native_speaker {
        bank.meta.base_f0_hz
    } else {
        profile.habits.base_f0_hz
    };
    if chosen.is_finite() && chosen >= MIN_VOICED_F0_HZ {
        chosen.clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ)
    } else if bank.meta.base_f0_hz.is_finite() && bank.meta.base_f0_hz >= MIN_VOICED_F0_HZ {
        bank.meta
            .base_f0_hz
            .clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ)
    } else {
        120.0
    }
}

const fn is_voiced_symbol(sym: DiphoneSymbol) -> bool {
    sym.is_vowel()
        || sym.is_nasal()
        || sym.is_liquid_glide()
        || matches!(
            sym,
            DiphoneSymbol::B
                | DiphoneSymbol::D
                | DiphoneSymbol::G
                | DiphoneSymbol::V
                | DiphoneSymbol::Dh
                | DiphoneSymbol::Z
                | DiphoneSymbol::Zh
                | DiphoneSymbol::Jh
        )
}

/// Computes the duration-weighted mean macro `QTA` pitch offset in semitones across all voiced
/// target segments so `QTA` intonation can be cleanly zero-meaned around the speaker's true `F0`.
fn compute_mean_voiced_qta_st(targets: &[TargetSegment], qta_contour: &QtaContour) -> f32 {
    let mut sum_st = 0.0_f64;
    let mut count = 0usize;

    for seg in targets {
        if !is_voiced_symbol(seg.symbol) {
            continue;
        }
        let dur = seg.duration_s();
        if dur <= 1e-4 {
            continue;
        }
        let n_steps = ((dur / FRAME_HOP_S).round() as usize).max(1);
        for step in 0..n_steps {
            let time_s = seg.start_s + dur * (((step as f32) + 0.5) / (n_steps as f32));
            let st = qta_contour.semitones_at(time_s);
            if st.is_finite() {
                sum_st += f64::from(st);
                count += 1;
            }
        }
    }

    if count == 0 {
        for seg in targets {
            if seg.symbol == DiphoneSymbol::Pau || seg.duration_s() <= 1e-4 {
                continue;
            }
            let mid = f32::midpoint(seg.start_s, seg.end_s);
            let st = qta_contour.semitones_at(mid);
            if st.is_finite() {
                sum_st += f64::from(st);
                count += 1;
            }
        }
    }

    if count > 0 {
        (sum_st / (count as f64)) as f32
    } else {
        0.0
    }
}

fn emit_leading_pause(
    out_core: &mut Vec<f64>,
    targets: &[TargetSegment],
    first_selected: &SelectedDiphone,
    total_dur_s: f32,
    cfg: PauseSynthesisConfig,
    rng: &mut Rng,
) {
    let lead_s = first_selected.start_s.max(0.0);
    let lead_samples = (f64::from(lead_s) * f64::from(cfg.sr)).round() as usize;
    if lead_samples == 0 {
        return;
    }
    let lead_is_breath = total_dur_s >= 3.0
        && targets
            .first()
            .is_some_and(|seg| seg.symbol == DiphoneSymbol::Pau && seg.is_breath);
    let pause_buf = synthesize_pause_or_breath_pcm(lead_samples, lead_is_breath, true, cfg, rng);
    out_core.extend_from_slice(&pause_buf);
}

fn emit_inter_clause_pause(
    out_core: &mut Vec<f64>,
    targets: &[TargetSegment],
    gap_start_s: f32,
    gap_end_s: f32,
    speech_since_breath_s: f32,
    cfg: PauseSynthesisConfig,
    rng: &mut Rng,
) -> bool {
    let gap_s = (gap_end_s - gap_start_s).max(0.0);
    let sr_f = f64::from(cfg.sr);
    let gap_samples = (f64::from(gap_s) * sr_f).round() as usize;
    let raw_is_breath = target_pau_is_breath(targets, gap_start_s, gap_end_s);
    let upcoming_span_s = upcoming_phrase_duration_s(targets, gap_end_s);
    let lungs_need_air = speech_since_breath_s >= 1.85 || upcoming_span_s >= 3.2;
    let gap_is_breath = raw_is_breath && lungs_need_air && gap_s >= 0.14;
    if gap_samples > 0 {
        let pause_buf = synthesize_pause_or_breath_pcm(gap_samples, gap_is_breath, false, cfg, rng);
        let fade = ((sr_f * 0.004).round() as usize).max(1);
        wsola_append(out_core, &pause_buf, fade, 0, false);
    }
    gap_is_breath
}

fn emit_trailing_pause(
    out_core: &mut Vec<f64>,
    selected: &[SelectedDiphone],
    total_dur_s: f32,
    pool_sr: u32,
) {
    let last_end_s = selected.last().map_or(0.0, |sel| sel.end_s);
    if total_dur_s > last_end_s + 0.5 * FRAME_HOP_S {
        let sr_f = f64::from(pool_sr);
        let tail_samples = (f64::from(total_dur_s - last_end_s) * sr_f).round() as usize;
        if tail_samples > 0 {
            let tail_buf = vec![0.0_f64; tail_samples];
            let fade = ((sr_f * 0.004).round() as usize).max(1);
            wsola_append(out_core, &tail_buf, fade, 0, false);
        }
    }
}

fn run_speech_duration_s(run: &[SelectedDiphone]) -> f32 {
    let mut dur = 0.0_f32;
    for sel in run {
        if sel.target_left != DiphoneSymbol::Pau {
            dur += sel.target_left_dur_s;
        }
        if sel.target_right != DiphoneSymbol::Pau {
            dur += sel.target_right_dur_s;
        }
    }
    dur
}

fn find_contiguous_run_end(
    bank: &DiphoneBank,
    selected: &[SelectedDiphone],
    run_start: usize,
) -> usize {
    let mut run_end = run_start;
    while run_end + 1 < selected.len() {
        let prev = &selected[run_end];
        let next = &selected[run_end + 1];
        let next_has_gap = next.start_s > prev.end_s + 0.5 * FRAME_HOP_S;
        if !next.is_contiguous_with_prev || next_has_gap {
            break;
        }
        let prev_u = &bank.units[prev.unit_index];
        let next_u = &bank.units[next.unit_index];
        if prev_u.frame_start.checked_add(u32::from(prev_u.frame_len)) != Some(next_u.frame_start) {
            break;
        }
        run_end += 1;
    }
    run_end
}

fn render_selected_run(
    bank: &DiphoneBank,
    pool: &WaveformPool,
    run: &[SelectedDiphone],
    qta_contour: &QtaContour,
    anchor: F0AnchorConfig,
) -> Option<Vec<f64>> {
    let first_u = &bank.units[run[0].unit_index];
    let last_u = &bank.units[run[run.len() - 1].unit_index];
    let pool_start = first_u.frame_start as usize;
    let pool_end = (last_u.frame_start as usize)
        .saturating_add(usize::from(last_u.frame_len))
        .min(bank.frame_pool.len());
    if pool_end <= pool_start {
        return None;
    }

    let run_frames = &bank.frame_pool[pool_start..pool_end];
    let run_pcm = pool.slice_for_frames(pool_start, pool_end - pool_start);
    if run_pcm.is_empty() || run_frames.is_empty() {
        return None;
    }

    let nat_len = run_frames.len();
    let unit_spans: Vec<(usize, usize, usize)> = run
        .iter()
        .map(|sel| {
            let unit = &bank.units[sel.unit_index];
            let u_start = (unit.frame_start as usize).saturating_sub(pool_start);
            let u_len = usize::from(unit.frame_len);
            let u_bound = u_start.saturating_add(usize::from(unit.boundary_frame).min(u_len));
            let u_end = u_start.saturating_add(u_len).min(nat_len);
            (u_start, u_bound.min(u_end), u_end)
        })
        .collect();
    let target_f0_hz = build_run_target_f0_hz(run_frames, &unit_spans, run, qta_contour, anchor);

    let nat_dur_s = ((nat_len as f32) * FRAME_HOP_S).max(FRAME_HOP_S);
    let tgt_dur_s: f32 = run
        .iter()
        .map(|sel| (sel.target_left_dur_s + sel.target_right_dur_s).max(FRAME_HOP_S))
        .sum();
    let raw_ratio = tgt_dur_s / nat_dur_s;
    // Natural recorded timing wins: only gentle stretching, none when close to natural.
    let mut ratio = if run[0].target_left.is_plosive()
        || run[0].target_right.is_plosive()
        || run[0].target_left.is_affricate()
        || run[0].target_right.is_affricate()
    {
        raw_ratio.clamp(0.92, 1.08)
    } else {
        raw_ratio.clamp(0.88, 1.15)
    };
    if (ratio - 1.0).abs() < 0.06 {
        ratio = 1.0;
    }

    let target_len_samples = ((run_pcm.len() as f64) * f64::from(ratio)).round().max(1.0) as usize;
    Some(render_run_psola(
        run_pcm,
        run_frames,
        &target_f0_hz,
        target_len_samples,
        pool.sample_rate,
        pool.hop_samples,
    ))
}

fn build_run_target_f0_hz(
    run_frames: &[AcousticFrame],
    unit_spans: &[(usize, usize, usize)],
    run: &[SelectedDiphone],
    qta_contour: &QtaContour,
    anchor: F0AnchorConfig,
) -> Vec<f32> {
    let nat_len = run_frames.len();
    let is_contiguous_run = run.len() >= 2;
    let run_med_f0 = median_voiced_f0(run_frames).unwrap_or(f64::from(anchor.bank_base_f0)) as f32;
    let native = (anchor.ref_f0 - anchor.bank_base_f0).abs() < 0.5;

    let mut macro_sum = 0.0_f32;
    let mut macro_cnt = 0usize;
    for (frame_idx, frame) in run_frames.iter().enumerate() {
        if is_voiced_frame(frame) {
            let target_t_s =
                map_run_target_time(unit_spans, run, nat_len, (frame_idx as f32) + 0.5);
            macro_sum +=
                (qta_contour.semitones_at(target_t_s) - anchor.mean_qta_st).clamp(-3.5, 3.5);
            macro_cnt += 1;
        }
    }
    let macro_mean_st = if macro_cnt > 0 {
        macro_sum / macro_cnt as f32
    } else {
        0.0
    };
    let nat_med_st = 12.0 * (run_med_f0 / anchor.bank_base_f0.max(1.0)).log2();
    let speaker_shift_st = 12.0 * (anchor.ref_f0 / anchor.bank_base_f0.max(1.0)).log2();

    let mut run_offset_st = (0.55 * (macro_mean_st - nat_med_st)).clamp(-2.2, 2.2);
    if native && run_offset_st.abs() < 0.65 {
        run_offset_st = 0.0;
    }
    let total_shift_st = if native {
        run_offset_st
    } else {
        speaker_shift_st + run_offset_st
    };
    let ratio_f0 = 2.0_f32.powf(total_shift_st / 12.0);
    let mut target_f0_hz = vec![0.0_f32; nat_len];
    for (frame_idx, frame) in run_frames.iter().enumerate() {
        if is_voiced_frame(frame) {
            target_f0_hz[frame_idx] =
                (frame.f0_hz * ratio_f0).clamp(MIN_VOICED_F0_HZ, MAX_VOICED_F0_HZ);
        }
    }
    let _ = is_contiguous_run;
    target_f0_hz
}

fn append_rendered_run(
    out_core: &mut Vec<f64>,
    rendered: &[f64],
    first_sel: &SelectedDiphone,
    run_start: usize,
    has_gap_before: bool,
    pool_sr: u32,
) {
    if out_core.is_empty() {
        out_core.extend_from_slice(rendered);
        return;
    }

    let sr_f = f64::from(pool_sr);
    if has_gap_before || run_start == 0 {
        let xfade = ((sr_f * 0.004).round() as usize).max(1);
        wsola_append(out_core, rendered, xfade, 0, false);
        return;
    }

    let is_stop_or_pause = first_sel.target_left == DiphoneSymbol::Pau
        || first_sel.target_left.is_plosive()
        || first_sel.target_left.is_affricate();
    let is_voiced_sonorant = first_sel.target_left.is_vowel()
        || first_sel.target_left.is_liquid_glide()
        || first_sel.target_left.is_nasal();
    if is_stop_or_pause {
        let xfade = ((sr_f * 0.0035).round() as usize).max(1);
        let search = ((sr_f * 0.0015).round() as usize).max(1);
        wsola_append(out_core, rendered, xfade, search, false);
    } else if is_voiced_sonorant {
        // ±7.5 ms lag search covers ±T0/2 down to 67 Hz so deep male vowels always phase-lock.
        let xfade = ((sr_f * 0.018).round() as usize).max(8);
        let search = ((sr_f * 0.0075).round() as usize).max(4);
        wsola_append(out_core, rendered, xfade, search, true);
    } else {
        let xfade = ((sr_f * 0.011).round() as usize).max(4);
        let search = ((sr_f * 0.0045).round() as usize).max(2);
        wsola_append(out_core, rendered, xfade, search, true);
    }
}

fn map_run_target_time(
    unit_spans: &[(usize, usize, usize)],
    run: &[SelectedDiphone],
    nat_len: usize,
    src_pos: f32,
) -> f32 {
    let clamped = src_pos.clamp(0.0, nat_len as f32);
    let mut slot_idx = unit_spans.len() - 1;
    for (idx, &(_, _, u_end)) in unit_spans.iter().enumerate() {
        if clamped < (u_end as f32) {
            slot_idx = idx;
            break;
        }
    }
    let (u_start, u_bound, u_end) = unit_spans[slot_idx];
    let sel = &run[slot_idx];
    if clamped < (u_bound as f32) {
        let half_len = u_bound.saturating_sub(u_start).max(1) as f32;
        let frac = ((clamped - (u_start as f32)) / half_len).clamp(0.0, 1.0);
        sel.start_s + (sel.boundary_s - sel.start_s).max(0.0) * frac
    } else {
        let half_len = u_end.saturating_sub(u_bound).max(1) as f32;
        let frac = ((clamped - (u_bound as f32)) / half_len).clamp(0.0, 1.0);
        sel.boundary_s + (sel.end_s - sel.boundary_s).max(0.0) * frac
    }
}

fn estimate_selected_voiced_rms(
    bank: &DiphoneBank,
    pool: &WaveformPool,
    selected: &[SelectedDiphone],
) -> f64 {
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for sel in selected {
        let unit = &bank.units[sel.unit_index];
        let frames = bank.frames_for_unit(unit);
        let pcm = pool.slice_for_frames(unit.frame_start as usize, usize::from(unit.frame_len));
        for (f_idx, frame) in frames.iter().enumerate() {
            if !is_voiced_frame(frame) || frame.log_energy < -8.5 {
                continue;
            }
            let s0 = f_idx.saturating_mul(pool.hop_samples);
            let s1 = s0.saturating_add(pool.hop_samples).min(pcm.len());
            for &sample in &pcm[s0..s1] {
                let val = f64::from(sample) * (1.0 / PCM_I16_SCALE);
                sum_sq += val * val;
                count += 1;
            }
        }
    }
    if count > 0 {
        (sum_sq / (count as f64)).sqrt().clamp(0.02, 0.45)
    } else {
        0.10
    }
}

fn target_pau_is_breath(targets: &[TargetSegment], gap_start_s: f32, gap_end_s: f32) -> bool {
    targets.iter().any(|seg| {
        seg.symbol == DiphoneSymbol::Pau
            && seg.is_breath
            && seg.end_s > gap_start_s + 1e-4
            && seg.start_s < gap_end_s - 1e-4
    })
}

fn upcoming_phrase_duration_s(targets: &[TargetSegment], from_s: f32) -> f32 {
    let mut dur = 0.0_f32;
    let mut started = false;
    for seg in targets {
        if seg.end_s <= from_s + 1e-4 {
            continue;
        }
        if seg.symbol == DiphoneSymbol::Pau {
            if started && seg.duration_s() >= 0.28 {
                break;
            }
            continue;
        }
        started = true;
        dur += seg.duration_s();
    }
    dur
}

/// Generates a quiet pause buffer, optionally embedding a subtle pink-filtered open-tract
/// inhalation swell on long lung-depleted inter-sentence gaps (purely aperiodic, zero buzz).
fn synthesize_pause_or_breath_pcm(
    gap_samples: usize,
    is_breath: bool,
    is_leading: bool,
    cfg: PauseSynthesisConfig,
    rng: &mut Rng,
) -> Vec<f64> {
    let mut buf = vec![0.0_f64; gap_samples];
    let sr_f = f64::from(cfg.sr);
    let min_gap = ((sr_f * 0.060).round() as usize).max(16);
    if !is_breath || cfg.breath_level <= 0.02 || gap_samples < min_gap {
        return buf;
    }

    let pre_onset =
        ((sr_f * if is_leading { 0.025 } else { 0.045 }).round() as usize).min(gap_samples / 3);
    let avail = gap_samples.saturating_sub(pre_onset);
    let min_breath = (sr_f * 0.050).round() as usize;
    if avail < min_breath {
        return buf;
    }
    let max_breath = (sr_f * if is_leading { 0.110 } else { 0.240 }).round() as usize;
    let wanted = if is_leading {
        avail.min(max_breath)
    } else {
        ((avail as f64) * 0.46).round() as usize
    };
    let breath_len = wanted.clamp(min_breath.min(avail), max_breath.min(avail));
    let start = gap_samples.saturating_sub(breath_len + pre_onset);

    let mut pink = PinkNoise::new();
    let hp_r = (-TAU * 380.0 / sr_f).exp();
    let lp_a = 1.0 - (-TAU * 2_500.0 / sr_f).exp();
    let f2_omega = TAU * (1_620.0_f64.min(0.42 * sr_f)) / sr_f;
    let f2_alpha = f2_omega.sin() / (2.0 * 2.6);
    let f2_inv_a0 = 1.0 / (1.0 + f2_alpha);
    let b0 = f2_alpha * f2_inv_a0;
    let b2 = -f2_alpha * f2_inv_a0;
    let a1 = (-2.0 * f2_omega.cos()) * f2_inv_a0;
    let a2 = (1.0 - f2_alpha) * f2_inv_a0;

    let mut raw = vec![0.0_f64; breath_len];
    let (mut prev_x, mut hp_y, mut lp_y) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
    for slot in &mut raw {
        let noise = f64::from(pink.next_sample(rng));
        hp_y = f64::midpoint(1.0, hp_r) * (noise - prev_x) + hp_r * hp_y;
        prev_x = noise;
        lp_y += lp_a * (hp_y - lp_y);
        let res = b0 * lp_y + z1;
        z1 = -a1 * res + z2;
        z2 = b2 * lp_y - a2 * res;
        *slot = 0.55 * lp_y + 0.45 * res;
    }

    let raw_rms = slice_rms(&raw).max(1e-6);
    let level_db =
        -26.5 + 4.5 * f64::from(cfg.breath_level - 0.35) + if is_leading { -3.5 } else { 0.0 };
    let target_peak_rms = cfg.ref_voiced_rms * 10.0_f64.powf(level_db / 20.0);
    let norm_gain = target_peak_rms / raw_rms;

    let breath_f = breath_len as f64;
    for (idx, &sample) in raw.iter().enumerate() {
        let phase = ((idx as f64) + 0.5) / breath_f;
        let env = (phase.powf(1.15) * (1.0 - phase).powf(1.55) / 0.145).clamp(0.0, 1.0);
        buf[start + idx] = sample * norm_gain * env;
    }
    buf
}

// ---------------------------------------------------------------------------
// 48-tap Blackman–Harris windowed-sinc resampler, DC blocker & soft limiter
// ---------------------------------------------------------------------------

#[inline]
fn sinc(val: f64) -> f64 {
    if val.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * val;
        px.sin() / px
    }
}

/// Symmetric 4-term minimum-sidelobe Blackman–Harris window on `norm_pos in [-1.0, 1.0]`.
#[inline]
fn blackman_harris_sym(norm_pos: f64) -> f64 {
    if norm_pos.abs() >= 1.0 {
        return 0.0;
    }
    let angle = PI * norm_pos;
    0.358_75
        + 0.488_29 * angle.cos()
        + 0.141_28 * (2.0 * angle).cos()
        + 0.011_68 * (3.0 * angle).cos()
}

/// 48-tap anti-aliased Blackman–Harris windowed-sinc resampler (`f64` precision), with fast
/// exact polyphase paths for canonical studio rate pairs (`32k -> 48k`, `16k -> 48k`,
/// `48k -> 32k`, `32k -> 16k`).
fn resample_windowed_sinc_f64(input: &[f64], src_sr: u32, dst_sr: u32) -> Vec<f64> {
    if input.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return input.to_vec();
    }
    if src_sr == FULLBAND_ANALYSIS_SR_HZ && dst_sr == 48_000 {
        return resample_polyphase_3_over_2(input);
    }
    if src_sr == ANALYSIS_SR_HZ && dst_sr == 48_000 {
        return resample_polyphase_3x(input);
    }
    if src_sr == 48_000 && dst_sr == FULLBAND_ANALYSIS_SR_HZ {
        return resample_polyphase_2_over_3(input);
    }
    if src_sr == FULLBAND_ANALYSIS_SR_HZ && dst_sr == ANALYSIS_SR_HZ {
        return resample_polyphase_half(input);
    }

    let safe_src_sr = src_sr.max(4_000);
    let safe_dst_sr = dst_sr.clamp(4_000, 384_000);
    let ratio = f64::from(safe_dst_sr) / f64::from(safe_src_sr);
    let max_out_len = input.len().saturating_mul(64).max(1);
    let out_len = (((input.len() as f64) * ratio).round().max(1.0) as usize).min(max_out_len);
    let cutoff = 0.95 * ratio.min(1.0);
    let half_taps = if ratio < 1.0 {
        (24.0 / ratio).ceil().clamp(24.0, 72.0) as usize
    } else {
        24usize
    };
    let half_f = half_taps as f64;
    let in_len = input.len();
    let mut out = vec![0.0_f64; out_len];

    for (out_idx, slot) in out.iter_mut().enumerate() {
        let src_pos = (out_idx as f64) / ratio;
        let center = src_pos.floor() as usize;
        let frac = src_pos - (center as f64);
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for tap in 0..(half_taps * 2) {
            let delta = ((tap + 1) as f64 - half_f) - frac;
            let norm_pos = delta / half_f;
            if norm_pos.abs() < 1.0 {
                let coeff = blackman_harris_sym(norm_pos) * sinc(cutoff * delta) * cutoff;
                w_sum += coeff;
                let pos = center + tap + 1;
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

fn build_polyphase_kernel<const HALF: usize, const TAPS: usize>(
    frac: f64,
    cutoff: f64,
) -> [f64; TAPS] {
    let mut coeffs = [0.0_f64; TAPS];
    let mut w_sum = 0.0_f64;
    for (tap, slot) in coeffs.iter_mut().enumerate() {
        let delta = ((tap + 1) as f64 - (HALF as f64)) - frac;
        let norm_pos = delta / (HALF as f64);
        let coeff = blackman_harris_sym(norm_pos) * sinc(cutoff * delta) * cutoff;
        *slot = coeff;
        w_sum += coeff;
    }
    if w_sum.abs() > 1e-12 {
        for coeff in &mut coeffs {
            *coeff /= w_sum;
        }
    }
    coeffs
}

fn resample_polyphase_3_over_2(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 24;
    const TAPS: usize = HALF * 2;
    let phases = [
        build_polyphase_kernel::<HALF, TAPS>(0.0, 0.96),
        build_polyphase_kernel::<HALF, TAPS>(2.0 / 3.0, 0.96),
        build_polyphase_kernel::<HALF, TAPS>(1.0 / 3.0, 0.96),
    ];
    let in_len = input.len();
    let out_len = ((in_len as f64) * 1.5).round().max(1.0) as usize;
    let mut out = vec![0.0_f64; out_len];
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let quot = out_idx / 3;
        let rem = out_idx % 3;
        let center = 2 * quot + usize::from(rem == 2);
        let coeffs = &phases[rem];
        let mut acc = 0.0_f64;
        for (tap, &coeff) in coeffs.iter().enumerate() {
            let pos = center + tap + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * coeff;
                }
            }
        }
        *slot = acc;
    }
    out
}

fn resample_polyphase_3x(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 24;
    const TAPS: usize = HALF * 2;
    let phases = [
        build_polyphase_kernel::<HALF, TAPS>(0.0, 0.95),
        build_polyphase_kernel::<HALF, TAPS>(1.0 / 3.0, 0.95),
        build_polyphase_kernel::<HALF, TAPS>(2.0 / 3.0, 0.95),
    ];
    let in_len = input.len();
    let mut out = vec![0.0_f64; in_len.saturating_mul(3)];
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let center = out_idx / 3;
        let coeffs = &phases[out_idx % 3];
        let mut acc = 0.0_f64;
        for (tap, &coeff) in coeffs.iter().enumerate() {
            let pos = center + tap + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * coeff;
                }
            }
        }
        *slot = acc;
    }
    out
}

fn resample_polyphase_2_over_3(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 36;
    const TAPS: usize = HALF * 2;
    let cutoff = 0.96 * (2.0 / 3.0);
    let phases = [
        build_polyphase_kernel::<HALF, TAPS>(0.0, cutoff),
        build_polyphase_kernel::<HALF, TAPS>(0.5, cutoff),
    ];
    let in_len = input.len();
    let out_len = ((in_len as f64) * (2.0 / 3.0)).round().max(1.0) as usize;
    let mut out = vec![0.0_f64; out_len];
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let quot = out_idx / 2;
        let rem = out_idx & 1;
        let center = 3 * quot + rem;
        let coeffs = &phases[rem];
        let mut acc = 0.0_f64;
        for (tap, &coeff) in coeffs.iter().enumerate() {
            let pos = center + tap + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * coeff;
                }
            }
        }
        *slot = acc;
    }
    out
}

fn resample_polyphase_half(input: &[f64]) -> Vec<f64> {
    const HALF: usize = 24;
    const TAPS: usize = HALF * 2;
    let coeffs = build_polyphase_kernel::<HALF, TAPS>(0.0, 0.475);
    let in_len = input.len();
    let out_len = ((in_len as f64) * 0.5).round().max(1.0) as usize;
    let mut out = vec![0.0_f64; out_len];
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let center = out_idx * 2;
        let mut acc = 0.0_f64;
        for (tap, &coeff) in coeffs.iter().enumerate() {
            let pos = center + tap + 1;
            if pos >= HALF {
                let idx = pos - HALF;
                if idx < in_len {
                    acc += input[idx] * coeff;
                }
            }
        }
        *slot = acc;
    }
    out
}

fn apply_edge_tapers(signal: &mut [f64], sr: u32) {
    let fade_len = ((f64::from(sr) * 0.002).round() as usize).min(signal.len() / 2);
    if fade_len == 0 {
        return;
    }
    let fade_f = fade_len as f64;
    let len = signal.len();
    for idx in 0..fade_len {
        let weight = 0.5 * (1.0 - (PI * ((idx as f64) + 0.5) / fade_f).cos());
        signal[idx] *= weight;
        signal[len - 1 - idx] *= weight;
    }
}

/// Applies a unity-passband `30 Hz` DC blocker and gentle `C¹` soft peak limiter (`<= 0.96`).
fn finalize_dc_and_limit(input: &[f64], sr: u32) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let pole = (-TAU * 30.0 / f64::from(sr.max(200))).exp();
    let gain = f64::midpoint(1.0, pole);
    let mut prev_x = 0.0_f64;
    let mut prev_y = 0.0_f64;
    let mut out = Vec::with_capacity(input.len());

    for &raw in input {
        let x_val = if raw.is_finite() { raw } else { 0.0 };
        let y_val = gain * (x_val - prev_x) + pole * prev_y;
        prev_x = x_val;
        prev_y = y_val;

        let abs_y = y_val.abs();
        let limited = if abs_y <= 0.88 {
            y_val
        } else {
            let excess = (abs_y - 0.88) / 0.08;
            y_val.signum() * (0.88 + 0.08 * excess.tanh())
        };
        out.push(limited.clamp(-0.96, 0.96) as f32);
    }
    out
}

// ---------------------------------------------------------------------------
// Small math utilities
// ---------------------------------------------------------------------------

#[inline]
fn slice_rms(slice: &[f64]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = slice.iter().map(|&v| v * v).sum();
    (sum_sq / (slice.len() as f64)).sqrt()
}

#[inline]
fn normalized_dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    let mut dot = 0.0_f64;
    let mut ea = 0.0_f64;
    let mut eb = 0.0_f64;
    for (&x_val, &y_val) in lhs.iter().zip(rhs.iter()) {
        dot += x_val * y_val;
        ea += x_val * x_val;
        eb += y_val * y_val;
    }
    let denom = (ea * eb).sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

#[inline]
fn strided_normalized_dot(lhs: &[f64], rhs: &[f64], stride: usize) -> f64 {
    let step = stride.max(1);
    let len = lhs.len().min(rhs.len());
    let mut dot = 0.0_f64;
    let mut ea = 0.0_f64;
    let mut eb = 0.0_f64;
    let mut idx = 0usize;
    while idx < len {
        let x_val = lhs[idx];
        let y_val = rhs[idx];
        dot += x_val * y_val;
        ea += x_val * x_val;
        eb += y_val * y_val;
        idx += step;
    }
    let denom = (ea * eb).sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

fn median_voiced_f0(frames: &[AcousticFrame]) -> Option<f64> {
    let mut f0s: Vec<f64> = frames
        .iter()
        .filter(|frame| is_voiced_frame(frame))
        .map(|frame| f64::from(frame.f0_hz))
        .collect();
    if f0s.is_empty() {
        return None;
    }
    f0s.sort_by(f64::total_cmp);
    let mid = f0s.len() / 2;
    if f0s.len() % 2 == 1 {
        Some(f0s[mid])
    } else {
        Some(f64::midpoint(f0s[mid - 1], f0s[mid]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustic_frame::{AP_BANDS, BankSpeakerMeta, MCEP_ORDER};
    use crate::diphone::DiphoneUnit;
    use crate::qta::PitchTarget;

    fn make_frame(voiced: bool, f0_hz: f32, log_energy: f32) -> AcousticFrame {
        AcousticFrame {
            mcep: [0.0; MCEP_ORDER],
            ap: if voiced {
                [0.05; AP_BANDS]
            } else {
                [1.0; AP_BANDS]
            },
            f0_hz: if voiced { f0_hz } else { 0.0 },
            log_energy,
            voiced,
            tilt_db: 0.0,
        }
    }

    /// Synthesizes a realistic glottal-pulse-excited multi-formant vowel wave (`f64`) at `sr`.
    fn synth_vowel_wave(
        sr: u32,
        n_samples: usize,
        f0_hz: f64,
        formants: &[(f64, f64, f64)],
    ) -> Vec<f64> {
        let sr_f = f64::from(sr);
        let t0 = sr_f / f0_hz;
        let ir_len = ((sr_f * 0.025).round() as usize).max(64);
        let mut ir = vec![0.0_f64; ir_len];
        for (idx, slot) in ir.iter_mut().enumerate() {
            let time_s = (idx as f64) / sr_f;
            let mut val = (-time_s * 1_400.0).exp() * 0.65;
            for &(fc, bw, amp) in formants {
                val += amp * (-PI * bw * time_s).exp() * (TAU * fc * time_s).cos();
            }
            *slot = val;
        }

        let mut out = vec![0.0_f64; n_samples];
        let mut gci = 0.35 * t0;
        while gci < (n_samples as f64) {
            let base = gci.round() as usize;
            for (offset, &imp) in ir.iter().enumerate() {
                if base + offset < n_samples {
                    out[base + offset] += imp;
                }
            }
            gci += t0;
        }
        let peak = out.iter().map(|val| val.abs()).fold(1e-6_f64, f64::max);
        let scale = 0.48 / peak;
        for sample in &mut out {
            *sample *= scale;
        }
        out
    }

    fn f64_to_i16_vec(samples: &[f64]) -> Vec<i16> {
        samples
            .iter()
            .map(|&s| (s * PCM_I16_SCALE).round().clamp(-32_768.0, 32_767.0) as i16)
            .collect()
    }

    fn make_sibilant_pcm(n_samples: usize, seed: u64) -> Vec<i16> {
        let mut rng = Rng::new(seed);
        let mut prev = 0.0_f64;
        let mut out = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            let white = f64::from(rng.next_bipolar());
            let hp = 0.14 * (white - prev);
            prev = white;
            out.push((hp * PCM_I16_SCALE).round().clamp(-32_768.0, 32_767.0) as i16);
        }
        out
    }

    /// Computes log-spectral distance (dB) between two equally long signals on a centered window.
    fn compute_lsd_db(sig_a: &[f64], sig_b: &[f64], sr: u32) -> f64 {
        let win_len = 1_024usize.min(sig_a.len()).min(sig_b.len());
        let start = (sig_a.len().min(sig_b.len()).saturating_sub(win_len)) / 2;
        let slice_a = &sig_a[start..(start + win_len)];
        let slice_b = &sig_b[start..(start + win_len)];
        let mut sum_sq = 0.0_f64;
        let mut bins = 0usize;
        let k_lo = ((120.0 * (win_len as f64) / f64::from(sr)).ceil() as usize).max(1);
        let k_hi = ((6_000.0 * (win_len as f64) / f64::from(sr)).floor() as usize).min(win_len / 2);

        for bin in k_lo..=k_hi {
            let (mut re_a, mut im_a, mut re_b, mut im_b) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let step = TAU * (bin as f64) / (win_len as f64);
            for idx in 0..win_len {
                let win = 0.5 * (1.0 - (TAU * ((idx as f64) + 0.5) / (win_len as f64)).cos());
                let (sin_v, cos_v) = (step * (idx as f64)).sin_cos();
                let va = slice_a[idx] * win;
                let vb = slice_b[idx] * win;
                re_a += va * cos_v;
                im_a -= va * sin_v;
                re_b += vb * cos_v;
                im_b -= vb * sin_v;
            }
            let db_a = 10.0 * (re_a * re_a + im_a * im_a + 1e-12).log10();
            let db_b = 10.0 * (re_b * re_b + im_b * im_b + 1e-12).log10();
            let diff = db_a - db_b;
            sum_sq += diff * diff;
            bins += 1;
        }
        (sum_sq / (bins.max(1) as f64)).sqrt()
    }

    /// Estimates fundamental frequency of a steady voiced segment via autocorrelation peak.
    fn estimate_f0_autocorr(sig: &[f64], sr: u32, f0_min: f64, f0_max: f64) -> f64 {
        let sr_f = f64::from(sr);
        let lag_min = (sr_f / f0_max).floor().max(8.0) as usize;
        let lag_max = (sr_f / f0_min).ceil().min((sig.len() / 2) as f64) as usize;
        let mut best_lag = lag_min;
        let mut best_val = f64::NEG_INFINITY;
        for lag in lag_min..=lag_max {
            let len = sig.len() - lag;
            let corr = normalized_dot(&sig[..len], &sig[lag..]);
            if corr > best_val {
                best_val = corr;
                best_lag = lag;
            }
        }
        sr_f / (best_lag as f64)
    }

    #[allow(clippy::too_many_lines)]
    fn build_demo_bank_and_pool(sr: u32, base_f0: f32) -> (DiphoneBank, WaveformPool) {
        let hop = (sr / 200) as usize;
        let make_vowel_frames = |count: usize, f0: f32| vec![make_frame(true, f0, -2.0); count];
        let u0_frames = [
            vec![make_frame(false, 0.0, -13.0); 3],
            make_vowel_frames(12, base_f0),
        ]
        .concat();
        let u1_frames = [
            make_vowel_frames(12, base_f0 + 2.0),
            vec![make_frame(false, 0.0, -3.5); 10],
        ]
        .concat();
        let u2_frames = [
            vec![make_frame(false, 0.0, -3.5); 10],
            make_vowel_frames(14, base_f0 - 1.5),
        ]
        .concat();
        let u3_frames = [
            make_vowel_frames(14, base_f0),
            vec![make_frame(false, 0.0, -13.0); 4],
        ]
        .concat();

        let u0 = DiphoneUnit::new(
            DiphoneSymbol::Pau,
            DiphoneSymbol::Aa,
            1,
            0,
            5,
            1,
            0,
            3,
            u0_frames,
        );
        let u1 = DiphoneUnit::new(
            DiphoneSymbol::Aa,
            DiphoneSymbol::S,
            1,
            0,
            1,
            1,
            1,
            12,
            u1_frames,
        );
        let u2 = DiphoneUnit::new(
            DiphoneSymbol::S,
            DiphoneSymbol::Iy,
            1,
            3,
            0,
            1,
            2,
            10,
            u2_frames,
        );
        let u3 = DiphoneUnit::new(
            DiphoneSymbol::Iy,
            DiphoneSymbol::Pau,
            2,
            5,
            0,
            2,
            0,
            14,
            u3_frames,
        );

        let meta = BankSpeakerMeta {
            name: String::from("skif_en"),
            is_female: false,
            base_f0_hz: base_f0,
            tract_length_cm: 17.5,
            sample_rate: sr,
            mean_mcep: [0.0; MCEP_ORDER],
        };
        let bank = DiphoneBank::from_units(meta, vec![u0, u1, u2, u3]);

        let mut pool_pcm: Vec<i16> = Vec::with_capacity(bank.frame_pool.len() * hop);
        pool_pcm.extend(std::iter::repeat_n(0_i16, 3 * hop));
        let aa_wave = synth_vowel_wave(
            sr,
            24 * hop,
            f64::from(base_f0),
            &[(730.0, 90.0, 0.9), (1_090.0, 110.0, 0.5)],
        );
        pool_pcm.extend(f64_to_i16_vec(&aa_wave));
        pool_pcm.extend(make_sibilant_pcm(20 * hop, 77));
        let iy1_wave = synth_vowel_wave(
            sr,
            14 * hop,
            f64::from(base_f0 - 1.5),
            &[(300.0, 75.0, 0.8), (2_250.0, 120.0, 0.6)],
        );
        pool_pcm.extend(f64_to_i16_vec(&iy1_wave));
        let iy2_wave = synth_vowel_wave(
            sr,
            14 * hop,
            f64::from(base_f0),
            &[(300.0, 75.0, 0.8), (2_250.0, 120.0, 0.6)],
        );
        pool_pcm.extend(f64_to_i16_vec(&iy2_wave));
        pool_pcm.extend(std::iter::repeat_n(0_i16, 4 * hop));

        let pool = WaveformPool::new(sr, pool_pcm);
        (bank, pool)
    }

    #[test]
    fn gwav_binary_roundtrip_and_bank_match() {
        let sr = FULLBAND_ANALYSIS_SR_HZ;
        let hop = (sr / 200) as usize;
        let f1 = vec![make_frame(true, 130.0, -2.0); 12];
        let f2 = vec![make_frame(true, 132.0, -2.1); 10];
        let u1 = DiphoneUnit::new(DiphoneSymbol::Pau, DiphoneSymbol::Aa, 1, 0, 1, 1, 0, 4, f1);
        let u2 = DiphoneUnit::new(DiphoneSymbol::Aa, DiphoneSymbol::Pau, 2, 0, 0, 1, 1, 5, f2);
        let meta = BankSpeakerMeta {
            name: String::from("skif_en"),
            is_female: false,
            base_f0_hz: 130.0,
            tract_length_cm: 17.5,
            sample_rate: sr,
            mean_mcep: [0.0; MCEP_ORDER],
        };
        let bank = DiphoneBank::from_units(meta, vec![u1, u2]);
        assert_eq!(bank.frame_pool.len(), 22);

        let total_samples = bank.frame_pool.len() * hop;
        let pcm: Vec<i16> = (0..total_samples)
            .map(|idx| (((idx as f64) * 0.13).sin() * 12_000.0).round() as i16)
            .collect();
        let pool = WaveformPool::new(sr, pcm.clone());
        assert_eq!(pool.hop_samples, 160);
        assert!(pool.matches_bank(&bank));

        let bytes = pool.save_to_bytes();
        assert_eq!(&bytes[..8], XWAV_MAGIC);
        let decoded = WaveformPool::load_from_bytes(&bytes).expect("valid .xwav should decode");
        assert_eq!(decoded, pool);
        let mut phonate_wave_bytes = bytes.clone();
        phonate_wave_bytes[..8].copy_from_slice(LEGACY_PWAV_MAGIC);
        let decoded_phonate = WaveformPool::load_from_bytes(&phonate_wave_bytes)
            .expect("legacy PHONWAVE should decode");
        assert_eq!(decoded_phonate, pool);
        let mut glottis_wave_bytes = bytes.clone();
        glottis_wave_bytes[..8].copy_from_slice(LEGACY_GWAV_MAGIC);
        let decoded_glottis = WaveformPool::load_from_bytes(&glottis_wave_bytes)
            .expect("legacy GLOTWAVE should decode");
        assert_eq!(decoded_glottis, pool);
        assert_eq!(
            companion_xwav_path("voices/skif_en.xbank"),
            "voices/skif_en.xwav"
        );
        assert_eq!(
            companion_xwav_path("voices/skif_en.gbank"),
            "voices/skif_en.xwav"
        );
        assert!(decoded.matches_bank(&bank));
        assert_eq!(decoded.slice_for_frames(4, 6), &pcm[(4 * hop)..(10 * hop)]);

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'?';
        assert!(WaveformPool::load_from_bytes(&bad_magic).is_err());
        assert!(WaveformPool::load_from_bytes(&bytes[..bytes.len() - 4]).is_err());

        let wrong_len = WaveformPool::new(sr, pcm[..(total_samples - hop)].to_vec());
        assert!(!wrong_len.matches_bank(&bank));
        let wrong_sr = WaveformPool::new(ANALYSIS_SR_HZ, vec![0; bank.frame_pool.len() * 80]);
        assert!(!wrong_sr.matches_bank(&bank));

        assert_eq!(
            companion_gwav_path("voices/skif_en.gbank"),
            "voices/skif_en.gwav"
        );
        assert_eq!(companion_gwav_path("voices/skif_en"), "voices/skif_en.gwav");

        let sine_48k: Vec<f32> = (0..4_800)
            .map(|idx| (0.5 * (TAU * 440.0 * f64::from(idx) / 48_000.0).sin()) as f32)
            .collect();
        let resampled_32k = resample_pcm_to_i16(&sine_48k, 48_000, 32_000);
        assert_eq!(resampled_32k.len(), 3_200);
        let rms = slice_rms(
            &resampled_32k[400..2_800]
                .iter()
                .map(|&s| f64::from(s) / PCM_I16_SCALE)
                .collect::<Vec<_>>(),
        );
        assert!(
            (rms - 0.5 / SQRT_2).abs() < 0.02,
            "unexpected resampled sine RMS: {rms}"
        );
    }

    #[test]
    fn gci_extraction_recovers_true_pitch_marks_on_synthetic_voiced_wave() {
        let sr = FULLBAND_ANALYSIS_SR_HZ;
        let hop = (sr / 200) as usize;
        let f0_true = 135.0_f64;
        let t0_true = f64::from(sr) / f0_true;

        let unvoiced_pad = 4 * hop;
        let voiced_len = 40 * hop;
        let vowel = synth_vowel_wave(
            sr,
            voiced_len,
            f0_true,
            &[
                (730.0, 90.0, 0.9),
                (1_120.0, 110.0, 0.55),
                (2_450.0, 150.0, 0.25),
            ],
        );
        let mut pcm = vec![0.0_f64; unvoiced_pad + voiced_len + unvoiced_pad];
        pcm[unvoiced_pad..(unvoiced_pad + voiced_len)].copy_from_slice(&vowel);

        let mut frames = Vec::with_capacity(48);
        frames.extend(std::iter::repeat_n(make_frame(false, 0.0, -13.0), 4));
        frames.extend(std::iter::repeat_n(
            make_frame(true, f0_true as f32, -2.0),
            40,
        ));
        frames.extend(std::iter::repeat_n(make_frame(false, 0.0, -13.0), 4));

        let marks = extract_gci_marks(&pcm, &frames, sr, hop);
        assert!(
            marks.len() >= 20,
            "expected >= 20 GCIs, got {}",
            marks.len()
        );
        assert!(marks.windows(2).all(|win| win[0] < win[1]));
        assert!(
            marks
                .iter()
                .all(|&m| m >= unvoiced_pad && m < unvoiced_pad + voiced_len)
        );

        let mut periods: Vec<f64> = marks
            .windows(2)
            .map(|win| (win[1] - win[0]) as f64)
            .collect();
        for &period in &periods[1..periods.len().saturating_sub(1)] {
            assert!(
                (period - t0_true).abs() <= 3.0,
                "period {period:.2} drifted from true T0 {t0_true:.2}"
            );
        }
        periods.sort_by(f64::total_cmp);
        let med_period = periods[periods.len() / 2];
        assert!(
            (med_period - t0_true).abs() <= 1.5,
            "median period {med_period:.2} vs true T0 {t0_true:.2}"
        );

        let inverted: Vec<f64> = pcm.iter().map(|&s| -s).collect();
        let inv_marks = extract_gci_marks(&inverted, &frames, sr, hop);
        assert!(inv_marks.len() >= 20);
        let inv_periods: Vec<f64> = inv_marks
            .windows(2)
            .map(|win| (win[1] - win[0]) as f64)
            .collect();
        for &period in &inv_periods[1..inv_periods.len().saturating_sub(1)] {
            assert!(
                (period - t0_true).abs() <= 3.0,
                "inverted-polarity period {period:.2} drifted from {t0_true:.2}"
            );
        }
    }

    #[test]
    fn td_psola_copy_and_pitch_shift_preserve_spectrum_and_stay_click_free() {
        let sr = FULLBAND_ANALYSIS_SR_HZ;
        let hop = (sr / 200) as usize;
        let n_frames = 56usize;
        let n_samples = n_frames * hop;
        let f0_src = 130.0_f64;

        let vowel = synth_vowel_wave(
            sr,
            n_samples,
            f0_src,
            &[
                (710.0, 85.0, 1.0),
                (1_100.0, 110.0, 0.6),
                (2_500.0, 140.0, 0.3),
            ],
        );
        let run_pcm = f64_to_i16_vec(&vowel);
        let run_frames = vec![make_frame(true, f0_src as f32, -2.0); n_frames];

        let copy_f0 = vec![f0_src as f32; n_frames];
        let copy_out = render_run_psola(&run_pcm, &run_frames, &copy_f0, n_samples, sr, hop);
        assert_eq!(copy_out.len(), n_samples);
        let lsd = compute_lsd_db(&vowel, &copy_out, sr);
        assert!(lsd < 0.5, "copy-synthesis LSD {lsd:.3} dB exceeded 0.5 dB");

        let shifted_f0_val = f0_src * 1.12;
        let shifted_f0 = vec![shifted_f0_val as f32; n_frames];
        let shifted_out = render_run_psola(&run_pcm, &run_frames, &shifted_f0, n_samples, sr, hop);
        assert_eq!(shifted_out.len(), n_samples);
        assert!(shifted_out.iter().all(|s| s.is_finite()));

        let interior = &shifted_out[1_600..(n_samples - 1_600)];
        let measured_f0 = estimate_f0_autocorr(interior, sr, 90.0, 220.0);
        let rel_err = ((measured_f0 - shifted_f0_val) / shifted_f0_val).abs();
        assert!(
            rel_err < 0.03,
            "shifted F0 {measured_f0:.2} Hz did not match target {shifted_f0_val:.2} Hz"
        );

        let max_src_diff = vowel
            .windows(2)
            .map(|win| (win[1] - win[0]).abs())
            .fold(0.0_f64, f64::max);
        let max_out_diff = interior
            .windows(2)
            .map(|win| (win[1] - win[0]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_out_diff <= max_src_diff * 2.2,
            "detected click in pitch-shifted PSOLA: max_out_diff={max_out_diff:.4} vs src={max_src_diff:.4}"
        );
    }

    #[test]
    fn wsola_phase_aligned_append_eliminates_out_of_phase_seam() {
        let sr = FULLBAND_ANALYSIS_SR_HZ;
        let sr_f = f64::from(sr);
        let seg_len = 3_840usize;
        let amp = 0.5_f64;

        let mut dst: Vec<f64> = (0..seg_len)
            .map(|idx| amp * (TAU * 120.0 * (idx as f64) / sr_f).sin())
            .collect();
        let src: Vec<f64> = (0..seg_len)
            .map(|idx| -amp * (TAU * 120.0 * ((seg_len + idx) as f64) / sr_f).sin())
            .collect();

        wsola_append(&mut dst, &src, 384, 160, true);

        let expected_step = amp * TAU * 120.0 / sr_f;
        let seam_lo = seg_len.saturating_sub(600);
        let seam_hi = (seg_len + 600).min(dst.len());
        let max_step = dst[seam_lo..seam_hi]
            .windows(2)
            .map(|win| (win[1] - win[0]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_step < expected_step * 2.0,
            "step discontinuity across WSOLA seam: {max_step:.5} vs smooth {expected_step:.5}"
        );

        let expected_rms = amp / SQRT_2;
        let period = (sr_f / 120.0).round() as usize;
        let mut pos = seam_lo;
        while pos + period <= seam_hi {
            let local_rms = slice_rms(&dst[pos..(pos + period)]);
            assert!(
                (local_rms - expected_rms).abs() < 0.04,
                "energy dip across WSOLA seam at {pos}: rms={local_rms:.4} vs expected={expected_rms:.4}"
            );
            pos += 32;
        }
    }

    #[test]
    fn synthesize_diphone_psola_renders_contiguous_and_spliced_utterance_cleanly() {
        let sr = FULLBAND_ANALYSIS_SR_HZ;
        let base_f0 = 132.0_f32;
        let (bank, pool) = build_demo_bank_and_pool(sr, base_f0);
        assert!(pool.matches_bank(&bank));

        let targets = vec![
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.0,
                end_s: 0.03,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 0.03,
                end_s: 0.15,
                stress_class: 1,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::S,
                start_s: 0.15,
                end_s: 0.25,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Iy,
                start_s: 0.25,
                end_s: 0.39,
                stress_class: 2,
                is_phrase_final: true,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.39,
                end_s: 0.45,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: false,
            },
        ];

        let (_selected, stats) = bank.select_units_viterbi_with_stats(&targets);
        assert_eq!(stats.contiguous_joins, 2);
        assert_eq!(stats.splice_count, 1);

        let qta = QtaContour::from_targets(
            vec![
                PitchTarget {
                    start_s: 0.0,
                    end_s: 0.22,
                    slope_st_per_s: 4.0,
                    intercept_st: -2.2,
                    lambda_hz: 18.0,
                },
                PitchTarget {
                    start_s: 0.22,
                    end_s: 0.45,
                    slope_st_per_s: -5.0,
                    intercept_st: -3.8,
                    lambda_hz: 18.0,
                },
            ],
            -3.0,
        );
        let mut profile = SpeakerProfile::neutral_male();
        profile.name = String::from("clone:skif_en");

        let audio = synthesize_diphone_psola(&bank, &pool, &targets, &qta, &profile, 48_000, 42);
        assert!(audio.len() > 14_000 && audio.len() < 30_000);
        assert!(audio.iter().all(|s| s.is_finite()));

        let peak = audio.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(peak > 0.08 && peak <= 0.96, "unexpected peak {peak}");

        let mean = audio.iter().map(|&s| f64::from(s)).sum::<f64>() / (audio.len() as f64);
        assert!(mean.abs() < 0.01, "DC offset too large: {mean}");

        // Verify zero-mean F0 anchoring preserved base_f0 (~132 Hz) despite -3.0 st QTA bias.
        let vowel_aa_48k: Vec<f64> = audio[2_400..6_800].iter().map(|&s| f64::from(s)).collect();
        let measured_f0 = estimate_f0_autocorr(&vowel_aa_48k, 48_000, 80.0, 220.0);
        assert!(
            ((measured_f0 - f64::from(base_f0)) / f64::from(base_f0)).abs() < 0.06,
            "zero-mean F0 anchoring drifted: measured {measured_f0:.1} Hz vs base {base_f0:.1} Hz"
        );
    }

    #[test]
    fn gwav_load_rejects_trailing_garbage_bytes() {
        let pool = WaveformPool::new(16_000, vec![0i16; 80]);
        let mut bytes = pool.save_to_bytes();
        bytes.push(0xAA);
        assert!(WaveformPool::load_from_bytes(&bytes).is_err());
    }

    #[test]
    fn parcor_lattice_analysis_and_synthesis_invert_to_machine_precision() {
        let sr = 16_000_u32;
        let order = 20usize;
        let n = 800usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                0.55 * (TAU * 115.0 * t).sin()
                    + 0.30 * (TAU * 710.0 * t).sin()
                    + 0.14 * (TAU * 1_240.0 * t).cos()
            })
            .collect();
        let hann: Vec<f64> = (0..320_u32)
            .map(|i| 0.5 * (1.0 - (TAU * (f64::from(i) + 0.5) / 320.0).cos()))
            .collect();
        let k0 = estimate_parcor_frame(&sig, 200, &hann, order);
        let k1 = estimate_parcor_frame(&sig, 600, &hann, order);
        let k_frames = [k0, k1];

        let mut ana_state = [0.0_f64; MAX_LPC_ORDER];
        let mut syn_state = [0.0_f64; MAX_LPC_ORDER];
        let mut max_err = 0.0_f64;
        for (i, &x) in sig.iter().enumerate() {
            let k = interp_parcor(&k_frames, (i as f64) / (n as f64), order);
            let res = lattice_analysis_step(x, &k, &mut ana_state, order);
            let x_hat = lattice_synthesis_step(res, &k, &mut syn_state, order);
            max_err = max_err.max((x - x_hat).abs());
        }
        assert!(
            max_err < 1e-12,
            "PARCOR analysis/synthesis must be exact algebraic inverses, max_err={max_err:e}"
        );
    }

    #[test]
    fn lpc_psola_preserves_formant_peak_under_five_semitone_pitch_shifts() {
        // Synthesize a resonant 1-formant + 2-formant vowel at F0 = 110 Hz, F1 = 720 Hz (B1 = 80 Hz).
        let sr = 16_000_u32;
        let hop = 80usize;
        let n_frames = 80usize;
        let n_samples = n_frames * hop;
        let f0_src = 110.0_f64;
        let f1_true = 720.0_f64;
        let bw1 = 85.0_f64;
        let r1 = (-PI * bw1 / f64::from(sr)).exp();
        let theta1 = TAU * f1_true / f64::from(sr);
        let a1 = -2.0 * r1 * theta1.cos();
        let a2 = r1 * r1;

        let mut pcm = vec![0i16; n_samples];
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        let period = (f64::from(sr) / f0_src).round() as usize;
        for (i, dst) in pcm.iter_mut().enumerate() {
            // Glottal-like bipolar impulse doublet once per period so GCI tracker locks cleanly.
            let phase = i % period;
            let exc = match phase {
                0 => 1.0,
                1 => -0.75,
                2 => -0.25,
                _ => 0.0,
            };
            let y = exc - a1 * z1 - a2 * z2;
            z2 = z1;
            z1 = y;
            *dst = (y * 2_400.0).clamp(-30_000.0, 30_000.0).round() as i16;
        }
        let frames: Vec<AcousticFrame> = (0..n_frames)
            .map(|_| AcousticFrame {
                mcep: [0.0; 40],
                ap: [0.05; 5],
                f0_hz: f0_src as f32,
                log_energy: -2.2,
                voiced: true,
                tilt_db: 0.0,
            })
            .collect();

        // Measure dominant spectral-envelope peak frequency via smoothed DFT band power (350..1350 Hz).
        let dominant_f1_hz = |sig: &[f64]| -> f64 {
            let mid = &sig[sig.len() / 4..(sig.len() * 3) / 4];
            let mut best_hz = 350.0_f64;
            let mut best_e = -1.0_f64;
            let mut probe_hz = 400.0_f64;
            while probe_hz <= 1_250.0 {
                // Average energy across a 130 Hz window around `probe_hz` so harmonic spacing washes out.
                let mut band_e = 0.0_f64;
                for off in [-50.0, -25.0, 0.0, 25.0, 50.0] {
                    let w = TAU * (probe_hz + off) / f64::from(sr);
                    let (mut re, mut im) = (0.0_f64, 0.0_f64);
                    for (n, &s) in mid.iter().enumerate() {
                        let ang = w * (n as f64);
                        re += s * ang.cos();
                        im -= s * ang.sin();
                    }
                    band_e += re * re + im * im;
                }
                if band_e > best_e {
                    best_e = band_e;
                    best_hz = probe_hz;
                }
                probe_hz += 15.0;
            }
            best_hz
        };

        let f0_up = (f0_src * 2.0_f64.powf(5.0 / 12.0)) as f32; // +5.0 st (~146.8 Hz; naive shift -> F1 = 961 Hz!)
        let f0_dn = (f0_src * 2.0_f64.powf(-4.5 / 12.0)) as f32; // -4.5 st (~84.8 Hz; naive shift -> F1 = 555 Hz!)

        let out_up = render_run_psola(&pcm, &frames, &vec![f0_up; n_frames], n_samples, sr, hop);
        let out_dn = render_run_psola(&pcm, &frames, &vec![f0_dn; n_frames], n_samples, sr, hop);

        let meas_f0_up = estimate_f0_autocorr(&out_up[1_000..5_000], sr, 70.0, 240.0);
        let meas_f0_dn = estimate_f0_autocorr(&out_dn[1_000..5_000], sr, 60.0, 200.0);
        assert!(
            ((meas_f0_up - f64::from(f0_up)) / f64::from(f0_up)).abs() < 0.07,
            "LPC-PSOLA +5 st pitch tracking error: got {meas_f0_up:.1} Hz vs {f0_up:.1} Hz"
        );
        assert!(
            ((meas_f0_dn - f64::from(f0_dn)) / f64::from(f0_dn)).abs() < 0.07,
            "LPC-PSOLA -4.5 st pitch tracking error: got {meas_f0_dn:.1} Hz vs {f0_dn:.1} Hz"
        );

        let f1_up = dominant_f1_hz(&out_up);
        let f1_dn = dominant_f1_hz(&out_dn);
        assert!(
            (f1_up - f1_true).abs() <= 95.0,
            "LPC-PSOLA +5 st shifted F1 instead of locking vocal tract: F1={f1_up:.0} Hz (true {f1_true:.0} Hz, naive 961 Hz)"
        );
        assert!(
            (f1_dn - f1_true).abs() <= 95.0,
            "LPC-PSOLA -4.5 st shifted F1 instead of locking vocal tract: F1={f1_dn:.0} Hz (true {f1_true:.0} Hz, naive 555 Hz)"
        );
    }
}
