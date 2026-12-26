//! Strictly non-AI Multisyn variable-length acoustic diphone bank (`.gbank` v2),
//! beam + contiguous-continuation Viterbi unit-selection dynamic programming, native
//! Praat `.TextGrid` / CMU Arctic `.lab` parsing, built-in pure-Rust HMM forced alignment,
//! and seamless Bark-cepstral concatenation engine.
//!
//! Operates directly on 5 ms [`AcousticFrame`] streams (`40` Bark-cepstral coefficients,
//! `5` D4C aperiodicity bands, dynamic `tilt_db`) and [`BankSpeakerMeta`] speaker
//! fingerprints from [`crate::acoustic_frame`], supporting both `16 kHz` wideband and
//! `32 kHz` fullband studio banks with:
//! - Contiguous shared `frame_pool` storage (`.gbank` v2, `89` bytes/frame, `17` bytes/unit)
//!   with exact non-overlapping single-cut geometry (`42%` plosive closure / `50%` continuant),
//! - Chain-preserving multi-variant pruning and pool compaction,
//! - Beam + `O(1)` contiguous-continuation Viterbi selection with a `-3.4` contiguous-run
//!   super-bonus and a 3-tier phonetic/bridge fallback ladder,
//! - Direct unbroken multi-phone / whole-word run stitching with gentle elastic scaling,
//!   overlap-aligned `C¹` boundary smoothing at true splices only, SR-aware open-tract
//!   inhalation breaths, and dynamic phrase-arc spectral tilt (`tilt_db`).

use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::OnceLock;

use crate::acoustic_frame::{
    ANALYSIS_SR_HZ, AP_BANDS, AcousticFrame, BankSpeakerMeta, FRAME_HOP_S, FULLBAND_ANALYSIS_SR_HZ,
    MCEP_ORDER,
};
use crate::profile::{SpeakerProfile, SpeakingHabits};
use crate::prosody::{
    Allophone, ArticulationPhase, DiphthongKind, Phoneme, ScheduledPhoneme, Utterance,
    schedule_utterance,
};
use crate::qta::QtaContour;
use crate::vocoder::{FULLBAND_SPEC_BINS, VOCODER_SPEC_BINS, log_spectrum_to_mcep_for_sr};

#[path = "diphone_lab.rs"]
mod diphone_lab;

pub use diphone_lab::{
    DiphoneSymbol, LabSegment, NUM_DIPHONE_PAIRS, NUM_DIPHONE_SYMBOLS, parse_alignment_file,
    parse_cmu_arctic_lab, parse_praat_textgrid,
};

/// Number of low-order Bark-cepstral (`mcep`) coefficients cached at each unit edge for
/// fast Viterbi spectral join scoring.
pub const JOIN_FEAT_DIM: usize = 12;

/// Binary magic header bytes identifying a `.xbank` XOVOX unit bank file.
pub const XBANK_MAGIC: &[u8; 8] = b"XOVXBANK";

/// Legacy binary magic header bytes accepted when reading `.pbank` files.
pub const LEGACY_PBANK_MAGIC: &[u8; 8] = b"PHONBANK";

/// Legacy binary magic header bytes accepted when reading pre-rename `.gbank` files.
pub const LEGACY_GBANK_MAGIC: &[u8; 8] = b"GLOTBANK";

/// Compatibility alias for [`XBANK_MAGIC`].
pub const PBANK_MAGIC: &[u8; 8] = XBANK_MAGIC;

/// Compatibility alias for [`XBANK_MAGIC`].
pub const GBANK_MAGIC: &[u8; 8] = XBANK_MAGIC;

/// Current binary format version for `.xbank` / `.pbank` / `.gbank` v2 contiguous frame-pool unit banks.
pub const XBANK_VERSION: u16 = 2;

/// Compatibility alias for [`XBANK_VERSION`].
pub const PBANK_VERSION: u16 = XBANK_VERSION;

/// Compatibility alias for [`XBANK_VERSION`].
pub const GBANK_VERSION: u16 = XBANK_VERSION;

/// Exact encoded byte size of one quantized [`AcousticFrame`] inside a `.gbank` v2 file
/// (`40 * i16` `mcep` + `5 * u8` `ap` + `u16` `f0_hz` + `i16` `log_energy` = `89` bytes).
pub const QUANTIZED_FRAME_BYTES: usize = MCEP_ORDER * 2 + AP_BANDS + 2 + 2;

/// Exact encoded byte size of one compact unit descriptor inside a `.gbank` v2 file (`17` bytes).
const UNIT_DESCRIPTOR_BYTES_V2: usize = 17;

/// Maximum retained frames per half-diphone during corpus harvesting (`200 ms` at `5 ms/frame`).
const MAX_HALF_FRAMES: usize = 40;

/// Maximum retained frames per half-diphone for plosives (`110 ms` at `5 ms/frame`).
const MAX_PLOSIVE_HALF_FRAMES: usize = 22;

/// Minimum retained frames per half-diphone during corpus harvesting (`10 ms`).
const MIN_HALF_FRAMES: usize = 2;

/// Maximum silence frames kept at the left edge of a `(Pau, X)` diphone (`15 ms`).
const MAX_LEFT_PAU_FRAMES: usize = 3;

/// Maximum silence frames kept at the right edge of an `(X, Pau)` diphone (`20 ms`).
const MAX_RIGHT_PAU_FRAMES: usize = 4;

/// Nominal overlap-crossfade width in frames across non-contiguous continuous joins (`25 ms`).
const CROSSFADE_FRAMES: usize = 5;

/// Number of low-order Bark-cepstral coefficients used by [`forced_align_utterance`].
const ALIGN_MCEP_DIMS: usize = 14;

/// Initial Viterbi beam width at step `0`.
const BEAM_INIT_CANDIDATES: usize = 40;

/// Maximum new non-continuation candidates injected per Viterbi step `t > 0`.
const BEAM_NEW_CANDIDATES: usize = 36;

/// Maximum active previous states whose `O(1)` contiguous successors are expanded per step.
const BEAM_MAX_PREV_EXPAND: usize = 64;

/// Internal concatenated frame paired with its source micro-`F0` offset, blend weight, and exact
/// mapped target-utterance timestamp so [`QtaContour`] pitch accents never drift from syllable edges.
#[derive(Debug, Clone, Copy)]
struct TrackSample {
    frame: AcousticFrame,
    micro_delta_st: f32,
    micro_f0_weight: f32,
    target_t_s: f32,
}

/// Quantization scale factor for Bark-cepstral coefficients (`1 / 256 ≈ 0.0039` log-mag).
const MCEP_Q_SCALE: f32 = 256.0;

/// Quantization scale factor for fundamental frequency (`1 / 32 ≈ 0.03125 Hz`).
const F0_Q_SCALE: f32 = 32.0;

/// Quantization scale factor for natural-log frame RMS energy (`1 / 1024 ≈ 0.0085 dB`).
const ENERGY_Q_SCALE: f32 = 1024.0;

/// Viterbi join-cost bonus awarded when two units are consecutive in the same recording.
/// Strongly prefers multi-phone / whole-word / whole-phrase unbroken human runs.
const CONTIGUOUS_JOIN_BONUS: f32 = -6.8;

/// Minimum voiced frequency threshold in Hz used when computing micro-`F0` statistics.
const MIN_VOICED_F0_HZ: f32 = 35.0;

/// Clamped maximum micro-`F0` deviation carried from a recorded human unit in semitones.
const MAX_MICRO_F0_ST: f32 = 1.5;

/// Blend weight applied to an isolated diphone's authentic micro-`F0` contour onto [`QtaContour`].
const MICRO_F0_BLEND: f32 = 0.55;

/// Stronger micro-`F0` blend weight applied inside unbroken contiguous multi-phone runs (`>= 2` units).
const CONTIGUOUS_MICRO_F0_BLEND: f32 = 0.72;

/// Grounded conversational macro-`F0` excursion scale applied to [`QtaContour`] deviations in
/// diphone mode so real human units never sound artificially sing-songy.
const MACRO_F0_EXCURSION_SCALE: f32 = 0.78;

/// Target phone segment produced from a scheduled `glottis` utterance for diphone selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetSegment {
    /// Collapsed CMU Arctic `ARPABET` symbol.
    pub symbol: DiphoneSymbol,
    /// Segment start time on the scheduled utterance timeline in seconds.
    pub start_s: f32,
    /// Segment end time on the scheduled utterance timeline in seconds.
    pub end_s: f32,
    /// Prosodic stress/boundary class (`0` = unstressed, `1` = stressed, `2` = phrase-final).
    pub stress_class: u8,
    /// `true` when this segment belongs to the final non-pause syllable before a pause or clause end.
    pub is_phrase_final: bool,
    /// `true` when this `Pau` segment included a scheduled inhalation breath.
    pub is_breath: bool,
}

impl TargetSegment {
    /// Duration of this target segment in seconds (non-negative).
    #[must_use]
    pub fn duration_s(self) -> f32 {
        (self.end_s - self.start_s).max(0.0)
    }
}

/// Maps a single scheduled `glottis` [`Phoneme`] + [`DiphthongKind`] to a [`DiphoneSymbol`].
const fn map_phoneme_to_diphone(phoneme: Phoneme, diphthong: DiphthongKind) -> DiphoneSymbol {
    match diphthong {
        DiphthongKind::Ai => return DiphoneSymbol::Ay,
        DiphthongKind::Au => return DiphoneSymbol::Aw,
        DiphthongKind::Ei => return DiphoneSymbol::Ey,
        DiphthongKind::Ou => return DiphoneSymbol::Ow,
        DiphthongKind::Oi => return DiphoneSymbol::Oy,
        DiphthongKind::None => {}
    }
    match phoneme {
        Phoneme::Silence | Phoneme::Breath => DiphoneSymbol::Pau,
        Phoneme::Ah => DiphoneSymbol::Aa,
        Phoneme::Ae => DiphoneSymbol::Ae,
        Phoneme::Uh => DiphoneSymbol::Ah,
        Phoneme::Aw => DiphoneSymbol::Ao,
        Phoneme::Schwa => DiphoneSymbol::Ax,
        Phoneme::Eh => DiphoneSymbol::Eh,
        Phoneme::Er => DiphoneSymbol::Er,
        Phoneme::Ih => DiphoneSymbol::Ih,
        Phoneme::Ee => DiphoneSymbol::Iy,
        Phoneme::Oh => DiphoneSymbol::Ow,
        Phoneme::Uu => DiphoneSymbol::Uh,
        Phoneme::Oo => DiphoneSymbol::Uw,
        Phoneme::M => DiphoneSymbol::M,
        Phoneme::N => DiphoneSymbol::N,
        Phoneme::Ng => DiphoneSymbol::Ng,
        Phoneme::L => DiphoneSymbol::L,
        Phoneme::R => DiphoneSymbol::R,
        Phoneme::W => DiphoneSymbol::W,
        Phoneme::Y => DiphoneSymbol::Y,
        Phoneme::F => DiphoneSymbol::F,
        Phoneme::V => DiphoneSymbol::V,
        Phoneme::Th => DiphoneSymbol::Th,
        Phoneme::Dh => DiphoneSymbol::Dh,
        Phoneme::S => DiphoneSymbol::S,
        Phoneme::Z => DiphoneSymbol::Z,
        Phoneme::Sh => DiphoneSymbol::Sh,
        Phoneme::Zh => DiphoneSymbol::Zh,
        Phoneme::H => DiphoneSymbol::Hh,
        Phoneme::P => DiphoneSymbol::P,
        Phoneme::B => DiphoneSymbol::B,
        Phoneme::T => DiphoneSymbol::T,
        Phoneme::D => DiphoneSymbol::D,
        Phoneme::K => DiphoneSymbol::K,
        Phoneme::G => DiphoneSymbol::G,
    }
}

/// Internal intermediate collapsed segment before final phrase-final stress tagging.
#[derive(Debug, Clone, Copy)]
struct RawTarget {
    symbol: DiphoneSymbol,
    start_s: f32,
    end_s: f32,
    stress: f32,
    clause_end_s: f32,
    is_breath: bool,
}

/// Converts a scheduled `glottis` [`Utterance`] and its [`ScheduledPhoneme`] timeline into
/// a collapsed [`TargetSegment`] stream in the 41-symbol CMU Arctic `ARPABET` inventory.
///
/// Specifically:
/// - Collapses multi-phase plosives (`Closure + Burst + Aspiration`, lenited, unreleased,
///   and glottalized stops) into a single `P/B/T/D/K/G` segment spanning the full closure
///   through release/aspiration.
/// - Fuses `AffricateStop(T) + AffricateFric(Sh)` into one [`DiphoneSymbol::Ch`] and
///   `AffricateStop(D) + AffricateFric(Zh)` into one [`DiphoneSymbol::Jh`].
/// - Maps native [`DiphthongKind`] trajectories (`Ai/Au/Ei/Ou/Oi` -> `Ay/Aw/Ey/Ow/Oy`) and
///   monophthongs (`Uh -> Ah`, `Uu -> Uh`, `Ee -> Iy`, `Oo -> Uw`, `Schwa -> Ax`, etc.).
/// - Collapses consecutive `Silence`/`Breath` entries into a single [`DiphoneSymbol::Pau`]
///   with `is_breath = true` if any breath occurred.
/// - Assigns `stress_class = 2` and `is_phrase_final = true` on the final non-pause syllable
///   preceding each pause or clause boundary, `1` when `stress >= 0.65`, and `0` otherwise.
#[must_use]
pub fn utterance_to_diphone_targets(
    utterance: &Utterance,
    scheduled: &[ScheduledPhoneme],
) -> Vec<TargetSegment> {
    let _ = utterance;
    if scheduled.is_empty() {
        return Vec::new();
    }

    let raw = collapse_scheduled_to_raw(scheduled);
    let is_final = mark_phrase_final_syllables(&raw);

    raw.into_iter()
        .zip(is_final)
        .map(|(seg, phrase_final)| {
            let stress_class = if seg.symbol == DiphoneSymbol::Pau {
                0
            } else if phrase_final {
                2
            } else {
                u8::from(seg.stress >= 0.65)
            };
            TargetSegment {
                symbol: seg.symbol,
                start_s: seg.start_s,
                end_s: seg.end_s,
                stress_class,
                is_phrase_final: seg.symbol != DiphoneSymbol::Pau && phrase_final,
                is_breath: seg.symbol == DiphoneSymbol::Pau && seg.is_breath,
            }
        })
        .collect()
}

fn collapse_scheduled_to_raw(scheduled: &[ScheduledPhoneme]) -> Vec<RawTarget> {
    let mut raw: Vec<RawTarget> = Vec::with_capacity(scheduled.len());
    let mut idx = 0usize;

    while idx < scheduled.len() {
        let cur = scheduled[idx];
        let start_s = if cur.start_s.is_finite() {
            cur.start_s
        } else {
            0.0
        };
        let mut end_s = if cur.end_s.is_finite() {
            cur.end_s.max(start_s)
        } else {
            start_s
        };
        let mut max_stress = cur.stress.clamp(0.0, 1.0);
        let mut clause_end_s = cur.clause_end_s;

        // 1. Fuse affricates: `AffricateStop(T/D)` (+ sub-phases) + `AffricateFric(Sh/Zh)`.
        if cur.allophone == Allophone::AffricateStop
            && matches!(cur.phoneme, Phoneme::T | Phoneme::D)
        {
            let (seg, next_idx) =
                consume_affricate_span(scheduled, idx, start_s, end_s, max_stress);
            push_raw_target(&mut raw, seg);
            idx = next_idx;
            continue;
        }

        // 2. Collapse multi-phase plosives (`Closure + Burst + Aspiration`, lenited, unreleased,
        //    and glottalized) of the same stop phoneme into one stop segment.
        if cur.phoneme.is_plosive() && cur.phase != ArticulationPhase::Normal {
            let mut next_idx = idx + 1;
            while next_idx < scheduled.len()
                && scheduled[next_idx].phoneme == cur.phoneme
                && scheduled[next_idx].allophone == cur.allophone
                && scheduled[next_idx].phase != ArticulationPhase::Closure
            {
                end_s = end_s.max(scheduled[next_idx].end_s);
                max_stress = max_stress.max(scheduled[next_idx].stress.clamp(0.0, 1.0));
                clause_end_s = scheduled[next_idx].clause_end_s;
                next_idx += 1;
            }
            push_raw_target(
                &mut raw,
                RawTarget {
                    symbol: map_phoneme_to_diphone(cur.phoneme, DiphthongKind::None),
                    start_s,
                    end_s,
                    stress: max_stress,
                    clause_end_s,
                    is_breath: false,
                },
            );
            idx = next_idx;
            continue;
        }

        // 3. Standard phoneme (vowels, diphthongs, fricatives, nasals, liquids, glides, pauses).
        let symbol = map_phoneme_to_diphone(cur.phoneme, cur.director.diphthong);
        push_raw_target(
            &mut raw,
            RawTarget {
                symbol,
                start_s,
                end_s,
                stress: max_stress,
                clause_end_s,
                is_breath: symbol == DiphoneSymbol::Pau && cur.phoneme == Phoneme::Breath,
            },
        );
        idx += 1;
    }

    raw
}

fn consume_affricate_span(
    scheduled: &[ScheduledPhoneme],
    idx: usize,
    start_s: f32,
    mut end_s: f32,
    mut max_stress: f32,
) -> (RawTarget, usize) {
    let cur = scheduled[idx];
    let mut clause_end_s = cur.clause_end_s;
    let expected_fric = if cur.phoneme == Phoneme::T {
        Phoneme::Sh
    } else {
        Phoneme::Zh
    };
    let mut next_idx = idx + 1;
    while next_idx < scheduled.len()
        && scheduled[next_idx].phoneme == cur.phoneme
        && scheduled[next_idx].allophone == Allophone::AffricateStop
        && scheduled[next_idx].phase != ArticulationPhase::Closure
    {
        end_s = end_s.max(scheduled[next_idx].end_s);
        max_stress = max_stress.max(scheduled[next_idx].stress.clamp(0.0, 1.0));
        clause_end_s = scheduled[next_idx].clause_end_s;
        next_idx += 1;
    }
    let mut fused_affricate = false;
    while next_idx < scheduled.len()
        && scheduled[next_idx].phoneme == expected_fric
        && scheduled[next_idx].allophone == Allophone::AffricateFric
    {
        fused_affricate = true;
        end_s = end_s.max(scheduled[next_idx].end_s);
        max_stress = max_stress.max(scheduled[next_idx].stress.clamp(0.0, 1.0));
        clause_end_s = scheduled[next_idx].clause_end_s;
        next_idx += 1;
    }
    let symbol = if fused_affricate {
        if cur.phoneme == Phoneme::T {
            DiphoneSymbol::Ch
        } else {
            DiphoneSymbol::Jh
        }
    } else {
        map_phoneme_to_diphone(cur.phoneme, DiphthongKind::None)
    };
    (
        RawTarget {
            symbol,
            start_s,
            end_s,
            stress: max_stress,
            clause_end_s,
            is_breath: false,
        },
        next_idx,
    )
}

fn mark_phrase_final_syllables(raw: &[RawTarget]) -> Vec<bool> {
    let mut is_final = vec![false; raw.len()];
    let mut cursor = 0usize;
    while cursor < raw.len() {
        if raw[cursor].symbol == DiphoneSymbol::Pau {
            cursor += 1;
            continue;
        }
        let phrase_start = cursor;
        let mut phrase_end = cursor;
        while phrase_end + 1 < raw.len()
            && raw[phrase_end + 1].symbol != DiphoneSymbol::Pau
            && (raw[phrase_end + 1].clause_end_s - raw[phrase_end].clause_end_s).abs() <= 1e-3
        {
            phrase_end += 1;
        }
        let final_syl_start = (phrase_start..=phrase_end)
            .rev()
            .find(|&k| raw[k].symbol.is_vowel())
            .unwrap_or(phrase_end);
        for slot in &mut is_final[final_syl_start..=phrase_end] {
            *slot = true;
        }
        cursor = phrase_end + 1;
    }
    is_final
}

fn push_raw_target(raw: &mut Vec<RawTarget>, item: RawTarget) {
    if item.symbol == DiphoneSymbol::Pau
        && let Some(prev) = raw.last_mut()
        && prev.symbol == DiphoneSymbol::Pau
    {
        prev.end_s = prev.end_s.max(item.end_s);
        prev.is_breath |= item.is_breath;
        return;
    }
    raw.push(item);
}

/// One harvested human diphone unit `(left -> right)` stored inside a [`DiphoneBank`].
///
/// Inside a finalized [`DiphoneBank`], acoustic frames live contiguously inside
/// [`DiphoneBank::frame_pool`] at `frame_start..frame_start + frame_len`, while [`Self::frames`]
/// stays empty for zero-duplication storage. [`Self::new`] temporarily stages `frames` until
/// [`DiphoneBank::from_units`] drains them into `frame_pool`.
#[derive(Debug, Clone, PartialEq)]
pub struct DiphoneUnit {
    /// Left phone symbol of the transition.
    pub left: DiphoneSymbol,
    /// Right phone symbol of the transition.
    pub right: DiphoneSymbol,
    /// Prosodic stress/boundary class (`0` = unstressed, `1` = stressed, `2` = phrase-final).
    pub stress_class: u8,
    /// Coarse 9-class phonetic context (`0..=8`) immediately preceding `left`.
    pub left_ctx: u8,
    /// Coarse 9-class phonetic context (`0..=8`) immediately following `right`.
    pub right_ctx: u8,
    /// Source corpus utterance ID (used for zero-join-cost contiguous-utterance bonus).
    pub utt_id: u16,
    /// Sequential segment index inside `utt_id` (`prev.seg_idx + 1 == cur.seg_idx` = contiguous).
    pub seg_idx: u16,
    /// Frame index offset inside `0..frame_len` where `left` transitions into `right`.
    pub boundary_frame: u16,
    /// Start frame offset inside [`DiphoneBank::frame_pool`].
    pub frame_start: u32,
    /// Number of 5 ms frames spanning this unit inside [`DiphoneBank::frame_pool`].
    pub frame_len: u16,
    /// Cached natural log-energy of the first frame in this unit.
    pub start_energy: f32,
    /// Cached natural log-energy of the final frame in this unit.
    pub end_energy: f32,
    /// Cached voicing flag of the first frame in this unit.
    pub start_voiced: bool,
    /// Cached voicing flag of the final frame in this unit.
    pub end_voiced: bool,
    /// Cached median voiced fundamental frequency in Hz (`0.0` when completely unvoiced).
    pub median_f0_hz: f32,
    /// Cached voiced fundamental frequency in Hz near unit start (`0.0` when unvoiced).
    pub start_f0_hz: f32,
    /// Cached voiced fundamental frequency in Hz near unit end (`0.0` when unvoiced).
    pub end_f0_hz: f32,
    /// Temporary staging buffer populated by [`Self::new`] and drained into
    /// [`DiphoneBank::frame_pool`] by [`DiphoneBank::from_units`]; empty in `.gbank` v2 banks.
    pub frames: Vec<AcousticFrame>,
    /// First [`JOIN_FEAT_DIM`] (`12`) `mcep` coefficients at unit start for fast Viterbi joins.
    pub start_feat: [f32; JOIN_FEAT_DIM],
    /// First [`JOIN_FEAT_DIM`] (`12`) `mcep` coefficients at unit end for fast Viterbi joins.
    pub end_feat: [f32; JOIN_FEAT_DIM],
    /// Per-hop `mcep` velocity (`Δmcep`) at unit start for `C¹` Viterbi spectral join scoring.
    pub start_delta_feat: [f32; JOIN_FEAT_DIM],
    /// Per-hop `mcep` velocity (`Δmcep`) at unit end for `C¹` Viterbi spectral join scoring.
    pub end_delta_feat: [f32; JOIN_FEAT_DIM],
}

impl DiphoneUnit {
    /// Constructs a [`DiphoneUnit`] with staged `frames` and caches edge join features and
    /// prosodic statistics. [`DiphoneBank::from_units`] drains `frames` into `frame_pool`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        left: DiphoneSymbol,
        right: DiphoneSymbol,
        stress_class: u8,
        left_ctx: u8,
        right_ctx: u8,
        utt_id: u16,
        seg_idx: u16,
        boundary_frame: u16,
        frames: Vec<AcousticFrame>,
    ) -> Self {
        let frame_len = frames.len().min(usize::from(u16::MAX)) as u16;
        let mut unit = Self {
            left,
            right,
            stress_class,
            left_ctx,
            right_ctx,
            utt_id,
            seg_idx,
            boundary_frame: boundary_frame.min(frame_len),
            frame_start: 0,
            frame_len,
            start_energy: -13.8,
            end_energy: -13.8,
            start_voiced: false,
            end_voiced: false,
            median_f0_hz: 0.0,
            start_f0_hz: 0.0,
            end_f0_hz: 0.0,
            frames: Vec::new(),
            start_feat: [0.0; JOIN_FEAT_DIM],
            end_feat: [0.0; JOIN_FEAT_DIM],
            start_delta_feat: [0.0; JOIN_FEAT_DIM],
            end_delta_feat: [0.0; JOIN_FEAT_DIM],
        };
        unit.refresh_cached_stats(&frames);
        unit.frames = frames;
        unit
    }

    #[allow(clippy::too_many_arguments)]
    fn from_pool_slice(
        left: DiphoneSymbol,
        right: DiphoneSymbol,
        stress_class: u8,
        left_ctx: u8,
        right_ctx: u8,
        utt_id: u16,
        seg_idx: u16,
        boundary_frame: u16,
        frame_start: u32,
        slice: &[AcousticFrame],
    ) -> Self {
        let frame_len = slice.len().min(usize::from(u16::MAX)) as u16;
        let mut unit = Self {
            left,
            right,
            stress_class,
            left_ctx,
            right_ctx,
            utt_id,
            seg_idx,
            boundary_frame: boundary_frame.min(frame_len),
            frame_start,
            frame_len,
            start_energy: -13.8,
            end_energy: -13.8,
            start_voiced: false,
            end_voiced: false,
            median_f0_hz: 0.0,
            start_f0_hz: 0.0,
            end_f0_hz: 0.0,
            frames: Vec::new(),
            start_feat: [0.0; JOIN_FEAT_DIM],
            end_feat: [0.0; JOIN_FEAT_DIM],
            start_delta_feat: [0.0; JOIN_FEAT_DIM],
            end_delta_feat: [0.0; JOIN_FEAT_DIM],
        };
        unit.refresh_cached_stats(slice);
        unit
    }

    fn refresh_cached_stats(&mut self, slice: &[AcousticFrame]) {
        self.start_feat = slice
            .first()
            .map_or([0.0; JOIN_FEAT_DIM], extract_join_feat);
        self.end_feat = slice.last().map_or([0.0; JOIN_FEAT_DIM], extract_join_feat);
        self.start_delta_feat = compute_edge_delta_feat(slice, true);
        self.end_delta_feat = compute_edge_delta_feat(slice, false);
        self.start_energy = slice.first().map_or(-13.8, |f| f.log_energy);
        self.end_energy = slice.last().map_or(-13.8, |f| f.log_energy);
        self.start_voiced = slice.first().is_some_and(|f| f.voiced);
        self.end_voiced = slice.last().is_some_and(|f| f.voiced);
        self.median_f0_hz = compute_median_voiced_f0_hz(slice).unwrap_or(0.0);
        self.start_f0_hz = compute_edge_voiced_f0_hz(slice, true);
        self.end_f0_hz = compute_edge_voiced_f0_hz(slice, false);
    }

    /// Total duration of this diphone unit in seconds.
    #[must_use]
    pub fn duration_s(&self) -> f32 {
        f32::from(self.frame_len) * FRAME_HOP_S
    }

    /// Natural log-energy of the first frame in this unit.
    #[must_use]
    pub const fn start_energy(&self) -> f32 {
        self.start_energy
    }

    /// Natural log-energy of the final frame in this unit.
    #[must_use]
    pub const fn end_energy(&self) -> f32 {
        self.end_energy
    }

    /// Voicing flag of the first frame in this unit.
    #[must_use]
    pub const fn start_voiced(&self) -> bool {
        self.start_voiced
    }

    /// Voicing flag of the final frame in this unit.
    #[must_use]
    pub const fn end_voiced(&self) -> bool {
        self.end_voiced
    }

    /// Returns the cached median voiced fundamental frequency in Hz across this unit's frames,
    /// returning `None` when no voiced frames exceed `MIN_VOICED_F0_HZ` (`40.0 Hz`).
    #[must_use]
    pub fn median_voiced_f0_hz(&self) -> Option<f32> {
        (self.median_f0_hz.is_finite() && self.median_f0_hz > MIN_VOICED_F0_HZ)
            .then_some(self.median_f0_hz)
    }
}

#[inline]
fn extract_join_feat(frame: &AcousticFrame) -> [f32; JOIN_FEAT_DIM] {
    std::array::from_fn(|k| frame.mcep[k])
}

fn compute_edge_delta_feat(slice: &[AcousticFrame], at_start: bool) -> [f32; JOIN_FEAT_DIM] {
    let n = slice.len();
    if n < 2 {
        return [0.0; JOIN_FEAT_DIM];
    }
    if at_start {
        if n >= 3 {
            std::array::from_fn(|k| 0.5 * (slice[2].mcep[k] - slice[0].mcep[k]))
        } else {
            std::array::from_fn(|k| slice[1].mcep[k] - slice[0].mcep[k])
        }
    } else if n >= 3 {
        std::array::from_fn(|k| 0.5 * (slice[n - 1].mcep[k] - slice[n - 3].mcep[k]))
    } else {
        std::array::from_fn(|k| slice[n - 1].mcep[k] - slice[n - 2].mcep[k])
    }
}

fn compute_edge_voiced_f0_hz(slice: &[AcousticFrame], at_start: bool) -> f32 {
    if at_start {
        for frame in slice.iter().take(2) {
            if frame.voiced && frame.f0_hz.is_finite() && frame.f0_hz > MIN_VOICED_F0_HZ {
                return frame.f0_hz;
            }
        }
    } else {
        for frame in slice.iter().rev().take(2) {
            if frame.voiced && frame.f0_hz.is_finite() && frame.f0_hz > MIN_VOICED_F0_HZ {
                return frame.f0_hz;
            }
        }
    }
    0.0
}

fn compute_median_voiced_f0_hz(frames: &[AcousticFrame]) -> Option<f32> {
    let mut f0s: Vec<f32> = frames
        .iter()
        .filter(|f| f.voiced && f.f0_hz.is_finite() && f.f0_hz > MIN_VOICED_F0_HZ)
        .map(|f| f.f0_hz)
        .collect();
    if f0s.is_empty() {
        return None;
    }
    f0s.sort_by(f32::total_cmp);
    let mid = f0s.len() / 2;
    if f0s.len() % 2 == 1 {
        Some(f0s[mid])
    } else {
        Some(f32::midpoint(f0s[mid - 1], f0s[mid]))
    }
}

/// Summary diagnostics describing unit-selection contiguity for a synthesized utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiphoneSelectStats {
    /// Total number of diphone units selected along the optimal Viterbi path.
    pub total_diphones: usize,
    /// Number of adjacent unit transitions satisfied by an unbroken contiguous corpus join.
    pub contiguous_joins: usize,
    /// Number of non-contiguous speech splice transitions (excluding inter-phrase pause gaps).
    pub splice_count: usize,
    /// Length (in diphones) of the longest unbroken contiguous run selected in this utterance.
    pub max_contiguous_run: usize,
}

/// One selected diphone unit along the globally optimal Viterbi synthesis path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedDiphone {
    /// Index into [`DiphoneBank::units`] of the selected [`DiphoneUnit`].
    pub unit_index: usize,
    /// Requested left phoneme symbol.
    pub target_left: DiphoneSymbol,
    /// Requested right phoneme symbol.
    pub target_right: DiphoneSymbol,
    /// Desired left-half duration in seconds.
    pub target_left_dur_s: f32,
    /// Desired right-half duration in seconds.
    pub target_right_dur_s: f32,
    /// Start time of this diphone on the target timeline in seconds.
    pub start_s: f32,
    /// Exact phoneme transition boundary time on the target timeline in seconds.
    pub boundary_s: f32,
    /// End time of this diphone on the target timeline in seconds.
    pub end_s: f32,
    /// Target cost incurred by selecting this unit at this step.
    pub target_cost: f32,
    /// Join cost from the previous selected unit (`0.0` at step 0, `-3.4` when contiguous).
    pub join_cost: f32,
    /// `true` when this unit directly follows the previous unit in the same source utterance.
    pub is_contiguous_with_prev: bool,
}

/// Multisyn variable-length acoustic diphone bank indexed for `O(1)` `(left, right)` pair lookup,
/// `O(1)` contiguous-successor expansion, zero-duplication `.gbank` v2 frame-pool storage,
/// beam Viterbi unit selection, and unbroken multi-phone run stitching.
#[derive(Debug, Clone, PartialEq)]
pub struct DiphoneBank {
    /// Physical reference metadata of the recorded human speaker.
    pub meta: BankSpeakerMeta,
    /// Shared contiguous pool of 5 ms [`AcousticFrame`] vectors referenced by [`Self::units`].
    pub frame_pool: Vec<AcousticFrame>,
    /// All multi-variant diphone units sorted by `(left, right, utt_id, seg_idx)`.
    pub units: Vec<DiphoneUnit>,
    /// `O(1)` index table (`41 * 41 = 1681` entries) mapping `pair_index` to `(start, end)`.
    pair_ranges: Vec<(u32, u32)>,
    /// `O(1)` contiguous-successor lookup aligned with [`Self::units`] (`u32::MAX` = none).
    contig_next: Vec<u32>,
    /// Optional source utterance excluded from unit selection (honest held-out evaluation).
    excluded_utt: Option<u16>,
}

impl DiphoneBank {
    /// Constructs a [`DiphoneBank`] from pre-harvested units, draining each unit's staged
    /// [`DiphoneUnit::frames`] seamlessly into the shared contiguous [`Self::frame_pool`],
    /// sorting units by `(left, right, utt_id, seg_idx)`, and building the `O(1)` `pair_ranges`
    /// and `contig_next` lookup tables.
    #[must_use]
    pub fn from_units(meta: BankSpeakerMeta, mut units: Vec<DiphoneUnit>) -> Self {
        // Order by source utterance & segment first so adjacent units from the same recording
        // are laid out contiguously inside `frame_pool`.
        units.sort_by_key(|u| (u.utt_id, u.seg_idx, u.left as u8, u.right as u8));
        let total_frames: usize = units.iter().map(|u| u.frames.len()).sum();
        let mut frame_pool = Vec::with_capacity(total_frames);
        for unit in &mut units {
            let staged = std::mem::take(&mut unit.frames);
            let start = frame_pool.len();
            let len = staged.len().min(usize::from(u16::MAX));
            frame_pool.extend_from_slice(&staged[..len]);
            unit.frame_start = start as u32;
            unit.frame_len = len as u16;
            unit.boundary_frame = unit.boundary_frame.min(unit.frame_len);
            unit.refresh_cached_stats(&frame_pool[start..(start + len)]);
        }
        Self::from_pool_and_units(meta, frame_pool, units)
    }

    fn from_pool_and_units(
        meta: BankSpeakerMeta,
        frame_pool: Vec<AcousticFrame>,
        mut units: Vec<DiphoneUnit>,
    ) -> Self {
        units.sort_by_key(|u| (u.left as u8, u.right as u8, u.utt_id, u.seg_idx));
        let mut pair_ranges = vec![(0_u32, 0_u32); NUM_DIPHONE_PAIRS];
        let mut cursor = 0usize;
        while cursor < units.len() {
            let left = units[cursor].left;
            let right = units[cursor].right;
            let start = cursor;
            while cursor < units.len() && units[cursor].left == left && units[cursor].right == right
            {
                cursor += 1;
            }
            let slot = DiphoneSymbol::pair_index(left, right);
            pair_ranges[slot] = (start as u32, cursor as u32);
        }
        let contig_next = build_contig_next(&units);
        Self {
            meta,
            frame_pool,
            units,
            pair_ranges,
            contig_next,
            excluded_utt: None,
        }
    }

    /// Returns the borrowed 5 ms [`AcousticFrame`] slice for `self.units[unit_index]` in `O(1)`.
    #[must_use]
    pub fn unit_frames(&self, unit_index: usize) -> &[AcousticFrame] {
        let Some(unit) = self.units.get(unit_index) else {
            return &[];
        };
        self.frames_for_unit(unit)
    }

    /// Returns the borrowed 5 ms [`AcousticFrame`] slice belonging to `unit` inside
    /// [`Self::frame_pool`] (falling back to `unit.frames` if staged outside a bank).
    #[must_use]
    pub fn frames_for_unit<'a>(&'a self, unit: &'a DiphoneUnit) -> &'a [AcousticFrame] {
        if !unit.frames.is_empty() {
            return &unit.frames;
        }
        let start = unit.frame_start as usize;
        let end = start.saturating_add(usize::from(unit.frame_len));
        if end <= self.frame_pool.len() {
            &self.frame_pool[start..end]
        } else {
            &[]
        }
    }

    /// Returns all candidate [`DiphoneUnit`]s for the exact ordered pair `(left, right)` in `O(1)`.
    #[must_use]
    pub fn units_for_pair(&self, left: DiphoneSymbol, right: DiphoneSymbol) -> &[DiphoneUnit] {
        let range = self.unit_indices_for_pair(left, right);
        &self.units[range]
    }

    /// Returns the index range inside [`Self::units`] for `(left, right)` in `O(1)`.
    #[must_use]
    pub fn unit_indices_for_pair(
        &self,
        left: DiphoneSymbol,
        right: DiphoneSymbol,
    ) -> std::ops::Range<usize> {
        let slot = DiphoneSymbol::pair_index(left, right);
        let (start, end) = self.pair_ranges.get(slot).copied().unwrap_or((0, 0));
        (start as usize)..(end as usize)
    }

    /// Returns the number of distinct `(left, right)` diphone pairs with at least one unit.
    #[must_use]
    pub fn covered_pair_count(&self) -> usize {
        self.pair_ranges
            .iter()
            .filter(|&&(start, end)| end > start)
            .count()
    }

    /// Harvests a Multisyn `.gbank` v2 [`DiphoneBank`] from aligned corpus utterances
    /// `(utt_id, lab_segments, acoustic_frames)` into a compact shared contiguous `frame_pool`.
    ///
    /// Uses single deterministic non-overlapping phone cut points (`42%` inside quiet plosive
    /// closures before release burst, `50%` on all other non-pause phones, `<= 3` / `<= 4`
    /// frames on `Pau` edges) so every adjacent diphone pair `(k, k+1)` and `(k+1, k+2)` in the
    /// same recording satisfies `prev.frame_start + prev.frame_len == cur.frame_start`.
    ///
    /// - Pass `max_variants_per_pair == 0` for unlimited full-corpus retention (keeping every
    ///   clean unit across the entire corpus).
    /// - Pass `max_variants_per_pair > 0` for chain-preserving diversity pruning that keeps
    ///   units connected to retained utterance neighbors first and compacts `frame_pool` to only
    ///   referenced frame spans.
    #[must_use]
    pub fn build_from_utterances(
        meta: BankSpeakerMeta,
        utterances: &[(u16, &[LabSegment], &[AcousticFrame])],
        max_variants_per_pair: usize,
    ) -> Self {
        let (avg_dur, avg_energy) = compute_corpus_symbol_stats(utterances);
        let total_raw_frames: usize = utterances.iter().map(|(_, _, f)| f.len()).sum();
        let mut raw_pool: Vec<AcousticFrame> = Vec::with_capacity(total_raw_frames);
        let mut buckets: Vec<Vec<HarvestedCandidate>> =
            (0..NUM_DIPHONE_PAIRS).map(|_| Vec::new()).collect();

        for &(utt_id, labs, frames) in utterances {
            if labs.len() < 2 || frames.is_empty() {
                continue;
            }
            let local_cands =
                harvest_utterance_candidates(utt_id, labs, frames, &avg_dur, &avg_energy);
            if local_cands.is_empty() {
                continue;
            }
            let utt_pool_offset = raw_pool.len() as u32;
            raw_pool.extend_from_slice(frames);
            for mut cand in local_cands {
                cand.unit.frame_start = cand.unit.frame_start.saturating_add(utt_pool_offset);
                let slot = DiphoneSymbol::pair_index(cand.unit.left, cand.unit.right);
                buckets[slot].push(cand);
            }
        }

        if utterances.len() >= 16 {
            purge_acoustic_outlier_candidates(&raw_pool, &mut buckets);
        }
        Self::finish_harvest(meta, &raw_pool, None, 0, buckets, max_variants_per_pair).0
    }

    /// Harvests a Multisyn `.gbank` v2 [`DiphoneBank`] exactly like
    /// [`Self::build_from_utterances`] while compacting each utterance's real recorded PCM
    /// (`hop_samples` samples per 5 ms frame at `meta.sample_rate`) in lockstep with
    /// `frame_pool`, returning `(bank, pcm)` with `pcm.len() == frame_pool.len() * hop_samples`.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn build_from_utterances_with_pcm(
        meta: BankSpeakerMeta,
        utterances: &[(u16, &[LabSegment], &[AcousticFrame], &[i16])],
        hop_samples: usize,
        max_variants_per_pair: usize,
    ) -> (Self, Vec<i16>) {
        let hop = hop_samples.max(1);
        let plain: Vec<(u16, &[LabSegment], &[AcousticFrame])> =
            utterances.iter().map(|&(id, l, f, _)| (id, l, f)).collect();
        let (avg_dur, avg_energy) = compute_corpus_symbol_stats(&plain);
        let total_raw_frames: usize = utterances.iter().map(|(_, _, f, _)| f.len()).sum();
        let mut raw_pool: Vec<AcousticFrame> = Vec::with_capacity(total_raw_frames);
        let mut raw_pcm: Vec<i16> = Vec::with_capacity(total_raw_frames.saturating_mul(hop));
        let mut buckets: Vec<Vec<HarvestedCandidate>> =
            (0..NUM_DIPHONE_PAIRS).map(|_| Vec::new()).collect();

        for &(utt_id, labs, frames, pcm) in utterances {
            if labs.len() < 2 || frames.is_empty() {
                continue;
            }
            let local_cands =
                harvest_utterance_candidates(utt_id, labs, frames, &avg_dur, &avg_energy);
            if local_cands.is_empty() {
                continue;
            }
            let utt_pool_offset = raw_pool.len() as u32;
            raw_pool.extend_from_slice(frames);
            let want = frames.len() * hop;
            let take = pcm.len().min(want);
            raw_pcm.extend_from_slice(&pcm[..take]);
            raw_pcm.resize(raw_pcm.len() + (want - take), 0);
            for mut cand in local_cands {
                cand.unit.frame_start = cand.unit.frame_start.saturating_add(utt_pool_offset);
                let slot = DiphoneSymbol::pair_index(cand.unit.left, cand.unit.right);
                buckets[slot].push(cand);
            }
        }

        if utterances.len() >= 16 {
            purge_acoustic_outlier_candidates(&raw_pool, &mut buckets);
        }
        Self::finish_harvest(
            meta,
            &raw_pool,
            Some(&raw_pcm),
            hop,
            buckets,
            max_variants_per_pair,
        )
    }

    fn finish_harvest(
        meta: BankSpeakerMeta,
        raw_pool: &[AcousticFrame],
        raw_pcm: Option<&[i16]>,
        hop_samples: usize,
        mut buckets: Vec<Vec<HarvestedCandidate>>,
        max_variants_per_pair: usize,
    ) -> (Self, Vec<i16>) {
        let mut retained: Vec<DiphoneUnit> = Vec::new();
        if max_variants_per_pair == 0 {
            for bucket in buckets {
                retained.extend(bucket.into_iter().map(|c| c.unit));
            }
        } else {
            // Process buckets from rarest to most frequent so frequent pairs prioritize units
            // that link contiguously to already-retained utterance neighbors.
            let mut order: Vec<usize> = (0..buckets.len())
                .filter(|&slot| !buckets[slot].is_empty())
                .collect();
            order.sort_by_key(|&slot| (buckets[slot].len(), slot));

            let mut retained_keys: HashSet<(u16, u16)> = HashSet::new();
            for slot in order {
                let bucket = std::mem::take(&mut buckets[slot]);
                let chosen = select_diverse_variants_chain_preserving(
                    bucket,
                    max_variants_per_pair,
                    &retained_keys,
                );
                for unit in &chosen {
                    retained_keys.insert((unit.utt_id, unit.seg_idx));
                }
                retained.extend(chosen);
            }
        }

        let (compact_pool, compact_pcm) =
            compact_frame_pool_with_pcm(raw_pool, raw_pcm, hop_samples, &mut retained);
        (
            Self::from_pool_and_units(meta, compact_pool, retained),
            compact_pcm,
        )
    }

    /// Excludes one source utterance (`utt_id`) from all future unit selection (or restores
    /// the full inventory with `None`) for honest held-out resynthesis evaluation.
    pub fn set_excluded_utterance(&mut self, utt_id: Option<u16>) {
        self.excluded_utt = utt_id;
    }

    /// Serializes this [`DiphoneBank`] into the compact binary `.gbank` v2 format
    /// (`89` bytes per unique [`AcousticFrame`] in `frame_pool` + `17` bytes per unit).
    #[must_use]
    pub fn save_to_bytes(&self) -> Vec<u8> {
        let est_bytes = 256
            + self.meta.name.len()
            + self.frame_pool.len() * QUANTIZED_FRAME_BYTES
            + self.units.len() * UNIT_DESCRIPTOR_BYTES_V2;
        let mut out = Vec::with_capacity(est_bytes);

        out.extend_from_slice(PBANK_MAGIC);
        out.extend_from_slice(&PBANK_VERSION.to_le_bytes());

        let mut name_end = self.meta.name.len().min(usize::from(u16::MAX));
        while name_end > 0 && !self.meta.name.is_char_boundary(name_end) {
            name_end -= 1;
        }
        let name_bytes = &self.meta.name.as_bytes()[..name_end];
        let name_len = name_bytes.len() as u16;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);

        let flags: u8 = u8::from(self.meta.is_female);
        out.push(flags);
        out.extend_from_slice(&self.meta.base_f0_hz.to_le_bytes());
        out.extend_from_slice(&self.meta.tract_length_cm.to_le_bytes());
        out.extend_from_slice(&self.meta.sample_rate.to_le_bytes());
        for &coeff in &self.meta.mean_mcep {
            out.extend_from_slice(&coeff.to_le_bytes());
        }

        let pool_len = self.frame_pool.len() as u32;
        out.extend_from_slice(&pool_len.to_le_bytes());
        for frame in &self.frame_pool {
            write_quantized_frame(&mut out, frame);
        }

        let unit_count = self.units.len() as u32;
        out.extend_from_slice(&unit_count.to_le_bytes());
        for unit in &self.units {
            let bound = unit.boundary_frame.min(unit.frame_len);
            out.push(unit.left as u8);
            out.push(unit.right as u8);
            out.push(unit.stress_class);
            out.push(unit.left_ctx);
            out.push(unit.right_ctx);
            out.extend_from_slice(&unit.utt_id.to_le_bytes());
            out.extend_from_slice(&unit.seg_idx.to_le_bytes());
            out.extend_from_slice(&bound.to_le_bytes());
            out.extend_from_slice(&unit.frame_start.to_le_bytes());
            out.extend_from_slice(&unit.frame_len.to_le_bytes());
        }

        out
    }

    /// Deserializes a [`DiphoneBank`] from binary `.gbank` v2 bytes, reconstructing all
    /// cached join features and prosodic edge statistics directly from `frame_pool`.
    ///
    /// # Errors
    /// Returns a descriptive error string when the magic header, version, metadata, frame pool,
    /// symbol discriminants, or unit ranges are invalid or truncated.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut rd = ByteReader::new(bytes);
        let magic = rd.read_bytes(8)?;
        if magic != XBANK_MAGIC && magic != LEGACY_PBANK_MAGIC && magic != LEGACY_GBANK_MAGIC {
            return Err(String::from(
                "invalid .xbank/.pbank/.gbank magic header (expected XOVXBANK, PHONBANK, or GLOTBANK)",
            ));
        }
        let version = rd.read_u16()?;
        if version != GBANK_VERSION {
            return Err(format!(
                "unsupported .gbank version {version} (expected {GBANK_VERSION})"
            ));
        }
        let meta = read_bank_meta_v2(&mut rd)?;

        let pool_len = rd.read_u32()? as usize;
        let pool_bytes = pool_len.saturating_mul(QUANTIZED_FRAME_BYTES);
        if pool_bytes > rd.remaining() {
            return Err(format!(
                "corrupt .gbank: declared frame_pool ({pool_len} frames = {pool_bytes} bytes) exceeds remaining {} bytes",
                rd.remaining()
            ));
        }
        let mut frame_pool = Vec::with_capacity(pool_len);
        for _ in 0..pool_len {
            frame_pool.push(read_quantized_frame(&mut rd)?);
        }

        let unit_count = rd.read_u32()? as usize;
        let unit_bytes = unit_count.saturating_mul(UNIT_DESCRIPTOR_BYTES_V2);
        if unit_bytes > rd.remaining() {
            return Err(format!(
                "corrupt .gbank: declared {unit_count} units ({unit_bytes} bytes) exceed remaining {} bytes",
                rd.remaining()
            ));
        }

        let mut units = Vec::with_capacity(unit_count);
        for unit_idx in 0..unit_count {
            units.push(read_unit_descriptor_v2(&mut rd, &frame_pool, unit_idx)?);
        }
        if rd.remaining() != 0 {
            return Err(format!(
                "corrupt .gbank: {} trailing bytes after unit table",
                rd.remaining()
            ));
        }

        Ok(Self::from_pool_and_units(meta, frame_pool, units))
    }

    /// Saves this [`DiphoneBank`] to a `.gbank` file on disk.
    ///
    /// # Errors
    /// Returns a formatted I/O error message if writing the file fails.
    pub fn save_to_file(&self, path: &str) -> Result<(), String> {
        let bytes = self.save_to_bytes();
        std::fs::write(path, bytes)
            .map_err(|err| format!("failed to write .gbank file '{path}': {err}"))
    }

    /// Loads a [`DiphoneBank`] from a `.gbank` file on disk.
    ///
    /// # Errors
    /// Returns a formatted error message if reading or decoding the `.gbank` file fails.
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|err| format!("failed to read .gbank file '{path}': {err}"))?;
        Self::load_from_bytes(&bytes)
    }

    /// Selects the globally lowest-cost sequence of [`DiphoneUnit`]s for `targets` via beam +
    /// `O(1)` contiguous-continuation Viterbi dynamic programming.
    ///
    /// Uses a 3-tier graceful fallback ladder (exact `(L, R)` -> close phonetic substitute ->
    /// half-bridging via `Ax` or `Pau` -> nearest available unit) while awarding a `-3.4`
    /// join-cost super-bonus to contiguous units from the same recording.
    #[must_use]
    pub fn select_units_viterbi(&self, targets: &[TargetSegment]) -> Vec<SelectedDiphone> {
        self.select_units_viterbi_with_stats(targets).0
    }

    /// Selects the optimal [`DiphoneUnit`] path via beam + contiguous-continuation Viterbi
    /// search and returns [`DiphoneSelectStats`] summarizing contiguous runs and splice counts.
    #[must_use]
    pub fn select_units_viterbi_with_stats(
        &self,
        targets: &[TargetSegment],
    ) -> (Vec<SelectedDiphone>, DiphoneSelectStats) {
        self.select_units_viterbi_internal(targets, None)
    }

    /// Selects the optimal [`DiphoneUnit`] path guided by [`QtaContour`] target fundamental
    /// frequency (`target_base_f0_hz`), preferring units recorded near the desired prosodic
    /// pitch register so downstream PSOLA / WORLD synthesis requires minimal pitch warping.
    #[must_use]
    pub fn select_units_viterbi_with_qta(
        &self,
        targets: &[TargetSegment],
        qta_contour: &QtaContour,
        target_base_f0_hz: f32,
    ) -> (Vec<SelectedDiphone>, DiphoneSelectStats) {
        self.select_units_viterbi_internal(targets, Some((qta_contour, target_base_f0_hz)))
    }

    fn select_units_viterbi_internal(
        &self,
        targets: &[TargetSegment],
        qta_guidance: Option<(&QtaContour, f32)>,
    ) -> (Vec<SelectedDiphone>, DiphoneSelectStats) {
        if self.units.is_empty() || targets.is_empty() {
            return (Vec::new(), DiphoneSelectStats::default());
        }
        let f0_guidance = qta_guidance.map(|(qta, req_base_f0)| {
            let bank_f0 =
                if self.meta.base_f0_hz.is_finite() && self.meta.base_f0_hz > MIN_VOICED_F0_HZ {
                    self.meta.base_f0_hz
                } else {
                    120.0
                };
            let anchor_f0 = if req_base_f0.is_finite() && req_base_f0 > MIN_VOICED_F0_HZ {
                let shift_st = (12.0 * (req_base_f0 / bank_f0).log2()).clamp(-6.0, 6.0);
                bank_f0 * 2.0_f32.powf(shift_st / 12.0)
            } else {
                bank_f0
            };
            let mean_qta_st = compute_mean_voiced_target_qta_st(targets, qta);
            (qta, anchor_f0, mean_qta_st)
        });
        let base_requests = build_target_requests_guided(targets, f0_guidance);
        if base_requests.is_empty() {
            return (Vec::new(), DiphoneSelectStats::default());
        }

        let mut requests: Vec<DiphoneRequest> = Vec::with_capacity(base_requests.len() + 4);
        let mut raw_pools: Vec<Vec<(usize, f32)>> = Vec::with_capacity(base_requests.len() + 4);
        for req in base_requests {
            self.resolve_request_with_fallback(req, &mut requests, &mut raw_pools);
        }
        if requests.is_empty() {
            return (Vec::new(), DiphoneSelectStats::default());
        }
        if let Some(ex) = self.excluded_utt {
            for pool in &mut raw_pools {
                if pool.iter().any(|&(i, _)| self.units[i].utt_id != ex) {
                    pool.retain(|&(i, _)| self.units[i].utt_id != ex);
                }
            }
        }

        let (active_pools, lattice) = self.run_viterbi_beam(&requests, &raw_pools);
        let selected = self.backtrack_viterbi_path(&requests, &active_pools, &lattice);
        let stats = compute_select_stats(&selected);
        (selected, stats)
    }

    /// Prunes mislabeled forced-alignment outlier units in place using Witt & Young (2000)
    /// Goodness-of-Pronunciation (`GOP`) diagonal-Gaussian core-frame models trained on this
    /// bank, keeping at least `min_variants_per_pair` units in every populated `(left, right)`
    /// bucket while leaving `frame_pool` offsets (and any paired `WaveformPool` alignment)
    /// strictly intact. Returns the number of pruned units.
    pub fn prune_gop_outliers(&mut self, min_variants_per_pair: usize) -> usize {
        if self.units.len() < 8 || self.frame_pool.is_empty() {
            return 0;
        }
        let prev_excluded = self.excluded_utt;
        let before = self.units.len();
        let mut buckets: Vec<Vec<HarvestedCandidate>> =
            (0..NUM_DIPHONE_PAIRS).map(|_| Vec::new()).collect();
        for unit in std::mem::take(&mut self.units) {
            let slot = DiphoneSymbol::pair_index(unit.left, unit.right);
            buckets[slot].push(HarvestedCandidate { unit, quality: 0.0 });
        }
        purge_acoustic_outlier_candidates_with_floor(
            &self.frame_pool,
            &mut buckets,
            min_variants_per_pair.max(1),
        );
        let mut retained: Vec<DiphoneUnit> = Vec::with_capacity(before);
        for bucket in buckets {
            retained.extend(bucket.into_iter().map(|c| c.unit));
        }
        let pruned = before.saturating_sub(retained.len());
        if pruned == 0 {
            retained.sort_by_key(|u| (u.left as u8, u.right as u8, u.utt_id, u.seg_idx));
            self.units = retained;
            return 0;
        }
        let pool = std::mem::take(&mut self.frame_pool);
        *self = Self::from_pool_and_units(self.meta.clone(), pool, retained);
        self.excluded_utt = prev_excluded;
        pruned
    }

    fn lookahead_bonus(&self, unit_idx: usize, step: usize, requests: &[DiphoneRequest]) -> f32 {
        let mut bonus = 0.0_f32;
        let mut cur_idx = unit_idx;
        for offset in 1..=2usize {
            let next_step = step + offset;
            if next_step >= requests.len() {
                break;
            }
            let prev_req = &requests[next_step - 1];
            let next_req = &requests[next_step];
            if next_req.start_s > prev_req.end_s + 0.5 * FRAME_HOP_S {
                break;
            }
            let next_u = self.contig_next[cur_idx];
            if next_u == u32::MAX {
                break;
            }
            let next_idx = next_u as usize;
            let u = &self.units[next_idx];
            if u.left == next_req.left && u.right == next_req.right {
                bonus += 3.6;
                cur_idx = next_idx;
            } else {
                break;
            }
        }
        bonus
    }

    fn top_k_candidates(
        &self,
        raw_pool: &[(usize, f32)],
        step: usize,
        requests: &[DiphoneRequest],
        limit: usize,
    ) -> Vec<(usize, f32)> {
        if raw_pool.len() <= limit {
            return raw_pool.to_vec();
        }
        let req = &requests[step];
        let mut scored: Vec<(usize, f32, f32)> = raw_pool
            .iter()
            .map(|&(unit_idx, fallback_pen)| {
                let t_cost = compute_target_cost(&self.units[unit_idx], req, fallback_pen);
                let rank_score = t_cost - self.lookahead_bonus(unit_idx, step, requests);
                (unit_idx, fallback_pen, rank_score)
            })
            .collect();
        let cmp = |a: &(usize, f32, f32), b: &(usize, f32, f32)| {
            a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0))
        };
        if limit < scored.len() {
            scored.select_nth_unstable_by(limit, cmp);
            scored.truncate(limit);
        }
        scored.sort_by(cmp);
        scored.into_iter().map(|(idx, pen, _)| (idx, pen)).collect()
    }

    #[allow(clippy::too_many_lines)]
    fn run_viterbi_beam(
        &self,
        requests: &[DiphoneRequest],
        raw_pools: &[Vec<(usize, f32)>],
    ) -> (Vec<Vec<(usize, f32)>>, ViterbiLattice) {
        let steps = requests.len();
        let mut active_pools: Vec<Vec<(usize, f32)>> = Vec::with_capacity(steps);
        let mut dp_costs: Vec<Vec<f32>> = Vec::with_capacity(steps);
        let mut dp_target_costs: Vec<Vec<f32>> = Vec::with_capacity(steps);
        let mut dp_join_costs: Vec<Vec<f32>> = Vec::with_capacity(steps);
        let mut backptr: Vec<Vec<usize>> = Vec::with_capacity(steps);

        let pool0 = self.top_k_candidates(&raw_pools[0], 0, requests, BEAM_INIT_CANDIDATES);
        let t0_targets: Vec<f32> = pool0
            .iter()
            .map(|&(unit_idx, fallback_pen)| {
                compute_target_cost(&self.units[unit_idx], &requests[0], fallback_pen)
            })
            .collect();
        dp_costs.push(t0_targets.clone());
        dp_target_costs.push(t0_targets);
        dp_join_costs.push(vec![0.0; pool0.len()]);
        backptr.push(vec![0; pool0.len()]);
        active_pools.push(pool0);

        for step in 1..steps {
            let cur_req = &requests[step];
            let prev_req = &requests[step - 1];
            let has_pause_gap = cur_req.start_s > prev_req.end_s + 0.5 * FRAME_HOP_S;
            let prev_pool = &active_pools[step - 1];
            let prev_dp = &dp_costs[step - 1];

            // Build `cur_pool` = ALL O(1) matching contiguous successors of the active beam
            // PLUS top `BEAM_NEW_CANDIDATES` lowest target-cost units from `raw_pools[step]`.
            let mut cur_pool: Vec<(usize, f32)> = Vec::with_capacity(BEAM_NEW_CANDIDATES + 32);
            if !has_pause_gap {
                let mut prev_slots: Vec<usize> = (0..prev_pool.len()).collect();
                if prev_slots.len() > BEAM_MAX_PREV_EXPAND {
                    let cmp_dp = |&a: &usize, &b: &usize| {
                        prev_dp[a].total_cmp(&prev_dp[b]).then_with(|| a.cmp(&b))
                    };
                    prev_slots.select_nth_unstable_by(BEAM_MAX_PREV_EXPAND, cmp_dp);
                    prev_slots.truncate(BEAM_MAX_PREV_EXPAND);
                    prev_slots.sort_by(cmp_dp);
                }
                for prev_slot in prev_slots {
                    let prev_unit_idx = prev_pool[prev_slot].0;
                    let next_u = self.contig_next[prev_unit_idx];
                    if next_u != u32::MAX {
                        let next_idx = next_u as usize;
                        let u = &self.units[next_idx];
                        if u.left == cur_req.left
                            && u.right == cur_req.right
                            && self.excluded_utt != Some(u.utt_id)
                            && !cur_pool.iter().any(|&(idx, _)| idx == next_idx)
                        {
                            cur_pool.push((next_idx, 0.0_f32));
                        }
                    }
                }
            }

            let top_new =
                self.top_k_candidates(&raw_pools[step], step, requests, BEAM_NEW_CANDIDATES);
            for (u_idx, pen) in top_new {
                if !cur_pool.iter().any(|&(idx, _)| idx == u_idx) {
                    cur_pool.push((u_idx, pen));
                }
            }

            let mut cur_costs = Vec::with_capacity(cur_pool.len());
            let mut cur_targets = Vec::with_capacity(cur_pool.len());
            let mut cur_joins = Vec::with_capacity(cur_pool.len());
            let mut cur_prev = Vec::with_capacity(cur_pool.len());

            for &(cur_unit_idx, fallback_pen) in &cur_pool {
                let cur_unit = &self.units[cur_unit_idx];
                let t_cost = compute_target_cost(cur_unit, cur_req, fallback_pen);
                let mut best_total = f32::INFINITY;
                let mut best_join = 0.0_f32;
                let mut best_prev_slot = 0usize;

                for (prev_slot, &(prev_unit_idx, _)) in prev_pool.iter().enumerate() {
                    let j_cost = if has_pause_gap {
                        0.0
                    } else {
                        compute_join_cost(&self.units[prev_unit_idx], cur_unit)
                    };
                    let total = prev_dp[prev_slot] + j_cost + t_cost;
                    if total < best_total {
                        best_total = total;
                        best_join = j_cost;
                        best_prev_slot = prev_slot;
                    }
                }
                cur_costs.push(best_total);
                cur_targets.push(t_cost);
                cur_joins.push(best_join);
                cur_prev.push(best_prev_slot);
            }

            dp_costs.push(cur_costs);
            dp_target_costs.push(cur_targets);
            dp_join_costs.push(cur_joins);
            backptr.push(cur_prev);
            active_pools.push(cur_pool);
        }

        (
            active_pools,
            ViterbiLattice {
                dp_costs,
                dp_target_costs,
                dp_join_costs,
                backptr,
            },
        )
    }

    fn backtrack_viterbi_path(
        &self,
        requests: &[DiphoneRequest],
        pools: &[Vec<(usize, f32)>],
        lattice: &ViterbiLattice,
    ) -> Vec<SelectedDiphone> {
        let steps = requests.len();
        let mut best_last = 0usize;
        let mut best_last_cost = f32::INFINITY;
        for (slot, &cost) in lattice.dp_costs[steps - 1].iter().enumerate() {
            if cost < best_last_cost {
                best_last_cost = cost;
                best_last = slot;
            }
        }

        let mut chosen_slots = vec![0usize; steps];
        chosen_slots[steps - 1] = best_last;
        for step in (1..steps).rev() {
            chosen_slots[step - 1] = lattice.backptr[step][chosen_slots[step]];
        }

        let mut selected = Vec::with_capacity(steps);
        for step in 0..steps {
            let slot = chosen_slots[step];
            let unit_index = pools[step][slot].0;
            let req = &requests[step];
            let is_contiguous_with_prev = if step == 0 {
                false
            } else {
                let prev_req = &requests[step - 1];
                let has_pause_gap = req.start_s > prev_req.end_s + 0.5 * FRAME_HOP_S;
                let prev_unit = &self.units[pools[step - 1][chosen_slots[step - 1]].0];
                !has_pause_gap && is_contiguous_pair(prev_unit, &self.units[unit_index])
            };
            selected.push(SelectedDiphone {
                unit_index,
                target_left: req.left,
                target_right: req.right,
                target_left_dur_s: req.target_left_dur_s,
                target_right_dur_s: req.target_right_dur_s,
                start_s: req.start_s,
                boundary_s: req.boundary_s,
                end_s: req.end_s,
                target_cost: lattice.dp_target_costs[step][slot],
                join_cost: lattice.dp_join_costs[step][slot],
                is_contiguous_with_prev,
            });
        }
        selected
    }

    /// Synthesizes a smooth 5 ms-hop [`AcousticFrame`] track for `targets` via Multisyn
    /// contiguous multi-phone / whole-word run direct stitching, burst-preserving isolated
    /// diphone scaling, overlap-aligned `C¹` splice smoothing ONLY at true splice points,
    /// SR-aware open-tract inhalation breaths, hybrid natural micro-`F0` / [`QtaContour`]
    /// intonation fusion, and dynamic phrase-arc spectral tilt (`tilt_db`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn synthesize_diphone_track(
        &self,
        targets: &[TargetSegment],
        qta_contour: &QtaContour,
        profile: &SpeakerProfile,
    ) -> Vec<AcousticFrame> {
        if targets.is_empty() {
            return Vec::new();
        }
        let total_dur_s = targets.last().map_or(0.0, |seg| seg.end_s).max(0.0);
        let own_speaker = self.meta.name == profile.name
            || profile.name.strip_prefix("clone:") == Some(self.meta.name.as_str());
        let sel_base_f0 = if own_speaker && self.meta.base_f0_hz > MIN_VOICED_F0_HZ {
            self.meta.base_f0_hz
        } else {
            profile.habits.base_f0_hz
        };
        let (selected, _) = self.select_units_viterbi_with_qta(targets, qta_contour, sel_base_f0);
        if selected.is_empty() {
            let n_frames = (total_dur_s / FRAME_HOP_S).round().max(1.0) as usize;
            return vec![silence_frame(); n_frames];
        }

        let mut track: Vec<TrackSample> = Vec::new();
        let mut prev_right_len = 0usize;
        let ref_voiced_log_e = estimate_bank_voiced_log_energy(self, &selected);
        let breath_level = if profile.habits.breath_intake_level.is_finite() {
            profile.habits.breath_intake_level.clamp(0.0, 1.0)
        } else {
            0.35
        };

        // 1. Leading pause / gentle pre-utterance breath (only on multi-word utterances >= 3s
        //    so short crisp greetings never start with an unnecessary loud inhale).
        let lead_silence_s = selected[0].start_s.max(0.0);
        let lead_frames = (lead_silence_s / FRAME_HOP_S).round() as usize;
        let lead_is_breath = total_dur_s >= 3.0
            && targets
                .first()
                .is_some_and(|t| t.symbol == DiphoneSymbol::Pau && t.is_breath);
        emit_pause_or_breath_frames(
            &mut track,
            0.0,
            lead_frames,
            lead_is_breath,
            true,
            ref_voiced_log_e,
            breath_level,
            self.meta.sample_rate,
        );

        // Track cumulative active speech since the last inhalation (respiratory lung physics).
        let mut speech_since_breath_s = 0.0_f32;
        let pad_s = 0.5 * (CROSSFADE_FRAMES as f32) * FRAME_HOP_S;

        // 2. Group consecutive contiguous units into unbroken multi-phone / whole-word runs
        //    and render directly from `self.frame_pool`, applying boundary smoothing & crossfades
        //    ONLY at true non-contiguous splice points.
        let mut run_start = 0usize;
        while run_start < selected.len() {
            let mut run_end = run_start;
            while run_end + 1 < selected.len() {
                let prev = &selected[run_end];
                let next = &selected[run_end + 1];
                let next_has_gap = next.start_s > prev.end_s + 0.5 * FRAME_HOP_S;
                if !next.is_contiguous_with_prev || next_has_gap {
                    break;
                }
                let prev_u = &self.units[prev.unit_index];
                let next_u = &self.units[next.unit_index];
                if prev_u.frame_start.checked_add(u32::from(prev_u.frame_len))
                    != Some(next_u.frame_start)
                {
                    break;
                }
                run_end += 1;
            }

            let first_sel = &selected[run_start];
            let last_sel = &selected[run_end];
            let has_gap_before = run_start > 0
                && first_sel.start_s > selected[run_start - 1].end_s + 0.5 * FRAME_HOP_S;
            if has_gap_before {
                let gap_start_s = selected[run_start - 1].end_s;
                let gap_s = (first_sel.start_s - gap_start_s).max(0.0);
                let gap_frames = (gap_s / FRAME_HOP_S).round() as usize;
                let raw_is_breath = target_pau_is_breath(targets, gap_start_s, first_sel.start_s);
                let upcoming_span_s = upcoming_phrase_duration_s(targets, first_sel.start_s);
                let lungs_need_air = speech_since_breath_s >= 1.85 || upcoming_span_s >= 3.2;
                let gap_is_breath = raw_is_breath && lungs_need_air;
                emit_pause_or_breath_frames(
                    &mut track,
                    gap_start_s,
                    gap_frames,
                    gap_is_breath,
                    false,
                    ref_voiced_log_e,
                    breath_level,
                    self.meta.sample_rate,
                );
                if gap_is_breath {
                    speech_since_breath_s = 0.0;
                }
                prev_right_len = gap_frames;
            }
            for sel in &selected[run_start..=run_end] {
                if sel.target_left != DiphoneSymbol::Pau {
                    speech_since_breath_s += sel.target_left_dur_s;
                }
                if sel.target_right != DiphoneSymbol::Pau {
                    speech_since_breath_s += sel.target_right_dur_s;
                }
            }

            let non_contig_left = run_start > 0 && !has_gap_before;
            let non_contig_right = run_end + 1 < selected.len()
                && selected[run_end + 1].start_s <= last_sel.end_s + 0.5 * FRAME_HOP_S;

            let pad_left_s = if non_contig_left
                && first_sel.target_left != DiphoneSymbol::Pau
                && !first_sel.target_left.is_plosive()
                && !first_sel.target_left.is_affricate()
            {
                pad_s
            } else {
                0.0
            };
            let pad_right_s = if non_contig_right
                && last_sel.target_right != DiphoneSymbol::Pau
                && !last_sel.target_right.is_plosive()
                && !last_sel.target_right.is_affricate()
            {
                pad_s
            } else {
                0.0
            };

            let (mut rendered, cur_left_len, cur_right_len) = if run_end > run_start {
                self.render_contiguous_run(&selected[run_start..=run_end], pad_left_s, pad_right_s)
            } else {
                let unit = &self.units[first_sel.unit_index];
                render_scaled_unit(
                    self.frames_for_unit(unit),
                    unit,
                    first_sel,
                    first_sel.target_left_dur_s + pad_left_s,
                    first_sel.target_right_dur_s + pad_right_s,
                    self.meta.base_f0_hz,
                )
            };

            if run_start == 0 && lead_frames == 0 {
                track.extend(rendered);
            } else if has_gap_before || (run_start == 0 && lead_frames > 0) {
                // Softly join out of pure silence without crossing `boundary_frame`.
                let safe_xfade = 2.min((cur_left_len / 2).max(1));
                append_with_cosine_crossfade(&mut track, &rendered, safe_xfade);
            } else {
                // True splice point between two non-contiguous runs: apply overlap-aligned C¹
                // smoothing + raised-cosine crossfade without crossing either phoneme boundary.
                let is_stop_edge = first_sel.target_left == DiphoneSymbol::Pau
                    || first_sel.target_left.is_plosive()
                    || first_sel.target_left.is_affricate();
                let max_xfade = if is_stop_edge { 3 } else { CROSSFADE_FRAMES };
                let safe_xfade = max_xfade
                    .min(prev_right_len.saturating_sub(1).max(1))
                    .min(cur_left_len.saturating_sub(1).max(1));

                if !is_stop_edge {
                    smooth_join_boundary(
                        &mut track,
                        &mut rendered,
                        prev_right_len,
                        cur_left_len,
                        safe_xfade,
                    );
                }
                append_with_cosine_crossfade(&mut track, &rendered, safe_xfade);
            }
            prev_right_len = cur_right_len;
            run_start = run_end + 1;
        }

        // 3. Trailing pure silence to match the end of the final target Pau segment.
        let last_end_s = selected.last().map_or(0.0, |s| s.end_s);
        if total_dur_s > last_end_s + 0.5 * FRAME_HOP_S {
            let tail_frames = ((total_dur_s - last_end_s) / FRAME_HOP_S).round() as usize;
            let tail_slice: Vec<TrackSample> = (0..tail_frames)
                .map(|f_i| TrackSample {
                    frame: silence_frame(),
                    micro_delta_st: 0.0,
                    micro_f0_weight: 0.0,
                    target_t_s: last_end_s + (f_i as f32 + 0.5) * FRAME_HOP_S,
                })
                .collect();
            append_with_cosine_crossfade(&mut track, &tail_slice, 2);
        }

        // 4. Hybrid Natural Micro-F0 + Exact Time-Locked Macro QTA Intonation Fusion.
        let own_speaker = self.meta.name == profile.name
            || profile.name.strip_prefix("clone:") == Some(self.meta.name.as_str());
        let anchor_f0 = own_speaker
            .then_some(self.meta.base_f0_hz)
            .filter(|f| f.is_finite() && *f > 40.0);
        let mut frames = apply_hybrid_qta_f0(&track, qta_contour, profile, anchor_f0);

        // 5. Living Phrase-Arc Voice Quality (soft glottal onset, stressed focus support,
        //    phrase-final subglottal declination, breathy offset, tilt_db, and declarative creak).
        apply_phrase_voice_quality_arc(&mut frames, &track, targets, profile);
        frames
    }

    fn render_contiguous_run(
        &self,
        run: &[SelectedDiphone],
        pad_left_s: f32,
        pad_right_s: f32,
    ) -> (Vec<TrackSample>, usize, usize) {
        let first_u = &self.units[run[0].unit_index];
        let last_u = &self.units[run[run.len() - 1].unit_index];
        let pool_start = first_u.frame_start as usize;
        let pool_end = (last_u.frame_start as usize)
            .saturating_add(usize::from(last_u.frame_len))
            .min(self.frame_pool.len());
        if pool_end <= pool_start {
            return (
                vec![TrackSample {
                    frame: silence_frame(),
                    micro_delta_st: 0.0,
                    micro_f0_weight: CONTIGUOUS_MICRO_F0_BLEND,
                    target_t_s: run[0].boundary_s,
                }],
                1,
                1,
            );
        }
        let run_frames = &self.frame_pool[pool_start..pool_end];
        let nat_len = run_frames.len();

        let ref_f0 = compute_median_voiced_f0_hz(run_frames)
            .unwrap_or_else(|| self.meta.base_f0_hz.max(50.0));
        let micro_deltas: Vec<f32> = run_frames
            .iter()
            .map(|frame| {
                if frame.voiced && frame.f0_hz > MIN_VOICED_F0_HZ && ref_f0 > MIN_VOICED_F0_HZ {
                    (12.0 * (frame.f0_hz / ref_f0).log2()).clamp(-MAX_MICRO_F0_ST, MAX_MICRO_F0_ST)
                } else {
                    0.0
                }
            })
            .collect();

        let nat_dur_s = (nat_len as f32 * FRAME_HOP_S).max(FRAME_HOP_S);
        let base_tgt_dur_s: f32 = run
            .iter()
            .map(|s| (s.target_left_dur_s + s.target_right_dur_s).max(FRAME_HOP_S))
            .sum();
        let tgt_dur_s = (base_tgt_dur_s + pad_left_s + pad_right_s).max(FRAME_HOP_S);
        let ratio = (tgt_dur_s / nat_dur_s).clamp(0.84, 1.38);
        let out_len = ((nat_len as f32 * ratio).round() as usize)
            .max(run.len().saturating_mul(2))
            .max(2);

        // Precompute local frame bounds `(u_start, u_bound, u_end)` inside `0..nat_len` for
        // piecewise-linear QTA target-time mapping across every constituent unit in the run.
        let unit_spans: Vec<(usize, usize, usize)> = run
            .iter()
            .map(|sel| {
                let u = &self.units[sel.unit_index];
                let u_start = (u.frame_start as usize).saturating_sub(pool_start);
                let u_len = usize::from(u.frame_len);
                let u_bound = u_start.saturating_add(usize::from(u.boundary_frame).min(u_len));
                let u_end = u_start.saturating_add(u_len).min(nat_len);
                (u_start, u_bound.min(u_end), u_end)
            })
            .collect();

        let mut out = Vec::with_capacity(out_len);
        let max_pos = (nat_len - 1) as f32;
        let denom = (out_len - 1).max(1) as f32;
        let out_f = out_len as f32;
        let nat_f = nat_len as f32;

        for j in 0..out_len {
            let src_center = ((j as f32 + 0.5) / out_f) * nat_f;
            let target_t_s = map_run_target_time(&unit_spans, run, nat_len, src_center);
            if nat_len == out_len {
                out.push(TrackSample {
                    frame: run_frames[j],
                    micro_delta_st: micro_deltas[j],
                    micro_f0_weight: CONTIGUOUS_MICRO_F0_BLEND,
                    target_t_s,
                });
            } else {
                let pos = (j as f32 * max_pos / denom).clamp(0.0, max_pos);
                let lo = (pos.floor() as usize).min(nat_len - 1);
                let hi = (lo + 1).min(nat_len - 1);
                let frac = pos - lo as f32;
                let frame = run_frames[lo].lerp(&run_frames[hi], frac);
                let delta = micro_deltas[lo] * (1.0 - frac) + micro_deltas[hi] * frac;
                out.push(TrackSample {
                    frame,
                    micro_delta_st: delta,
                    micro_f0_weight: CONTIGUOUS_MICRO_F0_BLEND,
                    target_t_s,
                });
            }
        }

        let scale = out_f / nat_f;
        let first_left_nat =
            usize::from(first_u.boundary_frame).clamp(1, usize::from(first_u.frame_len).max(1));
        let last_right_nat = usize::from(last_u.frame_len)
            .saturating_sub(usize::from(last_u.boundary_frame))
            .max(1);
        let first_left_out = ((first_left_nat as f32 * scale).round() as usize).clamp(1, out_len);
        let last_right_out = ((last_right_nat as f32 * scale).round() as usize).clamp(1, out_len);
        (out, first_left_out, last_right_out)
    }

    fn resolve_request_with_fallback(
        &self,
        req: DiphoneRequest,
        out_requests: &mut Vec<DiphoneRequest>,
        out_pools: &mut Vec<Vec<(usize, f32)>>,
    ) {
        // Tier 1: Exact `(left, right)` match.
        let exact = self.unit_indices_for_pair(req.left, req.right);
        if !exact.is_empty() {
            out_requests.push(req);
            out_pools.push(exact.map(|i| (i, 0.0_f32)).collect());
            return;
        }

        // Tier 2: Tight near-identical allophone substitution (strictly vowel/rhotic variants,
        // NEVER swapping consonant identity or manner of articulation).
        let tight_pool = self.tight_substitute_pool(req.left, req.right);
        if !tight_pool.is_empty() {
            out_requests.push(req);
            out_pools.push(tight_pool);
            return;
        }

        // Tier 3: Exact-phone half-bridging via neutral `Pau` (consonant clusters such as
        // `(Z, Jh)` in "is just") or `Ax` (vocalic transitions such as `(Uw, V)` in "blue valley").
        // Preserves 100% faithful phoneme identity instead of substituting across manners.
        let bridge_order = if !req.left.is_vowel() && !req.right.is_vowel() {
            [DiphoneSymbol::Pau, DiphoneSymbol::Ax]
        } else {
            [DiphoneSymbol::Ax, DiphoneSymbol::Pau]
        };
        for bridge in bridge_order {
            if bridge == req.left || bridge == req.right {
                continue;
            }
            let first_exact = self.unit_indices_for_pair(req.left, bridge);
            let second_exact = self.unit_indices_for_pair(bridge, req.right);
            if !first_exact.is_empty() && !second_exact.is_empty() {
                let first_pool: Vec<(usize, f32)> = first_exact.map(|i| (i, 0.0_f32)).collect();
                let second_pool: Vec<(usize, f32)> = second_exact.map(|i| (i, 0.0_f32)).collect();
                push_bridged_request(
                    req,
                    bridge,
                    first_pool,
                    second_pool,
                    if bridge == DiphoneSymbol::Ax {
                        2.2
                    } else {
                        2.6
                    },
                    out_requests,
                    out_pools,
                );
                return;
            }
        }

        // Tier 4: Manner-preserving phonetic substitution (only when exact phone bridging is
        // unavailable in a sparse bank).
        let sub_pool = self.substitute_pool(req.left, req.right);
        if !sub_pool.is_empty() {
            out_requests.push(req);
            out_pools.push(sub_pool);
            return;
        }

        // Tier 5: Two half-bridged diphones using substituted halves.
        for bridge in bridge_order {
            if bridge == req.left || bridge == req.right {
                continue;
            }
            let first_pool = self.exact_or_substitute_pool(req.left, bridge);
            let second_pool = self.exact_or_substitute_pool(bridge, req.right);
            if !first_pool.is_empty() && !second_pool.is_empty() {
                push_bridged_request(
                    req,
                    bridge,
                    first_pool,
                    second_pool,
                    if bridge == DiphoneSymbol::Ax {
                        3.0
                    } else {
                        3.8
                    },
                    out_requests,
                    out_pools,
                );
                return;
            }
        }

        // Ultimate last-resort fallback (guarantees synthesis can NEVER crash or drop out
        // even on a tiny sparse test bank).
        let fallback_pool = self.last_resort_pool(req.left, req.right);
        if !fallback_pool.is_empty() {
            out_requests.push(req);
            out_pools.push(fallback_pool);
        }
    }

    fn tight_substitute_pool(
        &self,
        left: DiphoneSymbol,
        right: DiphoneSymbol,
    ) -> Vec<(usize, f32)> {
        let mut out: Vec<(usize, f32)> = Vec::new();
        for (rank, &r_sub) in tight_allophone_substitutes(right).iter().enumerate() {
            let range = self.unit_indices_for_pair(left, r_sub);
            if !range.is_empty() {
                let pen = 1.1 + 0.4 * rank as f32;
                out.extend(range.map(|i| (i, pen)));
            }
        }
        for (rank, &l_sub) in tight_allophone_substitutes(left).iter().enumerate() {
            let range = self.unit_indices_for_pair(l_sub, right);
            if !range.is_empty() {
                let pen = 1.1 + 0.4 * rank as f32;
                out.extend(range.map(|i| (i, pen)));
            }
        }
        out
    }

    fn exact_or_substitute_pool(
        &self,
        left: DiphoneSymbol,
        right: DiphoneSymbol,
    ) -> Vec<(usize, f32)> {
        let exact = self.unit_indices_for_pair(left, right);
        if !exact.is_empty() {
            return exact.map(|i| (i, 0.0_f32)).collect();
        }
        self.substitute_pool(left, right)
    }

    fn substitute_pool(&self, left: DiphoneSymbol, right: DiphoneSymbol) -> Vec<(usize, f32)> {
        let mut out: Vec<(usize, f32)> = Vec::new();
        let left_subs = phonetic_substitutes(left);
        let right_subs = phonetic_substitutes(right);

        // Single-side close substitution first.
        for (rank, &r_sub) in right_subs.iter().enumerate() {
            let range = self.unit_indices_for_pair(left, r_sub);
            if !range.is_empty() {
                let pen = 1.6 + 0.5 * rank as f32;
                out.extend(range.map(|i| (i, pen)));
            }
        }
        for (rank, &l_sub) in left_subs.iter().enumerate() {
            let range = self.unit_indices_for_pair(l_sub, right);
            if !range.is_empty() {
                let pen = 1.6 + 0.5 * rank as f32;
                out.extend(range.map(|i| (i, pen)));
            }
        }
        if !out.is_empty() {
            return out;
        }

        // Two-side close substitution (top-2 nearest substitutes on each side).
        for (l_rank, &l_sub) in left_subs.iter().take(2).enumerate() {
            for (r_rank, &r_sub) in right_subs.iter().take(2).enumerate() {
                let range = self.unit_indices_for_pair(l_sub, r_sub);
                if !range.is_empty() {
                    let pen = 3.2 + 0.4 * (l_rank + r_rank) as f32;
                    out.extend(range.map(|i| (i, pen)));
                }
            }
        }
        out
    }

    fn last_resort_pool(&self, left: DiphoneSymbol, right: DiphoneSymbol) -> Vec<(usize, f32)> {
        let left_cls = left.context_class();
        let right_cls = right.context_class();
        let mut scored: Vec<(usize, f32)> = self
            .units
            .iter()
            .enumerate()
            .map(|(i, u)| {
                let mut pen = 6.0_f32;
                if u.left == left {
                    pen -= 2.0;
                } else if u.left.context_class() == left_cls {
                    pen -= 1.0;
                }
                if u.right == right {
                    pen -= 2.0;
                } else if u.right.context_class() == right_cls {
                    pen -= 1.0;
                }
                (i, pen)
            })
            .collect();
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(8);
        scored
    }
}

fn push_bridged_request(
    req: DiphoneRequest,
    bridge: DiphoneSymbol,
    first_pool: Vec<(usize, f32)>,
    second_pool: Vec<(usize, f32)>,
    bridge_pen: f32,
    out_requests: &mut Vec<DiphoneRequest>,
    out_pools: &mut Vec<Vec<(usize, f32)>>,
) {
    let first_dur = req.target_left_dur_s.max(2.0 * FRAME_HOP_S);
    let second_dur = req.target_right_dur_s.max(2.0 * FRAME_HOP_S);
    let bridge_half = (0.010_f32).min(0.28 * first_dur.min(second_dur));

    let first_req = DiphoneRequest {
        left: req.left,
        right: bridge,
        stress_class: req.stress_class,
        is_phrase_final: false,
        left_ctx: req.left_ctx,
        right_ctx: req.right.context_class(),
        target_left_dur_s: (first_dur - bridge_half).max(FRAME_HOP_S),
        target_right_dur_s: bridge_half.max(FRAME_HOP_S),
        target_f0_hz: req.target_f0_hz,
        start_s: req.start_s,
        boundary_s: (req.boundary_s - bridge_half).max(req.start_s),
        end_s: req.boundary_s,
    };
    let second_req = DiphoneRequest {
        left: bridge,
        right: req.right,
        stress_class: req.stress_class,
        is_phrase_final: req.is_phrase_final,
        left_ctx: req.left.context_class(),
        right_ctx: req.right_ctx,
        target_left_dur_s: bridge_half.max(FRAME_HOP_S),
        target_right_dur_s: (second_dur - bridge_half).max(FRAME_HOP_S),
        target_f0_hz: req.target_f0_hz,
        start_s: req.boundary_s,
        boundary_s: (req.boundary_s + bridge_half).min(req.end_s),
        end_s: req.end_s,
    };
    out_requests.push(first_req);
    out_pools.push(
        first_pool
            .into_iter()
            .map(|(i, p)| (i, p + bridge_pen))
            .collect(),
    );
    out_requests.push(second_req);
    out_pools.push(
        second_pool
            .into_iter()
            .map(|(i, p)| (i, p + bridge_pen))
            .collect(),
    );
}

/// Strictly near-identical vowel/rhotic allophones safe for Tier 2 substitution without ever
/// altering consonant identity or manner of articulation.
const fn tight_allophone_substitutes(sym: DiphoneSymbol) -> &'static [DiphoneSymbol] {
    match sym {
        DiphoneSymbol::Aa => &[DiphoneSymbol::Ao],
        DiphoneSymbol::Ao => &[DiphoneSymbol::Aa],
        DiphoneSymbol::Ah => &[DiphoneSymbol::Ax],
        DiphoneSymbol::Ax => &[DiphoneSymbol::Ah],
        DiphoneSymbol::Uh => &[DiphoneSymbol::Uw],
        DiphoneSymbol::Uw => &[DiphoneSymbol::Uh],
        DiphoneSymbol::Er => &[DiphoneSymbol::R],
        DiphoneSymbol::R => &[DiphoneSymbol::Er],
        _ => &[],
    }
}

/// Returns ordered manner-preserving phonetic substitutes for Tier 4 fallback when exact-phone
/// bridging is unavailable.
const fn phonetic_substitutes(sym: DiphoneSymbol) -> &'static [DiphoneSymbol] {
    match sym {
        DiphoneSymbol::Pau => &[DiphoneSymbol::Ax, DiphoneSymbol::Hh],
        DiphoneSymbol::Aa => &[DiphoneSymbol::Ao, DiphoneSymbol::Ah, DiphoneSymbol::Ae],
        DiphoneSymbol::Ae => &[DiphoneSymbol::Eh, DiphoneSymbol::Aa, DiphoneSymbol::Ah],
        DiphoneSymbol::Ah => &[DiphoneSymbol::Ax, DiphoneSymbol::Aa, DiphoneSymbol::Ao],
        DiphoneSymbol::Ao => &[DiphoneSymbol::Aa, DiphoneSymbol::Ow, DiphoneSymbol::Ah],
        DiphoneSymbol::Aw => &[DiphoneSymbol::Aa, DiphoneSymbol::Ow, DiphoneSymbol::Ao],
        DiphoneSymbol::Ax => &[DiphoneSymbol::Ah, DiphoneSymbol::Ih, DiphoneSymbol::Eh],
        DiphoneSymbol::Ay => &[DiphoneSymbol::Aa, DiphoneSymbol::Ey, DiphoneSymbol::Oy],
        DiphoneSymbol::B => &[DiphoneSymbol::P, DiphoneSymbol::D],
        DiphoneSymbol::Ch => &[DiphoneSymbol::Jh, DiphoneSymbol::Sh],
        DiphoneSymbol::D => &[DiphoneSymbol::T, DiphoneSymbol::B],
        DiphoneSymbol::Dh => &[DiphoneSymbol::V, DiphoneSymbol::Z, DiphoneSymbol::Th],
        DiphoneSymbol::Eh => &[DiphoneSymbol::Ae, DiphoneSymbol::Ih, DiphoneSymbol::Ey],
        DiphoneSymbol::Er => &[DiphoneSymbol::R, DiphoneSymbol::Ax, DiphoneSymbol::Ah],
        DiphoneSymbol::Ey => &[DiphoneSymbol::Eh, DiphoneSymbol::Iy, DiphoneSymbol::Ay],
        DiphoneSymbol::F => &[DiphoneSymbol::Th, DiphoneSymbol::V, DiphoneSymbol::Hh],
        DiphoneSymbol::G => &[DiphoneSymbol::K, DiphoneSymbol::D, DiphoneSymbol::B],
        DiphoneSymbol::Hh => &[DiphoneSymbol::F, DiphoneSymbol::Pau, DiphoneSymbol::Ax],
        DiphoneSymbol::Ih => &[DiphoneSymbol::Iy, DiphoneSymbol::Eh, DiphoneSymbol::Ax],
        DiphoneSymbol::Iy => &[DiphoneSymbol::Ih, DiphoneSymbol::Ey, DiphoneSymbol::Y],
        DiphoneSymbol::Jh => &[DiphoneSymbol::Ch, DiphoneSymbol::Zh],
        DiphoneSymbol::K => &[DiphoneSymbol::G, DiphoneSymbol::T, DiphoneSymbol::P],
        DiphoneSymbol::L => &[DiphoneSymbol::R, DiphoneSymbol::W, DiphoneSymbol::Ax],
        DiphoneSymbol::M => &[DiphoneSymbol::N, DiphoneSymbol::Ng],
        DiphoneSymbol::N => &[DiphoneSymbol::M, DiphoneSymbol::Ng],
        DiphoneSymbol::Ng => &[DiphoneSymbol::N, DiphoneSymbol::M],
        DiphoneSymbol::Ow => &[DiphoneSymbol::Ao, DiphoneSymbol::Uw, DiphoneSymbol::Uh],
        DiphoneSymbol::Oy => &[DiphoneSymbol::Ow, DiphoneSymbol::Ao, DiphoneSymbol::Ay],
        DiphoneSymbol::P => &[DiphoneSymbol::B, DiphoneSymbol::T, DiphoneSymbol::K],
        DiphoneSymbol::R => &[DiphoneSymbol::Er, DiphoneSymbol::L, DiphoneSymbol::W],
        DiphoneSymbol::S => &[DiphoneSymbol::Z, DiphoneSymbol::Sh, DiphoneSymbol::Th],
        DiphoneSymbol::Sh => &[DiphoneSymbol::Zh, DiphoneSymbol::Ch, DiphoneSymbol::S],
        DiphoneSymbol::T => &[DiphoneSymbol::D, DiphoneSymbol::P, DiphoneSymbol::K],
        DiphoneSymbol::Th => &[DiphoneSymbol::F, DiphoneSymbol::S, DiphoneSymbol::Dh],
        DiphoneSymbol::Uh => &[DiphoneSymbol::Uw, DiphoneSymbol::Ax, DiphoneSymbol::Ah],
        DiphoneSymbol::Uw => &[DiphoneSymbol::Uh, DiphoneSymbol::Ow, DiphoneSymbol::W],
        DiphoneSymbol::V => &[DiphoneSymbol::Dh, DiphoneSymbol::F, DiphoneSymbol::Z],
        DiphoneSymbol::W => &[DiphoneSymbol::Uw, DiphoneSymbol::L, DiphoneSymbol::R],
        DiphoneSymbol::Y => &[DiphoneSymbol::Iy, DiphoneSymbol::Ih, DiphoneSymbol::L],
        DiphoneSymbol::Z => &[DiphoneSymbol::S, DiphoneSymbol::Zh, DiphoneSymbol::Dh],
        DiphoneSymbol::Zh => &[DiphoneSymbol::Sh, DiphoneSymbol::Jh, DiphoneSymbol::Z],
    }
}

/// Internal candidate paired with a deterministic quality score during corpus harvesting.
struct HarvestedCandidate {
    unit: DiphoneUnit,
    quality: f32,
}

fn compute_corpus_symbol_stats(
    utterances: &[(u16, &[LabSegment], &[AcousticFrame])],
) -> ([f32; NUM_DIPHONE_SYMBOLS], [f32; NUM_DIPHONE_SYMBOLS]) {
    let mut dur_sum = [0.0_f64; NUM_DIPHONE_SYMBOLS];
    let mut energy_sum = [0.0_f64; NUM_DIPHONE_SYMBOLS];
    let mut counts = [0_u32; NUM_DIPHONE_SYMBOLS];

    for &(_, labs, frames) in utterances {
        if frames.is_empty() {
            continue;
        }
        for &seg in labs {
            let dur = seg.duration_s();
            if dur <= 1e-4 || dur > 1.5 {
                continue;
            }
            let start_f = (seg.start_s / FRAME_HOP_S).round().max(0.0) as usize;
            let end_f = ((seg.end_s / FRAME_HOP_S).round().max(0.0) as usize).min(frames.len());
            if end_f <= start_f {
                continue;
            }
            let mean_e: f64 = frames[start_f..end_f]
                .iter()
                .map(|f| f64::from(f.log_energy))
                .sum::<f64>()
                / (end_f - start_f) as f64;
            let slot = seg.symbol.index();
            dur_sum[slot] += f64::from(dur);
            energy_sum[slot] += mean_e;
            counts[slot] += 1;
        }
    }

    let mut avg_dur = [0.08_f32; NUM_DIPHONE_SYMBOLS];
    let mut avg_energy = [-4.0_f32; NUM_DIPHONE_SYMBOLS];
    for sym in 0..NUM_DIPHONE_SYMBOLS {
        if counts[sym] > 0 {
            avg_dur[sym] = (dur_sum[sym] / f64::from(counts[sym])) as f32;
            avg_energy[sym] = (energy_sum[sym] / f64::from(counts[sym])) as f32;
        }
    }
    (avg_dur, avg_energy)
}

fn build_contig_next(units: &[DiphoneUnit]) -> Vec<u32> {
    let n = units.len();
    let mut contig_next = vec![u32::MAX; n];
    if n < 2 {
        return contig_next;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (units[i].utt_id, units[i].seg_idx, i));
    let mut scan = 0usize;
    for pos in 0..n {
        let prev_i = order[pos];
        let prev = &units[prev_i];
        let Some(target_seg) = prev.seg_idx.checked_add(1) else {
            continue;
        };
        if scan <= pos {
            scan = pos + 1;
        }
        while scan < n
            && (units[order[scan]].utt_id < prev.utt_id
                || (units[order[scan]].utt_id == prev.utt_id
                    && units[order[scan]].seg_idx < target_seg))
        {
            scan += 1;
        }
        let mut probe = scan;
        while probe < n
            && units[order[probe]].utt_id == prev.utt_id
            && units[order[probe]].seg_idx == target_seg
        {
            let cur_i = order[probe];
            if is_contiguous_pair(prev, &units[cur_i]) {
                contig_next[prev_i] = cur_i as u32;
                break;
            }
            probe += 1;
        }
    }
    contig_next
}

fn compute_select_stats(selected: &[SelectedDiphone]) -> DiphoneSelectStats {
    if selected.is_empty() {
        return DiphoneSelectStats::default();
    }
    let mut contiguous_joins = 0usize;
    let mut splice_count = 0usize;
    let mut cur_run = 1usize;
    let mut max_contiguous_run = 1usize;

    for step in 1..selected.len() {
        let prev = &selected[step - 1];
        let cur = &selected[step];
        let has_pause_gap = cur.start_s > prev.end_s + 0.5 * FRAME_HOP_S;
        if cur.is_contiguous_with_prev && !has_pause_gap {
            contiguous_joins += 1;
            cur_run += 1;
            max_contiguous_run = max_contiguous_run.max(cur_run);
        } else {
            if !has_pause_gap {
                splice_count += 1;
            }
            cur_run = 1;
        }
    }

    DiphoneSelectStats {
        total_diphones: selected.len(),
        contiguous_joins,
        splice_count,
        max_contiguous_run,
    }
}

fn map_run_target_time(
    unit_spans: &[(usize, usize, usize)],
    run: &[SelectedDiphone],
    nat_len: usize,
    src_pos: f32,
) -> f32 {
    let clamped = src_pos.clamp(0.0, nat_len as f32);
    let mut m = unit_spans.len() - 1;
    for (idx, &(_, _, u_end)) in unit_spans.iter().enumerate() {
        if clamped < u_end as f32 {
            m = idx;
            break;
        }
    }
    let (u_start, u_bound, u_end) = unit_spans[m];
    let sel = &run[m];
    if clamped < u_bound as f32 {
        let half_len = u_bound.saturating_sub(u_start).max(1) as f32;
        let frac = ((clamped - u_start as f32) / half_len).clamp(0.0, 1.0);
        sel.start_s + (sel.boundary_s - sel.start_s).max(0.0) * frac
    } else {
        let half_len = u_end.saturating_sub(u_bound).max(1) as f32;
        let frac = ((clamped - u_bound as f32) / half_len).clamp(0.0, 1.0);
        sel.boundary_s + (sel.end_s - sel.boundary_s).max(0.0) * frac
    }
}

fn compute_segment_cut_points(
    labs: &[LabSegment],
    n_frames: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n_segs = labs.len();
    let mut start_f = vec![0usize; n_segs];
    let mut end_f = vec![0usize; n_segs];
    let mut cut_f = vec![0usize; n_segs];
    for (k, seg) in labs.iter().enumerate() {
        let s = ((seg.start_s / FRAME_HOP_S).round().max(0.0) as usize).min(n_frames);
        let e = ((seg.end_s / FRAME_HOP_S).round().max(0.0) as usize).min(n_frames);
        start_f[k] = s;
        end_f[k] = e;
        if e > s {
            let len = e - s;
            let frac = if seg.symbol.is_plosive() {
                0.42_f32
            } else {
                0.50_f32
            };
            let raw_cut = s + ((len as f32) * frac).round() as usize;
            cut_f[k] = if len >= 2 * MIN_HALF_FRAMES {
                raw_cut.clamp(s + MIN_HALF_FRAMES, e - MIN_HALF_FRAMES)
            } else {
                raw_cut.clamp(s, e)
            };
        } else {
            cut_f[k] = s;
        }
    }
    (start_f, end_f, cut_f)
}

/// Harvests all clean diphone candidates from one utterance using single deterministic phone
/// cut points (`42%` inside quiet plosive closures, `50%` on all other non-pause phones) so
/// consecutive harvested diphones share exact non-overlapping boundaries `prev_end == cur_start`.
#[allow(clippy::too_many_lines)]
fn harvest_utterance_candidates(
    utt_id: u16,
    labs: &[LabSegment],
    frames: &[AcousticFrame],
    avg_dur: &[f32; NUM_DIPHONE_SYMBOLS],
    avg_energy: &[f32; NUM_DIPHONE_SYMBOLS],
) -> Vec<HarvestedCandidate> {
    let n_segs = labs.len();
    let (start_f, end_f, cut_f) = compute_segment_cut_points(labs, frames.len());

    let mut out = Vec::with_capacity(n_segs.saturating_sub(1));
    for seg_i in 0..(n_segs - 1) {
        let left_seg = labs[seg_i];
        let right_seg = labs[seg_i + 1];
        let left = left_seg.symbol;
        let right = right_seg.symbol;
        if left == DiphoneSymbol::Pau && right == DiphoneSymbol::Pau {
            continue;
        }
        let left_start = start_f[seg_i];
        let bound_f = end_f[seg_i];
        let right_start = start_f[seg_i + 1];
        let right_end = end_f[seg_i + 1];
        if bound_f <= left_start || right_end <= bound_f || right_start.abs_diff(bound_f) > 1 {
            continue;
        }
        let left_total = bound_f - left_start;
        let right_total = right_end - bound_f;
        if left_total < MIN_HALF_FRAMES || right_total < MIN_HALF_FRAMES {
            continue;
        }

        // Single deterministic cut point per phone:
        // - Plosive: `cut_f(k) = start + round(0.42 * len)` (inside quiet closure before burst).
        // - Continuant/vowel: `cut_f(k) = start + round(0.50 * len)`.
        // - Pau edges: trimmed to <= 3 left frames / <= 4 right frames.
        let cut_start = if left == DiphoneSymbol::Pau {
            bound_f - left_total.min(MAX_LEFT_PAU_FRAMES)
        } else {
            cut_f[seg_i]
        };
        let cut_end = if right == DiphoneSymbol::Pau {
            bound_f + right_total.min(MAX_RIGHT_PAU_FRAMES)
        } else {
            cut_f[seg_i + 1]
        };

        if cut_start >= bound_f || cut_end <= bound_f || cut_end > frames.len() {
            continue;
        }
        let left_half_len = bound_f - cut_start;
        let right_half_len = cut_end - bound_f;
        let max_left = if left.is_plosive() {
            MAX_PLOSIVE_HALF_FRAMES
        } else {
            MAX_HALF_FRAMES
        };
        let max_right = if right.is_plosive() {
            MAX_PLOSIVE_HALF_FRAMES
        } else {
            MAX_HALF_FRAMES
        };
        if left_half_len < MIN_HALF_FRAMES
            || right_half_len < MIN_HALF_FRAMES
            || left_half_len > max_left
            || right_half_len > max_right
        {
            continue;
        }

        let slice = &frames[cut_start..cut_end];
        if slice.len() > usize::from(u16::MAX) || !slice_is_clean(slice, left, right, left_half_len)
        {
            continue;
        }

        let stress_class = estimate_harvest_stress(
            seg_i,
            labs,
            frames,
            left_start..bound_f,
            bound_f..right_end,
            avg_dur,
            avg_energy,
        );
        let left_ctx = if seg_i > 0 {
            labs[seg_i - 1].symbol.context_class()
        } else {
            DiphoneSymbol::Pau.context_class()
        };
        let right_ctx = if seg_i + 2 < labs.len() {
            labs[seg_i + 2].symbol.context_class()
        } else {
            DiphoneSymbol::Pau.context_class()
        };

        let quality = score_candidate_quality(
            slice,
            left,
            right,
            left_half_len,
            left_seg.duration_s(),
            right_seg.duration_s(),
            avg_dur,
            avg_energy,
        );

        let unit = DiphoneUnit::from_pool_slice(
            left,
            right,
            stress_class,
            left_ctx,
            right_ctx,
            utt_id,
            seg_i as u16,
            left_half_len as u16,
            cut_start as u32,
            slice,
        );
        out.push(HarvestedCandidate { unit, quality });
    }

    out
}

fn slice_is_clean(
    slice: &[AcousticFrame],
    left: DiphoneSymbol,
    right: DiphoneSymbol,
    boundary: usize,
) -> bool {
    for frame in slice {
        if !frame.log_energy.is_finite()
            || !frame.f0_hz.is_finite()
            || frame.log_energy > 0.5
            || frame.mcep.iter().any(|v| !v.is_finite())
            || frame.ap.iter().any(|v| !v.is_finite())
        {
            return false;
        }
    }
    let check_half = |half: &[AcousticFrame], sym: DiphoneSymbol| -> bool {
        if half.is_empty() {
            return false;
        }
        if sym.is_vowel() {
            let max_e = half
                .iter()
                .map(|f| f.log_energy)
                .fold(f32::NEG_INFINITY, f32::max);
            if max_e < -11.5 {
                return false;
            }
            if half.len() >= 3 {
                let voiced = half.iter().filter(|f| f.voiced).count();
                if voiced * 100 < half.len() * 45 {
                    return false;
                }
            }
        } else if matches!(
            sym,
            DiphoneSymbol::S
                | DiphoneSymbol::Sh
                | DiphoneSymbol::F
                | DiphoneSymbol::Th
                | DiphoneSymbol::Ch
        ) && half.len() >= 3
        {
            let voiced = half.iter().filter(|f| f.voiced).count();
            if voiced * 100 > half.len() * 45 {
                return false;
            }
        }
        true
    };
    check_half(&slice[..boundary], left) && check_half(&slice[boundary..], right)
}

fn estimate_harvest_stress(
    seg_i: usize,
    labs: &[LabSegment],
    frames: &[AcousticFrame],
    left_range: std::ops::Range<usize>,
    right_range: std::ops::Range<usize>,
    avg_dur: &[f32; NUM_DIPHONE_SYMBOLS],
    avg_energy: &[f32; NUM_DIPHONE_SYMBOLS],
) -> u8 {
    let left_seg = labs[seg_i];
    let right_seg = labs[seg_i + 1];
    let next_is_pau = labs
        .get(seg_i + 2)
        .is_some_and(|seg| seg.symbol == DiphoneSymbol::Pau);
    if right_seg.symbol == DiphoneSymbol::Pau || (next_is_pau && !right_seg.symbol.is_vowel()) {
        return 2;
    }

    let check_prominent = |seg: LabSegment, range: std::ops::Range<usize>| -> bool {
        if range.is_empty() {
            return false;
        }
        let mean_e = frames[range.clone()]
            .iter()
            .map(|f| f.log_energy)
            .sum::<f32>()
            / range.len() as f32;
        let sym = seg.symbol.index();
        let dur_ratio = seg.duration_s() / avg_dur[sym].max(0.02);
        let energy_delta = mean_e - avg_energy[sym];
        if seg.symbol.is_vowel() {
            dur_ratio >= 1.12 || (dur_ratio >= 0.96 && energy_delta >= 0.35)
        } else {
            dur_ratio >= 1.18 && energy_delta >= 0.25
        }
    };

    if left_seg.symbol.is_vowel() || right_seg.symbol.is_vowel() {
        let left_hi = left_seg.symbol.is_vowel() && check_prominent(left_seg, left_range);
        let right_hi = right_seg.symbol.is_vowel() && check_prominent(right_seg, right_range);
        u8::from(left_hi || right_hi)
    } else {
        u8::from(check_prominent(left_seg, left_range) || check_prominent(right_seg, right_range))
    }
}

#[allow(clippy::too_many_arguments)]
fn score_candidate_quality(
    slice: &[AcousticFrame],
    left: DiphoneSymbol,
    right: DiphoneSymbol,
    boundary: usize,
    left_dur_s: f32,
    right_dur_s: f32,
    avg_dur: &[f32; NUM_DIPHONE_SYMBOLS],
    avg_energy: &[f32; NUM_DIPHONE_SYMBOLS],
) -> f32 {
    let mut penalty = 0.0_f32;
    if left != DiphoneSymbol::Pau {
        let ratio = (left_dur_s / avg_dur[left.index()].max(0.02)).clamp(0.1, 10.0);
        penalty += 0.6 * ratio.ln().abs();
    }
    if right != DiphoneSymbol::Pau {
        let ratio = (right_dur_s / avg_dur[right.index()].max(0.02)).clamp(0.1, 10.0);
        penalty += 0.6 * ratio.ln().abs();
    }

    // Penalize unvoiced dropouts inside vowel halves.
    if left.is_vowel() && boundary > 0 {
        let voiced_frac =
            slice[..boundary].iter().filter(|f| f.voiced).count() as f32 / boundary as f32;
        penalty += 1.5 * (1.0 - voiced_frac);
        let mean_e = slice[..boundary].iter().map(|f| f.log_energy).sum::<f32>() / boundary as f32;
        penalty += 0.25 * (mean_e - avg_energy[left.index()]).abs();
    }
    if right.is_vowel() && slice.len() > boundary {
        let r_len = slice.len() - boundary;
        let voiced_frac =
            slice[boundary..].iter().filter(|f| f.voiced).count() as f32 / r_len as f32;
        penalty += 1.5 * (1.0 - voiced_frac);
        let mean_e = slice[boundary..].iter().map(|f| f.log_energy).sum::<f32>() / r_len as f32;
        penalty += 0.25 * (mean_e - avg_energy[right.index()]).abs();
    }

    // Penalize erratic pitch jumps across adjacent voiced frames.
    let mut pitch_jitter = 0.0_f32;
    let mut pitch_pairs = 0_u32;
    for pair in slice.windows(2) {
        if pair[0].voiced
            && pair[1].voiced
            && pair[0].f0_hz > MIN_VOICED_F0_HZ
            && pair[1].f0_hz > MIN_VOICED_F0_HZ
        {
            let st_jump = 12.0 * (pair[1].f0_hz / pair[0].f0_hz).log2().abs();
            if st_jump > 1.5 {
                pitch_jitter += st_jump - 1.5;
            }
            pitch_pairs += 1;
        }
    }
    if pitch_pairs > 0 {
        penalty += 0.4 * (pitch_jitter / pitch_pairs as f32);
    }

    -penalty
}

fn select_diverse_variants_chain_preserving(
    mut candidates: Vec<HarvestedCandidate>,
    max_variants: usize,
    retained_keys: &HashSet<(u16, u16)>,
) -> Vec<DiphoneUnit> {
    if candidates.len() <= max_variants {
        return candidates.into_iter().map(|c| c.unit).collect();
    }

    let neighbor_bonus = |u: &DiphoneUnit| -> f32 {
        let mut bonus = 0.0_f32;
        if let Some(prev_seg) = u.seg_idx.checked_sub(1)
            && retained_keys.contains(&(u.utt_id, prev_seg))
        {
            bonus += 1.0;
        }
        if let Some(next_seg) = u.seg_idx.checked_add(1)
            && retained_keys.contains(&(u.utt_id, next_seg))
        {
            bonus += 1.0;
        }
        bonus
    };

    // Sort highest chain-connected quality first with deterministic tie-breaking.
    candidates.sort_by(|a, b| {
        let score_a = a.quality + 1.6 * neighbor_bonus(&a.unit);
        let score_b = b.quality + 1.6 * neighbor_bonus(&b.unit);
        score_b
            .total_cmp(&score_a)
            .then_with(|| b.quality.total_cmp(&a.quality))
            .then_with(|| a.unit.utt_id.cmp(&b.unit.utt_id))
            .then_with(|| a.unit.seg_idx.cmp(&b.unit.seg_idx))
    });

    let mut chosen_flags = vec![false; candidates.len()];
    let mut chosen_count = 0usize;
    let mut seen_stress = [false; 3];
    let mut seen_left_ctx = [false; 9];
    let mut seen_right_ctx = [false; 9];
    let mut seen_triples: Vec<(u8, u8, u8)> = Vec::with_capacity(max_variants);

    // Phase 1: cover distinct stress classes (0, 1, 2) with highest-quality / chain-linked units.
    for target_stress in 0..=2_u8 {
        if chosen_count >= max_variants {
            break;
        }
        if let Some(best_idx) = candidates
            .iter()
            .enumerate()
            .find(|&(idx, c)| !chosen_flags[idx] && c.unit.stress_class == target_stress)
            .map(|(idx, _)| idx)
        {
            let u = &candidates[best_idx].unit;
            chosen_flags[best_idx] = true;
            chosen_count += 1;
            seen_stress[usize::from(u.stress_class.min(2))] = true;
            seen_left_ctx[usize::from(u.left_ctx.min(8))] = true;
            seen_right_ctx[usize::from(u.right_ctx.min(8))] = true;
            seen_triples.push((u.stress_class, u.left_ctx, u.right_ctx));
        }
    }

    // Phase 2: greedily maximize chain preservation + context diversity + acoustic quality.
    while chosen_count < max_variants {
        let mut best_idx = None;
        let mut best_score = f32::NEG_INFINITY;

        for (idx, cand) in candidates.iter().enumerate() {
            if chosen_flags[idx] {
                continue;
            }
            let u = &cand.unit;
            let triple = (u.stress_class, u.left_ctx, u.right_ctx);
            let mut score = cand.quality + 1.8 * neighbor_bonus(u);
            if !seen_triples.contains(&triple) {
                score += 2.0;
            }
            if !seen_stress[usize::from(u.stress_class.min(2))] {
                score += 0.8;
            }
            if !seen_left_ctx[usize::from(u.left_ctx.min(8))] {
                score += 0.9;
            }
            if !seen_right_ctx[usize::from(u.right_ctx.min(8))] {
                score += 0.9;
            }
            if best_idx.is_none() || score.total_cmp(&best_score) == Ordering::Greater {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        let Some(pick) = best_idx else {
            break;
        };
        let u = &candidates[pick].unit;
        chosen_flags[pick] = true;
        chosen_count += 1;
        seen_stress[usize::from(u.stress_class.min(2))] = true;
        seen_left_ctx[usize::from(u.left_ctx.min(8))] = true;
        seen_right_ctx[usize::from(u.right_ctx.min(8))] = true;
        seen_triples.push((u.stress_class, u.left_ctx, u.right_ctx));
    }

    let mut out = Vec::with_capacity(chosen_count);
    for (idx, cand) in candidates.into_iter().enumerate() {
        if chosen_flags[idx] {
            out.push(cand.unit);
        }
    }
    out
}

/// Compacts `raw_pool` down to the exact union of frame ranges referenced by `units`, merging
/// adjacent or overlapping spans so contiguous multi-phone chains stay 100% contiguous and
/// unreferenced silence/pruned frames consume zero bytes in `.gbank` v2 files.
fn compact_frame_pool_with_pcm(
    raw_pool: &[AcousticFrame],
    raw_pcm: Option<&[i16]>,
    hop_samples: usize,
    units: &mut [DiphoneUnit],
) -> (Vec<AcousticFrame>, Vec<i16>) {
    let Some(pcm) = raw_pcm else {
        return (compact_frame_pool(raw_pool, units, None), Vec::new());
    };
    let mut out_pcm: Vec<i16> = Vec::new();
    let pool = compact_frame_pool(
        raw_pool,
        units,
        Some((pcm, hop_samples.max(1), &mut out_pcm)),
    );
    (pool, out_pcm)
}

fn compact_frame_pool(
    raw_pool: &[AcousticFrame],
    units: &mut [DiphoneUnit],
    mut pcm_io: Option<(&[i16], usize, &mut Vec<i16>)>,
) -> Vec<AcousticFrame> {
    if units.is_empty() || raw_pool.is_empty() {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(units.len());
    for unit in units.iter() {
        let s = (unit.frame_start as usize).min(raw_pool.len());
        let e = s
            .saturating_add(usize::from(unit.frame_len))
            .min(raw_pool.len());
        if e > s {
            ranges.push((s, e));
        }
    }
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_unstable();

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }

    let total_compact: usize = merged.iter().map(|&(s, e)| e - s).sum();
    let mut compact_pool = Vec::with_capacity(total_compact);
    let mut span_map: Vec<(usize, usize, usize)> = Vec::with_capacity(merged.len());
    for (s, e) in merged {
        let new_start = compact_pool.len();
        compact_pool.extend_from_slice(&raw_pool[s..e]);
        if let Some((pcm, hop, out_pcm)) = pcm_io.as_mut() {
            let ps = (s * *hop).min(pcm.len());
            let pe = (e * *hop).min(pcm.len());
            out_pcm.extend_from_slice(&pcm[ps..pe]);
            out_pcm.resize(compact_pool.len() * *hop, 0);
        }
        span_map.push((s, e, new_start));
    }

    for unit in units.iter_mut() {
        let old_start = unit.frame_start as usize;
        let idx = span_map
            .partition_point(|&(s, _, _)| s <= old_start)
            .saturating_sub(1);
        let (span_old_start, span_old_end, span_new_start) = span_map[idx];
        debug_assert!(old_start >= span_old_start && old_start < span_old_end);
        let remapped = span_new_start + old_start.saturating_sub(span_old_start);
        unit.frame_start = remapped as u32;
    }

    compact_pool
}

/// Internal Viterbi forward dynamic-programming tables.
struct ViterbiLattice {
    dp_costs: Vec<Vec<f32>>,
    dp_target_costs: Vec<Vec<f32>>,
    dp_join_costs: Vec<Vec<f32>>,
    backptr: Vec<Vec<usize>>,
}

/// Internal target diphone request fed into Viterbi DP.
#[derive(Debug, Clone, Copy)]
struct DiphoneRequest {
    left: DiphoneSymbol,
    right: DiphoneSymbol,
    stress_class: u8,
    is_phrase_final: bool,
    left_ctx: u8,
    right_ctx: u8,
    target_left_dur_s: f32,
    target_right_dur_s: f32,
    target_f0_hz: Option<f32>,
    start_s: f32,
    boundary_s: f32,
    end_s: f32,
}

const fn is_voiced_diphone_symbol(sym: DiphoneSymbol) -> bool {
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

fn compute_mean_voiced_target_qta_st(targets: &[TargetSegment], qta_contour: &QtaContour) -> f32 {
    let mut sum_st = 0.0_f64;
    let mut count = 0usize;
    for seg in targets {
        if !is_voiced_diphone_symbol(seg.symbol) {
            continue;
        }
        let dur = seg.duration_s();
        if dur <= 1e-4 {
            continue;
        }
        let n_steps = ((dur / FRAME_HOP_S).round() as usize).max(1);
        for step in 0..n_steps {
            let t_s = seg.start_s + dur * ((step as f32 + 0.5) / n_steps as f32);
            let st = qta_contour.semitones_at(t_s);
            if st.is_finite() {
                sum_st += f64::from(st);
                count += 1;
            }
        }
    }
    if count > 0 {
        (sum_st / count as f64) as f32
    } else {
        0.0
    }
}

fn pad_target_segments(targets: &[TargetSegment]) -> Vec<TargetSegment> {
    let mut padded: Vec<TargetSegment> = Vec::with_capacity(targets.len() + 2);
    let first = targets[0];
    if first.symbol != DiphoneSymbol::Pau {
        let pau_dur = 0.015_f32;
        padded.push(TargetSegment {
            symbol: DiphoneSymbol::Pau,
            start_s: (first.start_s - pau_dur).max(0.0),
            end_s: first.start_s,
            stress_class: 0,
            is_phrase_final: false,
            is_breath: false,
        });
    }
    padded.extend_from_slice(targets);
    let last = padded[padded.len() - 1];
    if last.symbol != DiphoneSymbol::Pau {
        let pau_dur = 0.020_f32;
        padded.push(TargetSegment {
            symbol: DiphoneSymbol::Pau,
            start_s: last.end_s,
            end_s: last.end_s + pau_dur,
            stress_class: 0,
            is_phrase_final: false,
            is_breath: false,
        });
    }
    padded
}

fn build_target_requests_guided(
    targets: &[TargetSegment],
    f0_guidance: Option<(&QtaContour, f32, f32)>,
) -> Vec<DiphoneRequest> {
    let padded = pad_target_segments(targets);
    if padded.len() < 2 {
        return Vec::new();
    }

    // Compute per-segment split points matching harvesting geometry:
    // plosives split at 42% (quiet closure), all other non-pause segments at 50%.
    let mut requests = Vec::with_capacity(padded.len() - 1);
    for idx in 0..(padded.len() - 1) {
        let left_seg = padded[idx];
        let right_seg = padded[idx + 1];
        if left_seg.symbol == DiphoneSymbol::Pau && right_seg.symbol == DiphoneSymbol::Pau {
            continue;
        }

        let boundary_s = left_seg.end_s;
        let left_dur_full = left_seg.duration_s();
        let right_dur_full = right_seg.duration_s();

        let left_half = if left_seg.symbol == DiphoneSymbol::Pau {
            let cap = if idx == 0 {
                0.015_f32
            } else {
                (0.5 * left_dur_full).min(0.015_f32)
            };
            left_dur_full.min(cap).max(2.0 * FRAME_HOP_S)
        } else {
            let frac = if left_seg.symbol.is_plosive() {
                0.58
            } else {
                0.50
            };
            (left_dur_full * frac).max(2.0 * FRAME_HOP_S)
        };

        let right_half = if right_seg.symbol == DiphoneSymbol::Pau {
            let cap = if idx + 1 == padded.len() - 1 {
                0.020_f32
            } else {
                (0.5 * right_dur_full).min(0.020_f32)
            };
            right_dur_full.min(cap).max(2.0 * FRAME_HOP_S)
        } else {
            let frac = if right_seg.symbol.is_plosive() {
                0.42
            } else {
                0.50
            };
            (right_dur_full * frac).max(2.0 * FRAME_HOP_S)
        };

        let start_s = (boundary_s - left_half).max(left_seg.start_s);
        let end_s = (boundary_s + right_half).min(right_seg.end_s.max(boundary_s + right_half));
        let is_phrase_final = left_seg.is_phrase_final
            || right_seg.is_phrase_final
            || right_seg.symbol == DiphoneSymbol::Pau;
        let stress_class = if is_phrase_final {
            2
        } else {
            left_seg.stress_class.max(right_seg.stress_class)
        };
        let left_ctx = if idx > 0 {
            padded[idx - 1].symbol.context_class()
        } else {
            DiphoneSymbol::Pau.context_class()
        };
        let right_ctx = if idx + 2 < padded.len() {
            padded[idx + 2].symbol.context_class()
        } else {
            DiphoneSymbol::Pau.context_class()
        };
        let left_v = is_voiced_diphone_symbol(left_seg.symbol);
        let right_v = is_voiced_diphone_symbol(right_seg.symbol);
        let target_f0_hz = if let Some((qta, anchor_f0, mean_qta_st)) = f0_guidance
            && (left_v || right_v)
        {
            let probe_s = match (left_v, right_v) {
                (true, true) => f32::midpoint(start_s, end_s),
                (true, false) => f32::midpoint(start_s, boundary_s),
                (false, true) => f32::midpoint(boundary_s, end_s),
                (false, false) => boundary_s,
            };
            let delta_st = ((qta.semitones_at(probe_s) - mean_qta_st) * MACRO_F0_EXCURSION_SCALE)
                .clamp(-7.5, 8.5);
            Some((anchor_f0 * 2.0_f32.powf(delta_st / 12.0)).clamp(MIN_VOICED_F0_HZ, 900.0))
        } else {
            None
        };

        requests.push(DiphoneRequest {
            left: left_seg.symbol,
            right: right_seg.symbol,
            stress_class,
            is_phrase_final,
            left_ctx,
            right_ctx,
            target_left_dur_s: left_half,
            target_right_dur_s: right_half,
            target_f0_hz,
            start_s,
            boundary_s,
            end_s,
        });
    }

    requests
}

fn apply_hybrid_qta_f0(
    track: &[TrackSample],
    qta_contour: &QtaContour,
    profile: &SpeakerProfile,
    anchor_f0_hz: Option<f32>,
) -> Vec<AcousticFrame> {
    let raw_deltas: Vec<f32> = track.iter().map(|s| s.micro_delta_st).collect();
    let voiced_mask: Vec<bool> = track.iter().map(|s| s.frame.voiced).collect();
    let smooth_deltas = smooth_micro_f0_deltas(&raw_deltas, &voiced_mask);

    let profile_f0 = if profile.habits.base_f0_hz.is_finite() && profile.habits.base_f0_hz > 24.0 {
        profile.habits.base_f0_hz
    } else {
        120.0
    };
    let base_f0 = anchor_f0_hz.unwrap_or(profile_f0);

    // Zero-mean the macro declination contour around the speaker's true median pitch so
    // phrase declination never drags the whole utterance several semitones down into fry.
    let mut macro_sum = 0.0_f64;
    let mut macro_cnt = 0usize;
    for sample in track {
        if sample.frame.voiced {
            let st = (qta_contour.semitones_at(sample.target_t_s) * MACRO_F0_EXCURSION_SCALE)
                .clamp(-7.5, 8.5);
            macro_sum += f64::from(st);
            macro_cnt += 1;
        }
    }
    let macro_offset = if macro_cnt > 0 {
        (0.85 * macro_sum / (macro_cnt as f64)) as f32
    } else {
        0.0
    };

    track
        .iter()
        .zip(smooth_deltas)
        .map(|(&sample, delta_st)| {
            let mut frame = sample.frame;
            if frame.voiced {
                let raw_macro_st = qta_contour.semitones_at(sample.target_t_s);
                let scaled_macro_st =
                    (raw_macro_st * MACRO_F0_EXCURSION_SCALE).clamp(-7.5, 8.5) - macro_offset;
                let weight = if sample.micro_f0_weight > 0.0 {
                    sample.micro_f0_weight
                } else {
                    MICRO_F0_BLEND
                };
                let shift_st = (weight * delta_st).clamp(-MAX_MICRO_F0_ST, MAX_MICRO_F0_ST);
                let total_st = scaled_macro_st + shift_st;
                frame.f0_hz = (base_f0 * 2.0_f32.powf(total_st / 12.0)).clamp(24.0, 1_100.0);
            } else {
                frame.f0_hz = 0.0;
            }
            frame
        })
        .collect()
}

/// Evaluates the open-tract inhalation log-magnitude envelope at frequency `f` Hz.
fn open_tract_breath_log_mag_at_hz(f: f64) -> f64 {
    let resonances = [
        (560.0_f64, 280.0_f64, 1.05_f64),
        (1620.0_f64, 360.0_f64, 1.35_f64),
        (2680.0_f64, 450.0_f64, 1.20_f64),
        (3850.0_f64, 620.0_f64, 0.55_f64),
    ];
    let mut val = -1.6_f64;
    for &(fc, bw, gain) in &resonances {
        let d = (f - fc) / bw;
        val += gain / (1.0 + d * d);
    }
    // Gentle sub-420 Hz low-cut and warm >2.6 kHz turbulent rolloff (silky nasal/oral
    // inhalation without harsh windy hiss across both 8 kHz and 16 kHz bandwidths).
    if f < 420.0 {
        let t = (1.0 - f / 420.0).clamp(0.0, 1.0);
        val -= 1.05 * t * t;
    }
    if f > 2600.0 {
        val -= 1.35 * (f / 2600.0).log2();
    }
    val
}

/// Computes the physical Bark-warped cepstrum of an open-tract human inhalation breath
/// calibrated for either `16 kHz` wideband (`8 kHz` Nyquist) or `32 kHz` fullband (`16 kHz`
/// Nyquist) `.gbank` speaker banks.
fn open_tract_breath_mcep_for_sr(analysis_sr: u32) -> &'static [f32; MCEP_ORDER] {
    if analysis_sr >= FULLBAND_ANALYSIS_SR_HZ {
        static MCEP_32K: OnceLock<[f32; MCEP_ORDER]> = OnceLock::new();
        MCEP_32K.get_or_init(|| {
            let mut log_mag = [0.0_f64; FULLBAND_SPEC_BINS];
            let bin_hz = f64::from(FULLBAND_ANALYSIS_SR_HZ) / 1024.0;
            for (k, slot) in log_mag.iter_mut().enumerate() {
                *slot = open_tract_breath_log_mag_at_hz((k as f64) * bin_hz);
            }
            log_spectrum_to_mcep_for_sr(&log_mag, FULLBAND_ANALYSIS_SR_HZ)
        })
    } else {
        static MCEP_16K: OnceLock<[f32; MCEP_ORDER]> = OnceLock::new();
        MCEP_16K.get_or_init(|| {
            let mut log_mag = [0.0_f64; VOCODER_SPEC_BINS];
            let bin_hz = f64::from(ANALYSIS_SR_HZ) / 512.0;
            for (k, slot) in log_mag.iter_mut().enumerate() {
                *slot = open_tract_breath_log_mag_at_hz((k as f64) * bin_hz);
            }
            log_spectrum_to_mcep_for_sr(&log_mag, ANALYSIS_SR_HZ)
        })
    }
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

fn estimate_bank_voiced_log_energy(bank: &DiphoneBank, selected: &[SelectedDiphone]) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for sel in selected {
        for frame in bank.unit_frames(sel.unit_index) {
            if frame.voiced && frame.log_energy > -8.5 && frame.log_energy.is_finite() {
                sum += f64::from(frame.log_energy);
                count += 1;
            }
        }
    }
    if count > 0 {
        (sum / (count as f64)).clamp(-5.5, -0.8) as f32
    } else {
        -2.3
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

/// Emits quiet cognitive pause frames plus a physically shaped open-tract inhalation breath
/// when `is_breath` is true and `breath_level > 0.02`.
#[allow(clippy::too_many_arguments)]
fn emit_pause_or_breath_frames(
    dst: &mut Vec<TrackSample>,
    gap_start_s: f32,
    gap_frames: usize,
    is_breath: bool,
    is_leading: bool,
    ref_voiced_log_e: f32,
    breath_level: f32,
    analysis_sr: u32,
) {
    if gap_frames == 0 {
        return;
    }
    if !is_breath || breath_level <= 0.02 || gap_frames < 12 {
        for f_i in 0..gap_frames {
            dst.push(TrackSample {
                frame: silence_frame(),
                micro_delta_st: 0.0,
                micro_f0_weight: 0.0,
                target_t_s: gap_start_s + (f_i as f32 + 0.5) * FRAME_HOP_S,
            });
        }
        return;
    }

    // Reserve natural pre-onset glottal-adduction readiness right before speech begins.
    let pre_onset_still = if is_leading { 5usize } else { 9usize };
    let avail = gap_frames.saturating_sub(pre_onset_still);
    if avail < 8 {
        for f_i in 0..gap_frames {
            dst.push(TrackSample {
                frame: silence_frame(),
                micro_delta_st: 0.0,
                micro_f0_weight: 0.0,
                target_t_s: gap_start_s + (f_i as f32 + 0.5) * FRAME_HOP_S,
            });
        }
        return;
    }

    let max_breath_frames = if is_leading { 22usize } else { 48usize };
    let wanted_breath = if is_leading {
        avail.min(max_breath_frames)
    } else {
        ((avail as f32) * 0.46).round() as usize
    };
    let breath_len = wanted_breath.clamp(10.min(avail), max_breath_frames.min(avail));
    let quiet_before = gap_frames.saturating_sub(breath_len + pre_onset_still);

    let breath_mcep = *open_tract_breath_mcep_for_sr(analysis_sr);
    // Subtle, tactile studio human inhalation (~ -27 to -24 dB below voiced speech RMS —
    // unmistakably alive without ever sounding loud or gaspy).
    let lead_trim = if is_leading { -0.45_f32 } else { 0.0_f32 };
    let peak_log_e =
        (ref_voiced_log_e - 3.05 + 0.55 * (breath_level - 0.35) + lead_trim).clamp(-10.2, -4.6);

    for f_i in 0..gap_frames {
        let target_t_s = gap_start_s + (f_i as f32 + 0.5) * FRAME_HOP_S;
        let frame = if f_i >= quiet_before && f_i < quiet_before + breath_len {
            let local = f_i - quiet_before;
            let u = (local as f32 + 0.5) / (breath_len as f32);
            // Smooth asymmetric inhalation swell (peaks ~43% through, gentle organic taper).
            let raw_env = u.powf(1.15) * (1.0 - u).powf(1.55);
            let norm_env = (raw_env / 0.145).clamp(0.0, 1.0);
            let log_e = if norm_env > 0.015 {
                (peak_log_e + norm_env.ln()).clamp(-13.8, peak_log_e)
            } else {
                -13.8
            };
            AcousticFrame {
                mcep: breath_mcep,
                ap: [1.0; AP_BANDS],
                f0_hz: 0.0,
                log_energy: log_e,
                voiced: false,
                tilt_db: 0.0,
            }
        } else {
            silence_frame()
        };
        dst.push(TrackSample {
            frame,
            micro_delta_st: 0.0,
            micro_f0_weight: 0.0,
            target_t_s,
        });
    }
}

/// Applies living phrase-level voice-quality dynamics across each speech breath-group:
/// 1. Soft phrase-initial glottal adduction (`~25 ms`) + gentle `-0.7 dB` onset warmth (`tilt_db`),
/// 2. Subglottal support + `+1.2 dB` nuclear brilliance (`tilt_db`) on stressed focus vowels,
/// 3. Phrase-final breath-group pressure declination, warm `-1.8 dB` declarative spectral tilt,
///    breathy offset, and gentle declarative pitch relaxation while preserving rising questions.
#[allow(clippy::too_many_lines)]
fn apply_phrase_voice_quality_arc(
    frames: &mut [AcousticFrame],
    track: &[TrackSample],
    targets: &[TargetSegment],
    profile: &SpeakerProfile,
) {
    if frames.len() < 12 || frames.len() != track.len() {
        return;
    }

    // Identify contiguous speech islands separated by quiet/breath pauses (`>= 10` frames = 50 ms).
    let is_quiet = |f: &AcousticFrame| !f.voiced && f.log_energy < -6.2;
    let mut phrases: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, pause_after_frames)
    let mut i = 0usize;
    while i < frames.len() {
        while i < frames.len() && is_quiet(&frames[i]) {
            i += 1;
        }
        if i >= frames.len() {
            break;
        }
        let start = i;
        let mut end = i;
        while i < frames.len() {
            if is_quiet(&frames[i]) {
                let q_start = i;
                while i < frames.len() && is_quiet(&frames[i]) {
                    i += 1;
                }
                let q_len = i - q_start;
                if q_len >= 10 || i >= frames.len() {
                    phrases.push((start, end, if i >= frames.len() { 80 } else { q_len }));
                    break;
                }
            } else {
                end = i + 1;
                i += 1;
            }
        }
        if i >= frames.len() && phrases.last().is_none_or(|p| p.0 != start) {
            phrases.push((start, end, 80));
        }
    }

    let fry_tendency = profile.habits.fry_tendency.clamp(0.0, 0.85);
    let mut tgt_idx = 0usize;

    for (p_start, p_end, pause_after) in phrases {
        let p_len = p_end.saturating_sub(p_start);
        if p_len < 6 {
            continue;
        }

        // 1. Gentle phrase-initial glottal adduction on the first ~25 ms of voiced speech
        //    with soft `-0.7 dB` spectral-tilt onset warmth.
        let onset_voiced_limit = 5usize;
        let mut seen_voiced = 0usize;
        for frame in &mut frames[p_start..p_end] {
            if frame.voiced {
                if seen_voiced < onset_voiced_limit {
                    let u = (seen_voiced as f32 + 0.5) / (onset_voiced_limit as f32);
                    let fade = 1.0 - u;
                    frame.log_energy = (frame.log_energy - 0.14 * fade * fade).clamp(-13.8, 0.2);
                    frame.tilt_db = (frame.tilt_db - 0.7 * fade).clamp(-4.0, 4.0);
                    for band in &mut frame.ap {
                        *band = (*band + 0.05 * fade).clamp(0.005, 0.96);
                    }
                }
                seen_voiced += 1;
                if seen_voiced >= onset_voiced_limit {
                    break;
                }
            }
        }

        // 2. Diaphragm support & `+1.2 dB` spectral-tilt clarity on stressed vowel nuclei.
        for idx in p_start..p_end {
            let t_s = track[idx].target_t_s;
            while tgt_idx + 1 < targets.len() && targets[tgt_idx].end_s <= t_s {
                tgt_idx += 1;
            }
            if let Some(seg) = targets.get(tgt_idx)
                && seg.stress_class == 1
                && seg.symbol.is_vowel()
                && frames[idx].voiced
                && frames[idx].log_energy > -8.5
            {
                frames[idx].log_energy = (frames[idx].log_energy + 0.09).clamp(-13.8, 0.2);
                frames[idx].tilt_db = (frames[idx].tilt_db + 1.2).clamp(-4.0, 4.0);
            }
        }

        // 3. Phrase-final breath-group pressure taper, breathy offset, warm declarative tilt,
        //    and declarative finality (while preserving rising yes/no question tails).
        let is_major_break = pause_after >= 52; // >= 260 ms (sentence boundary or end)
        let is_medium_break = pause_after >= 24; // >= 120 ms (comma / clause boundary)
        let tail_len = if is_major_break {
            34usize.min(p_len / 2)
        } else if is_medium_break {
            18usize.min(p_len / 2)
        } else {
            10usize.min(p_len / 3)
        };
        if tail_len < 4 {
            continue;
        }
        let tail_start = p_end - tail_len;
        // Detect rising yes/no question intonation so we NEVER pull a question's final rise down!
        let mid_f0 = frames[p_start..tail_start]
            .iter()
            .rev()
            .find(|f| f.voiced && f.f0_hz > 40.0)
            .map_or(0.0, |f| f.f0_hz);
        let tail_end_f0 = frames[tail_start..p_end]
            .iter()
            .rev()
            .find(|f| f.voiced && f.f0_hz > 40.0)
            .map_or(0.0, |f| f.f0_hz);
        let is_rising_question = mid_f0 > 40.0 && tail_end_f0 > mid_f0 * 1.06;

        let max_drop_neper = if is_major_break && !is_rising_question {
            0.36_f32
        } else if is_medium_break || is_rising_question {
            0.14_f32
        } else {
            0.08_f32
        };

        for (offset, frame) in frames[tail_start..p_end].iter_mut().enumerate() {
            let u = (offset as f32 + 0.5) / (tail_len as f32);
            if frame.log_energy > -11.5 {
                frame.log_energy =
                    (frame.log_energy - max_drop_neper * u.powf(1.65)).clamp(-13.8, 0.2);
            }
            if frame.voiced && !is_rising_question {
                if is_major_break {
                    frame.tilt_db = (frame.tilt_db - 1.8 * u.powf(1.35)).clamp(-4.0, 4.0);
                    let breath_add = 0.08 * u.powf(1.6);
                    for band in &mut frame.ap[1..] {
                        *band = (*band + breath_add).clamp(0.005, 0.96);
                    }
                    // Gentle final declarative pitch relaxation into natural vocal-fold ease.
                    if u > 0.55 && frame.f0_hz > 45.0 {
                        let tail_u = (u - 0.55) / 0.45;
                        let drop_st = (0.60 + 0.80 * fry_tendency) * tail_u * tail_u;
                        frame.f0_hz =
                            (frame.f0_hz * 2.0_f32.powf(-drop_st / 12.0)).clamp(35.0, 950.0);
                    }
                } else if is_medium_break {
                    frame.tilt_db = (frame.tilt_db - 0.8 * u.powf(1.35)).clamp(-4.0, 4.0);
                }
            }
        }
    }
}

#[inline]
fn is_contiguous_pair(prev: &DiphoneUnit, cur: &DiphoneUnit) -> bool {
    prev.utt_id == cur.utt_id
        && prev.seg_idx.checked_add(1) == Some(cur.seg_idx)
        && prev.right == cur.left
        && prev.right != DiphoneSymbol::Pau
}

const fn phone_join_sensitivity(sym: DiphoneSymbol) -> f32 {
    if matches!(
        sym,
        DiphoneSymbol::Pau | DiphoneSymbol::P | DiphoneSymbol::T | DiphoneSymbol::K
    ) {
        0.50
    } else if sym.is_vowel() || sym.is_liquid_glide() {
        1.35
    } else if sym.is_nasal() {
        1.10
    } else if matches!(
        sym,
        DiphoneSymbol::F
            | DiphoneSymbol::Th
            | DiphoneSymbol::S
            | DiphoneSymbol::Sh
            | DiphoneSymbol::Hh
            | DiphoneSymbol::Ch
    ) {
        0.68
    } else {
        0.90
    }
}

fn compute_target_cost(unit: &DiphoneUnit, req: &DiphoneRequest, fallback_penalty: f32) -> f32 {
    let stress_diff = unit.stress_class.abs_diff(req.stress_class);
    let stress_cost = match stress_diff {
        0 => 0.0,
        1 => 1.2,
        _ => 2.8,
    };

    let unit_is_final = unit.stress_class == 2 || unit.right == DiphoneSymbol::Pau;
    let final_cost = if unit_is_final == req.is_phrase_final {
        0.0
    } else {
        2.5
    };

    let left_ctx_cost = if unit.left_ctx == req.left_ctx {
        0.0
    } else {
        1.15
    };
    let right_ctx_cost = if unit.right_ctx == req.right_ctx {
        0.0
    } else {
        1.15
    };

    let unit_dur = unit.duration_s().max(FRAME_HOP_S);
    let target_dur = (req.target_left_dur_s + req.target_right_dur_s).max(FRAME_HOP_S);
    let dur_cost = 1.4 * (unit_dur / target_dur).ln().abs();

    // Generous ±2.0 st natural-prosody deadband so contiguous multi-phone chains stay unbroken,
    // ramping steeply above 2.0..4.5 st to reject shouted/out-of-register outlier recordings.
    let f0_cost = if let Some(tgt_f0) = req.target_f0_hz
        && tgt_f0 > MIN_VOICED_F0_HZ
        && unit.median_f0_hz > MIN_VOICED_F0_HZ
    {
        let diff_st = (12.0 * (unit.median_f0_hz / tgt_f0).log2()).abs().min(12.0);
        if diff_st <= 2.0 {
            0.06 * diff_st
        } else {
            0.12 + 0.36 * (diff_st - 2.0) + 0.38 * (diff_st - 4.5).max(0.0)
        }
    } else {
        0.0
    };

    stress_cost
        + final_cost
        + left_ctx_cost
        + right_ctx_cost
        + dur_cost
        + f0_cost
        + fallback_penalty
}

fn compute_join_cost(prev: &DiphoneUnit, cur: &DiphoneUnit) -> f32 {
    if is_contiguous_pair(prev, cur) {
        return CONTIGUOUS_JOIN_BONUS;
    }

    let mut sq_dist = 0.0_f32;
    let mut delta_sq = 0.0_f32;
    for k in 0..JOIN_FEAT_DIM {
        let diff = prev.end_feat[k] - cur.start_feat[k];
        sq_dist += diff * diff;
        let v_diff = prev.end_delta_feat[k] - cur.start_delta_feat[k];
        delta_sq += v_diff * v_diff;
    }
    let cep_cost = 0.35 * sq_dist.sqrt();
    let delta_cep_cost = 0.18 * delta_sq.sqrt();
    let energy_cost = 2.4 * (prev.end_energy() - cur.start_energy()).abs();
    let voice_cost = if prev.end_voiced() == cur.start_voiced() {
        0.0
    } else {
        2.5
    };
    let prev_edge_f0 = if prev.end_f0_hz > MIN_VOICED_F0_HZ {
        prev.end_f0_hz
    } else {
        prev.median_f0_hz
    };
    let cur_edge_f0 = if cur.start_f0_hz > MIN_VOICED_F0_HZ {
        cur.start_f0_hz
    } else {
        cur.median_f0_hz
    };
    let f0_cost = if prev.end_voiced()
        && cur.start_voiced()
        && prev_edge_f0 > MIN_VOICED_F0_HZ
        && cur_edge_f0 > MIN_VOICED_F0_HZ
    {
        let st_jump = (12.0 * (prev_edge_f0 / cur_edge_f0).log2()).abs().min(12.0);
        0.28 * st_jump + 0.20 * (st_jump - 2.5).max(0.0)
    } else {
        0.0
    };
    let sensitivity = phone_join_sensitivity(cur.left);
    sensitivity * (cep_cost + delta_cep_cost + energy_cost + f0_cost) + voice_cost
}

fn silence_frame() -> AcousticFrame {
    AcousticFrame::default()
}

fn render_scaled_unit(
    unit_frames: &[AcousticFrame],
    unit: &DiphoneUnit,
    sel: &SelectedDiphone,
    target_left_dur_s: f32,
    target_right_dur_s: f32,
    speaker_base_f0_hz: f32,
) -> (Vec<TrackSample>, usize, usize) {
    let n_frames = unit_frames.len();
    if n_frames == 0 {
        return (
            vec![TrackSample {
                frame: silence_frame(),
                micro_delta_st: 0.0,
                micro_f0_weight: MICRO_F0_BLEND,
                target_t_s: sel.boundary_s,
            }],
            1,
            0,
        );
    }

    let ref_f0 = unit
        .median_voiced_f0_hz()
        .unwrap_or_else(|| speaker_base_f0_hz.max(50.0));
    let raw_pairs: Vec<(AcousticFrame, f32)> = unit_frames
        .iter()
        .map(|&frame| {
            let delta_st =
                if frame.voiced && frame.f0_hz > MIN_VOICED_F0_HZ && ref_f0 > MIN_VOICED_F0_HZ {
                    (12.0 * (frame.f0_hz / ref_f0).log2()).clamp(-MAX_MICRO_F0_ST, MAX_MICRO_F0_ST)
                } else {
                    0.0
                };
            (frame, delta_st)
        })
        .collect();

    let bound = usize::from(unit.boundary_frame).clamp(1, n_frames.saturating_sub(1).max(1));
    let left_slice = &raw_pairs[..bound.min(n_frames)];
    let right_slice = if bound < n_frames {
        &raw_pairs[bound..]
    } else {
        &raw_pairs[n_frames - 1..]
    };

    let left_out_n = scaled_half_frame_count(sel.target_left, left_slice.len(), target_left_dur_s);
    let right_out_n =
        scaled_half_frame_count(sel.target_right, right_slice.len(), target_right_dur_s);

    let mut out = Vec::with_capacity(left_out_n + right_out_n);
    resample_half_frames(
        left_slice,
        left_out_n,
        sel.start_s,
        sel.boundary_s,
        &mut out,
    );
    resample_half_frames(
        right_slice,
        right_out_n,
        sel.boundary_s,
        sel.end_s,
        &mut out,
    );
    (out, left_out_n, right_out_n)
}

fn scaled_half_frame_count(sym: DiphoneSymbol, nat_frames: usize, target_dur_s: f32) -> usize {
    if nat_frames == 0 {
        return 0;
    }
    if sym == DiphoneSymbol::Pau {
        let wanted = (target_dur_s / FRAME_HOP_S).round().max(1.0) as usize;
        return wanted.clamp(1, 6);
    }
    let nat_s = (nat_frames as f32 * FRAME_HOP_S).max(FRAME_HOP_S);
    let raw_ratio = (target_dur_s / nat_s).max(0.1);
    let clamped_ratio = if sym.is_plosive() || sym.is_affricate() {
        // Burst-preserving scaling: stop & affricate bursts stay faithful to natural human timing.
        raw_ratio.clamp(0.85, 1.18)
    } else if matches!(
        sym,
        DiphoneSymbol::F
            | DiphoneSymbol::V
            | DiphoneSymbol::Th
            | DiphoneSymbol::Dh
            | DiphoneSymbol::S
            | DiphoneSymbol::Z
            | DiphoneSymbol::Sh
            | DiphoneSymbol::Zh
            | DiphoneSymbol::Hh
    ) {
        // Protect weak fricatives (especially initial `/ð/` in "The air") from over-compression.
        raw_ratio.clamp(0.86, 1.45)
    } else {
        // Respect natural human CMU Arctic unit pace without rushing vowels or sonorants.
        raw_ratio.clamp(0.84, 1.60)
    };
    ((nat_frames as f32 * clamped_ratio).round() as usize).max(MIN_HALF_FRAMES.min(nat_frames))
}

fn resample_half_frames(
    src: &[(AcousticFrame, f32)],
    out_len: usize,
    t_start_s: f32,
    t_end_s: f32,
    dst: &mut Vec<TrackSample>,
) {
    let src_len = src.len();
    if src_len == 0 || out_len == 0 {
        return;
    }
    let span_s = (t_end_s - t_start_s).max(0.0);
    if out_len == 1 {
        dst.push(TrackSample {
            frame: src[0].0,
            micro_delta_st: src[0].1,
            micro_f0_weight: MICRO_F0_BLEND,
            target_t_s: t_start_s + 0.5 * span_s,
        });
        return;
    }
    let max_pos = (src_len - 1) as f32;
    let denom = (out_len - 1) as f32;
    let out_f = out_len as f32;
    for j in 0..out_len {
        let target_t_s = t_start_s + span_s * ((j as f32 + 0.5) / out_f);
        if src_len == out_len {
            dst.push(TrackSample {
                frame: src[j].0,
                micro_delta_st: src[j].1,
                micro_f0_weight: MICRO_F0_BLEND,
                target_t_s,
            });
            continue;
        }
        let pos = (j as f32 * max_pos / denom).clamp(0.0, max_pos);
        let lo = (pos.floor() as usize).min(src_len - 1);
        let hi = (lo + 1).min(src_len - 1);
        let frac = pos - lo as f32;
        let frame = src[lo].0.lerp(&src[hi].0, frac);
        let delta = src[lo].1 * (1.0 - frac) + src[hi].1 * frac;
        dst.push(TrackSample {
            frame,
            micro_delta_st: delta,
            micro_f0_weight: MICRO_F0_BLEND,
            target_t_s,
        });
    }
}

/// Equalizes `log_energy` and low-order Bark-cepstral (`mcep[0..18]`) discontinuities smoothly
/// across non-contiguous continuous-phone joins so mid-vowel / mid-sonorant splices produce zero
/// loudness bumps or timbre seams while leaving plosive transients untouched.
///
/// Keeps the equalization plateau constant across the `xfade` overlap window and decays via a
/// raised cosine smoothly outward into each half-phone so the crossfade never overshoots or
/// introduces an inflection step.
fn smooth_join_boundary(
    dst: &mut [TrackSample],
    src: &mut [TrackSample],
    prev_right_len: usize,
    cur_left_len: usize,
    xfade: usize,
) {
    let (Some(prev_edge), Some(cur_edge)) = (dst.last().copied(), src.first().copied()) else {
        return;
    };
    if prev_edge.frame.voiced != cur_edge.frame.voiced {
        return;
    }
    if prev_edge.frame.log_energy < -11.5 || cur_edge.frame.log_energy < -11.5 {
        return;
    }

    let plateau_decay = |k: usize, plateau: usize, total: usize| -> f32 {
        if k < plateau {
            1.0
        } else {
            let tail_len = total.saturating_sub(plateau).max(1);
            let frac = ((k - plateau + 1) as f32 / (tail_len as f32)).clamp(0.0, 1.0);
            f32::midpoint(1.0, (std::f32::consts::PI * frac).cos())
        }
    };

    // 1. Raised-cosine decaying log-energy equalization across the shared center phone.
    let delta_e = (prev_edge.frame.log_energy - cur_edge.frame.log_energy).clamp(-1.15, 1.15);
    let energy_back_len = prev_right_len.min(dst.len()).min(xfade + 6);
    let energy_fwd_len = cur_left_len.min(src.len()).min(xfade + 8);
    let back_plat = xfade.min(energy_back_len);
    let fwd_plat = xfade.min(energy_fwd_len);
    for k in 0..energy_back_len {
        let decay = plateau_decay(k, back_plat, energy_back_len);
        let idx = dst.len() - 1 - k;
        if dst[idx].frame.voiced == prev_edge.frame.voiced {
            dst[idx].frame.log_energy =
                (dst[idx].frame.log_energy - 0.48 * delta_e * decay).clamp(-13.8, 0.2);
        }
    }
    for (k, item) in src.iter_mut().take(energy_fwd_len).enumerate() {
        let decay = plateau_decay(k, fwd_plat, energy_fwd_len);
        if item.frame.voiced == cur_edge.frame.voiced {
            item.frame.log_energy =
                (item.frame.log_energy + 0.48 * delta_e * decay).clamp(-13.8, 0.2);
        }
    }

    // 2. Symmetric Bark-cepstral C¹ boundary ramp on voiced continuous phones (`mcep[0..22]`).
    if prev_edge.frame.voiced && cur_edge.frame.voiced {
        let cep_back_len = prev_right_len.min(dst.len()).min(xfade + 4);
        let cep_fwd_len = cur_left_len.min(src.len()).min(xfade + 4);
        let cep_back_plat = xfade.min(cep_back_len);
        let cep_fwd_plat = xfade.min(cep_fwd_len);
        let cep_dims = 22.min(MCEP_ORDER);
        let mut diff = [0.0_f32; 22];
        for (d, slot) in diff.iter_mut().enumerate().take(cep_dims) {
            *slot = (prev_edge.frame.mcep[d] - cur_edge.frame.mcep[d]).clamp(-3.0, 3.0);
        }
        for k in 0..cep_back_len {
            let decay = plateau_decay(k, cep_back_plat, cep_back_len);
            let idx = dst.len() - 1 - k;
            if dst[idx].frame.voiced {
                for (d, &delta_c) in diff.iter().enumerate().take(cep_dims) {
                    dst[idx].frame.mcep[d] -= 0.40 * delta_c * decay;
                }
            }
        }
        for (k, item) in src.iter_mut().take(cep_fwd_len).enumerate() {
            let decay = plateau_decay(k, cep_fwd_plat, cep_fwd_len);
            if item.frame.voiced {
                for (d, &delta_c) in diff.iter().enumerate().take(cep_dims) {
                    item.frame.mcep[d] += 0.40 * delta_c * decay;
                }
            }
        }
    }
}

fn append_with_cosine_crossfade(dst: &mut Vec<TrackSample>, src: &[TrackSample], max_xfade: usize) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() || max_xfade == 0 {
        dst.extend_from_slice(src);
        return;
    }
    let xfade = max_xfade.min(dst.len()).min(src.len());
    let dst_start = dst.len() - xfade;
    for k in 0..xfade {
        let u = (k as f32 + 0.5) / xfade as f32;
        let weight = 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
        let prev = dst[dst_start + k];
        let cur = src[k];
        let blended_frame = prev.frame.lerp(&cur.frame, weight);
        let blended_delta = prev.micro_delta_st * (1.0 - weight) + cur.micro_delta_st * weight;
        let blended_weight = prev.micro_f0_weight * (1.0 - weight) + cur.micro_f0_weight * weight;
        let blended_t = prev.target_t_s * (1.0 - weight) + cur.target_t_s * weight;
        dst[dst_start + k] = TrackSample {
            frame: blended_frame,
            micro_delta_st: blended_delta,
            micro_f0_weight: blended_weight,
            target_t_s: blended_t,
        };
    }
    dst.extend_from_slice(&src[xfade..]);
}

fn smooth_micro_f0_deltas(raw: &[f32], voiced: &[bool]) -> Vec<f32> {
    let len = raw.len();
    if len == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; len];
    for idx in 0..len {
        if !voiced[idx] {
            continue;
        }
        let mut num = 0.5 * raw[idx];
        let mut den = 0.5_f32;
        if idx > 0 && voiced[idx - 1] {
            num += 0.25 * raw[idx - 1];
            den += 0.25;
        }
        if idx + 1 < len && voiced[idx + 1] {
            num += 0.25 * raw[idx + 1];
            den += 0.25;
        }
        out[idx] = (num / den).clamp(-MAX_MICRO_F0_ST, MAX_MICRO_F0_ST);
    }
    out
}

fn write_quantized_frame(out: &mut Vec<u8>, frame: &AcousticFrame) {
    for &coeff in &frame.mcep {
        let sanitized = if coeff.is_finite() { coeff } else { 0.0 };
        let q = (sanitized * MCEP_Q_SCALE)
            .round()
            .clamp(-32_767.0, 32_767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    for &band in &frame.ap {
        let sanitized = if band.is_finite() {
            band.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let q = (sanitized * 255.0).round().clamp(0.0, 255.0) as u8;
        out.push(q);
    }
    let q_f0: u16 = if frame.voiced && frame.f0_hz.is_finite() && frame.f0_hz > 0.0 {
        (frame.f0_hz * F0_Q_SCALE).round().clamp(1.0, 65_535.0) as u16
    } else {
        0
    };
    out.extend_from_slice(&q_f0.to_le_bytes());

    let e_val = if frame.log_energy.is_finite() {
        frame.log_energy
    } else {
        -13.8
    };
    let q_e = (e_val * ENERGY_Q_SCALE).round().clamp(-32_767.0, 32_767.0) as i16;
    out.extend_from_slice(&q_e.to_le_bytes());
}

fn read_quantized_frame(rd: &mut ByteReader<'_>) -> Result<AcousticFrame, String> {
    let mut mcep = [0.0_f32; MCEP_ORDER];
    for slot in &mut mcep {
        *slot = f32::from(rd.read_i16()?) / MCEP_Q_SCALE;
    }
    let mut ap = [0.0_f32; AP_BANDS];
    for slot in &mut ap {
        *slot = f32::from(rd.read_u8()?) / 255.0;
    }
    let q_f0 = rd.read_u16()?;
    let voiced = q_f0 > 0;
    let f0_hz = if voiced {
        f32::from(q_f0) / F0_Q_SCALE
    } else {
        0.0
    };
    let log_energy = f32::from(rd.read_i16()?) / ENERGY_Q_SCALE;
    Ok(AcousticFrame {
        mcep,
        ap,
        f0_hz,
        log_energy,
        voiced,
        tilt_db: 0.0,
    })
}

fn read_bank_meta_v2(rd: &mut ByteReader<'_>) -> Result<BankSpeakerMeta, String> {
    let name_len = usize::from(rd.read_u16()?);
    let name_raw = rd.read_bytes(name_len)?;
    let name = String::from_utf8(name_raw.to_vec())
        .map_err(|err| format!("invalid UTF-8 speaker name in .gbank: {err}"))?;
    let flags = rd.read_u8()?;
    let is_female = (flags & 1) != 0;
    let base_f0_hz = rd.read_f32()?;
    let tract_length_cm = rd.read_f32()?;
    let sample_rate = rd.read_u32()?;
    if !base_f0_hz.is_finite() || !tract_length_cm.is_finite() || sample_rate == 0 {
        return Err(String::from("invalid speaker metadata values in .gbank"));
    }
    let mut mean_mcep = [0.0_f32; MCEP_ORDER];
    for slot in &mut mean_mcep {
        let val = rd.read_f32()?;
        if !val.is_finite() {
            return Err(String::from("non-finite mean_mcep value in .gbank"));
        }
        *slot = val;
    }
    Ok(BankSpeakerMeta {
        name,
        is_female,
        base_f0_hz,
        tract_length_cm,
        sample_rate,
        mean_mcep,
    })
}

fn read_unit_descriptor_v2(
    rd: &mut ByteReader<'_>,
    frame_pool: &[AcousticFrame],
    unit_idx: usize,
) -> Result<DiphoneUnit, String> {
    let left_raw = rd.read_u8()?;
    let right_raw = rd.read_u8()?;
    let left = DiphoneSymbol::from_u8(left_raw)
        .ok_or_else(|| format!("invalid left symbol {left_raw} at unit {unit_idx}"))?;
    let right = DiphoneSymbol::from_u8(right_raw)
        .ok_or_else(|| format!("invalid right symbol {right_raw} at unit {unit_idx}"))?;
    let stress_class = rd.read_u8()?;
    let left_ctx = rd.read_u8()?;
    let right_ctx = rd.read_u8()?;
    let utt_id = rd.read_u16()?;
    let seg_idx = rd.read_u16()?;
    let boundary_frame = rd.read_u16()?;
    let frame_start = rd.read_u32()?;
    let frame_len = rd.read_u16()?;
    if frame_len == 0 {
        return Err(format!("empty frame span at unit {unit_idx}"));
    }
    if boundary_frame > frame_len {
        return Err(format!(
            "boundary_frame {boundary_frame} exceeds frame_len {frame_len} at unit {unit_idx}"
        ));
    }
    let start_usize = frame_start as usize;
    let end_usize = start_usize
        .checked_add(usize::from(frame_len))
        .ok_or_else(|| format!("frame range overflow at unit {unit_idx}"))?;
    if end_usize > frame_pool.len() {
        return Err(format!(
            "unit {unit_idx} frame range {start_usize}..{end_usize} exceeds frame_pool length {}",
            frame_pool.len()
        ));
    }
    Ok(DiphoneUnit::from_pool_slice(
        left,
        right,
        stress_class,
        left_ctx,
        right_ctx,
        utt_id,
        seg_idx,
        boundary_frame,
        frame_start,
        &frame_pool[start_usize..end_usize],
    ))
}

/// Diagonal Gaussian + Bernoulli-voicing + aperiodicity acoustic model for one
/// [`DiphoneSymbol`] used by the zero-dependency Viterbi forced aligner.
#[derive(Debug, Clone, Copy)]
struct SymbolAcousticModel {
    mcep_mean: [f32; ALIGN_MCEP_DIMS],
    mcep_var: [f32; ALIGN_MCEP_DIMS],
    voiced_prob: f32,
    energy_mean: f32,
    energy_var: f32,
    ap_mid_mean: f32,
    ap_mid_var: f32,
    ap_hi_mean: f32,
    ap_hi_var: f32,
    is_pau: bool,
    /// Frame energy below which non-silence phones are penalized (deep silence floor).
    silence_floor_e: f32,
    /// Penalty per nat of energy below `silence_floor_e`.
    silence_weight: f32,
}

#[inline]
fn frame_ap_summary(frame: &AcousticFrame) -> (f32, f32) {
    let mid = f32::midpoint(frame.ap[1], frame.ap[2]).clamp(0.0, 1.0);
    let hi = f32::midpoint(frame.ap[3], frame.ap[4]).clamp(0.0, 1.0);
    (mid, hi)
}

impl SymbolAcousticModel {
    fn default_for(sym: DiphoneSymbol, speech_mean: &[f32; ALIGN_MCEP_DIMS]) -> Self {
        if sym == DiphoneSymbol::Pau {
            Self {
                mcep_mean: [0.0; ALIGN_MCEP_DIMS],
                mcep_var: [4.0; ALIGN_MCEP_DIMS],
                voiced_prob: 0.02,
                energy_mean: -12.5,
                energy_var: 2.5,
                ap_mid_mean: 0.92,
                ap_mid_var: 0.08,
                ap_hi_mean: 0.95,
                ap_hi_var: 0.08,
                is_pau: true,
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            }
        } else if sym.is_vowel() || sym.is_nasal() || sym.is_liquid_glide() {
            Self {
                mcep_mean: *speech_mean,
                mcep_var: [2.5; ALIGN_MCEP_DIMS],
                voiced_prob: 0.92,
                energy_mean: -3.0,
                energy_var: 4.0,
                ap_mid_mean: 0.14,
                ap_mid_var: 0.06,
                ap_hi_mean: 0.35,
                ap_hi_var: 0.10,
                is_pau: false,
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            }
        } else if matches!(
            sym,
            DiphoneSymbol::B
                | DiphoneSymbol::D
                | DiphoneSymbol::G
                | DiphoneSymbol::V
                | DiphoneSymbol::Dh
                | DiphoneSymbol::Z
                | DiphoneSymbol::Zh
                | DiphoneSymbol::Jh
        ) {
            Self {
                mcep_mean: *speech_mean,
                mcep_var: [2.5; ALIGN_MCEP_DIMS],
                voiced_prob: 0.62,
                energy_mean: -5.0,
                energy_var: 5.0,
                ap_mid_mean: 0.45,
                ap_mid_var: 0.12,
                ap_hi_mean: 0.68,
                ap_hi_var: 0.12,
                is_pau: false,
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            }
        } else {
            Self {
                mcep_mean: *speech_mean,
                mcep_var: [2.5; ALIGN_MCEP_DIMS],
                voiced_prob: 0.08,
                energy_mean: -6.0,
                energy_var: 6.0,
                ap_mid_mean: 0.84,
                ap_mid_var: 0.08,
                ap_hi_mean: 0.92,
                ap_hi_var: 0.06,
                is_pau: false,
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            }
        }
    }

    #[inline]
    fn emission_cost(&self, frame: &AcousticFrame) -> f32 {
        let mut cep_nll = 0.0_f32;
        for d in 0..ALIGN_MCEP_DIMS {
            let diff = frame.mcep[d] - self.mcep_mean[d];
            let var = self.mcep_var[d];
            cep_nll += f32::midpoint((diff * diff) / var, var.ln());
        }
        let e_diff = if self.is_pau {
            // One-sided: silence may be arbitrarily quiet, only louder-than-floor costs.
            (frame.log_energy - self.energy_mean).max(0.0)
        } else {
            frame.log_energy - self.energy_mean
        };
        let energy_nll = f32::midpoint((e_diff * e_diff) / self.energy_var, self.energy_var.ln());
        let vp = if frame.voiced {
            self.voiced_prob
        } else {
            1.0 - self.voiced_prob
        };
        let voice_nll = -vp.clamp(0.01, 0.99).ln();
        let (ap_mid, ap_hi) = frame_ap_summary(frame);
        let d_mid = ap_mid - self.ap_mid_mean;
        let d_hi = ap_hi - self.ap_hi_mean;
        let ap_nll = f32::midpoint((d_mid * d_mid) / self.ap_mid_var, self.ap_mid_var.ln())
            + f32::midpoint((d_hi * d_hi) / self.ap_hi_var, self.ap_hi_var.ln());

        if self.is_pau {
            // Silence is identified by low energy, unvoiced status, and high aperiodicity rather
            // than vocal-tract cepstrum.
            0.05 * cep_nll + 2.4 * energy_nll + 4.2 * voice_nll + 0.8 * ap_nll
        } else {
            // Deep-silence penalty: speech phones must not swallow long pauses.
            let silence_pen =
                self.silence_weight * (self.silence_floor_e - frame.log_energy).max(0.0);
            0.30 * cep_nll + 2.0 * energy_nll + 4.0 * voice_nll + 1.4 * ap_nll + silence_pen
        }
    }
}

/// Converts raw text (English or Ukrainian Cyrillic) into a canonical [`DiphoneSymbol`]
/// sequence wrapped in leading and trailing [`DiphoneSymbol::Pau`].
#[must_use]
pub fn text_to_diphone_symbols(text: &str) -> Vec<DiphoneSymbol> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let utt = crate::text::text_to_utterance(text);
    let scheduled = schedule_utterance(&utt, &SpeakingHabits::default());
    let targets = utterance_to_diphone_targets(&utt, &scheduled);
    let mut symbols: Vec<DiphoneSymbol> = targets.into_iter().map(|t| t.symbol).collect();
    if symbols.is_empty() {
        return symbols;
    }
    if symbols.first() != Some(&DiphoneSymbol::Pau) {
        symbols.insert(0, DiphoneSymbol::Pau);
    }
    if symbols.last() != Some(&DiphoneSymbol::Pau) {
        symbols.push(DiphoneSymbol::Pau);
    }
    symbols
}

/// Converts raw text (English or Ukrainian Cyrillic) into forced-alignment tokens
/// `(symbol, is_optional_pau)`, inserting a skippable optional [`DiphoneSymbol::Pau`] at every
/// word and clause boundary so dramatic pauses are absorbed cleanly while run-together words
/// skip silence with zero frames.
fn text_to_align_tokens(text: &str) -> Vec<(DiphoneSymbol, bool)> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let utt = crate::text::text_to_utterance(text);
    let scheduled = schedule_utterance(&utt, &SpeakingHabits::default());
    let targets = utterance_to_diphone_targets(&utt, &scheduled);
    if targets.is_empty() {
        return Vec::new();
    }

    // Collect start times of word-initial non-pause events to insert optional inter-word `Pau`.
    let mut word_starts: Vec<f32> = Vec::new();
    for sched in &scheduled {
        if sched.director.word_initial
            && !matches!(sched.phoneme, Phoneme::Silence | Phoneme::Breath)
            && word_starts
                .last()
                .is_none_or(|&w| sched.start_s > w + 0.004)
        {
            word_starts.push(sched.start_s);
        }
    }

    let mut tokens: Vec<(DiphoneSymbol, bool)> =
        Vec::with_capacity(targets.len() + word_starts.len() + 2);
    tokens.push((DiphoneSymbol::Pau, false));
    let mut word_cursor = 0usize;
    let mut seen_speech = false;

    for target in &targets {
        if target.symbol == DiphoneSymbol::Pau {
            if seen_speech && tokens.last().is_some_and(|&(s, _)| s != DiphoneSymbol::Pau) {
                tokens.push((DiphoneSymbol::Pau, true));
            }
            continue;
        }
        while word_cursor < word_starts.len() && word_starts[word_cursor] < target.start_s - 0.008 {
            word_cursor += 1;
        }
        let is_new_word = word_cursor < word_starts.len()
            && (word_starts[word_cursor] - target.start_s).abs() <= 0.008;
        if is_new_word {
            word_cursor += 1;
            if seen_speech && tokens.last().is_some_and(|&(s, _)| s != DiphoneSymbol::Pau) {
                tokens.push((DiphoneSymbol::Pau, true));
            }
        }
        tokens.push((target.symbol, false));
        seen_speech = true;
    }

    if tokens.last().is_some_and(|&(s, _)| s == DiphoneSymbol::Pau) {
        if let Some(last) = tokens.last_mut() {
            last.1 = false;
        }
    } else {
        tokens.push((DiphoneSymbol::Pau, false));
    }
    tokens
}

/// Evaluates objective alignment confidence (`0.0..=1.0`) from voicing agreement between
/// aligned phone classes and measured `frame.voiced`, plus plausible phone-duration ratios.
#[must_use]
pub fn forced_align_confidence(frames: &[AcousticFrame], labs: &[LabSegment]) -> f32 {
    if frames.is_empty() || labs.len() < 2 {
        return 0.0;
    }
    let mut voice_checked = 0u64;
    let mut voice_matched = 0u64;
    let mut speech_segs = 0u64;
    let mut dur_ok_segs = 0u64;

    for seg in labs {
        if seg.symbol == DiphoneSymbol::Pau {
            continue;
        }
        speech_segs += 1;
        let dur = seg.duration_s();
        let max_ok = if seg.symbol.is_vowel() {
            0.38
        } else if seg.symbol.is_plosive() {
            0.22
        } else {
            0.26
        };
        if (0.015..=max_ok).contains(&dur) {
            dur_ok_segs += 1;
        }

        let lo = ((seg.start_s / FRAME_HOP_S).round().max(0.0) as usize).min(frames.len());
        let hi = ((seg.end_s / FRAME_HOP_S).round().max(0.0) as usize).min(frames.len());
        if hi <= lo {
            continue;
        }
        let expected_voiced =
            if seg.symbol.is_vowel() || seg.symbol.is_nasal() || seg.symbol.is_liquid_glide() {
                Some(true)
            } else if matches!(
                seg.symbol,
                DiphoneSymbol::P
                    | DiphoneSymbol::T
                    | DiphoneSymbol::K
                    | DiphoneSymbol::S
                    | DiphoneSymbol::Sh
                    | DiphoneSymbol::F
                    | DiphoneSymbol::Th
                    | DiphoneSymbol::Ch
            ) {
                Some(false)
            } else {
                None
            };
        if let Some(exp_v) = expected_voiced {
            for f in &frames[lo..hi] {
                voice_checked += 1;
                if f.voiced == exp_v {
                    voice_matched += 1;
                }
            }
        }
    }

    if speech_segs == 0 {
        return 0.0;
    }
    let voice_acc = if voice_checked > 0 {
        (voice_matched as f32) / (voice_checked as f32)
    } else {
        0.5
    };
    let dur_ok = (dur_ok_segs as f32) / (speech_segs as f32);
    (0.65 * voice_acc + 0.35 * dur_ok).clamp(0.0, 1.0)
}

/// Pure-Rust zero-dependency Bakis HMM Viterbi forced aligner with optional skippable
/// inter-word silence arcs and utterance confidence scoring (`0.0..=1.0`).
#[must_use]
pub fn forced_align_text(
    frames: &[AcousticFrame],
    text: &str,
    bootstrap_bank: &DiphoneBank,
) -> (Vec<LabSegment>, f32) {
    let tokens = text_to_align_tokens(text);
    if frames.is_empty() || tokens.len() < 3 {
        return (Vec::new(), 0.0);
    }
    let labs = forced_align_tokens_inner(frames, &tokens, bootstrap_bank);
    let conf = forced_align_confidence(frames, &labs);
    (labs, conf)
}

/// Pure-Rust zero-dependency HMM Viterbi forced aligner that aligns a 5 ms [`AcousticFrame`]
/// utterance against a target [`DiphoneSymbol`] transcription using diagonal Gaussian acoustic
/// models bootstrapped from `bootstrap_bank`.
#[must_use]
pub fn forced_align_utterance(
    frames: &[AcousticFrame],
    symbols: &[DiphoneSymbol],
    bootstrap_bank: &DiphoneBank,
) -> Vec<LabSegment> {
    if frames.is_empty() || symbols.is_empty() {
        return Vec::new();
    }
    let last_idx = symbols.len().saturating_sub(1);
    let tokens: Vec<(DiphoneSymbol, bool)> = symbols
        .iter()
        .enumerate()
        .map(|(i, &sym)| (sym, sym == DiphoneSymbol::Pau && i > 0 && i < last_idx))
        .collect();
    forced_align_tokens_inner(frames, &tokens, bootstrap_bank)
}

fn forced_align_tokens_inner(
    frames: &[AcousticFrame],
    tokens: &[(DiphoneSymbol, bool)],
    bootstrap_bank: &DiphoneBank,
) -> Vec<LabSegment> {
    let mut prior_models = build_bootstrap_acoustic_models(bootstrap_bank);
    calibrate_pau_model_for_utterance(&mut prior_models[DiphoneSymbol::Pau.index()], frames);
    let floor_e = prior_models[DiphoneSymbol::Pau.index()].energy_mean;
    for (idx, model) in prior_models.iter_mut().enumerate() {
        let sym = DiphoneSymbol::ALL[idx];
        if sym != DiphoneSymbol::Pau {
            model.silence_floor_e = floor_e + 1.5;
            model.silence_weight = if sym.is_plosive() { 1.0 } else { 3.0 };
        }
    }

    let mut pass1_models = prior_models;
    let symbols_only: Vec<DiphoneSymbol> = tokens.iter().map(|&(s, _)| s).collect();
    apply_utterance_channel_shift(&mut pass1_models, frames, &symbols_only);

    let pass1_ranges = run_forced_align_viterbi_tokens(frames, tokens, &pass1_models);
    if pass1_ranges.len() != tokens.len() {
        return Vec::new();
    }

    // Speaker-adapted re-estimation pass: blend 50% utterance-aligned means with 50% priors.
    let adapted_models =
        adapt_models_to_utterance(&prior_models, frames, &symbols_only, &pass1_ranges);
    let pass2_ranges = run_forced_align_viterbi_tokens(frames, tokens, &adapted_models);

    let mut out: Vec<LabSegment> = Vec::with_capacity(tokens.len());
    for ((start_f, end_f), &(symbol, _)) in pass2_ranges.into_iter().zip(tokens) {
        if end_f <= start_f {
            // Optional inter-word `Pau` skipped cleanly by Viterbi (`0` frames).
            continue;
        }
        let start_s = start_f as f32 * FRAME_HOP_S;
        let end_s = end_f as f32 * FRAME_HOP_S;
        if let Some(prev) = out.last_mut()
            && prev.symbol == DiphoneSymbol::Pau
            && symbol == DiphoneSymbol::Pau
        {
            prev.end_s = end_s;
        } else {
            out.push(LabSegment {
                symbol,
                start_s,
                end_s,
            });
        }
    }
    out
}

fn calibrate_pau_model_for_utterance(
    pau_model: &mut SymbolAcousticModel,
    frames: &[AcousticFrame],
) {
    let mut energies: Vec<f32> = frames
        .iter()
        .filter(|f| f.log_energy.is_finite())
        .map(|f| f.log_energy)
        .collect();
    if energies.len() < 6 {
        return;
    }
    energies.sort_by(f32::total_cmp);
    let p10 = energies[energies.len() / 10];
    let p90 = energies[(energies.len() * 9) / 10];
    // Floor sits at utterance p10 silence, always safely below speech energy.
    let floor_e = p10.min(p90 - 4.5).clamp(-13.8, -8.0);
    pau_model.energy_mean = floor_e;
    pau_model.energy_var = 2.2;
    pau_model.voiced_prob = 0.02;
    pau_model.ap_mid_mean = 0.90;
    pau_model.ap_mid_var = 0.08;
    pau_model.ap_hi_mean = 0.94;
    pau_model.ap_hi_var = 0.08;
    pau_model.is_pau = true;
}

struct BootstrapAccum {
    sum_mcep: [[f64; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS],
    sq_mcep: [[f64; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS],
    sum_e: [f64; NUM_DIPHONE_SYMBOLS],
    sq_e: [f64; NUM_DIPHONE_SYMBOLS],
    sum_ap_mid: [f64; NUM_DIPHONE_SYMBOLS],
    sq_ap_mid: [f64; NUM_DIPHONE_SYMBOLS],
    sum_ap_hi: [f64; NUM_DIPHONE_SYMBOLS],
    sq_ap_hi: [f64; NUM_DIPHONE_SYMBOLS],
    voiced_cnt: [u64; NUM_DIPHONE_SYMBOLS],
    counts: [u64; NUM_DIPHONE_SYMBOLS],
    speech_sum: [f64; ALIGN_MCEP_DIMS],
    speech_cnt: u64,
}

impl BootstrapAccum {
    fn from_bank(bank: &DiphoneBank) -> Self {
        let mut acc = Self {
            sum_mcep: [[0.0; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS],
            sq_mcep: [[0.0; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS],
            sum_e: [0.0; NUM_DIPHONE_SYMBOLS],
            sq_e: [0.0; NUM_DIPHONE_SYMBOLS],
            sum_ap_mid: [0.0; NUM_DIPHONE_SYMBOLS],
            sq_ap_mid: [0.0; NUM_DIPHONE_SYMBOLS],
            sum_ap_hi: [0.0; NUM_DIPHONE_SYMBOLS],
            sq_ap_hi: [0.0; NUM_DIPHONE_SYMBOLS],
            voiced_cnt: [0; NUM_DIPHONE_SYMBOLS],
            counts: [0; NUM_DIPHONE_SYMBOLS],
            speech_sum: [0.0; ALIGN_MCEP_DIMS],
            speech_cnt: 0,
        };
        for unit in &bank.units {
            let slice = bank.frames_for_unit(unit);
            let bound = usize::from(unit.boundary_frame).min(slice.len());
            for frame in &slice[..bound] {
                acc.push(unit.left, frame);
            }
            for frame in &slice[bound..] {
                acc.push(unit.right, frame);
            }
        }
        acc
    }

    fn push(&mut self, sym: DiphoneSymbol, f: &AcousticFrame) {
        if !f.log_energy.is_finite() {
            return;
        }
        let s = sym.index();
        for d in 0..ALIGN_MCEP_DIMS {
            let v = f64::from(f.mcep[d]);
            if !v.is_finite() {
                return;
            }
            self.sum_mcep[s][d] += v;
            self.sq_mcep[s][d] += v * v;
            if sym != DiphoneSymbol::Pau {
                self.speech_sum[d] += v;
            }
        }
        let e = f64::from(f.log_energy);
        self.sum_e[s] += e;
        self.sq_e[s] += e * e;
        let (ap_mid, ap_hi) = frame_ap_summary(f);
        let am = f64::from(ap_mid);
        let ah = f64::from(ap_hi);
        self.sum_ap_mid[s] += am;
        self.sq_ap_mid[s] += am * am;
        self.sum_ap_hi[s] += ah;
        self.sq_ap_hi[s] += ah * ah;
        if f.voiced {
            self.voiced_cnt[s] += 1;
        }
        self.counts[s] += 1;
        if sym != DiphoneSymbol::Pau {
            self.speech_cnt += 1;
        }
    }
}

fn build_bootstrap_acoustic_models(
    bank: &DiphoneBank,
) -> [SymbolAcousticModel; NUM_DIPHONE_SYMBOLS] {
    let acc = BootstrapAccum::from_bank(bank);

    let mut global_speech_mean = [0.0_f32; ALIGN_MCEP_DIMS];
    if acc.speech_cnt > 0 {
        for (d, slot) in global_speech_mean.iter_mut().enumerate() {
            *slot = (acc.speech_sum[d] / acc.speech_cnt as f64) as f32;
        }
    }

    let mut models = std::array::from_fn(|i| {
        SymbolAcousticModel::default_for(DiphoneSymbol::ALL[i], &global_speech_mean)
    });

    for s in 0..NUM_DIPHONE_SYMBOLS {
        let is_pau = s == DiphoneSymbol::Pau.index();
        let n = acc.counts[s];
        if n >= 2 {
            let nf = n as f64;
            let mut mcep_mean = [0.0_f32; ALIGN_MCEP_DIMS];
            let mut mcep_var = [1.0_f32; ALIGN_MCEP_DIMS];
            for d in 0..ALIGN_MCEP_DIMS {
                let mu = acc.sum_mcep[s][d] / nf;
                let var = (acc.sq_mcep[s][d] / nf - mu * mu).max(0.35);
                mcep_mean[d] = mu as f32;
                mcep_var[d] = var as f32;
            }
            let e_mu = acc.sum_e[s] / nf;
            let e_var = (acc.sq_e[s] / nf - e_mu * e_mu).max(0.55);
            let ap_mid_mu = acc.sum_ap_mid[s] / nf;
            let ap_mid_var = (acc.sq_ap_mid[s] / nf - ap_mid_mu * ap_mid_mu).max(0.04);
            let ap_hi_mu = acc.sum_ap_hi[s] / nf;
            let ap_hi_var = (acc.sq_ap_hi[s] / nf - ap_hi_mu * ap_hi_mu).max(0.04);
            let vp = ((acc.voiced_cnt[s] as f64 + 0.5) / (nf + 1.0)).clamp(0.02, 0.98) as f32;
            models[s] = SymbolAcousticModel {
                mcep_mean,
                mcep_var,
                voiced_prob: vp,
                energy_mean: e_mu as f32,
                energy_var: e_var as f32,
                ap_mid_mean: ap_mid_mu as f32,
                ap_mid_var: ap_mid_var as f32,
                ap_hi_mean: ap_hi_mu as f32,
                ap_hi_var: ap_hi_var as f32,
                is_pau,
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            };
        } else if n == 1 {
            let mcep_mean = std::array::from_fn(|d| acc.sum_mcep[s][d] as f32);
            models[s] = SymbolAcousticModel {
                mcep_mean,
                mcep_var: [1.2; ALIGN_MCEP_DIMS],
                voiced_prob: if acc.voiced_cnt[s] > 0 { 0.85 } else { 0.15 },
                energy_mean: acc.sum_e[s] as f32,
                energy_var: 2.0,
                ap_mid_mean: acc.sum_ap_mid[s] as f32,
                ap_mid_var: 0.08,
                ap_hi_mean: acc.sum_ap_hi[s] as f32,
                ap_hi_var: 0.08,
                is_pau,
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            };
        }
    }

    // Borrow nearest observed phonetic substitute for any symbol absent from `bootstrap_bank`.
    let snapshot = models;
    for (s, &sym) in DiphoneSymbol::ALL.iter().enumerate() {
        if acc.counts[s] == 0 {
            for &sub in phonetic_substitutes(sym) {
                if acc.counts[sub.index()] > 0 {
                    models[s] = snapshot[sub.index()];
                    models[s].is_pau = sym == DiphoneSymbol::Pau;
                    break;
                }
            }
        }
    }

    models
}

fn steady_half_core(half: &[AcousticFrame], is_left_half: bool) -> &[AcousticFrame] {
    if half.len() < 3 {
        return half;
    }
    if is_left_half {
        let end = ((half.len() * 3) / 5).max(1);
        &half[..end]
    } else {
        let start = ((half.len() * 2) / 5).min(half.len() - 1);
        &half[start..]
    }
}

#[inline]
fn gop_frame_cost(model: &SymbolAcousticModel, frame: &AcousticFrame) -> f32 {
    let mut cep_nll = 0.0_f32;
    for d in 1..ALIGN_MCEP_DIMS {
        let diff = frame.mcep[d] - model.mcep_mean[d];
        let var = model.mcep_var[d];
        cep_nll += f32::midpoint((diff * diff) / var, var.ln());
    }
    let e_diff = if model.is_pau {
        (frame.log_energy - model.energy_mean).max(0.0)
    } else {
        frame.log_energy - model.energy_mean
    };
    let energy_nll = f32::midpoint((e_diff * e_diff) / model.energy_var, model.energy_var.ln());
    let vp = if frame.voiced {
        model.voiced_prob
    } else {
        1.0 - model.voiced_prob
    };
    let voice_nll = -vp.clamp(0.01, 0.99).ln();
    let (ap_mid, ap_hi) = frame_ap_summary(frame);
    let d_mid = ap_mid - model.ap_mid_mean;
    let d_hi = ap_hi - model.ap_hi_mean;
    let ap_nll = f32::midpoint((d_mid * d_mid) / model.ap_mid_var, model.ap_mid_var.ln())
        + f32::midpoint((d_hi * d_hi) / model.ap_hi_var, model.ap_hi_var.ln());
    0.75 * cep_nll + 1.5 * energy_nll + 3.6 * voice_nll + 1.4 * ap_nll
}

fn mean_half_gop_cost(half: &[AcousticFrame], model: &SymbolAcousticModel) -> f32 {
    if half.is_empty() {
        return 0.0;
    }
    let sum: f32 = half.iter().map(|f| gop_frame_cost(model, f)).sum();
    sum / (half.len() as f32)
}

fn half_mislabel_excess(
    half: &[AcousticFrame],
    sym: DiphoneSymbol,
    is_left_half: bool,
    models: &[SymbolAcousticModel; NUM_DIPHONE_SYMBOLS],
    observed: &[bool; NUM_DIPHONE_SYMBOLS],
) -> (f32, f32) {
    if sym == DiphoneSymbol::Pau || half.is_empty() || !observed[sym.index()] {
        return (0.0, 0.0);
    }
    let core = steady_half_core(half, is_left_half);
    let own_cost = mean_half_gop_cost(core, &models[sym.index()]);
    let own_cls = sym.context_class();
    let tight_subs = tight_allophone_substitutes(sym);
    let mut best_excess = 0.0_f32;
    for (idx, &other) in DiphoneSymbol::ALL.iter().enumerate() {
        if !observed[idx]
            || other == sym
            || other == DiphoneSymbol::Pau
            || tight_subs.contains(&other)
        {
            continue;
        }
        let other_cost = mean_half_gop_cost(core, &models[idx]);
        let raw_excess = (own_cost - other_cost).max(0.0);
        let weight = if other.context_class() == own_cls {
            0.85
        } else {
            1.0
        };
        best_excess = best_excess.max(raw_excess * weight);
    }
    (own_cost, best_excess)
}

fn fit_gop_symbol_models(
    acc: &BootstrapAccum,
) -> (
    [SymbolAcousticModel; NUM_DIPHONE_SYMBOLS],
    [bool; NUM_DIPHONE_SYMBOLS],
) {
    let mut global_speech_mean = [0.0_f32; ALIGN_MCEP_DIMS];
    if acc.speech_cnt > 0 {
        for (d, slot) in global_speech_mean.iter_mut().enumerate() {
            *slot = (acc.speech_sum[d] / acc.speech_cnt as f64) as f32;
        }
    }
    let mut models = std::array::from_fn(|i| {
        SymbolAcousticModel::default_for(DiphoneSymbol::ALL[i], &global_speech_mean)
    });
    let mut observed = [false; NUM_DIPHONE_SYMBOLS];
    for s in 0..NUM_DIPHONE_SYMBOLS {
        let n = acc.counts[s];
        if n >= 6 {
            observed[s] = true;
            let nf = n as f64;
            let mut mcep_mean = [0.0_f32; ALIGN_MCEP_DIMS];
            let mut mcep_var = [1.0_f32; ALIGN_MCEP_DIMS];
            for d in 0..ALIGN_MCEP_DIMS {
                let mu = acc.sum_mcep[s][d] / nf;
                let var = (acc.sq_mcep[s][d] / nf - mu * mu).max(0.28);
                mcep_mean[d] = mu as f32;
                mcep_var[d] = var as f32;
            }
            let e_mu = acc.sum_e[s] / nf;
            let e_var = (acc.sq_e[s] / nf - e_mu * e_mu).max(0.45);
            let ap_mid_mu = acc.sum_ap_mid[s] / nf;
            let ap_mid_var = (acc.sq_ap_mid[s] / nf - ap_mid_mu * ap_mid_mu).max(0.035);
            let ap_hi_mu = acc.sum_ap_hi[s] / nf;
            let ap_hi_var = (acc.sq_ap_hi[s] / nf - ap_hi_mu * ap_hi_mu).max(0.035);
            let vp = ((acc.voiced_cnt[s] as f64 + 0.5) / (nf + 1.0)).clamp(0.02, 0.98) as f32;
            models[s] = SymbolAcousticModel {
                mcep_mean,
                mcep_var,
                voiced_prob: vp,
                energy_mean: e_mu as f32,
                energy_var: e_var as f32,
                ap_mid_mean: ap_mid_mu as f32,
                ap_mid_var: ap_mid_var as f32,
                ap_hi_mean: ap_hi_mu as f32,
                ap_hi_var: ap_hi_var as f32,
                is_pau: s == DiphoneSymbol::Pau.index(),
                silence_floor_e: -100.0,
                silence_weight: 0.0,
            };
        }
    }
    (models, observed)
}

/// Removes forced-alignment outlier units from diphone buckets using two-pass outlier-trimmed
/// Witt & Young (2000) Goodness-of-Pronunciation (`GOP`) excess log-likelihood against
/// steady-state core-frame Gaussian/voicing/aperiodicity models.
fn purge_acoustic_outlier_candidates(
    raw_pool: &[AcousticFrame],
    buckets: &mut [Vec<HarvestedCandidate>],
) {
    purge_acoustic_outlier_candidates_with_floor(raw_pool, buckets, 3);
}

#[allow(clippy::too_many_lines)]
fn purge_acoustic_outlier_candidates_with_floor(
    raw_pool: &[AcousticFrame],
    buckets: &mut [Vec<HarvestedCandidate>],
    min_keep_per_bucket: usize,
) {
    let empty_acc = || BootstrapAccum {
        sum_mcep: [[0.0; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS],
        sq_mcep: [[0.0; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS],
        sum_e: [0.0; NUM_DIPHONE_SYMBOLS],
        sq_e: [0.0; NUM_DIPHONE_SYMBOLS],
        sum_ap_mid: [0.0; NUM_DIPHONE_SYMBOLS],
        sq_ap_mid: [0.0; NUM_DIPHONE_SYMBOLS],
        sum_ap_hi: [0.0; NUM_DIPHONE_SYMBOLS],
        sq_ap_hi: [0.0; NUM_DIPHONE_SYMBOLS],
        voiced_cnt: [0; NUM_DIPHONE_SYMBOLS],
        counts: [0; NUM_DIPHONE_SYMBOLS],
        speech_sum: [0.0; ALIGN_MCEP_DIMS],
        speech_cnt: 0,
    };

    let mut pass1_acc = empty_acc();
    for bucket in buckets.iter() {
        for cand in bucket {
            let s = cand.unit.frame_start as usize;
            let e = s
                .saturating_add(usize::from(cand.unit.frame_len))
                .min(raw_pool.len());
            if e <= s {
                continue;
            }
            let slice = &raw_pool[s..e];
            let bound = usize::from(cand.unit.boundary_frame).min(slice.len());
            for frame in steady_half_core(&slice[..bound], true) {
                pass1_acc.push(cand.unit.left, frame);
            }
            for frame in steady_half_core(&slice[bound..], false) {
                pass1_acc.push(cand.unit.right, frame);
            }
        }
    }
    let (pass1_models, pass1_obs) = fit_gop_symbol_models(&pass1_acc);

    // Pass 2: re-estimate clean Gaussian phone models excluding suspect halves (`excess > 2.2`)
    // so gross misalignments cannot inflate their own symbol's variance or skew its mean.
    let mut trimmed_acc = empty_acc();
    for bucket in buckets.iter() {
        for cand in bucket {
            let s = cand.unit.frame_start as usize;
            let e = s
                .saturating_add(usize::from(cand.unit.frame_len))
                .min(raw_pool.len());
            if e <= s {
                continue;
            }
            let slice = &raw_pool[s..e];
            let bound = usize::from(cand.unit.boundary_frame).min(slice.len());
            let (_, l_exc) = half_mislabel_excess(
                &slice[..bound],
                cand.unit.left,
                true,
                &pass1_models,
                &pass1_obs,
            );
            if l_exc <= 2.2 {
                for frame in steady_half_core(&slice[..bound], true) {
                    trimmed_acc.push(cand.unit.left, frame);
                }
            }
            let (_, r_exc) = half_mislabel_excess(
                &slice[bound..],
                cand.unit.right,
                false,
                &pass1_models,
                &pass1_obs,
            );
            if r_exc <= 2.2 {
                for frame in steady_half_core(&slice[bound..], false) {
                    trimmed_acc.push(cand.unit.right, frame);
                }
            }
        }
    }
    for s in 0..NUM_DIPHONE_SYMBOLS {
        if trimmed_acc.counts[s] < 6 && pass1_acc.counts[s] >= 6 {
            trimmed_acc.sum_mcep[s] = pass1_acc.sum_mcep[s];
            trimmed_acc.sq_mcep[s] = pass1_acc.sq_mcep[s];
            trimmed_acc.sum_e[s] = pass1_acc.sum_e[s];
            trimmed_acc.sq_e[s] = pass1_acc.sq_e[s];
            trimmed_acc.sum_ap_mid[s] = pass1_acc.sum_ap_mid[s];
            trimmed_acc.sq_ap_mid[s] = pass1_acc.sq_ap_mid[s];
            trimmed_acc.sum_ap_hi[s] = pass1_acc.sum_ap_hi[s];
            trimmed_acc.sq_ap_hi[s] = pass1_acc.sq_ap_hi[s];
            trimmed_acc.voiced_cnt[s] = pass1_acc.voiced_cnt[s];
            trimmed_acc.counts[s] = pass1_acc.counts[s];
        }
    }
    let (models, observed) = fit_gop_symbol_models(&trimmed_acc);

    let min_bucket_size = min_keep_per_bucket.saturating_add(1).max(2);
    for bucket in buckets.iter_mut() {
        let len = bucket.len();
        if len < min_bucket_size {
            continue;
        }
        let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(len);
        for (idx, cand) in bucket.iter().enumerate() {
            let s = cand.unit.frame_start as usize;
            let e = s
                .saturating_add(usize::from(cand.unit.frame_len))
                .min(raw_pool.len());
            if e <= s {
                scored.push((idx, f32::INFINITY, f32::INFINITY));
                continue;
            }
            let slice = &raw_pool[s..e];
            let bound = usize::from(cand.unit.boundary_frame).min(slice.len());
            let (l_fit, l_exc) =
                half_mislabel_excess(&slice[..bound], cand.unit.left, true, &models, &observed);
            let (r_fit, r_exc) =
                half_mislabel_excess(&slice[bound..], cand.unit.right, false, &models, &observed);
            let mislabel = l_exc + r_exc;
            let rank = mislabel + 0.45 * (l_fit + r_fit) - 0.5 * cand.quality;
            scored.push((idx, rank, mislabel));
        }
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        // Drop gross GOP misalignments (both cross-class and severe intra-class confusions) while
        // preserving clean contiguous multi-phone chains.
        let min_keep = min_keep_per_bucket.min(len);
        let mut keep_flags = vec![false; len];
        let mut kept = 0usize;
        for &(idx, _, mislabel) in &scored {
            if kept >= min_keep && mislabel > 5.6 {
                continue;
            }
            keep_flags[idx] = true;
            kept += 1;
        }

        let mut cur_i = 0usize;
        bucket.retain(|_| {
            let keep = keep_flags[cur_i];
            cur_i += 1;
            keep
        });
    }
}

fn apply_utterance_channel_shift(
    models: &mut [SymbolAcousticModel; NUM_DIPHONE_SYMBOLS],
    frames: &[AcousticFrame],
    symbols: &[DiphoneSymbol],
) {
    let mut utt_mcep = [0.0_f64; ALIGN_MCEP_DIMS];
    let mut utt_e = 0.0_f64;
    let mut utt_cnt = 0_u64;
    for frame in frames {
        if frame.log_energy > -9.5 && frame.log_energy.is_finite() {
            for (d, slot) in utt_mcep.iter_mut().enumerate() {
                *slot += f64::from(frame.mcep[d]);
            }
            utt_e += f64::from(frame.log_energy);
            utt_cnt += 1;
        }
    }

    let mut exp_mcep = [0.0_f64; ALIGN_MCEP_DIMS];
    let mut exp_e = 0.0_f64;
    let mut exp_cnt = 0_u64;
    for &sym in symbols {
        if sym != DiphoneSymbol::Pau {
            let m = &models[sym.index()];
            for (d, slot) in exp_mcep.iter_mut().enumerate() {
                *slot += f64::from(m.mcep_mean[d]);
            }
            exp_e += f64::from(m.energy_mean);
            exp_cnt += 1;
        }
    }

    if utt_cnt < 4 || exp_cnt < 2 {
        return;
    }

    let mut shift_mcep = [0.0_f32; ALIGN_MCEP_DIMS];
    for d in 0..ALIGN_MCEP_DIMS {
        let delta = (utt_mcep[d] / utt_cnt as f64) - (exp_mcep[d] / exp_cnt as f64);
        shift_mcep[d] = (0.60 * delta) as f32;
    }
    let shift_e = (0.70 * ((utt_e / utt_cnt as f64) - (exp_e / exp_cnt as f64))) as f32;

    for (idx, model) in models.iter_mut().enumerate() {
        if idx != DiphoneSymbol::Pau.index() {
            for (d, slot) in model.mcep_mean.iter_mut().enumerate() {
                *slot += shift_mcep[d];
            }
            model.energy_mean += shift_e;
        }
    }
}

fn adapt_models_to_utterance(
    priors: &[SymbolAcousticModel; NUM_DIPHONE_SYMBOLS],
    frames: &[AcousticFrame],
    symbols: &[DiphoneSymbol],
    ranges: &[(usize, usize)],
) -> [SymbolAcousticModel; NUM_DIPHONE_SYMBOLS] {
    let mut sum_mcep = [[0.0_f64; ALIGN_MCEP_DIMS]; NUM_DIPHONE_SYMBOLS];
    let mut sum_e = [0.0_f64; NUM_DIPHONE_SYMBOLS];
    let mut sum_ap_m = [0.0_f64; NUM_DIPHONE_SYMBOLS];
    let mut sum_ap_h = [0.0_f64; NUM_DIPHONE_SYMBOLS];
    let mut voiced_cnt = [0_u64; NUM_DIPHONE_SYMBOLS];
    let mut counts = [0_u64; NUM_DIPHONE_SYMBOLS];

    for (&(start_f, end_f), &sym) in ranges.iter().zip(symbols) {
        let s = sym.index();
        let hi = end_f.min(frames.len());
        let lo = start_f.min(hi);
        for frame in &frames[lo..hi] {
            for d in 0..ALIGN_MCEP_DIMS {
                sum_mcep[s][d] += f64::from(frame.mcep[d]);
            }
            sum_e[s] += f64::from(frame.log_energy);
            let (am, ah) = frame_ap_summary(frame);
            sum_ap_m[s] += f64::from(am);
            sum_ap_h[s] += f64::from(ah);
            if frame.voiced {
                voiced_cnt[s] += 1;
            }
            counts[s] += 1;
        }
    }

    let mut adapted = *priors;
    for s in 0..NUM_DIPHONE_SYMBOLS {
        if s == DiphoneSymbol::Pau.index() {
            continue;
        }
        let n = counts[s];
        if n >= 2 {
            let nf = n as f64;
            for d in 0..ALIGN_MCEP_DIMS {
                let utt_mu = (sum_mcep[s][d] / nf) as f32;
                adapted[s].mcep_mean[d] = f32::midpoint(priors[s].mcep_mean[d], utt_mu);
            }
            let utt_e = (sum_e[s] / nf) as f32;
            adapted[s].energy_mean = f32::midpoint(priors[s].energy_mean, utt_e);
            let utt_ap_mid = (sum_ap_m[s] / nf) as f32;
            let utt_ap_hi = (sum_ap_h[s] / nf) as f32;
            adapted[s].ap_mid_mean = f32::midpoint(priors[s].ap_mid_mean, utt_ap_mid);
            adapted[s].ap_hi_mean = f32::midpoint(priors[s].ap_hi_mean, utt_ap_hi);
            let utt_vp = ((voiced_cnt[s] as f64 + 0.5) / (nf + 1.0)).clamp(0.02, 0.98) as f32;
            adapted[s].voiced_prob = f32::midpoint(priors[s].voiced_prob, utt_vp);
        }
    }
    adapted
}

#[inline]
const fn align_substate_params(sym: DiphoneSymbol, is_optional_pau: bool) -> (usize, f32, f32) {
    // Returns `(num_substates, self_loop_cost, advance_cost)`.
    if matches!(sym, DiphoneSymbol::Pau) {
        if is_optional_pau {
            (1, 0.04, 2.4)
        } else {
            (1, 0.03, 0.25)
        }
    } else if sym.is_plosive() || matches!(sym, DiphoneSymbol::Ax) {
        // Short closures/taps/schwa: 2 substates (min 10 ms), firmer self-loop decay (~55 ms).
        (2, 0.34, 0.30)
    } else if sym.is_vowel()
        || matches!(
            sym,
            DiphoneSymbol::S
                | DiphoneSymbol::Z
                | DiphoneSymbol::Sh
                | DiphoneSymbol::Zh
                | DiphoneSymbol::Ch
                | DiphoneSymbol::Jh
        )
    {
        // Full vowels & sibilants: 3 substates (min 15 ms), natural ~90 ms Erlang-3 duration.
        (3, 0.18, 0.30)
    } else {
        // Nasals, liquids, weak fricatives: 3 substates (min 15 ms), natural ~65 ms duration.
        (3, 0.26, 0.30)
    }
}

/// Exact `O(T * S)` left-to-right Bakis HMM Viterbi forced alignment with 2/3-substate
/// duration-penalized topology and optional skippable inter-word `Pau` arcs (`backptr == 2`).
#[allow(clippy::too_many_lines)]
fn run_forced_align_viterbi_tokens(
    frames: &[AcousticFrame],
    tokens: &[(DiphoneSymbol, bool)],
    models: &[SymbolAcousticModel; NUM_DIPHONE_SYMBOLS],
) -> Vec<(usize, usize)> {
    let n_frames = frames.len();
    let n_toks = tokens.len();
    if n_frames == 0 || n_toks == 0 {
        return Vec::new();
    }

    let mandatory_min_bakis: usize = tokens
        .iter()
        .map(|&(sym, opt)| {
            if opt {
                0
            } else {
                align_substate_params(sym, false).0
            }
        })
        .sum();
    let mandatory_min_2: usize = tokens
        .iter()
        .map(|&(sym, opt)| {
            if opt {
                0
            } else if sym == DiphoneSymbol::Pau {
                1
            } else {
                2
            }
        })
        .sum();
    let mandatory_count: usize = tokens.iter().filter(|&&(_, opt)| !opt).count();

    if n_frames < mandatory_count {
        let mut ranges = vec![(0usize, 0usize); n_toks];
        let mut cur_m = 0usize;
        for (i, &(_, opt)) in tokens.iter().enumerate() {
            if opt {
                continue;
            }
            let lo = (cur_m * n_frames) / mandatory_count.max(1);
            let hi = ((cur_m + 1) * n_frames) / mandatory_count.max(1);
            ranges[i] = (lo, hi);
            cur_m += 1;
        }
        return ranges;
    }

    let sub_cap = if n_frames >= mandatory_min_bakis {
        3usize
    } else if n_frames >= mandatory_min_2 {
        2usize
    } else {
        1usize
    };

    let mut state_tok: Vec<usize> = Vec::with_capacity(n_toks * sub_cap);
    let mut state_stay_cost: Vec<f32> = Vec::with_capacity(n_toks * sub_cap);
    let mut state_adv_cost: Vec<f32> = Vec::with_capacity(n_toks * sub_cap);
    let mut state_is_opt_pau: Vec<bool> = Vec::with_capacity(n_toks * sub_cap);

    for (tok_idx, &(sym, is_opt)) in tokens.iter().enumerate() {
        let (raw_subs, stay_c, adv_c) = align_substate_params(sym, is_opt);
        let subs = raw_subs.min(sub_cap).max(1);
        for sub in 0..subs {
            state_tok.push(tok_idx);
            state_stay_cost.push(stay_c);
            state_adv_cost.push(if sub == 0 { adv_c } else { 0.15 });
            state_is_opt_pau.push(is_opt && sym == DiphoneSymbol::Pau);
        }
    }

    let n_states = state_tok.len();
    let mut prev_dp = vec![f32::INFINITY; n_states];
    let mut cur_dp = vec![f32::INFINITY; n_states];
    // `backptr`: `0` = stayed in `k`, `1` = from `k - 1`, `2` = skipped optional `Pau` at `k - 1`.
    let mut backptr = vec![0_u8; n_frames * n_states];

    prev_dp[0] = models[tokens[state_tok[0]].0.index()].emission_cost(&frames[0]);

    for (t, frame) in frames.iter().enumerate().skip(1) {
        let mut sym_emit = [0.0_f32; NUM_DIPHONE_SYMBOLS];
        for (s_idx, slot) in sym_emit.iter_mut().enumerate() {
            *slot = models[s_idx].emission_cost(frame);
        }
        cur_dp.fill(f32::INFINITY);
        let row_off = t * n_states;

        for k in 0..n_states {
            let mut best_prev = prev_dp[k] + state_stay_cost[k];
            let mut best_bp = 0_u8;

            if k > 0 {
                let adv = prev_dp[k - 1] + state_adv_cost[k];
                if adv < best_prev {
                    best_prev = adv;
                    best_bp = 1_u8;
                }
            }
            if k >= 2 && state_is_opt_pau[k - 1] {
                let skip = prev_dp[k - 2] + state_adv_cost[k];
                if skip < best_prev {
                    best_prev = skip;
                    best_bp = 2_u8;
                }
            }
            if best_prev.is_finite() {
                let emit = sym_emit[tokens[state_tok[k]].0.index()];
                cur_dp[k] = best_prev + emit;
                backptr[row_off + k] = best_bp;
            }
        }
        std::mem::swap(&mut prev_dp, &mut cur_dp);
    }

    let mut frame_toks = vec![0usize; n_frames];
    let mut k = n_states - 1;
    for t in (0..n_frames).rev() {
        frame_toks[t] = state_tok[k];
        if t > 0 {
            let bp = backptr[t * n_states + k];
            if bp == 2 && k >= 2 {
                k -= 2;
            } else if bp == 1 && k >= 1 {
                k -= 1;
            }
        }
    }

    let mut ranges = vec![(0usize, 0usize); n_toks];
    let mut seen = vec![false; n_toks];
    for (t, &tok_idx) in frame_toks.iter().enumerate() {
        if !seen[tok_idx] {
            ranges[tok_idx].0 = t;
            seen[tok_idx] = true;
        }
        ranges[tok_idx].1 = t + 1;
    }
    ranges
}

/// Safe bounds-checked little-endian binary reader for `.gbank` deserialization.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| String::from("integer overflow while reading .gbank"))?;
        if end > self.data.len() {
            return Err(format!(
                "unexpected EOF in .gbank at byte {} (needed {len} bytes)",
                self.pos
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;
    use crate::acoustic_frame::ANALYSIS_SR_HZ;
    use crate::prosody::{PhonemeEvent, schedule_utterance};
    use crate::qta::PitchTarget;

    fn make_frame(
        mcep0: f32,
        mcep1: f32,
        f0_hz: f32,
        log_energy: f32,
        voiced: bool,
    ) -> AcousticFrame {
        let mut mcep = [0.0_f32; MCEP_ORDER];
        mcep[0] = mcep0;
        mcep[1] = mcep1;
        for (idx, slot) in mcep.iter_mut().enumerate().skip(2) {
            *slot = 0.05 * idx as f32 * mcep0.signum();
        }
        AcousticFrame {
            mcep,
            ap: if voiced {
                [0.05, 0.12, 0.35, 0.72, 0.85]
            } else {
                [0.95, 0.96, 0.98, 0.99, 1.0]
            },
            f0_hz: if voiced { f0_hz } else { 0.0 },
            log_energy,
            voiced,
            tilt_db: 0.0,
        }
    }

    fn make_target(
        symbol: DiphoneSymbol,
        start_s: f32,
        end_s: f32,
        stress_class: u8,
        is_phrase_final: bool,
    ) -> TargetSegment {
        TargetSegment {
            symbol,
            start_s,
            end_s,
            stress_class,
            is_phrase_final,
            is_breath: false,
        }
    }

    fn make_diphthong_event(phoneme: Phoneme, stress: f32, kind: DiphthongKind) -> PhonemeEvent {
        let mut ev = PhonemeEvent::new(phoneme, stress);
        ev.director.diphthong = kind;
        ev
    }

    #[test]
    fn parse_cmu_arctic_lab_handles_header_ssil_and_all_41_symbols() {
        // Verify all 41 symbols roundtrip via `as_str`, `from_arpabet`, and `from_u8`.
        assert_eq!(DiphoneSymbol::ALL.len(), NUM_DIPHONE_SYMBOLS);
        for (idx, &sym) in DiphoneSymbol::ALL.iter().enumerate() {
            assert_eq!(DiphoneSymbol::from_u8(idx as u8), Some(sym));
            assert_eq!(DiphoneSymbol::from_arpabet(sym.as_str()), Some(sym));
            assert_eq!(
                DiphoneSymbol::from_arpabet(&sym.as_str().to_ascii_uppercase()),
                Some(sym)
            );
            assert!(sym.context_class() <= 8);
        }
        assert_eq!(DiphoneSymbol::from_u8(NUM_DIPHONE_SYMBOLS as u8), None);
        assert_eq!(
            DiphoneSymbol::from_arpabet("ssil"),
            Some(DiphoneSymbol::Pau)
        );
        assert_eq!(DiphoneSymbol::from_arpabet("SIL"), Some(DiphoneSymbol::Pau));
        assert_eq!(DiphoneSymbol::from_arpabet("unknown"), None);

        // Build a synthetic .lab containing header lines, consecutive pau+ssil, zero-duration
        // and invalid entries, followed by every single one of the 41 symbols.
        let mut lab = String::from("separator ;\nnfields 1\n#\n");
        lab.push_str("\t0.050000 125 pau\n");
        lab.push_str("\t0.050000 125 aa\n"); // zero duration -> ignored
        lab.push_str("\t0.110000 125 ssil\n"); // merges with preceding pau -> 0.0..0.11
        lab.push_str("\tbadline\n"); // malformed -> ignored
        let mut time_s = 0.110_f32;
        for &sym in &DiphoneSymbol::ALL[1..] {
            time_s += 0.060;
            let _ = writeln!(lab, "\t{time_s:.6} 125 {}", sym.as_str());
        }
        time_s += 0.080;
        let _ = writeln!(lab, "\t{time_s:.6} 125 sil");

        let parsed = parse_cmu_arctic_lab(&lab);
        // 1 merged leading Pau + 40 non-Pau symbols + 1 trailing Pau = 42 segments.
        assert_eq!(parsed.len(), 42);
        assert_eq!(parsed[0].symbol, DiphoneSymbol::Pau);
        assert!((parsed[0].start_s - 0.0).abs() < 1e-5);
        assert!((parsed[0].end_s - 0.110).abs() < 1e-5);
        for (offset, &expected_sym) in DiphoneSymbol::ALL[1..].iter().enumerate() {
            let seg = parsed[offset + 1];
            assert_eq!(seg.symbol, expected_sym);
            assert!((seg.duration_s() - 0.060).abs() < 1e-4);
        }
        assert_eq!(parsed[41].symbol, DiphoneSymbol::Pau);
        assert!((parsed[41].duration_s() - 0.080).abs() < 1e-4);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gbank_binary_roundtrip_preserves_meta_units_and_quantized_frames() {
        let mut mean_mcep = [0.0_f32; MCEP_ORDER];
        for (idx, slot) in mean_mcep.iter_mut().enumerate() {
            *slot = -0.35 + 0.02 * idx as f32;
        }
        let meta = BankSpeakerMeta {
            name: String::from("cmu-us-slt"),
            is_female: true,
            base_f0_hz: 176.5,
            tract_length_cm: 14.8,
            sample_rate: ANALYSIS_SR_HZ,
            mean_mcep,
        };

        let unit_a = DiphoneUnit::new(
            DiphoneSymbol::Pau,
            DiphoneSymbol::Aa,
            1,
            0,
            5,
            12,
            0,
            2,
            vec![
                make_frame(0.0, 0.0, 0.0, -13.8, false),
                make_frame(0.1, -0.1, 0.0, -12.5, false),
                make_frame(2.25, -1.125, 174.25, -2.35, true),
                make_frame(2.40, -1.05, 178.75, -2.10, true),
                make_frame(2.30, -0.95, 180.50, -2.20, true),
            ],
        );
        let unit_b = DiphoneUnit::new(
            DiphoneSymbol::Aa,
            DiphoneSymbol::T,
            2,
            0,
            0,
            12,
            1,
            3,
            vec![
                make_frame(2.30, -0.95, 180.50, -2.20, true),
                make_frame(2.10, -0.80, 176.00, -2.50, true),
                make_frame(1.40, -0.40, 168.50, -4.10, true),
                make_frame(-0.50, 0.20, 0.0, -10.40, false),
                make_frame(-0.60, 0.30, 0.0, -11.20, false),
            ],
        );

        let bank = DiphoneBank::from_units(meta.clone(), vec![unit_b, unit_a]);
        let bytes = bank.save_to_bytes();
        assert_eq!(&bytes[..8], GBANK_MAGIC);
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), GBANK_VERSION);
        assert_eq!(GBANK_VERSION, 2);
        assert_eq!(QUANTIZED_FRAME_BYTES, 89);

        let decoded = DiphoneBank::load_from_bytes(&bytes).expect("valid .gbank must decode");
        assert_eq!(decoded.meta, meta);
        assert_eq!(decoded.units.len(), 2);
        assert_eq!(decoded.covered_pair_count(), 2);
        assert_eq!(decoded.frame_pool.len(), bank.frame_pool.len());

        let pau_aa = decoded.units_for_pair(DiphoneSymbol::Pau, DiphoneSymbol::Aa);
        assert_eq!(pau_aa.len(), 1);
        assert_eq!(pau_aa[0].utt_id, 12);
        assert_eq!(pau_aa[0].seg_idx, 0);
        assert_eq!(pau_aa[0].boundary_frame, 2);
        assert_eq!(pau_aa[0].stress_class, 1);
        assert_eq!(pau_aa[0].left_ctx, 0);
        assert_eq!(pau_aa[0].right_ctx, 5);
        assert_eq!(pau_aa[0].frames.len(), 0);

        for idx in 0..bank.units.len() {
            let orig_u = &bank.units[idx];
            let dec_u = &decoded.units[idx];
            assert_eq!(orig_u.frames.len(), 0);
            assert_eq!(dec_u.frames.len(), 0);
            let orig_frames = bank.unit_frames(idx);
            let dec_frames = decoded.unit_frames(idx);
            assert_eq!(orig_frames.len(), dec_frames.len());
            assert_eq!(orig_frames.len(), usize::from(orig_u.frame_len));
            for (orig_f, dec_f) in orig_frames.iter().zip(dec_frames) {
                assert_eq!(orig_f.voiced, dec_f.voiced);
                for k in 0..MCEP_ORDER {
                    assert!(
                        (orig_f.mcep[k] - dec_f.mcep[k]).abs() < 0.005,
                        "mcep[{k}] quantization error exceeded tolerance"
                    );
                }
                for b in 0..AP_BANDS {
                    assert!((orig_f.ap[b] - dec_f.ap[b]).abs() < 0.005);
                }
                assert!((orig_f.f0_hz - dec_f.f0_hz).abs() < 0.04);
                assert!((orig_f.log_energy - dec_f.log_energy).abs() < 0.002);
            }
            for k in 0..JOIN_FEAT_DIM {
                assert!((orig_u.start_feat[k] - dec_u.start_feat[k]).abs() < 0.005);
                assert!((orig_u.end_feat[k] - dec_u.end_feat[k]).abs() < 0.005);
            }
            assert!((orig_u.start_energy() - dec_u.start_energy()).abs() < 0.002);
            assert!((orig_u.end_energy() - dec_u.end_energy()).abs() < 0.002);
            assert_eq!(orig_u.start_voiced(), dec_u.start_voiced());
            assert_eq!(orig_u.end_voiced(), dec_u.end_voiced());
        }

        // Verify file save/load roundtrip and corrupt-buffer error handling.
        let tmp_path = std::env::temp_dir().join(format!(
            "glottis_diphone_roundtrip_test_{}.gbank",
            std::process::id()
        ));
        let tmp_str = tmp_path.to_string_lossy().into_owned();
        bank.save_to_file(&tmp_str)
            .expect("save_to_file should succeed");
        let from_disk =
            DiphoneBank::load_from_file(&tmp_str).expect("load_from_file should succeed");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(from_disk.units.len(), 2);

        assert!(DiphoneBank::load_from_bytes(b"BADMAGIC").is_err());
        assert!(DiphoneBank::load_from_bytes(&bytes[..bytes.len() - 10]).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn viterbi_prefers_contiguous_units_and_low_spectral_join_cost() {
        let const_u = |left, right, stress, lctx, rctx, utt, seg, m0, e, voiced| {
            DiphoneUnit::new(
                left,
                right,
                stress,
                lctx,
                rctx,
                utt,
                seg,
                3,
                vec![make_frame(m0, 0.2, 120.0, e, voiced); 6],
            )
        };

        // Test A: Contiguous utterance island (utt 7) beats identical non-contiguous units.
        let bank = DiphoneBank::from_units(
            BankSpeakerMeta::default(),
            vec![
                const_u(
                    DiphoneSymbol::Pau,
                    DiphoneSymbol::Aa,
                    1,
                    0,
                    5,
                    21,
                    0,
                    1.0,
                    -3.0,
                    true,
                ),
                const_u(
                    DiphoneSymbol::Aa,
                    DiphoneSymbol::T,
                    1,
                    0,
                    0,
                    34,
                    5,
                    1.0,
                    -3.0,
                    true,
                ),
                const_u(
                    DiphoneSymbol::T,
                    DiphoneSymbol::Pau,
                    2,
                    3,
                    0,
                    45,
                    9,
                    1.0,
                    -3.0,
                    true,
                ),
                const_u(
                    DiphoneSymbol::Pau,
                    DiphoneSymbol::Aa,
                    1,
                    0,
                    5,
                    7,
                    0,
                    1.0,
                    -3.0,
                    true,
                ),
                const_u(
                    DiphoneSymbol::Aa,
                    DiphoneSymbol::T,
                    1,
                    0,
                    0,
                    7,
                    1,
                    1.0,
                    -3.0,
                    true,
                ),
                const_u(
                    DiphoneSymbol::T,
                    DiphoneSymbol::Pau,
                    2,
                    3,
                    0,
                    7,
                    2,
                    1.0,
                    -3.0,
                    true,
                ),
            ],
        );
        let targets = vec![
            make_target(DiphoneSymbol::Aa, 0.02, 0.08, 1, false),
            make_target(DiphoneSymbol::T, 0.08, 0.14, 2, true),
        ];

        let path = bank.select_units_viterbi(&targets);
        assert_eq!(path.len(), 3);
        for (step, sel) in path.iter().enumerate() {
            assert_eq!(bank.units[sel.unit_index].utt_id, 7);
            if step > 0 {
                assert!(sel.is_contiguous_with_prev);
                assert!((sel.join_cost - CONTIGUOUS_JOIN_BONUS).abs() < 1e-6);
            }
        }

        // Test B: Non-contiguous units -> Viterbi picks the low-spectral-join-cost match.
        let bank_join = DiphoneBank::from_units(
            BankSpeakerMeta::default(),
            vec![
                const_u(
                    DiphoneSymbol::Pau,
                    DiphoneSymbol::Iy,
                    1,
                    0,
                    7,
                    10,
                    0,
                    2.0,
                    -2.5,
                    true,
                ),
                const_u(
                    DiphoneSymbol::Iy,
                    DiphoneSymbol::N,
                    1,
                    0,
                    0,
                    11,
                    0,
                    2.05,
                    -2.55,
                    true,
                ),
                const_u(
                    DiphoneSymbol::Iy,
                    DiphoneSymbol::N,
                    1,
                    0,
                    0,
                    12,
                    0,
                    -4.5,
                    -9.5,
                    false,
                ),
                const_u(
                    DiphoneSymbol::N,
                    DiphoneSymbol::Pau,
                    2,
                    1,
                    0,
                    13,
                    0,
                    2.0,
                    -2.6,
                    true,
                ),
            ],
        );
        let targets_b = vec![
            make_target(DiphoneSymbol::Iy, 0.02, 0.08, 1, false),
            make_target(DiphoneSymbol::N, 0.08, 0.14, 2, true),
        ];
        let path_b = bank_join.select_units_viterbi(&targets_b);
        assert_eq!(path_b.len(), 3);
        assert_eq!(bank_join.units[path_b[1].unit_index].utt_id, 11);
        assert!(path_b[1].join_cost < 0.5);
    }

    #[test]
    fn utterance_to_diphone_targets_collapses_plosives_diphthongs_and_affricates() {
        let utterance = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::Breath, 0.0),
                PhonemeEvent::new(Phoneme::Silence, 0.0),
                // Released 3-phase plosive `P` + diphthong `Ai` -> P, Ay
                PhonemeEvent::new(Phoneme::P, 0.5),
                make_diphthong_event(Phoneme::Ah, 0.85, DiphthongKind::Ai),
                // Voiceless affricate `T + Sh` -> Ch
                PhonemeEvent::new(Phoneme::T, 0.5),
                PhonemeEvent::new(Phoneme::Sh, 0.5),
                // Monophthong `Uh` (/ʌ/ -> ARPABET `Ah`) + voiced affricate `D + Zh` -> Jh
                PhonemeEvent::new(Phoneme::Uh, 0.7),
                PhonemeEvent::new(Phoneme::D, 0.5),
                PhonemeEvent::new(Phoneme::Zh, 0.5),
                // Remaining diphthongs + `Uu` (/ʊ/ -> `Uh`), `Oo` (/u/ -> `Uw`), `K`
                make_diphthong_event(Phoneme::Oh, 0.80, DiphthongKind::Ou),
                make_diphthong_event(Phoneme::Ah, 0.70, DiphthongKind::Au),
                make_diphthong_event(Phoneme::Eh, 0.75, DiphthongKind::Ei),
                make_diphthong_event(Phoneme::Aw, 0.75, DiphthongKind::Oi),
                PhonemeEvent::new(Phoneme::Uu, 0.4),
                PhonemeEvent::new(Phoneme::Oo, 0.8),
                PhonemeEvent::new(Phoneme::K, 0.5),
                PhonemeEvent::new(Phoneme::Silence, 0.0),
            ],
            is_question: false,
        };

        let profile = SpeakerProfile::neutral_male();
        let scheduled = schedule_utterance(&utterance, &profile.habits);
        // Confirm the scheduler actually expanded plosives & affricates into multiple phases.
        assert!(scheduled.len() > utterance.events.len());

        let targets = utterance_to_diphone_targets(&utterance, &scheduled);
        let symbols: Vec<DiphoneSymbol> = targets.iter().map(|t| t.symbol).collect();
        assert_eq!(
            symbols,
            vec![
                DiphoneSymbol::Pau,
                DiphoneSymbol::P,
                DiphoneSymbol::Ay,
                DiphoneSymbol::Ch,
                DiphoneSymbol::Ah,
                DiphoneSymbol::Jh,
                DiphoneSymbol::Ow,
                DiphoneSymbol::Aw,
                DiphoneSymbol::Ey,
                DiphoneSymbol::Oy,
                DiphoneSymbol::Uh,
                DiphoneSymbol::Uw,
                DiphoneSymbol::K,
                DiphoneSymbol::Pau,
            ]
        );

        // Leading Breath + Silence collapsed into one Pau with is_breath = true.
        assert!(targets[0].is_breath);
        assert_eq!(targets[0].stress_class, 0);

        // Monotonic non-negative spans.
        for pair in targets.windows(2) {
            assert!(pair[0].end_s > pair[0].start_s);
            assert!(pair[1].start_s >= pair[0].end_s - 1e-4);
        }

        // Final syllable before trailing Pau (`Uw` + coda `K`) marked phrase-final (`stress_class == 2`).
        let uw_seg = targets[targets.len() - 3];
        let k_seg = targets[targets.len() - 2];
        assert_eq!(uw_seg.symbol, DiphoneSymbol::Uw);
        assert_eq!(k_seg.symbol, DiphoneSymbol::K);
        assert!(uw_seg.is_phrase_final);
        assert_eq!(uw_seg.stress_class, 2);
        assert!(k_seg.is_phrase_final);
        assert_eq!(k_seg.stress_class, 2);
    }

    #[test]
    fn concatenate_crossfade_is_smooth_and_handles_missing_diphones_gracefully() {
        let make_const_unit = |left, right, utt_id, m0, f0, voiced| {
            let frames = (0..12)
                .map(|i| {
                    let f0_mod = if voiced {
                        f0 * (1.0 + 0.015 * ((i as f32) - 5.5) / 5.5)
                    } else {
                        0.0
                    };
                    make_frame(m0, 0.25 * m0, f0_mod, -2.5, voiced)
                })
                .collect();
            DiphoneUnit::new(left, right, 1, 0, 0, utt_id, 0, 6, frames)
        };

        let bank = DiphoneBank::from_units(
            BankSpeakerMeta::default(),
            vec![
                make_const_unit(DiphoneSymbol::Pau, DiphoneSymbol::Aa, 1, 0.5, 110.0, true),
                make_const_unit(DiphoneSymbol::Aa, DiphoneSymbol::T, 2, 4.5, 112.0, true),
                make_const_unit(DiphoneSymbol::T, DiphoneSymbol::Ax, 3, 1.0, 108.0, true),
                make_const_unit(DiphoneSymbol::Ax, DiphoneSymbol::Zh, 4, -1.5, 106.0, true),
                make_const_unit(DiphoneSymbol::Zh, DiphoneSymbol::Pau, 5, -1.0, 105.0, true),
            ],
        );

        // Requests `(Aa, T)` (non-contiguous jump 0.5 -> 4.5) AND missing `(T, Zh)`
        // (must gracefully bridge via `(T, Ax)` + `(Ax, Zh)` without dropping out).
        let targets = vec![
            make_target(DiphoneSymbol::Pau, 0.0, 0.06, 0, false),
            make_target(DiphoneSymbol::Aa, 0.06, 0.16, 1, false),
            make_target(DiphoneSymbol::T, 0.16, 0.36, 0, false),
            make_target(DiphoneSymbol::Zh, 0.36, 0.46, 2, true),
            make_target(DiphoneSymbol::Pau, 0.46, 0.54, 0, false),
        ];

        let profile = SpeakerProfile::neutral_female(); // base_f0 ~ 210 Hz
        let qta = QtaContour::from_targets(
            vec![
                PitchTarget {
                    start_s: 0.0,
                    end_s: 0.25,
                    slope_st_per_s: 4.0,
                    intercept_st: 1.5,
                    lambda_hz: 18.0,
                },
                PitchTarget {
                    start_s: 0.25,
                    end_s: 0.54,
                    slope_st_per_s: -6.0,
                    intercept_st: -1.5,
                    lambda_hz: 18.0,
                },
            ],
            0.0,
        );

        let selected = bank.select_units_viterbi(&targets);
        assert_eq!(selected.len(), 5);
        assert_eq!(selected[2].target_left, DiphoneSymbol::T);
        assert_eq!(selected[2].target_right, DiphoneSymbol::Ax);
        assert_eq!(selected[3].target_left, DiphoneSymbol::Ax);
        assert_eq!(selected[3].target_right, DiphoneSymbol::Zh);

        let frames = bank.synthesize_diphone_track(&targets, &qta, &profile);
        assert!(frames.len() >= 40);
        for frame in &frames {
            assert!(frame.log_energy.is_finite());
            assert!(frame.f0_hz.is_finite());
            assert!(frame.mcep.iter().all(|v| v.is_finite()));
            assert!(
                frame
                    .ap
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
        }

        // Raised-cosine 4-frame crossfade keeps largest single-frame step well below half of 4.0.
        let max_step = frames
            .windows(2)
            .map(|w| (w[1].mcep[0] - w[0].mcep[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_step < 2.2,
            "expected smooth crossfaded mcep[0] step < 2.2 across 4.0 jump, got {max_step}"
        );

        assert!(!frames[0].voiced);
        assert!(frames[0].log_energy <= -13.0);

        let voiced_f0s: Vec<f32> = frames
            .iter()
            .filter(|f| f.voiced)
            .map(|f| f.f0_hz)
            .collect();
        assert!(voiced_f0s.len() >= 10);
        let mean_f0 = voiced_f0s.iter().sum::<f32>() / voiced_f0s.len() as f32;
        assert!(
            (160.0..=270.0).contains(&mean_f0),
            "expected hybrid F0 near female QTA baseline (~210 Hz), got {mean_f0} Hz"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn build_from_utterances_protects_plosive_bursts_and_caps_variants() {
        // Synthesize 5 utterances with `[Pau(100ms), Aa(100ms), T(100ms), Iy(100ms), Pau(100ms)]`
        // (`20` frames per segment at `5 ms/frame`).
        let labs = [
            LabSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.0,
                end_s: 0.10,
            },
            LabSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 0.10,
                end_s: 0.20,
            },
            LabSegment {
                symbol: DiphoneSymbol::T,
                start_s: 0.20,
                end_s: 0.30,
            },
            LabSegment {
                symbol: DiphoneSymbol::Iy,
                start_s: 0.30,
                end_s: 0.40,
            },
            LabSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.40,
                end_s: 0.50,
            },
        ];

        let mut frame_bufs: Vec<Vec<AcousticFrame>> = Vec::new();
        for utt in 0..5_u16 {
            let mut frames = Vec::with_capacity(100);
            for idx in 0..100 {
                let is_pau = !(20..80).contains(&idx);
                let is_t = (40..60).contains(&idx);
                frames.push(make_frame(
                    if is_pau {
                        0.0
                    } else {
                        1.0 + 0.1 * f32::from(utt)
                    },
                    0.2,
                    120.0 + f32::from(utt),
                    if is_pau {
                        -13.8
                    } else if is_t {
                        -7.0
                    } else {
                        -2.5
                    },
                    !is_pau && !is_t,
                ));
            }
            frame_bufs.push(frames);
        }

        let refs: Vec<(u16, &[LabSegment], &[AcousticFrame])> = frame_bufs
            .iter()
            .enumerate()
            .map(|(i, buf)| (i as u16, labs.as_slice(), buf.as_slice()))
            .collect();

        let bank = DiphoneBank::build_from_utterances(BankSpeakerMeta::default(), &refs, 3);
        assert_eq!(bank.covered_pair_count(), 4);

        // Max variants per pair capped at 3.
        assert_eq!(
            bank.units_for_pair(DiphoneSymbol::Aa, DiphoneSymbol::T)
                .len(),
            3
        );

        // `(Pau, Aa)`: left Pau capped to 3 frames, right Aa cut at 50% (10 frames).
        let pau_aa = &bank.units_for_pair(DiphoneSymbol::Pau, DiphoneSymbol::Aa)[0];
        let pau_aa_frames = bank.frames_for_unit(pau_aa);
        assert_eq!(pau_aa.boundary_frame, 3);
        assert_eq!(pau_aa_frames.len() - usize::from(pau_aa.boundary_frame), 10);

        // `(Aa, T)`: R is plosive -> single cut at 42% (round(0.42 * 20) = 8 frames before burst!).
        let aa_t = &bank.units_for_pair(DiphoneSymbol::Aa, DiphoneSymbol::T)[0];
        let aa_t_frames = bank.frames_for_unit(aa_t);
        assert_eq!(aa_t.boundary_frame, 10);
        assert_eq!(aa_t_frames.len() - usize::from(aa_t.boundary_frame), 8);

        // `(T, Iy)`: L is plosive -> same single cut at 42% (retains 12 frames with burst+VOT!).
        let t_iy = &bank.units_for_pair(DiphoneSymbol::T, DiphoneSymbol::Iy)[0];
        let t_iy_frames = bank.frames_for_unit(t_iy);
        assert_eq!(t_iy.boundary_frame, 12);
        assert_eq!(t_iy_frames.len() - usize::from(t_iy.boundary_frame), 10);

        // `(Iy, Pau)`: right Pau capped to 4 frames and marked phrase-final (`stress_class == 2`).
        let iy_pau = &bank.units_for_pair(DiphoneSymbol::Iy, DiphoneSymbol::Pau)[0];
        let iy_pau_frames = bank.frames_for_unit(iy_pau);
        assert_eq!(iy_pau.boundary_frame, 10);
        assert_eq!(iy_pau_frames.len() - usize::from(iy_pau.boundary_frame), 4);
        assert_eq!(iy_pau.stress_class, 2);

        // Verify exact zero-overlap contiguous pool geometry within the same utterance.
        let same_utt = pau_aa.utt_id;
        if let Some(u_aat) = bank
            .units_for_pair(DiphoneSymbol::Aa, DiphoneSymbol::T)
            .iter()
            .find(|u| u.utt_id == same_utt)
        {
            assert_eq!(
                pau_aa.frame_start + u32::from(pau_aa.frame_len),
                u_aat.frame_start
            );
            if let Some(u_tiy) = bank
                .units_for_pair(DiphoneSymbol::T, DiphoneSymbol::Iy)
                .iter()
                .find(|u| u.utt_id == same_utt)
            {
                assert_eq!(
                    u_aat.frame_start + u32::from(u_aat.frame_len),
                    u_tiy.frame_start
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn synthesizes_open_tract_breaths_after_long_phrases_and_preserves_rising_questions() {
        let make_unit = |l: DiphoneSymbol, r: DiphoneSymbol, utt: u16, seg: u16| {
            let frames: Vec<AcousticFrame> = (0..16)
                .map(|idx| {
                    let is_pau = (idx < 8 && l == DiphoneSymbol::Pau)
                        || (idx >= 8 && r == DiphoneSymbol::Pau);
                    make_frame(
                        if is_pau { 0.0 } else { -1.2 },
                        0.3,
                        if is_pau { 0.0 } else { 115.0 },
                        if is_pau { -13.8 } else { -2.1 },
                        !is_pau,
                    )
                })
                .collect();
            DiphoneUnit::new(l, r, 1, 0, 0, utt, seg, 8, frames)
        };

        let bank = DiphoneBank::from_units(
            BankSpeakerMeta::default(),
            vec![
                make_unit(DiphoneSymbol::Pau, DiphoneSymbol::Aa, 1, 0),
                make_unit(DiphoneSymbol::Aa, DiphoneSymbol::Aa, 1, 1),
                make_unit(DiphoneSymbol::Aa, DiphoneSymbol::Pau, 1, 2),
            ],
        );

        // Long 2.4s first phrase (rising question contour!) + 600 ms breath pause + second phrase.
        let targets = vec![
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.0,
                end_s: 0.04,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 0.04,
                end_s: 1.24,
                stress_class: 1,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 1.24,
                end_s: 2.44,
                stress_class: 2,
                is_phrase_final: true,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 2.44,
                end_s: 3.04,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: true,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 3.04,
                end_s: 3.44,
                stress_class: 2,
                is_phrase_final: true,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 3.44,
                end_s: 3.64,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: false,
            },
        ];

        let qta = QtaContour::from_targets(
            vec![
                PitchTarget {
                    start_s: 0.0,
                    end_s: 2.0,
                    slope_st_per_s: 0.0,
                    intercept_st: 0.0,
                    lambda_hz: 16.0,
                },
                PitchTarget {
                    start_s: 2.0,
                    end_s: 2.44,
                    slope_st_per_s: 12.0,
                    intercept_st: 4.5,
                    lambda_hz: 16.0,
                },
                PitchTarget {
                    start_s: 3.04,
                    end_s: 3.64,
                    slope_st_per_s: -6.0,
                    intercept_st: -2.0,
                    lambda_hz: 16.0,
                },
            ],
            0.0,
        );

        let profile = SpeakerProfile::neutral_male();
        let frames = bank.synthesize_diphone_track(&targets, &qta, &profile);

        // Verify audible unvoiced open-tract breath frames exist inside the inter-sentence pause.
        let breath_frames = frames
            .iter()
            .filter(|f| !f.voiced && f.log_energy > -9.5 && f.log_energy < -3.5)
            .count();
        assert!(
            breath_frames >= 15,
            "expected >= 15 physical open-tract inhalation breath frames in inter-sentence gap, got {breath_frames}"
        );

        // Verify rising question pitch is preserved (not pulled downward by declarative tail arc).
        let first_phrase_voiced: Vec<f32> = frames[..frames.len() / 2]
            .iter()
            .filter(|f| f.voiced && f.f0_hz > 40.0)
            .map(|f| f.f0_hz)
            .collect();
        let mid_f0 = first_phrase_voiced[first_phrase_voiced.len() / 2];
        let peak_tail_f0 = first_phrase_voiced[first_phrase_voiced.len() - 5..]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        assert!(
            peak_tail_f0 > mid_f0 * 1.08,
            "expected rising question tail to stay elevated above mid_f0 ({mid_f0:.1} Hz), got {peak_tail_f0:.1} Hz"
        );

        // Verify dynamic phrase-arc spectral tilt (`tilt_db`): positive on stressed vowels and
        // negative on the declarative final phrase tail.
        let has_bright_focus = frames.iter().any(|f| f.voiced && f.tilt_db > 0.8);
        let has_warm_tail = frames[frames.len() / 2..]
            .iter()
            .any(|f| f.voiced && f.tilt_db < -0.5);
        assert!(
            has_bright_focus,
            "expected positive tilt_db on stressed vowel nuclei"
        );
        assert!(
            has_warm_tail,
            "expected negative tilt_db on declarative final tail"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn multisyn_v2_preserves_contiguous_runs_and_cuts_splices() {
        // Build one complete 5-phone utterance `[Pau, Dh, Ax, K, Ae, T, Pau]` (6 contiguous
        // diphones) plus fragmented utterances in a 32 kHz fullband v2 bank.
        let full_labs = [
            LabSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.00,
                end_s: 0.08,
            },
            LabSegment {
                symbol: DiphoneSymbol::Dh,
                start_s: 0.08,
                end_s: 0.16,
            },
            LabSegment {
                symbol: DiphoneSymbol::Ax,
                start_s: 0.16,
                end_s: 0.26,
            },
            LabSegment {
                symbol: DiphoneSymbol::K,
                start_s: 0.26,
                end_s: 0.36,
            },
            LabSegment {
                symbol: DiphoneSymbol::Ae,
                start_s: 0.36,
                end_s: 0.48,
            },
            LabSegment {
                symbol: DiphoneSymbol::T,
                start_s: 0.48,
                end_s: 0.58,
            },
            LabSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.58,
                end_s: 0.68,
            },
        ];
        // Distinct frame-by-frame mcep[0] fingerprint so we can prove unbroken exact slicing.
        let full_frames: Vec<AcousticFrame> = (0..136)
            .map(|i| {
                let is_pau = !(16..116).contains(&i);
                let is_unvoiced = (52..72).contains(&i) || (96..116).contains(&i);
                let signature = if is_pau {
                    0.0
                } else {
                    1.0 + 0.015 * (i as f32)
                };
                make_frame(
                    signature,
                    0.25,
                    if is_pau || is_unvoiced {
                        0.0
                    } else {
                        132.0 + 0.1 * (i as f32)
                    },
                    if is_pau {
                        -13.8
                    } else if is_unvoiced {
                        -6.0
                    } else {
                        -2.2
                    },
                    !is_pau && !is_unvoiced,
                )
            })
            .collect();

        // Add competing non-contiguous utterances covering individual pairs + a second chain.
        let alt_labs = [
            LabSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.00,
                end_s: 0.06,
            },
            LabSegment {
                symbol: DiphoneSymbol::S,
                start_s: 0.06,
                end_s: 0.16,
            },
            LabSegment {
                symbol: DiphoneSymbol::Ae,
                start_s: 0.16,
                end_s: 0.28,
            },
            LabSegment {
                symbol: DiphoneSymbol::T,
                start_s: 0.28,
                end_s: 0.38,
            },
            LabSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.38,
                end_s: 0.46,
            },
        ];
        let alt_frames: Vec<AcousticFrame> = (0..92)
            .map(|i| {
                let is_pau = !(12..76).contains(&i);
                let is_unvoiced = (12..32).contains(&i) || (56..76).contains(&i);
                make_frame(
                    if is_pau { 0.0 } else { -1.8 },
                    -0.3,
                    if is_pau || is_unvoiced { 0.0 } else { 125.0 },
                    if is_pau {
                        -13.8
                    } else if is_unvoiced {
                        -5.8
                    } else {
                        -2.3
                    },
                    !is_pau && !is_unvoiced,
                )
            })
            .collect();

        let meta = BankSpeakerMeta {
            name: String::from("fullband-32k"),
            is_female: false,
            base_f0_hz: 132.0,
            tract_length_cm: 17.4,
            sample_rate: FULLBAND_ANALYSIS_SR_HZ,
            mean_mcep: [0.0; MCEP_ORDER],
        };
        let utts: Vec<(u16, &[LabSegment], &[AcousticFrame])> = vec![
            (1, full_labs.as_slice(), full_frames.as_slice()),
            (2, alt_labs.as_slice(), alt_frames.as_slice()),
        ];

        // Unlimited full-corpus mode (`max_variants = 0`), then `.gbank` v2 roundtrip.
        let built = DiphoneBank::build_from_utterances(meta, &utts, 0);
        let bytes = built.save_to_bytes();
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 2);
        let bank = DiphoneBank::load_from_bytes(&bytes).expect("v2 bank must decode");
        assert!(bank.units.iter().all(|u| u.frames.is_empty()));
        // Compaction must strip unused leading/trailing silence frames from raw utterances.
        assert!(bank.frame_pool.len() < full_frames.len() + alt_frames.len());

        // Query the exact 5-phone utterance `"the cat"` with matching natural durations.
        let targets = vec![
            make_target(DiphoneSymbol::Pau, 0.00, 0.015, 0, false),
            make_target(DiphoneSymbol::Dh, 0.015, 0.095, 0, false),
            make_target(DiphoneSymbol::Ax, 0.095, 0.195, 0, false),
            make_target(DiphoneSymbol::K, 0.195, 0.295, 1, false),
            make_target(DiphoneSymbol::Ae, 0.295, 0.415, 1, false),
            make_target(DiphoneSymbol::T, 0.415, 0.515, 2, true),
            make_target(DiphoneSymbol::Pau, 0.515, 0.535, 0, false),
        ];

        let (selected, stats) = bank.select_units_viterbi_with_stats(&targets);
        assert_eq!(stats.total_diphones, 6);
        assert_eq!(stats.contiguous_joins, 5);
        assert_eq!(stats.splice_count, 0);
        assert_eq!(stats.max_contiguous_run, 6);
        for step in 1..selected.len() {
            let prev_u = &bank.units[selected[step - 1].unit_index];
            let cur_u = &bank.units[selected[step].unit_index];
            assert_eq!(prev_u.utt_id, 1);
            assert_eq!(cur_u.utt_id, 1);
            assert_eq!(
                prev_u.frame_start + u32::from(prev_u.frame_len),
                cur_u.frame_start
            );
        }

        // Direct contiguous run stitching must reproduce exact unbroken frame_pool mcep[0]
        // values with zero crossfade smearing.
        let qta = QtaContour::from_targets(Vec::new(), 0.0);
        let profile = SpeakerProfile::neutral_male();
        let synth_frames = bank.synthesize_diphone_track(&targets, &qta, &profile);

        let first_u = &bank.units[selected[0].unit_index];
        let last_u = &bank.units[selected[selected.len() - 1].unit_index];
        let expected_slice = &bank.frame_pool[first_u.frame_start as usize
            ..(last_u.frame_start as usize + usize::from(last_u.frame_len))];
        assert_eq!(synth_frames.len(), expected_slice.len());
        for (got, exp) in synth_frames.iter().zip(expected_slice) {
            assert!(
                (got.mcep[0] - exp.mcep[0]).abs() < 1e-4,
                "expected exact unbroken frame_pool mcep[0]={}, got {}",
                exp.mcep[0],
                got.mcep[0]
            );
        }

        // Now test a spliced query `[Dh, Ax, S, Ae, T]` that requires bridging two runs.
        let spliced_targets = vec![
            make_target(DiphoneSymbol::Pau, 0.00, 0.02, 0, false),
            make_target(DiphoneSymbol::Dh, 0.02, 0.10, 0, false),
            make_target(DiphoneSymbol::Ax, 0.10, 0.20, 0, false),
            make_target(DiphoneSymbol::S, 0.20, 0.30, 0, false),
            make_target(DiphoneSymbol::Ae, 0.30, 0.42, 1, false),
            make_target(DiphoneSymbol::T, 0.42, 0.52, 2, true),
            make_target(DiphoneSymbol::Pau, 0.52, 0.54, 0, false),
        ];
        let (_, splice_stats) = bank.select_units_viterbi_with_stats(&spliced_targets);
        assert!(splice_stats.splice_count >= 1);
        assert!(splice_stats.max_contiguous_run >= 2);
        let fullband_breath_mcep = open_tract_breath_mcep_for_sr(FULLBAND_ANALYSIS_SR_HZ);
        assert!(fullband_breath_mcep.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parse_praat_textgrid_maps_mfa_arpabet_stress_and_schwa() {
        // Direct stress-aware symbol parsing verification.
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("AH0"),
            Some((DiphoneSymbol::Ax, Some(0)))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("AH1"),
            Some((DiphoneSymbol::Ah, Some(1)))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("AH2"),
            Some((DiphoneSymbol::Ah, Some(2)))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("AA1"),
            Some((DiphoneSymbol::Aa, Some(1)))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress(""),
            Some((DiphoneSymbol::Pau, None))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("sp"),
            Some((DiphoneSymbol::Pau, None))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("spn"),
            Some((DiphoneSymbol::Pau, None))
        );
        assert_eq!(
            DiphoneSymbol::from_arpabet_with_stress("T"),
            Some((DiphoneSymbol::T, None))
        );
        assert_eq!(DiphoneSymbol::from_arpabet_with_stress("T1"), None);

        // Long-format 2-tier MFA Praat `.TextGrid` (`words` + `phones`).
        let long_tg = r#"File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 0.85
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 0.85
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.10
            text = ""
        intervals [2]:
            xmin = 0.10
            xmax = 0.70
            text = "the cup"
        intervals [3]:
            xmin = 0.70
            xmax = 0.85
            text = ""
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 0.85
        intervals: size = 8
        intervals [1]:
            xmin = 0
            xmax = 0.05
            text = ""
        intervals [2]:
            xmin = 0.05
            xmax = 0.10
            text = "spn"
        intervals [3]:
            xmin = 0.10
            xmax = 0.18
            text = "DH"
        intervals [4]:
            xmin = 0.18
            xmax = 0.28
            text = "AH0"
        intervals [5]:
            xmin = 0.28
            xmax = 0.40
            text = "K"
        intervals [6]:
            xmin = 0.40
            xmax = 0.56
            text = "AH1"
        intervals [7]:
            xmin = 0.56
            xmax = 0.70
            text = "AA1"
        intervals [8]:
            xmin = 0.70
            xmax = 0.85
            text = "sp"
"#;

        let parsed = parse_praat_textgrid(long_tg);
        let syms: Vec<DiphoneSymbol> = parsed.iter().map(|s| s.symbol).collect();
        assert_eq!(
            syms,
            vec![
                DiphoneSymbol::Pau,
                DiphoneSymbol::Dh,
                DiphoneSymbol::Ax,
                DiphoneSymbol::K,
                DiphoneSymbol::Ah,
                DiphoneSymbol::Aa,
                DiphoneSymbol::Pau,
            ]
        );
        // Leading `""` [0..0.05] + `"spn"` [0.05..0.10] merged into single Pau [0.0..0.10].
        assert!((parsed[0].start_s - 0.0).abs() < 1e-5);
        assert!((parsed[0].end_s - 0.10).abs() < 1e-5);
        assert!((parsed[2].start_s - 0.18).abs() < 1e-5);
        assert!((parsed[2].end_s - 0.28).abs() < 1e-5);
        assert!((parsed[4].start_s - 0.40).abs() < 1e-5);
        assert!((parsed[4].end_s - 0.56).abs() < 1e-5);
        assert!((parsed[6].end_s - 0.85).abs() < 1e-5);

        // Auto-detection via `parse_alignment_file` works identically for TextGrid and `.lab`.
        assert_eq!(parse_alignment_file(long_tg), parsed);
        let lab_sample = "#\n0.10 125 pau\n0.25 125 ah0\n0.40 125 ah1\n";
        let parsed_lab = parse_alignment_file(lab_sample);
        assert_eq!(
            parsed_lab.iter().map(|s| s.symbol).collect::<Vec<_>>(),
            vec![DiphoneSymbol::Pau, DiphoneSymbol::Ax, DiphoneSymbol::Ah]
        );

        // Short-format Praat `.TextGrid` parsing.
        let short_tg = "File type = \"ooTextFile\"\nObject class = \"TextGrid\"\n\n0\n0.40\n<exists>\n1\n\"IntervalTier\"\n\"phones\"\n0\n0.40\n3\n0\n0.10\n\"\"\n0.10\n0.25\n\"AH0\"\n0.25\n0.40\n\"AH1\"\n";
        let parsed_short = parse_praat_textgrid(short_tg);
        assert_eq!(
            parsed_short.iter().map(|s| s.symbol).collect::<Vec<_>>(),
            vec![DiphoneSymbol::Pau, DiphoneSymbol::Ax, DiphoneSymbol::Ah]
        );
    }

    #[test]
    fn pure_rust_forced_aligner_recovers_segment_boundaries() {
        // Distinct acoustic prototypes for 5 symbols: Pau, Aa, S, Iy, T.
        let proto = |sym: DiphoneSymbol, shift: f32| -> AcousticFrame {
            match sym {
                DiphoneSymbol::Pau => make_frame(0.0, 0.0, 0.0, -13.2, false),
                DiphoneSymbol::Aa => make_frame(3.2 + shift, -1.8, 130.0, -2.0, true),
                DiphoneSymbol::S => make_frame(-2.8 + shift, 2.4, 0.0, -5.0, false),
                DiphoneSymbol::Iy => make_frame(-1.2 + shift, -3.0, 136.0, -2.2, true),
                DiphoneSymbol::T => make_frame(-0.5 + shift, 0.9, 0.0, -8.5, false),
                _ => make_frame(0.0, 0.0, 120.0, -4.0, true),
            }
        };

        // Construct a clean bootstrap bank containing all 5 symbols.
        let make_pair = |l: DiphoneSymbol, r: DiphoneSymbol, seg: u16| {
            let mut frames = Vec::with_capacity(16);
            for k in 0..8 {
                let mut f = proto(l, 0.05 * (k as f32 - 3.5));
                f.mcep[2] += 0.04 * (k as f32 - 3.5);
                frames.push(f);
            }
            for k in 0..8 {
                let mut f = proto(r, 0.05 * (k as f32 - 3.5));
                f.mcep[2] += 0.04 * (k as f32 - 3.5);
                frames.push(f);
            }
            DiphoneUnit::new(l, r, 1, 0, 0, 1, seg, 8, frames)
        };
        let bootstrap = DiphoneBank::from_units(
            BankSpeakerMeta::default(),
            vec![
                make_pair(DiphoneSymbol::Pau, DiphoneSymbol::Aa, 0),
                make_pair(DiphoneSymbol::Aa, DiphoneSymbol::S, 1),
                make_pair(DiphoneSymbol::S, DiphoneSymbol::Iy, 2),
                make_pair(DiphoneSymbol::Iy, DiphoneSymbol::T, 3),
                make_pair(DiphoneSymbol::T, DiphoneSymbol::Pau, 4),
            ],
        );

        // Synthesize a 4-phone utterance (+ leading & trailing Pau) with known ground-truth
        // boundaries and a mild speaker channel shift (+0.35 on mcep[0]).
        let ground_truth = [
            (DiphoneSymbol::Pau, 12usize),
            (DiphoneSymbol::Aa, 20usize),
            (DiphoneSymbol::S, 16usize),
            (DiphoneSymbol::Iy, 22usize),
            (DiphoneSymbol::T, 14usize),
            (DiphoneSymbol::Pau, 10usize),
        ];
        let mut frames = Vec::new();
        let mut expected_bounds: Vec<(DiphoneSymbol, f32, f32)> = Vec::new();
        let mut cursor = 0usize;
        for &(sym, len) in &ground_truth {
            let start_s = cursor as f32 * FRAME_HOP_S;
            let end_s = (cursor + len) as f32 * FRAME_HOP_S;
            expected_bounds.push((sym, start_s, end_s));
            for k in 0..len {
                let jitter = 0.04 * ((k % 3) as f32 - 1.0);
                let shift = if sym == DiphoneSymbol::Pau {
                    0.0
                } else {
                    0.35 + jitter
                };
                frames.push(proto(sym, shift));
            }
            cursor += len;
        }

        let syms: Vec<DiphoneSymbol> = ground_truth.iter().map(|&(s, _)| s).collect();
        let aligned = forced_align_utterance(&frames, &syms, &bootstrap);
        assert_eq!(aligned.len(), expected_bounds.len());

        for (got, &(exp_sym, exp_start, exp_end)) in aligned.iter().zip(&expected_bounds) {
            assert_eq!(got.symbol, exp_sym);
            let start_err = (got.start_s - exp_start).abs();
            let end_err = (got.end_s - exp_end).abs();
            assert!(
                start_err <= 0.025,
                "symbol {:?} start_s={:.3} differed from ground truth {:.3} by {:.3}s (> 25 ms)",
                exp_sym,
                got.start_s,
                exp_start,
                start_err
            );
            assert!(
                end_err <= 0.025,
                "symbol {:?} end_s={:.3} differed from ground truth {:.3} by {:.3}s (> 25 ms)",
                exp_sym,
                got.end_s,
                exp_end,
                end_err
            );
        }

        // Verify convenience text-to-symbol helper produces Pau-wrapped ARPABET symbols.
        let hello_syms = text_to_diphone_symbols("Hello world.");
        assert!(hello_syms.len() >= 5);
        assert_eq!(hello_syms.first(), Some(&DiphoneSymbol::Pau));
        assert_eq!(hello_syms.last(), Some(&DiphoneSymbol::Pau));
        assert_eq!(text_to_diphone_symbols("   ").len(), 0);
    }

    #[test]
    fn exact_phone_bridge_preserves_affricate_instead_of_stop_substitution() {
        let make_u = |l: DiphoneSymbol, r: DiphoneSymbol, utt: u16| {
            let frames = vec![make_frame(0.5, 0.1, 130.0, -2.5, l.is_vowel() || r.is_vowel()); 10];
            DiphoneUnit::new(l, r, 1, 0, 0, utt, 0, 5, frames)
        };
        // Bank has `(Z, D)`, `(Z, Pau)`, and `(Pau, Jh)` — but NOT `(Z, Jh)` (like "is just").
        // Must bridge via exact `(Z, Pau) + (Pau, Jh)` instead of turning "just" into "dust"!
        let bank = DiphoneBank::from_units(
            BankSpeakerMeta::default(),
            vec![
                make_u(DiphoneSymbol::Pau, DiphoneSymbol::Ih, 1),
                make_u(DiphoneSymbol::Ih, DiphoneSymbol::Z, 2),
                make_u(DiphoneSymbol::Z, DiphoneSymbol::D, 3),
                make_u(DiphoneSymbol::Z, DiphoneSymbol::Pau, 4),
                make_u(DiphoneSymbol::Pau, DiphoneSymbol::Jh, 5),
                make_u(DiphoneSymbol::Jh, DiphoneSymbol::Ah, 6),
                make_u(DiphoneSymbol::Ah, DiphoneSymbol::Pau, 7),
            ],
        );
        let targets = vec![
            make_target(DiphoneSymbol::Pau, 0.00, 0.04, 0, false),
            make_target(DiphoneSymbol::Ih, 0.04, 0.12, 0, false),
            make_target(DiphoneSymbol::Z, 0.12, 0.20, 0, false),
            make_target(DiphoneSymbol::Jh, 0.20, 0.30, 1, false),
            make_target(DiphoneSymbol::Ah, 0.30, 0.42, 1, true),
            make_target(DiphoneSymbol::Pau, 0.42, 0.48, 0, false),
        ];
        let selected = bank.select_units_viterbi(&targets);
        assert!(
            selected.iter().any(|s| s.target_left == DiphoneSymbol::Pau
                && s.target_right == DiphoneSymbol::Jh),
            "expected exact `(Pau, Jh)` bridge for missing `(Z, Jh)` instead of `(Z, D)`"
        );
        assert!(
            !selected
                .iter()
                .any(|s| bank.units[s.unit_index].right == DiphoneSymbol::D),
            "must never corrupt affricate `Jh` into stop `D` when exact `(Pau, Jh)` exists"
        );
    }

    #[test]
    fn short_textgrid_extreme_counts_and_gbank_trailing_bytes_fail_safely() {
        let evil_tiers = "File type = \"ooTextFile\"\nObject class = \"TextGrid\"\n0\n1\n<exists>\n999999999999999\n";
        assert_eq!(parse_praat_textgrid(evil_tiers).len(), 0);

        let evil_intervals =
            "ooTextFile\n<exists>\n1\n\"IntervalTier\"\n\"phones\"\n0\n1\n999999999999999\n";
        assert_eq!(parse_praat_textgrid(evil_intervals).len(), 0);

        let bank = DiphoneBank::from_units(BankSpeakerMeta::default(), Vec::new());
        let mut bytes = bank.save_to_bytes();
        bytes.push(0xFF);
        assert!(DiphoneBank::load_from_bytes(&bytes).is_err());
    }

    #[test]
    fn parse_cmu_arctic_lab_headerless_unknown_phones_and_non_monotonic_times() {
        let raw = "\
0.080 125 pau
0.180 125 unknown_phone_xyz
0.140 125 aa
0.310 125 iy
";
        let segs = parse_cmu_arctic_lab(raw);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].symbol, DiphoneSymbol::Pau);
        assert!((segs[0].start_s - 0.0).abs() < 1e-6);
        assert!((segs[0].end_s - 0.080).abs() < 1e-6);
        // Unknown phone at 0.180 still advances prev_end_s; backward 0.140 is skipped.
        assert_eq!(segs[1].symbol, DiphoneSymbol::Iy);
        assert!((segs[1].start_s - 0.180).abs() < 1e-6);
        assert!((segs[1].end_s - 0.310).abs() < 1e-6);
    }

    #[test]
    fn parse_praat_textgrid_tier_density_fallback_point_tier_skip_and_escaped_quotes() {
        let short_tg = "\
File type = \"ooTextFile\"
Object class = \"TextGrid\"

0
0.40
<exists>
3
\"TextTier\"
\"tones\"
0
0.40
1
0.20
\"H*\"
\"IntervalTier\"
\"custom_a\"
0
0.40
2
0
0.20
\"hello \"\"world\"\"\"
0.20
0.40
\"there\"
\"IntervalTier\"
\"custom_b\"
0
0.40
3
0
0.10
\"\"
0.10
0.26
\"HH\"
0.26
0.40
\"AE1\"
";
        let segs = parse_alignment_file(short_tg);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].symbol, DiphoneSymbol::Pau);
        assert_eq!(segs[1].symbol, DiphoneSymbol::Hh);
        assert!((segs[1].start_s - 0.10).abs() < 1e-6 && (segs[1].end_s - 0.26).abs() < 1e-6);
        assert_eq!(segs[2].symbol, DiphoneSymbol::Ae);
        assert!((segs[2].start_s - 0.26).abs() < 1e-6 && (segs[2].end_s - 0.40).abs() < 1e-6);
    }

    #[test]
    fn xbank_writer_and_legacy_pbank_gbank_readers_all_roundtrip() {
        let bank = DiphoneBank::from_units(BankSpeakerMeta::default(), Vec::new());
        let xbank_bytes = bank.save_to_bytes();
        assert_eq!(&xbank_bytes[..8], XBANK_MAGIC);
        let decoded_new = DiphoneBank::load_from_bytes(&xbank_bytes).expect("decode XOVXBANK");
        assert_eq!(decoded_new.units.len(), 0);

        let mut phonate_bank_bytes = xbank_bytes.clone();
        phonate_bank_bytes[..8].copy_from_slice(LEGACY_PBANK_MAGIC);
        let decoded_phonate =
            DiphoneBank::load_from_bytes(&phonate_bank_bytes).expect("decode legacy PHONBANK");
        assert_eq!(decoded_phonate.meta.name, decoded_new.meta.name);

        let mut legacy_bytes = xbank_bytes;
        legacy_bytes[..8].copy_from_slice(LEGACY_GBANK_MAGIC);
        let decoded_legacy =
            DiphoneBank::load_from_bytes(&legacy_bytes).expect("decode legacy GLOTBANK");
        assert_eq!(decoded_legacy.meta.name, decoded_new.meta.name);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn viterbi_qta_target_f0_selects_matching_pitch_register() {
        let mk_voiced_frames = |f0: f32, n: usize| -> Vec<AcousticFrame> {
            (0..n)
                .map(|_| AcousticFrame {
                    mcep: [0.2; MCEP_ORDER],
                    ap: [0.1; AP_BANDS],
                    f0_hz: f0,
                    log_energy: -2.4,
                    voiced: true,
                    tilt_db: 0.0,
                })
                .collect()
        };
        let mk_unvoiced_frames = |n: usize| -> Vec<AcousticFrame> {
            (0..n)
                .map(|_| AcousticFrame {
                    mcep: [0.0; MCEP_ORDER],
                    ap: [0.95; AP_BANDS],
                    f0_hz: 0.0,
                    log_energy: -6.5,
                    voiced: false,
                    tilt_db: 0.0,
                })
                .collect()
        };
        let pau_ctx = DiphoneSymbol::Pau.context_class();
        let u_pau_s = DiphoneUnit::new(
            DiphoneSymbol::Pau,
            DiphoneSymbol::S,
            1,
            pau_ctx,
            DiphoneSymbol::Aa.context_class(),
            1,
            0,
            2,
            mk_unvoiced_frames(6),
        );
        let mk_s_aa = |f0: f32, utt_id: u16| {
            let mut frames = mk_unvoiced_frames(3);
            frames.extend(mk_voiced_frames(f0, 5));
            DiphoneUnit::new(
                DiphoneSymbol::S,
                DiphoneSymbol::Aa,
                1,
                pau_ctx,
                DiphoneSymbol::Pau.context_class(),
                utt_id,
                1,
                3,
                frames,
            )
        };
        let mk_aa_pau = |f0: f32, utt_id: u16| {
            let mut frames = mk_voiced_frames(f0, 5);
            frames.extend(mk_unvoiced_frames(3));
            DiphoneUnit::new(
                DiphoneSymbol::Aa,
                DiphoneSymbol::Pau,
                2,
                DiphoneSymbol::S.context_class(),
                pau_ctx,
                utt_id,
                2,
                5,
                frames,
            )
        };

        let meta = BankSpeakerMeta {
            base_f0_hz: 115.0,
            ..BankSpeakerMeta::default()
        };
        let bank = DiphoneBank::from_units(
            meta,
            vec![
                u_pau_s,
                mk_s_aa(104.0, 10),
                mk_aa_pau(104.0, 10),
                mk_s_aa(168.0, 20),
                mk_aa_pau(168.0, 20),
            ],
        );
        let targets = [
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.0,
                end_s: 0.03,
                stress_class: 0,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::S,
                start_s: 0.03,
                end_s: 0.11,
                stress_class: 1,
                is_phrase_final: false,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 0.11,
                end_s: 0.25,
                stress_class: 2,
                is_phrase_final: true,
                is_breath: false,
            },
            TargetSegment {
                symbol: DiphoneSymbol::Pau,
                start_s: 0.25,
                end_s: 0.30,
                stress_class: 0,
                is_phrase_final: true,
                is_breath: false,
            },
        ];

        let flat_qta = QtaContour::from_targets(
            vec![crate::qta::PitchTarget {
                start_s: 0.03,
                end_s: 0.25,
                slope_st_per_s: 0.0,
                intercept_st: 0.0,
                lambda_hz: 24.0,
            }],
            0.0,
        );

        let (sel_low, _) = bank.select_units_viterbi_with_qta(&targets, &flat_qta, 104.0);
        let (sel_high, _) = bank.select_units_viterbi_with_qta(&targets, &flat_qta, 168.0);
        let picked_low_f0 = bank.units[sel_low[1].unit_index].median_f0_hz;
        let picked_high_f0 = bank.units[sel_high[1].unit_index].median_f0_hz;
        assert!(
            picked_low_f0 < 120.0,
            "expected modal low unit (~104 Hz) for 104 Hz target, got {picked_low_f0}"
        );
        assert!(
            picked_high_f0 > 150.0,
            "expected high-pitched unit (~168 Hz) for 168 Hz target, got {picked_high_f0}"
        );
    }

    #[test]
    fn join_cost_penalizes_edge_f0_delta_mcep_and_vowel_splice_sensitivity() {
        let mk_ramp_unit = |left: DiphoneSymbol,
                            right: DiphoneSymbol,
                            utt_id: u16,
                            f0_a: f32,
                            f0_b: f32,
                            slope_mcep: f32| {
            let frames: Vec<AcousticFrame> = (0..5)
                .map(|i| {
                    let u = i as f32 / 4.0;
                    let mut mcep = [0.0_f32; MCEP_ORDER];
                    mcep[1] = 1.0 + slope_mcep * (i as f32 - 2.0);
                    AcousticFrame {
                        mcep,
                        ap: [0.1; AP_BANDS],
                        f0_hz: f0_a + (f0_b - f0_a) * u,
                        log_energy: -2.5,
                        voiced: true,
                        tilt_db: 0.0,
                    }
                })
                .collect();
            // Force matching static edge feature so Δmcep and edge-F0 drive the difference.
            let mut frames = frames;
            frames[0].mcep[1] = 1.0;
            frames[4].mcep[1] = 1.0;
            DiphoneUnit::new(left, right, 1, 0, 0, utt_id, 1, 2, frames)
        };

        // `prev` rises from 100 -> 140 Hz (median 120 Hz) with positive Δmcep (+0.4/hop).
        let prev = mk_ramp_unit(DiphoneSymbol::P, DiphoneSymbol::Aa, 1, 100.0, 140.0, 0.4);
        // `good_cur` starts at 140 -> 100 Hz (median 120 Hz!) and continues positive Δmcep.
        let good_cur = mk_ramp_unit(DiphoneSymbol::Aa, DiphoneSymbol::N, 2, 140.0, 100.0, 0.4);
        // `bad_cur` has the EXACT SAME median F0 (120 Hz) and edge mcep, but starts at 100 Hz
        // and reverses Δmcep (-0.4/hop).
        let bad_cur = mk_ramp_unit(DiphoneSymbol::Aa, DiphoneSymbol::N, 3, 100.0, 140.0, -0.4);

        let good_cost = compute_join_cost(&prev, &good_cur);
        let bad_cost = compute_join_cost(&prev, &bad_cur);
        assert!(
            bad_cost > good_cost + 1.5,
            "edge-F0 + Δmcep mismatch should be heavily penalized: good={good_cost:.3}, bad={bad_cost:.3}"
        );

        // Phone-class join sensitivity: mid-vowel splice (`Aa`) >> voiceless stop splice (`T`).
        let mut stop_prev = prev.clone();
        stop_prev.right = DiphoneSymbol::T;
        let mut stop_bad = bad_cur.clone();
        stop_bad.left = DiphoneSymbol::T;
        let stop_cost = compute_join_cost(&stop_prev, &stop_bad);
        assert!(
            bad_cost > stop_cost * 2.5,
            "mid-vowel join cost ({bad_cost:.3}) must exceed voiceless stop join cost ({stop_cost:.3}) by >2.5x"
        );
    }

    #[test]
    fn prune_gop_outliers_removes_mislabeled_units_without_emptying_buckets() {
        let mk_frame = |shape: [f32; 4], voiced: bool, f0_hz: f32, log_energy: f32| {
            let mut mcep = [0.0_f32; MCEP_ORDER];
            mcep[1..5].copy_from_slice(&shape);
            let ap = if voiced {
                [0.05, 0.08, 0.12, 0.25, 0.35]
            } else {
                [0.92, 0.94, 0.95, 0.97, 0.98]
            };
            AcousticFrame {
                mcep,
                ap,
                f0_hz,
                log_energy,
                voiced,
                tilt_db: 0.0,
            }
        };
        let vowel_aa = |e: f32| mk_frame([1.8, -0.9, 0.4, 0.1], true, 115.0, e);
        let vowel_iy = |e: f32| mk_frame([-1.7, 1.4, -0.8, 0.3], true, 122.0, e);
        let fric_s = |e: f32| mk_frame([-1.9, -0.8, 0.6, -0.2], false, 0.0, e);

        let mut units = Vec::new();
        for u in 0..4u16 {
            let mut f_aa_s = vec![vowel_aa(-2.2 + 0.05 * f32::from(u)); 4];
            f_aa_s.extend(vec![fric_s(-5.0); 4]);
            units.push(DiphoneUnit::new(
                DiphoneSymbol::Aa,
                DiphoneSymbol::S,
                1,
                0,
                0,
                u,
                0,
                4,
                f_aa_s,
            ));

            let mut f_iy_s = vec![vowel_iy(-2.3 + 0.05 * f32::from(u)); 4];
            f_iy_s.extend(vec![fric_s(-5.1); 4]);
            units.push(DiphoneUnit::new(
                DiphoneSymbol::Iy,
                DiphoneSymbol::S,
                1,
                0,
                0,
                10 + u,
                0,
                4,
                f_iy_s,
            ));
        }
        // Inject two gross misalignments into `(Aa, S)`:
        // 1) Cross-class misalignment: pure unvoiced `/s/` hiss mislabeled `(Aa, S)` (`utt_id = 98`).
        units.push(DiphoneUnit::new(
            DiphoneSymbol::Aa,
            DiphoneSymbol::S,
            1,
            0,
            0,
            98,
            0,
            4,
            vec![fric_s(-5.2); 8],
        ));
        // 2) Intra-class vowel misalignment: `/i/` frames mislabeled `(Aa, S)` (`utt_id = 99`).
        let mut wrong_vowel = vec![vowel_iy(-2.3); 4];
        wrong_vowel.extend(vec![fric_s(-5.0); 4]);
        units.push(DiphoneUnit::new(
            DiphoneSymbol::Aa,
            DiphoneSymbol::S,
            1,
            0,
            0,
            99,
            0,
            4,
            wrong_vowel,
        ));

        let mut bank = DiphoneBank::from_units(BankSpeakerMeta::default(), units);
        let orig_pool_len = bank.frame_pool.len();
        bank.set_excluded_utterance(Some(42));
        let pruned = bank.prune_gop_outliers(2);
        assert_eq!(
            pruned, 2,
            "expected both cross-class and intra-class GOP outliers pruned"
        );
        assert_eq!(
            bank.frame_pool.len(),
            orig_pool_len,
            "post-hoc GOP pruning must preserve frame_pool length for companion WaveformPool parity"
        );
        assert_eq!(bank.excluded_utt, Some(42));
        assert_eq!(bank.prune_gop_outliers(2), 0);
        assert_eq!(bank.excluded_utt, Some(42));
        let kept_aa_s = bank.units_for_pair(DiphoneSymbol::Aa, DiphoneSymbol::S);
        assert_eq!(kept_aa_s.len(), 4);
        assert!(kept_aa_s.iter().all(|u| u.utt_id < 90));
    }
}
