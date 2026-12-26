//! High-resolution dense 0.5 ms (`2000 Hz`) acoustic parameter trajectory (`GlottisTrack` /
//! `.gtrack`) with Fritsch–Carlson monotone cubic Hermite interpolation, Saltzman & Munhall
//! (1989) / Browman & Goldstein (1992) 6-tier asynchronous Task Dynamics (jaw, tongue body,
//! tongue tip, anticipatory lips, inertial velum, and Löfqvist–`McGowan` pre-voiceless glottal
//! abduction), sub-phonemic Vowel-Inherent Spectral Change (VISC), Lindblom (1963/1990) H&H
//! vowel formant dynamics, coronal `/u/` fronting, consonant-cluster liquid devoicing, Hombert
//! (1979) consonantal `F0` micro-prosody, smooth subglottal syllable pressure arcs, and
//! human-editable export/import.

use std::f32::consts::{PI, TAU};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::director::DirectorTrack;
use crate::formant::{FormantFrame, FormantTrack};
use crate::lungs::{NonSpeechKind, evaluate_non_speech};
use crate::profile::SpeakerProfile;
use crate::prosody::{
    Allophone, ArticulationPhase, ClauseKind, DiscourseMelody, Phoneme, ScheduledPhoneme,
    VocalEventKind, subglottal_pressure_arc_scale,
};
use crate::qta::{QtaContour, QtaDimensionFilter};

/// Default frame hop of [`GlottisTrack`] in seconds (`0.5 ms` = `2000 Hz` control resolution).
pub const DEFAULT_TRACK_HOP_S: f32 = 0.0005;

/// Anticipatory lip protrusion lead time in seconds (`75 ms` before rounded segments).
const LIP_ANTICIPATION_S: f32 = 0.075;
/// Post-rounded lip protrusion carryover relaxation window in seconds (`25 ms`).
const LIP_CARRYOVER_S: f32 = 0.025;
/// Anticipatory velopharyngeal motor pre-command lead time in seconds (`90 ms` before nasals).
const VELUM_ANTICIPATION_S: f32 = 0.090;
/// Post-nasal velum carryover relaxation window in seconds (`35 ms` into following vowels).
const VELUM_CARRYOVER_S: f32 = 0.035;
/// Minimum aerodynamic ramp time constant (seconds) for phrase-final voiceless stop releases
/// (`>= 2.6 ms`), preventing transient clicks while preserving crisp studio release articulation.
const CLAUSE_FINAL_STOP_FRIC_TAU_S: f32 = 0.0028;
/// Maximum parallel frication burst envelope for phrase-final voiceless stop releases (`<= 0.42`).
const CLAUSE_FINAL_STOP_BASE_FRIC: f32 = 0.40;

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smooth_cos(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * x).cos()
}

/// Uniform-grid Fritsch–Carlson (1980) monotone cubic Hermite interpolation between `p1` (`t = 0`)
/// and `p2` (`t = 1`) using neighbors `p0` and `p3`. Strictly `C¹`-smooth with guaranteed zero
/// overshoot outside `[min(p1, p2), max(p1, p2)]`.
#[inline]
fn monotone_cubic(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let d0 = p1 - p0;
    let d1 = p2 - p1;
    let d2 = p3 - p2;
    if d1.abs() < 1e-12 {
        return p1;
    }
    let mut m1 = if d0 * d1 > 0.0 {
        2.0 * d0 * d1 / (d0 + d1)
    } else {
        0.0
    };
    let mut m2 = if d1 * d2 > 0.0 {
        2.0 * d1 * d2 / (d1 + d2)
    } else {
        0.0
    };
    let alpha = m1 / d1;
    let beta = m2 / d1;
    let r2 = alpha * alpha + beta * beta;
    if r2 > 9.0 {
        let tau = 3.0 / r2.sqrt();
        m1 = tau * alpha * d1;
        m2 = tau * beta * d1;
    }
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = (2.0 * t3 - 3.0 * t2) + 1.0;
    let h10 = (t3 - 2.0 * t2) + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    let val = h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2;
    val.clamp(p1.min(p2), p1.max(p2))
}

#[inline]
fn sanitize(val: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        fallback
    }
}

/// Converts a [`Phoneme`] to its compact canonical mnemonic label for `.gtrack` files.
#[must_use]
pub const fn phoneme_to_code(phoneme: Phoneme) -> &'static str {
    match phoneme {
        Phoneme::Silence => "SIL",
        Phoneme::Breath => "BR",
        Phoneme::Ah => "AA",
        Phoneme::Ae => "AE",
        Phoneme::Ee => "IY",
        Phoneme::Ih => "IH",
        Phoneme::Eh => "EH",
        Phoneme::Uh => "AH",
        Phoneme::Oo => "UW",
        Phoneme::Uu => "UH",
        Phoneme::Oh => "OW",
        Phoneme::Aw => "AO",
        Phoneme::Er => "ER",
        Phoneme::Schwa => "AX",
        Phoneme::M => "M",
        Phoneme::N => "N",
        Phoneme::Ng => "NG",
        Phoneme::L => "L",
        Phoneme::R => "R",
        Phoneme::W => "W",
        Phoneme::Y => "Y",
        Phoneme::F => "F",
        Phoneme::V => "V",
        Phoneme::Th => "TH",
        Phoneme::Dh => "DH",
        Phoneme::S => "S",
        Phoneme::Z => "Z",
        Phoneme::Sh => "SH",
        Phoneme::Zh => "ZH",
        Phoneme::H => "HH",
        Phoneme::P => "P",
        Phoneme::B => "B",
        Phoneme::T => "T",
        Phoneme::D => "D",
        Phoneme::K => "K",
        Phoneme::G => "G",
    }
}

/// Parses a `.gtrack` phoneme mnemonic back into a [`Phoneme`].
#[must_use]
pub fn phoneme_from_code(code: &str) -> Option<Phoneme> {
    match code.trim().to_ascii_uppercase().as_str() {
        "SIL" => Some(Phoneme::Silence),
        "BR" => Some(Phoneme::Breath),
        "AA" | "AH0" => Some(Phoneme::Ah),
        "AE" => Some(Phoneme::Ae),
        "IY" | "EE" => Some(Phoneme::Ee),
        "IH" => Some(Phoneme::Ih),
        "EH" => Some(Phoneme::Eh),
        "AH" | "UH1" => Some(Phoneme::Uh),
        "UW" | "OO" => Some(Phoneme::Oo),
        "UH" | "UU" => Some(Phoneme::Uu),
        "OW" | "OH" => Some(Phoneme::Oh),
        "AO" | "AW" => Some(Phoneme::Aw),
        "ER" => Some(Phoneme::Er),
        "AX" | "SCHWA" => Some(Phoneme::Schwa),
        "M" => Some(Phoneme::M),
        "N" => Some(Phoneme::N),
        "NG" => Some(Phoneme::Ng),
        "L" => Some(Phoneme::L),
        "R" => Some(Phoneme::R),
        "W" => Some(Phoneme::W),
        "Y" => Some(Phoneme::Y),
        "F" => Some(Phoneme::F),
        "V" => Some(Phoneme::V),
        "TH" => Some(Phoneme::Th),
        "DH" => Some(Phoneme::Dh),
        "S" => Some(Phoneme::S),
        "Z" => Some(Phoneme::Z),
        "SH" => Some(Phoneme::Sh),
        "ZH" => Some(Phoneme::Zh),
        "HH" | "H" => Some(Phoneme::H),
        "P" => Some(Phoneme::P),
        "B" => Some(Phoneme::B),
        "T" => Some(Phoneme::T),
        "D" => Some(Phoneme::D),
        "K" => Some(Phoneme::K),
        "G" => Some(Phoneme::G),
        _ => None,
    }
}

/// Single high-resolution control frame at a discrete `0.5 ms` timestamp inside [`GlottisTrack`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackFrame {
    /// Timestamp in seconds from the start of the utterance.
    pub time_s: f32,
    /// Instantaneous target fundamental frequency `F0` in Hz.
    pub f0_hz: f32,
    /// Complete 8-formant cascade + parallel vocal-tract frame.
    pub formant: FormantFrame,
    /// Optional explicit Klatt open quotient `OQ` in `0.25..=0.88` (`0.0` = derive from `Rd`).
    pub oq: f32,
    /// Optional explicit Klatt speed quotient `SQ` in `1.0..=5.0` (`0.0` = derive from `Rd`).
    pub sq: f32,
    /// Independent Klatt & Klatt (1990) glottal spectral tilt in dB at `3 kHz` (`0.0..=28.0`).
    pub tilt_db: f32,
    /// Irregular glottal-fry / creaky-onset double-pulsing intensity (`0.0..=1.0`).
    pub glottalization: f32,
    /// Additive dynamic larynx height offset (`-1.0..=1.0`).
    pub larynx_offset: f32,
    /// Additive epilarynx twang offset (`-0.5..=1.0`).
    pub twang_offset: f32,
    /// Additive vocal-fold gravel / false-fold boost (`0.0..=1.0`).
    pub gravel_boost: f32,
    /// Target subglottal lung pressure in Pascals (`0.0..=2400.0`).
    pub lung_pressure_pa: f32,
    /// Phrase-end factor in `[0.0, 1.0]` for natural final tapering.
    pub phrase_end_factor: f32,
    /// True if this frame sits on a sharp stop closure/burst boundary (disables formant blurring).
    pub sharp_boundary: bool,
}

impl Default for TrackFrame {
    fn default() -> Self {
        Self {
            time_s: 0.0,
            f0_hz: 120.0,
            formant: FormantFrame::neutral_schwa(),
            oq: 0.0,
            sq: 0.0,
            tilt_db: 0.0,
            glottalization: 0.0,
            larynx_offset: 0.0,
            twang_offset: 0.0,
            gravel_boost: 0.0,
            lung_pressure_pa: 800.0,
            phrase_end_factor: 0.0,
            sharp_boundary: false,
        }
    }
}

/// Legacy compatibility type alias for [`XovoxTrack`].
pub type GlottisTrack = XovoxTrack;
/// Legacy compatibility type alias for [`XovoxTrack`].
pub type PhonateTrack = XovoxTrack;

/// High-resolution (`0.5 ms` hop) editable acoustic parameter trajectory compiled from an
/// utterance or loaded from a `.xtrack` (or legacy `.ptrack`/`.gtrack`) file.
#[derive(Debug, Clone)]
pub struct XovoxTrack {
    /// Time step between consecutive frames in seconds (default `0.0005` s = 0.5 ms).
    pub hop_s: f32,
    /// Total duration in seconds.
    pub duration_s: f32,
    /// Ordered sequence of high-resolution control frames.
    pub frames: Vec<TrackFrame>,
}

/// Lip-protrusion target strength for Tier 4 anticipatory rounding (`1.0` for close/mid back
/// rounded vowels and `/w/`, `0.70` for open-mid `/ɔ/`, `/r/`, and `/ʃ/`).
const fn is_lip_rounded_target(phoneme: Phoneme) -> f32 {
    match phoneme {
        Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::W => 1.0,
        Phoneme::Aw | Phoneme::R | Phoneme::Sh => 0.70,
        _ => 0.0,
    }
}

/// Returns `true` for fast alveolar/coronal tongue-tip gestures (Tier 3 Task Dynamics).
const fn is_tongue_tip_gesture(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::T
            | Phoneme::D
            | Phoneme::N
            | Phoneme::L
            | Phoneme::R
            | Phoneme::S
            | Phoneme::Z
            | Phoneme::Th
            | Phoneme::Dh
    )
}

/// Returns `true` for voiceless stops, fricatives, and `/h/` triggering Löfqvist & `McGowan`
/// (1992) pre-voiceless glottal abduction.
const fn is_voiceless_abduction_target(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::P
            | Phoneme::T
            | Phoneme::K
            | Phoneme::F
            | Phoneme::Th
            | Phoneme::S
            | Phoneme::Sh
            | Phoneme::H
    )
}

/// Returns `true` for vowels and voiced sonorants (nasals, liquids, glides) that carry continuous
/// velopharyngeal and laryngeal coarticulation.
const fn is_sonorant_or_vowel(phoneme: Phoneme) -> bool {
    phoneme.is_vowel()
        || matches!(
            phoneme,
            Phoneme::M
                | Phoneme::N
                | Phoneme::Ng
                | Phoneme::L
                | Phoneme::R
                | Phoneme::W
                | Phoneme::Y
        )
}

/// Fant (1995) baseline open quotient (`OQ`) derived from speaker `glottal_rd`.
#[inline]
fn fant_baseline_oq(glottal_rd: f32) -> f32 {
    let rd = sanitize(glottal_rd, 0.3, 2.7, 0.75);
    (0.36 + 0.20 * rd).clamp(0.40, 0.76)
}

const fn is_coronal(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::T
            | Phoneme::D
            | Phoneme::N
            | Phoneme::S
            | Phoneme::Z
            | Phoneme::L
            | Phoneme::Y
            | Phoneme::Sh
            | Phoneme::Zh
    )
}

const fn is_voiced_obstruent(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::B | Phoneme::D | Phoneme::G | Phoneme::V | Phoneme::Dh | Phoneme::Z | Phoneme::Zh
    )
}

const fn is_nasal(phoneme: Phoneme) -> bool {
    matches!(phoneme, Phoneme::M | Phoneme::N | Phoneme::Ng)
}

/// Returns `true` for bilabial, labiodental, and glottal consonants whose articulation leaves
/// the tongue body anatomically free for Öhman (1966) vowel-to-vowel coarticulation.
const fn is_tongue_free_consonant(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::P | Phoneme::B | Phoneme::M | Phoneme::F | Phoneme::V | Phoneme::H
    )
}

/// Precomputed Öhman (1966) vowel-to-vowel tongue-body substrate spanning one or more
/// intervening tongue-free consonants (`P, B, M, F, V, H`).
#[derive(Debug, Clone, Copy)]
struct V2vSpan {
    prev_f2: f32,
    prev_f3: f32,
    next_f2: f32,
    next_f3: f32,
    span_start_s: f32,
    span_end_s: f32,
}

fn precompute_v2v_spans(scheduled: &[ScheduledPhoneme]) -> Vec<Option<V2vSpan>> {
    let n = scheduled.len();
    let mut spans = vec![None; n];
    let mut idx = 0usize;
    while idx < n {
        let ev = &scheduled[idx];
        if ev.director.vocal_kind == VocalEventKind::Speech && is_tongue_free_consonant(ev.phoneme)
        {
            let run_start = idx;
            while idx < n
                && scheduled[idx].director.vocal_kind == VocalEventKind::Speech
                && is_tongue_free_consonant(scheduled[idx].phoneme)
            {
                idx += 1;
            }
            let run_end = idx;
            if run_start > 0
                && run_end < n
                && scheduled[run_start - 1].director.vocal_kind == VocalEventKind::Speech
                && scheduled[run_start - 1].phoneme.is_vowel()
                && scheduled[run_end].director.vocal_kind == VocalEventKind::Speech
                && scheduled[run_end].phoneme.is_vowel()
            {
                let prev_v =
                    FormantFrame::canonical_for_phoneme(scheduled[run_start - 1].phoneme, false);
                let next_v = FormantFrame::canonical_for_phoneme(scheduled[run_end].phoneme, false);
                let span = V2vSpan {
                    prev_f2: prev_v.f[1],
                    prev_f3: prev_v.f[2],
                    next_f2: next_v.f[1],
                    next_f3: next_v.f[2],
                    span_start_s: scheduled[run_start].start_s,
                    span_end_s: scheduled[run_end - 1].end_s,
                };
                for slot in &mut spans[run_start..run_end] {
                    *slot = Some(span);
                }
            }
        } else {
            idx += 1;
        }
    }
    spans
}

/// Runs Tier 4 (Lips / Rounding) zero-phase 3rd-order QTA task dynamics (`λ ≈ 26 Hz`) over the
/// continuous lip-protrusion gesture trajectory and applies anticipatory `F2`/`F3` and parallel
/// resonance lowering onto every non-rounded speech frame overlapped by the lip gesture.
fn apply_lips_task_dynamics(
    frames: &mut [TrackFrame],
    lip_targets: &[f32],
    hop_s: f32,
    articulator_stiffness_hz: f32,
) {
    let n = frames.len();
    if n == 0 || lip_targets.len() != n {
        return;
    }
    let stiff_scale = (articulator_stiffness_hz / 32.0).clamp(0.45, 1.8);
    let lam_lips = (26.0 * stiff_scale).clamp(18.0, 42.0);
    let dt_qta = hop_s * TAU;

    let mut fwd = vec![0.0_f32; n];
    let mut bwd = vec![0.0_f32; n];
    let mut idx = 0usize;
    while idx < n {
        if matches!(
            frames[idx].formant.phoneme,
            Phoneme::Silence | Phoneme::Breath
        ) {
            idx += 1;
            continue;
        }
        let run_start = idx;
        while idx < n
            && !matches!(
                frames[idx].formant.phoneme,
                Phoneme::Silence | Phoneme::Breath
            )
        {
            idx += 1;
        }
        let run_end = idx;
        let len = run_end - run_start;
        if len == 0 {
            continue;
        }
        let mut filter = QtaDimensionFilter::new(lip_targets[run_start], lam_lips);
        fwd[run_start] = lip_targets[run_start];
        for j in 1..len {
            fwd[run_start + j] = filter.step(lip_targets[run_start + j], 0.0, lam_lips, dt_qta);
        }
        filter.reset(lip_targets[run_end - 1]);
        bwd[run_end - 1] = lip_targets[run_end - 1];
        for j in (0..(len - 1)).rev() {
            bwd[run_start + j] = filter.step(lip_targets[run_start + j], 0.0, lam_lips, dt_qta);
        }
        for (frame, (&f_val, &b_val)) in frames[run_start..run_end]
            .iter_mut()
            .zip(fwd[run_start..run_end].iter().zip(&bwd[run_start..run_end]))
        {
            let ph = frame.formant.phoneme;
            if is_lip_rounded_target(ph) > 0.0 {
                continue;
            }
            let round_amt = f32::midpoint(f_val, b_val).clamp(0.0, 1.0);
            if round_amt <= 0.005 {
                continue;
            }
            let form = &mut frame.formant;
            if ph.is_vowel() {
                form.f[1] = (form.f[1] * (1.0 - 0.055 * round_amt)).clamp(580.0, 2700.0);
                form.f[2] = (form.f[2] * (1.0 - 0.045 * round_amt)).clamp(1320.0, 3450.0);
            } else {
                form.f[1] = (form.f[1] * (1.0 - 0.095 * round_amt)).clamp(580.0, 2700.0);
                form.f[2] = (form.f[2] * (1.0 - 0.070 * round_amt)).clamp(1320.0, 3450.0);
                for pf in &mut form.parallel_f {
                    *pf *= 1.0 - 0.070 * round_amt;
                }
            }
        }
    }
}

/// Runs Tier 5 (Velum / Nasality) causal inertial 3rd-order QTA task dynamics (`λ ≈ 22 Hz`,
/// soft palate inertia) over the pre-commanded velopharyngeal trajectory (`90 ms` anticipation
/// before `/m, n, ŋ/` and `~35 ms` carryover into following vowels), snapping cleanly closed on
/// oral obstruents and pauses.
fn apply_velum_task_dynamics(
    frames: &mut [TrackFrame],
    velum_targets: &[f32],
    hop_s: f32,
    articulator_stiffness_hz: f32,
) {
    let n = frames.len();
    if n == 0 || velum_targets.len() != n {
        return;
    }
    let stiff_scale = (articulator_stiffness_hz / 32.0).clamp(0.45, 1.8);
    let lam_velum = (22.0 * stiff_scale).clamp(14.0, 32.0);
    let dt_qta = hop_s * TAU;
    let mut filter = QtaDimensionFilter::new(0.0, lam_velum);

    for (frame, &target_v) in frames.iter_mut().zip(velum_targets) {
        let ph = frame.formant.phoneme;
        if !is_sonorant_or_vowel(ph) {
            filter.reset(0.0);
            continue;
        }
        let smoothed = if is_nasal(ph) {
            filter.step(target_v, 0.0, lam_velum * 1.6, dt_qta)
        } else {
            filter.step(target_v, 0.0, lam_velum, dt_qta)
        }
        .clamp(0.0, 1.0);

        if ph.is_vowel() {
            let form = &mut frame.formant;
            if smoothed > 0.002 {
                form.fnp = 285.0;
                form.bnp = 95.0;
                form.velum_open = (smoothed * 0.85).clamp(0.0, 0.78);
                form.fnz = lerp(form.fnp, 660.0, smoothed);
                form.bnz = lerp(form.bnp, 165.0, smoothed);
            } else {
                form.velum_open = 0.0;
                form.fnz = form.fnp;
                form.bnz = form.bnp;
            }
        }
    }
}

/// Runs Tier 6 (Larynx / Glottal Abduction) zero-phase 3rd-order QTA smoothing (`λ ≈ 52 Hz`) on
/// spectral tilt across contiguous voiced runs (`av >= 0.05 && !sharp_boundary`), preserving crisp
/// stop/fricative boundaries and onset/offset abduction arcs.
fn smooth_larynx_task_dynamics(
    frames: &mut [TrackFrame],
    hop_s: f32,
    articulator_stiffness_hz: f32,
) {
    let n = frames.len();
    if n < 3 {
        return;
    }
    let stiff_scale = (articulator_stiffness_hz / 32.0).clamp(0.45, 1.8);
    let lam_larynx = (52.0 * stiff_scale).clamp(36.0, 78.0);
    let dt_qta = hop_s * TAU;

    let mut fwd = Vec::new();
    let mut bwd = Vec::new();
    let mut idx = 0usize;
    while idx < n {
        if frames[idx].sharp_boundary
            || frames[idx].formant.av < 0.05
            || frames[idx].formant.phoneme.is_voiceless()
        {
            idx += 1;
            continue;
        }
        let run_start = idx;
        while idx < n
            && !frames[idx].sharp_boundary
            && frames[idx].formant.av >= 0.05
            && !frames[idx].formant.phoneme.is_voiceless()
        {
            idx += 1;
        }
        let run_end = idx;
        let len = run_end - run_start;
        if len < 3 {
            continue;
        }
        fwd.resize(len, 0.0);
        bwd.resize(len, 0.0);

        let first = frames[run_start].tilt_db;
        let mut filter = QtaDimensionFilter::new(first, lam_larynx);
        fwd[0] = first;
        for j in 1..len {
            fwd[j] = filter.step(frames[run_start + j].tilt_db, 0.0, lam_larynx, dt_qta);
        }

        let last = frames[run_end - 1].tilt_db;
        filter.reset(last);
        bwd[len - 1] = last;
        for j in (0..(len - 1)).rev() {
            bwd[j] = filter.step(frames[run_start + j].tilt_db, 0.0, lam_larynx, dt_qta);
        }

        for (frame, (&f_val, &b_val)) in frames[run_start..run_end]
            .iter_mut()
            .zip(fwd.iter().zip(&bwd))
        {
            frame.tilt_db = f32::midpoint(f_val, b_val).clamp(0.0, 28.0);
        }
    }
}

/// Runs Saltzman & Munhall (1989) Tiers 1–3 zero-phase (`0.5 * fwd + 0.5 * bwd`) 3rd-order QTA
/// task-dynamics filtering over continuous voiced formant & bandwidth trajectories (`F1..F4`,
/// `B1..B4`):
/// - **Tier 1 (Jaw / `F1`)**: heavy inertial mass (`λ ∈ [12, 28] Hz`, nominal `15.5 Hz`) for
///   continuous living-muscle mouth glides instead of flat box-stepped vowels.
/// - **Tier 2 (Tongue Body / `F2, F3, F4`)**: fluid viscoelastic mass (`λ ∈ [16, 42] Hz`,
///   nominal `22.0 / 26.0 / 25.0 Hz`).
/// - **Tier 3 (Tongue Tip / Alveolar taps, bursts & coronals)**: fast crisp (`λ ∈ [42, 82] Hz`,
///   nominal `54.0 Hz`) dynamically engaged on coronal tongue-tip gestures for `F2, F3`.
///
/// Snaps cleanly at every `sharp_boundary` (stop closures, bursts, fricatives, glottalized codas,
/// silences) so release transients stay razor sharp.
fn smooth_formants_qta_zero_phase(
    frames: &mut [TrackFrame],
    hop_s: f32,
    articulator_stiffness_hz: f32,
) {
    let n = frames.len();
    if n < 3 {
        return;
    }
    let stiff_scale = (articulator_stiffness_hz / 32.0).clamp(0.45, 1.8);
    let base_lambdas = [
        (15.5 * stiff_scale).clamp(12.0, 28.0), // Tier 1: Jaw / F1
        (22.0 * stiff_scale).clamp(16.0, 42.0), // Tier 2: Tongue Body / F2
        (26.0 * stiff_scale).clamp(16.0, 42.0), // Tier 2b: Tongue Body / F3
        (25.0 * stiff_scale).clamp(16.0, 42.0), // Upper tract / F4
    ];
    let tip_lambda = (54.0 * stiff_scale).clamp(42.0, 82.0); // Tier 3: Tongue Tip
    let dt_qta = hop_s * TAU;

    let mut fwd_f = Vec::new();
    let mut bwd_f = Vec::new();
    let mut fwd_b = Vec::new();
    let mut bwd_b = Vec::new();

    let mut idx = 0usize;
    while idx < n {
        if frames[idx].sharp_boundary {
            idx += 1;
            continue;
        }
        let run_start = idx;
        while idx < n && !frames[idx].sharp_boundary {
            idx += 1;
        }
        let run_end = idx;
        let len = run_end - run_start;
        if len < 3 {
            continue;
        }

        fwd_f.resize(len, 0.0);
        bwd_f.resize(len, 0.0);
        fwd_b.resize(len, 0.0);
        bwd_b.resize(len, 0.0);

        for (k, &base_lam) in base_lambdas.iter().enumerate() {
            let first_f = frames[run_start].formant.f[k];
            let first_b = frames[run_start].formant.b[k];
            let mut filter_f = QtaDimensionFilter::new(first_f, base_lam);
            let mut filter_b = QtaDimensionFilter::new(first_b, base_lam);
            fwd_f[0] = first_f;
            fwd_b[0] = first_b;
            for j in 1..len {
                let fr = &frames[run_start + j].formant;
                let lam = if (k == 1 || k == 2) && is_tongue_tip_gesture(fr.phoneme) {
                    tip_lambda
                } else {
                    base_lam
                };
                fwd_f[j] = filter_f.step(fr.f[k], 0.0, lam, dt_qta);
                fwd_b[j] = filter_b.step(fr.b[k], 0.0, lam, dt_qta);
            }

            let last_f = frames[run_end - 1].formant.f[k];
            let last_b = frames[run_end - 1].formant.b[k];
            filter_f.reset(last_f);
            filter_b.reset(last_b);
            bwd_f[len - 1] = last_f;
            bwd_b[len - 1] = last_b;
            for j in (0..(len - 1)).rev() {
                let fr = &frames[run_start + j].formant;
                let lam = if (k == 1 || k == 2) && is_tongue_tip_gesture(fr.phoneme) {
                    tip_lambda
                } else {
                    base_lam
                };
                bwd_f[j] = filter_f.step(fr.f[k], 0.0, lam, dt_qta);
                bwd_b[j] = filter_b.step(fr.b[k], 0.0, lam, dt_qta);
            }

            for j in 0..len {
                frames[run_start + j].formant.f[k] = f32::midpoint(fwd_f[j], bwd_f[j]);
                frames[run_start + j].formant.b[k] = f32::midpoint(fwd_b[j], bwd_b[j]);
            }
        }
    }
}

/// Applies speaker-calibrated Stevens (1998) laryngeal `F1`-cutback and tracheal `B1` damping
/// after inertial jaw Task-Dynamics smoothing (strictly zero-cost identity when `vot_scale ≈ 1.0`).
fn apply_speaker_vot_f1_cutback(
    frames: &mut [TrackFrame],
    scheduled: &[ScheduledPhoneme],
    hop_s: f32,
    vot_scale: f32,
) {
    let delta_vot = (vot_scale - 1.0).clamp(-0.35, 0.55);
    if delta_vot.abs() <= 1e-3 || frames.is_empty() {
        return;
    }
    for (idx, seg) in scheduled.iter().enumerate() {
        if idx == 0
            || !seg.phoneme.is_vowel()
            || !scheduled[idx - 1].phoneme.is_plosive()
            || !scheduled[idx - 1].phoneme.is_voiceless()
            || !matches!(
                scheduled[idx - 1].phase,
                ArticulationPhase::Burst | ArticulationPhase::Aspiration
            )
        {
            continue;
        }
        let win_s = (0.022 * vot_scale.clamp(0.70, 1.45)).min((seg.end_s - seg.start_s) * 0.55);
        if win_s <= 1e-4 {
            continue;
        }
        let start_fi = ((seg.start_s / hop_s).ceil() as usize).min(frames.len());
        let end_fi = (((seg.start_s + win_s) / hop_s).ceil() as usize).min(frames.len());
        for frame in &mut frames[start_fi..end_fi] {
            let u = ((frame.time_s - seg.start_s) / win_s).clamp(0.0, 1.0);
            let env = 0.5 + 0.5 * (PI * u).cos();
            let f1_max = (frame.formant.f[1] - 80.0).max(210.0);
            frame.formant.f[0] =
                (frame.formant.f[0] - 140.0 * delta_vot * env).clamp(210.0, f1_max);
            frame.formant.b[0] = (frame.formant.b[0] + 45.0 * delta_vot * env).clamp(40.0, 600.0);
        }
    }
}

/// Neutral schwa reference `[F1, F2, F3]` (Hz) used as the centralization anchor in
/// Lindblom's (1963/1990) H&H (Hyper- and Hypo-Articulation) model.
const LINDBLOM_NEUTRAL_F_HZ: [f32; 3] = [500.0, 1500.0, 2500.0];

/// Applies Lindblom (1963 Eq. 1 / 1990) H&H duration- and stress-dependent vowel formant
/// dynamics right before zero-phase QTA smoothing:
/// - **Hypo-articulation (reduction)**: short unstressed vowels (`stress < 0.65`, primarily
///   `stress < 0.45` and `dur_s < 0.085 s`) gently centralize toward neutral schwa
///   `[500, 1500, 2500]` via `k_base * exp(-dur_s / 0.055)` (up to `18%`), scaled by
///   `prosodic_dynamics`. In connected multi-word speech, unforced function words and deeply
///   unstressed low-prominence syllables (`conv_reduction > 0.0`) pull `F1, F2` `28–42%` toward
///   neutral schwa without over-collapsing isolated probes.
/// - **Zero stressed undershoot**: stressed vowels (`stress >= 0.65`) never centralize.
/// - **Hyper-articulation (expansion)**: nuclear-focused or strongly stressed vowels
///   (`is_nuclear_accent || stress >= 0.85`) in connected speech expand `F1` and `F2`
///   by `+3.5%` away from neutral `[500, 1500]` for crisp intelligibility.
fn apply_lindblom_hh(
    formant: &mut FormantFrame,
    active: &ScheduledPhoneme,
    dur_s: f32,
    prosodic_dynamics: f32,
    connected_speech: bool,
    conv_reduction: f32,
) {
    let stress = active.stress.clamp(0.0, 1.0);
    let dyn_w = sanitize(prosodic_dynamics, 0.5, 1.5, 1.0);
    let prominence = sanitize(active.director.prominence, 0.0, 1.5, 0.75);
    let is_parenthetical = active.director.discourse_melody == DiscourseMelody::Parenthetical;
    let is_contrast = active.director.discourse_melody == DiscourseMelody::ContrastTarget;

    // Lindblom (1990) Hyper-Articulation on nuclear-focused, strongly stressed, or high-prominence
    // contrastive vowels in connected speech (isolated single-vowel calibration probes stay at
    // canonical targets).
    if connected_speech
        && !is_parenthetical
        && conv_reduction <= 1e-4
        && (active.is_nuclear_accent || stress >= 0.85 || is_contrast || prominence > 0.95)
    {
        let focus_extra = 0.012 * active.director.focus_boost.clamp(0.0, 1.0);
        let prom_extra = (prominence - 0.75).max(0.0) * 0.032;
        let contrast_extra = if is_contrast { 0.014 } else { 0.0 };
        let base_expand = if active.is_nuclear_accent || stress >= 0.85 {
            0.035
        } else {
            0.015
        };
        let expand =
            ((base_expand + focus_extra + prom_extra + contrast_extra) * dyn_w).clamp(0.0, 0.085);
        formant.f[0] =
            (formant.f[0] + expand * (formant.f[0] - LINDBLOM_NEUTRAL_F_HZ[0])).clamp(210.0, 920.0);
        formant.f[1] = (formant.f[1] + expand * (formant.f[1] - LINDBLOM_NEUTRAL_F_HZ[1]))
            .clamp(620.0, 2650.0);
        return;
    }

    // Stressed neutral/content vowels (`stress >= 0.65`) never undergo centralization undershoot
    // unless explicitly subordinated as a parenthetical aside, reduced function word, or
    // low-prominence given syllable.
    if !is_parenthetical && prominence >= 0.45 && stress >= 0.65 && conv_reduction <= 1e-4 {
        return;
    }

    // Lindblom (1963 Eq. 1) exponential duration-dependent centralization:
    // `centralize = k_base * exp(-dur_s / 0.055)` modulated by syllable stress & dynamics.
    let mut centralize = if stress < 0.65 {
        let unstressed_w = ((0.65 - stress) / 0.25).clamp(0.0, 1.0);
        let dur_gate = if dur_s <= 0.085 {
            1.0
        } else if dur_s < 0.115 {
            (0.115 - dur_s) / 0.030
        } else {
            0.0
        };
        let k_base = 0.34_f32;
        (k_base * (-dur_s / 0.055).exp() * unstressed_w * dur_gate * dyn_w).clamp(0.0, 0.18)
    } else {
        0.0
    };

    // Unstressed function words ("the", "to", "of", "in") maintain gentle reduction without
    // compounding past the 18% baseline Lindblom cap unless conversational reduction applies.
    let is_reduced_fn = active.director.is_function_word && stress < 0.35;
    if is_reduced_fn {
        centralize = centralize.max((0.14 * dyn_w).clamp(0.07, 0.18));
    }
    // Parenthetical asides and low-prominence given/function syllables gently centralize.
    if connected_speech && (is_parenthetical || prominence < 0.45) {
        let low_prom_w = ((0.45 - prominence) / 0.35).clamp(0.0, 1.0);
        let aside_c = if is_parenthetical {
            0.11 + 0.05 * low_prom_w
        } else {
            0.08 * low_prom_w
        };
        centralize = centralize.max((aside_c * dyn_w).clamp(0.0, 0.18));
    }
    // Deep conversational Lindblom (1990) H&H hypo-articulation on unforced function words and
    // deeply unstressed low-prominence syllables: pull `F1, F2` 28-42% toward neutral schwa.
    if conv_reduction > 1e-4 {
        let conv_c = (0.42 * conv_reduction.powf(0.85) * dyn_w).clamp(0.0, 0.42);
        centralize = centralize.max(conv_c);
    }

    if centralize > 1e-4 {
        formant.f[0] = lerp(formant.f[0], LINDBLOM_NEUTRAL_F_HZ[0], centralize).clamp(210.0, 920.0);
        formant.f[1] =
            lerp(formant.f[1], LINDBLOM_NEUTRAL_F_HZ[1], centralize).clamp(620.0, 2650.0);
        formant.f[2] =
            lerp(formant.f[2], LINDBLOM_NEUTRAL_F_HZ[2], centralize * 0.5).clamp(1380.0, 3400.0);
    }
    if is_reduced_fn {
        formant.b[0] += 8.0;
        formant.b[1] += 10.0;
        if conv_reduction <= 1e-4 {
            formant.av *= 0.94;
        }
    }
}

/// Co-modulates dynamic vowel-space expansion (`F1` slight jaw opening and `F2` subtle fronting
/// on front vowels) on high-prominence or high-arousal vowel frames in connected speech,
/// leaving neutral single-vowel probes and non-elevated vowels untouched.
fn apply_arousal_vowel_expansion(
    formant: &mut FormantFrame,
    active: &ScheduledPhoneme,
    u: f32,
    arousal_drive: f32,
    connected_speech: bool,
    conv_reduction: f32,
) {
    if !connected_speech
        || conv_reduction > 1e-4
        || active.director.discourse_melody == DiscourseMelody::Parenthetical
    {
        return;
    }
    let prominence = sanitize(active.director.prominence, 0.0, 1.5, 0.75);
    let hi_prom_drive = ((prominence - 0.92) / 0.50).clamp(0.0, 1.0);
    let aro = arousal_drive.clamp(0.0, 1.0);
    if aro <= 1e-4 && hi_prom_drive <= 1e-4 {
        return;
    }
    let nuc_w = 0.40 + 0.60 * (PI * u.clamp(0.0, 1.0)).sin();
    let f1_open_hz = (26.0 * aro + 14.0 * hi_prom_drive) * nuc_w;
    formant.f[0] = (formant.f[0] + f1_open_hz).clamp(210.0, 920.0);
    if matches!(
        active.phoneme,
        Phoneme::Ee | Phoneme::Ih | Phoneme::Eh | Phoneme::Ae
    ) {
        let f2_front_hz = (48.0 * aro + 26.0 * hi_prom_drive) * nuc_w;
        formant.f[1] = (formant.f[1] + f2_front_hz).clamp(620.0, 2650.0);
    }
}

/// Computes Lindblom (1990) H&H conversational hypo-articulation depth (`0.0..=1.0`) for unforced
/// function words and deeply unstressed low-prominence syllables in connected multi-word speech
/// (`scheduled.len() > 2`). Returns `0.0` on isolated probes, singing, non-speech vocalizations,
/// nuclear accents, narrow focus, and contrastive targets.
#[must_use]
fn conversational_reduction_amount(active: &ScheduledPhoneme, connected_multi_word: bool) -> f32 {
    if !connected_multi_word
        || active.director.vocal_kind != VocalEventKind::Speech
        || active.director.sing_f0_hz.is_some()
        || matches!(active.phoneme, Phoneme::Silence | Phoneme::Breath)
        || active.is_nuclear_accent
        || active.director.focus_boost > 0.1
        || active.director.discourse_melody == DiscourseMelody::ContrastTarget
    {
        return 0.0;
    }
    let prominence = sanitize(active.director.prominence, 0.0, 1.5, 0.75);
    let stress = active.stress.clamp(0.0, 1.0);
    let base = ((0.55 - prominence) / 0.35).clamp(0.0, 1.0);
    if active.director.is_function_word {
        base
    } else if stress < 0.36 && prominence < 0.45 {
        0.65 * base
    } else {
        0.0
    }
}

/// Skewed `C¹`-smooth ballistic intra-syllable aerodynamic envelope
/// `(pressure_scale, av_scale, tail_tilt_db, tail_oq_delta)` across normalized vowel progression
/// `u ∈ [0, 1]`.
///
/// Spoken human vowels bloom rapidly over `u ∈ [0.0, 0.30]` (`0.76 -> 1.18` pressure arc and up
/// to `+12%` vocal amplitude bloom on stressed / prominent vowels, `0.70 -> 0.96` on unstressed),
/// peak early around `u ≈ 0.30`, then taper continuously across `u ∈ [0.30, 1.0]` down to
/// `0.64–0.70` while softly warming spectral tilt and opening `OQ` over the decaying tail past
/// the modal core.
#[must_use]
fn ballistic_vowel_arc(
    u: f32,
    stress: f32,
    prominence: f32,
    prosodic_dynamics: f32,
    tempo_elasticity: f32,
    abduct_ant: f32,
) -> (f32, f32, f32, f32) {
    const U_PEAK: f32 = 0.30;

    let u_c = u.clamp(0.0, 1.0);
    let stress_w = ((stress.clamp(0.0, 1.0) - 0.30) / 0.55).clamp(0.0, 1.0);
    let prom_w = ((sanitize(prominence, 0.0, 1.5, 0.75) - 0.45) / 0.55).clamp(0.0, 1.0);
    let weight = (0.65 * stress_w + 0.35 * prom_w).clamp(0.0, 1.0);

    let start_val = lerp(0.70, 0.76, weight);
    let peak_val = lerp(0.96, 1.18, weight);
    let end_val = lerp(0.64, 0.70, weight);

    let arc = if u_c <= U_PEAK {
        lerp(start_val, peak_val, smooth_cos(u_c / U_PEAK))
    } else {
        lerp(
            peak_val,
            end_val,
            smooth_cos((u_c - U_PEAK) / (1.0 - U_PEAK)),
        )
    };

    let dyn_w = sanitize(prosodic_dynamics, 0.5, 1.5, 1.0);
    let elast = sanitize(tempo_elasticity, 0.0, 1.0, 0.55);
    let depth = ((0.78 + 0.40 * elast) * dyn_w).clamp(0.55, 1.30);

    let pressure_scale = (1.0 + (arc - 1.0) * depth).clamp(0.62, 1.24);
    let av_scale = (1.0 + 0.68 * (arc - 1.0) * depth).clamp(0.76, 1.12);

    let tail_u = ((u_c - 0.34) / 0.66).clamp(0.0, 1.0);
    let tail_tilt_db = 1.2 * smooth_cos(tail_u) * depth.min(1.15);

    // Open `OQ` softly over the decaying vowel tail past the crisp modal core (`u > 0.56`),
    // scaled by the speaker's glottal abduction anticipation habit.
    let tail_oq_u = ((u_c - 0.56) / 0.44).clamp(0.0, 1.0);
    let tail_oq_delta = if abduct_ant > 0.01 && tail_oq_u > 0.0 {
        let abd_scale = (abduct_ant / 0.55).clamp(0.0, 1.35);
        0.025 * smooth_cos(tail_oq_u) * abd_scale
    } else {
        0.0
    };

    (pressure_scale, av_scale, tail_tilt_db, tail_oq_delta)
}

/// Computes a smooth phrase-arc and syllable-to-syllable dynamic voicing intensity multiplier for
/// connected multi-word speech (`scheduled.len() > 2`):
/// - Confident energetic phrase-onset lift (`+4%` smoothly decaying over the first `25%` of the
///   breath group, skipped on parenthetical asides).
/// - Distinct focal/nuclear stressed vowel surge (`+6%..+10%` on `stress > 0.72`, nuclear
///   accents, or high prominence) peaking smoothly across the syllable nucleus.
/// - Clean tuck (`-10%..-14%`) on truly unstressed reduced vowels (`stress < 0.25`, ramping
///   smoothly below `0.30`, tempered slightly when conversational reduction is already active).
/// - Smooth raised-cosine syllable-nucleus intensity breathing across contiguous voiced
///   vowel/sonorant stretches so adjacent syllables sculpt dynamic RMS contrast instead of flat
///   plateaus.
#[must_use]
fn syllable_dynamic_contrast_av_scale(
    active: &ScheduledPhoneme,
    u: f32,
    clause_progress: f32,
    prosodic_dynamics: f32,
    conv_reduction: f32,
    arousal_drive: f32,
    adjacent_voiced: (bool, bool),
) -> f32 {
    let u_c = u.clamp(0.0, 1.0);
    let dyn_w = sanitize(prosodic_dynamics, 0.5, 1.5, 1.0).clamp(0.75, 1.15);
    let stress = active.stress.clamp(0.0, 1.0);
    let prominence = sanitize(active.director.prominence, 0.0, 1.5, 0.75);
    let aro = arousal_drive.clamp(0.0, 1.0);
    let is_parenthetical = active.director.discourse_melody == DiscourseMelody::Parenthetical;
    let (prev_voiced, next_voiced) = adjacent_voiced;

    let onset_w = smooth_cos(((0.25 - clause_progress.clamp(0.0, 1.0)) / 0.25).clamp(0.0, 1.0));
    let onset_aro = if conv_reduction > 0.25 {
        0.0
    } else {
        0.03 * aro
    };
    let phrase_onset_scale = if is_parenthetical {
        1.0
    } else {
        1.0 + (0.04 + onset_aro) * onset_w * dyn_w
    };

    let contrast_scale = if active.phoneme.is_vowel() {
        if !is_parenthetical
            && conv_reduction <= 1e-4
            && (active.is_nuclear_accent
                || stress > 0.72
                || prominence > 0.95
                || active.director.focus_boost > 0.15
                || (aro > 0.15 && stress >= 0.55))
        {
            let s_drive = ((stress - 0.72) / 0.28).clamp(0.0, 1.0);
            let p_drive = ((prominence - 0.85) / 0.45).clamp(0.0, 1.0);
            let f_drive = active.director.focus_boost.clamp(0.0, 1.0);
            let nuc_bonus = if active.is_nuclear_accent { 0.35 } else { 0.0 };
            let drive = (0.55 * s_drive + 0.35 * p_drive + 0.25 * f_drive + 0.30 * aro + nuc_bonus)
                .clamp(0.0, 1.0);
            let engage = smooth_cos((drive / 0.15).clamp(0.0, 1.0));
            let nuc_peak = 0.45 + 0.55 * (PI * u_c.powf(0.85)).sin();
            1.0 + (0.06 + 0.04 * drive + 0.03 * aro) * engage * nuc_peak * dyn_w
        } else if !active.is_nuclear_accent && active.director.focus_boost <= 0.10 && stress < 0.30
        {
            let unstr_w = smooth_cos(((0.30 - stress) / 0.10).clamp(0.0, 1.0));
            let base_tuck = if active.director.is_function_word || active.phoneme == Phoneme::Schwa
            {
                0.14
            } else {
                0.115
            };
            let conv_temper = 1.0 - 0.32 * conv_reduction.clamp(0.0, 1.0);
            1.0 - base_tuck * unstr_w * conv_temper * dyn_w
        } else {
            1.0
        }
    } else {
        1.0
    };

    let syllable_env = if active.phoneme.is_vowel() {
        let left_edge = if prev_voiced && u_c < 0.26 {
            lerp(0.92, 1.0, smooth_cos(u_c / 0.26))
        } else {
            1.0
        };
        let right_edge = if next_voiced && u_c > 0.74 {
            lerp(1.0, 0.92, smooth_cos((u_c - 0.74) / 0.26))
        } else {
            1.0
        };
        left_edge * right_edge
    } else if active.allophone != Allophone::Syllabic
        && !active.director.is_syllabic
        && prev_voiced
        && next_voiced
    {
        let valley = (PI * u_c).sin();
        1.0 - 0.10 * valley * valley
    } else {
        1.0
    };

    (phrase_onset_scale * contrast_scale * syllable_env).clamp(0.72, 1.18)
}

/// Shapes a phrase-final voiceless stop release (`Burst` -> `Aspiration` immediately preceding
/// `Silence`, `Breath`, or utterance end) into a smooth, pop-free studio airflow puff:
/// - `Burst`: `C¹`-smooth ramp-in (`tau = 2.8 ms >= 2.6 ms`, `base_fric <= 0.42`), gentle
///   exponential decay, capped broadband click, and seamless `ah` handoff.
/// - `Aspiration`: moderate `ah` release puff (`0.28..=0.38`) blooming smoothly from the burst
///   and tapering via raised-cosine down to exact `0.0` at the silence boundary.
fn shape_clause_final_voiceless_release(
    formant: &mut FormantFrame,
    phase: ArticulationPhase,
    timing: (f32, f32, f32),
    prominence: f32,
    asp_soft: f32,
) {
    let (since_start, until_end, u) = timing;
    let u_c = u.clamp(0.0, 1.0);
    let asp_peak =
        (0.34 * (1.0 + 0.14 * (prominence - 0.75)) * (1.06 - 0.12 * asp_soft)).clamp(0.28, 0.38);
    formant.av = 0.0;
    match phase {
        ArticulationPhase::Burst => {
            let ramp_in = (1.0 - (-since_start / CLAUSE_FINAL_STOP_FRIC_TAU_S).exp())
                * smooth_cos((since_start / 0.0032).clamp(0.0, 1.0));
            let decay = (-1.65 * u_c).exp();
            let tail_blend = if until_end < 0.0025 {
                smooth_cos(until_end / 0.0025)
            } else {
                1.0
            };
            let final_fric_env = ((ramp_in * decay / 0.45) * tail_blend).clamp(0.0, 1.0);
            let prom_s = (1.0 + 0.14 * (prominence - 0.75)).clamp(0.84, 1.05);
            formant.af = (CLAUSE_FINAL_STOP_BASE_FRIC * prom_s * final_fric_env).clamp(0.0, 0.42);
            formant.parallel_gains[5] = formant.parallel_gains[5].min(0.32);
            let ah_bloom = smooth_cos(((u_c - 0.28) / 0.72).clamp(0.0, 1.0));
            formant.ah = asp_peak * 0.72 * ah_bloom;
        }
        ArticulationPhase::Aspiration => {
            let asp_env = if u_c < 0.22 {
                lerp(0.72, 1.0, smooth_cos(u_c / 0.22))
            } else {
                smooth_cos(1.0 - (u_c - 0.22) / 0.78).powf(1.25)
            };
            formant.ah = asp_peak * asp_env;
            formant.af = 0.0;
        }
        _ => {}
    }
}

/// Applies a gentle symmetric zero-phase 1st-order biomechanical smoothing pass (`τ = 8 ms`)
/// over contiguous spoken subglottal pressure runs so syllable-nucleus swells and phrase-final
/// tapers glide seamlessly across phoneme boundaries while leaving silences and breaths intact.
fn smooth_lung_pressure(frames: &mut [TrackFrame], hop_s: f32) {
    let n = frames.len();
    if n < 3 {
        return;
    }
    let alpha = 1.0 - (-hop_s / 0.008).exp();
    let mut fwd = Vec::new();
    let mut bwd = Vec::new();

    let mut idx = 0usize;
    while idx < n {
        if matches!(
            frames[idx].formant.phoneme,
            Phoneme::Silence | Phoneme::Breath
        ) || frames[idx].lung_pressure_pa <= 0.0
        {
            idx += 1;
            continue;
        }
        let run_start = idx;
        while idx < n
            && !matches!(
                frames[idx].formant.phoneme,
                Phoneme::Silence | Phoneme::Breath
            )
            && frames[idx].lung_pressure_pa > 0.0
        {
            idx += 1;
        }
        let run_end = idx;
        let len = run_end - run_start;
        if len < 3 {
            continue;
        }

        fwd.resize(len, 0.0);
        bwd.resize(len, 0.0);

        let mut p_f = frames[run_start].lung_pressure_pa;
        fwd[0] = p_f;
        for (j, slot) in fwd.iter_mut().enumerate().skip(1) {
            p_f += (frames[run_start + j].lung_pressure_pa - p_f) * alpha;
            *slot = p_f;
        }

        let mut p_b = frames[run_end - 1].lung_pressure_pa;
        bwd[len - 1] = p_b;
        for j in (0..(len - 1)).rev() {
            p_b += (frames[run_start + j].lung_pressure_pa - p_b) * alpha;
            bwd[j] = p_b;
        }

        for (fr, (&f_val, &b_val)) in frames[run_start..run_end]
            .iter_mut()
            .zip(fwd.iter().zip(&bwd))
        {
            fr.lung_pressure_pa = f32::midpoint(f_val, b_val).clamp(0.0, 2200.0);
        }
    }
}

/// Computes Vowel-Inherent Spectral Change (VISC, Nearey & Assmann 1986) offsets `(df1, df2, df3)`
/// in Hz across normalized vowel progression `u` in `[0.0, 1.0]`, replacing static "box" vowels
/// with authentic subtle internal human vowel movement.
#[must_use]
fn visc_offsets_hz(phoneme: Phoneme, u: f32, stress: f32) -> (f32, f32, f32) {
    let s = (0.45 + 0.55 * stress.clamp(0.0, 1.0)).clamp(0.35, 1.0);
    // Centered progression in `[-1.0, +1.0]` and bell peaking at vowel core (`u = 0.5`).
    let ramp = (u.clamp(0.0, 1.0) - 0.5) * 2.0;
    let bell = (std::f32::consts::PI * u.clamp(0.0, 1.0)).sin();
    match phoneme {
        Phoneme::Ae => (22.0 * ramp * s, -55.0 * ramp * s, 0.0),
        Phoneme::Eh => (18.0 * ramp * s, -42.0 * ramp * s, 0.0),
        Phoneme::Ih => (20.0 * ramp * s, -40.0 * ramp * s, 0.0),
        Phoneme::Ee => (-14.0 * ramp * s, 50.0 * ramp * s, 30.0 * ramp * s),
        Phoneme::Oh => (-34.0 * ramp * s, -70.0 * ramp * s, -20.0 * ramp * s),
        Phoneme::Oo => (-16.0 * ramp * s, -55.0 * ramp * s, -20.0 * ramp * s),
        Phoneme::Aw => (-20.0 * ramp * s, -35.0 * ramp * s, 0.0),
        Phoneme::Ah => (14.0 * bell * s, -28.0 * ramp * s, 0.0),
        Phoneme::Er => (0.0, -20.0 * bell * s, -65.0 * bell * s),
        _ => (0.0, 0.0, 0.0),
    }
}

/// Overshoot-free Fritsch–Carlson monotone cubic interpolation of a [`FormantFrame`] between
/// `f1` and `f2` using neighbors `f0` and `f3`, keeping discrete phoneme identity and incompatible
/// parallel burst/fricative banks stepped cleanly at the nearest frame.
fn interpolate_formant_cubic(
    f0: &FormantFrame,
    f1: &FormantFrame,
    f2: &FormantFrame,
    f3: &FormantFrame,
    frac: f32,
) -> FormantFrame {
    let cubic = |v0: f32, v1: f32, v2: f32, v3: f32| monotone_cubic(v0, v1, v2, v3, frac);
    let mut formant = if frac < 0.5 { *f1 } else { *f2 };
    for k in 0..8 {
        formant.f[k] = cubic(f0.f[k], f1.f[k], f2.f[k], f3.f[k]);
        formant.b[k] = cubic(f0.b[k], f1.b[k], f2.b[k], f3.b[k]);
    }
    formant.fnz = cubic(f0.fnz, f1.fnz, f2.fnz, f3.fnz);
    formant.bnz = cubic(f0.bnz, f1.bnz, f2.bnz, f3.bnz);
    formant.fnp = cubic(f0.fnp, f1.fnp, f2.fnp, f3.fnp);
    formant.bnp = cubic(f0.bnp, f1.bnp, f2.bnp, f3.bnp);
    formant.lateral_mix = cubic(
        f0.lateral_mix,
        f1.lateral_mix,
        f2.lateral_mix,
        f3.lateral_mix,
    );
    formant.av = cubic(f0.av, f1.av, f2.av, f3.av);
    formant.ah = cubic(f0.ah, f1.ah, f2.ah, f3.ah);
    formant.af = cubic(f0.af, f1.af, f2.af, f3.af);
    formant.velum_open = cubic(f0.velum_open, f1.velum_open, f2.velum_open, f3.velum_open);
    formant.voice_mod_fric = cubic(
        f0.voice_mod_fric,
        f1.voice_mod_fric,
        f2.voice_mod_fric,
        f3.voice_mod_fric,
    );
    if f1.phoneme == f2.phoneme {
        let pb0 = if f0.phoneme == f1.phoneme { f0 } else { f1 };
        let pb3 = if f3.phoneme == f2.phoneme { f3 } else { f2 };
        for k in 0..5 {
            formant.parallel_f[k] = cubic(
                pb0.parallel_f[k],
                f1.parallel_f[k],
                f2.parallel_f[k],
                pb3.parallel_f[k],
            );
            formant.parallel_b[k] = cubic(
                pb0.parallel_b[k],
                f1.parallel_b[k],
                f2.parallel_b[k],
                pb3.parallel_b[k],
            );
        }
        for k in 0..6 {
            formant.parallel_gains[k] = cubic(
                pb0.parallel_gains[k],
                f1.parallel_gains[k],
                f2.parallel_gains[k],
                pb3.parallel_gains[k],
            );
        }
        formant.fric_zero_hz = cubic(
            pb0.fric_zero_hz,
            f1.fric_zero_hz,
            f2.fric_zero_hz,
            pb3.fric_zero_hz,
        );
    }
    formant
}

/// Maps `director.effort` (relative to neutral `0.50`) and `DiscourseMelody::ContrastTarget`
/// into physiological vocal-fold register offsets `(tilt_db, oq_delta, ah_delta, pressure_scale)`:
/// - **Neutral invariance**: exact `(0.0, 0.0, 0.0, 1.0)` when `effort ≈ 0.50` and
///   `melody != ContrastTarget`.
/// - **Calm / Intimate (`effort < 0.45`)**: `+2.4..+4.2 dB` warmer spectral tilt,
///   `+0.034..+0.045` more open `OQ`, `+0.030..+0.045` velvety breath aspiration, and
///   `-16%..-22%` softer lung pressure.
/// - **Climactic / Intense (`effort > 0.58` or `ContrastTarget`)**: `-1.6..-2.2 dB` brighter
///   spectral tilt, `-0.026..-0.035` firmer `OQ`, and `+18%..+26%` fuller lung pressure.
fn compute_affective_effort_offsets(
    dir_effort: f32,
    melody: DiscourseMelody,
    is_voiced_sonorant: bool,
) -> (f32, f32, f32, f32) {
    if dir_effort < 0.495 {
        let calm_ramp = smooth_cos(((0.495 - dir_effort) / 0.050).clamp(0.0, 1.0));
        let calm_depth = ((0.45 - dir_effort) / 0.15).clamp(0.0, 1.0);
        let pressure_scale = 1.0 - calm_ramp * (0.16 + 0.06 * calm_depth);
        if is_voiced_sonorant {
            let tilt_db = calm_ramp * (2.4 + 1.8 * calm_depth);
            let oq_delta = calm_ramp * (0.034 + 0.011 * calm_depth);
            let ah_delta = calm_ramp * (0.030 + 0.015 * calm_depth);
            (tilt_db, oq_delta, ah_delta, pressure_scale)
        } else {
            (0.0, 0.0, 0.0, pressure_scale)
        }
    } else if dir_effort > 0.505 || melody == DiscourseMelody::ContrastTarget {
        let effort_ramp = smooth_cos(((dir_effort - 0.505) / 0.075).clamp(0.0, 1.0));
        let intense_ramp = if melody == DiscourseMelody::ContrastTarget {
            effort_ramp.max(0.85)
        } else {
            effort_ramp
        };
        let intense_depth = ((dir_effort - 0.58) / 0.17).clamp(0.0, 1.0);
        let pressure_scale = 1.0 + intense_ramp * (0.18 + 0.08 * intense_depth);
        if is_voiced_sonorant {
            let tilt_db = -intense_ramp * (1.6 + 0.6 * intense_depth);
            let oq_delta = -intense_ramp * (0.026 + 0.009 * intense_depth);
            (tilt_db, oq_delta, 0.0, pressure_scale)
        } else {
            (0.0, 0.0, 0.0, pressure_scale)
        }
    } else {
        (0.0, 0.0, 0.0, 1.0)
    }
}

impl XovoxTrack {
    /// Compiles a dense `0.5 ms` [`GlottisTrack`] from a scheduled utterance, exact `C²` QTA pitch
    /// contour, speaker profile, and optional continuous [`DirectorTrack`] using strict
    /// `O(N_frames + N_events)` 6-tier Saltzman–Munhall Task Dynamics and Löfqvist–`McGowan`
    /// glottal abduction.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compile(
        scheduled: &[ScheduledPhoneme],
        qta: &QtaContour,
        profile: &SpeakerProfile,
        director: Option<&DirectorTrack>,
        hop_s: f32,
    ) -> Self {
        let hop = sanitize(hop_s, 0.00025, 0.020, DEFAULT_TRACK_HOP_S);
        let Some(last) = scheduled.last() else {
            return Self {
                hop_s: hop,
                duration_s: 0.0,
                frames: Vec::new(),
            };
        };

        let duration_s = last.end_s.max(hop);
        let num_frames = ((duration_s / hop).ceil() as usize).max(1) + 1;
        let formant_plan = FormantTrack::from_scheduled(scheduled);

        // Precompute O(N_events) contextual cues, prefix barriers (for O(1) pause/obstruent
        // lookahead), and chronological gesture indices for strict O(N_frames + N_events) runtime.
        let n_ev = scheduled.len();
        let mut coronal_u_front = vec![0.0_f32; n_ev];
        let mut cluster_liquid_devoice = vec![false; n_ev];
        let mut tr_dr_affric = vec![false; n_ev];
        let mut clause_tail_release = vec![false; n_ev];
        let mut clause_final_voiceless_release = vec![false; n_ev];
        let mut pause_prefix = vec![0usize; n_ev + 1];
        let mut obstruent_prefix = vec![0usize; n_ev + 1];
        let mut rounded_events = Vec::new();
        let mut nasal_events = Vec::new();
        let mut voiceless_events = Vec::new();
        let v2v_spans = precompute_v2v_spans(scheduled);

        for i in 0..n_ev {
            let ev = &scheduled[i];
            let is_pause = matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
                || ev.director.vocal_kind != VocalEventKind::Speech;
            let is_oral_obs = !is_pause && !is_sonorant_or_vowel(ev.phoneme);
            pause_prefix[i + 1] = pause_prefix[i] + usize::from(is_pause);
            obstruent_prefix[i + 1] = obstruent_prefix[i] + usize::from(is_oral_obs);

            if !is_pause {
                if is_lip_rounded_target(ev.phoneme) > 0.0 {
                    rounded_events.push(i);
                }
                if is_nasal(ev.phoneme) {
                    nasal_events.push(i);
                }
                if is_voiceless_abduction_target(ev.phoneme)
                    && ev.allophone != Allophone::Glottalized
                    && (!ev.phoneme.is_plosive() || ev.phase == ArticulationPhase::Closure)
                {
                    voiceless_events.push(i);
                }
            }

            if matches!(ev.phoneme, Phoneme::Oo | Phoneme::Uu) {
                let prev_coronal = i > 0 && is_coronal(scheduled[i - 1].phoneme);
                let next_dark_l = scheduled
                    .get(i + 1)
                    .is_some_and(|n| n.phoneme == Phoneme::L && n.allophone == Allophone::DarkL);
                if prev_coronal && !next_dark_l {
                    coronal_u_front[i] = 1.0;
                }
            }
            if matches!(ev.phoneme, Phoneme::L | Phoneme::R | Phoneme::W)
                && i > 0
                && scheduled[i - 1].phoneme.is_plosive()
                && scheduled[i - 1].phoneme.is_voiceless()
                && scheduled[i - 1].phase == ArticulationPhase::Aspiration
            {
                cluster_liquid_devoice[i] = true;
            }
            if matches!(ev.phoneme, Phoneme::T | Phoneme::D)
                && ev.phase == ArticulationPhase::Burst
                && scheduled
                    .get(i + 2)
                    .or_else(|| scheduled.get(i + 1))
                    .is_some_and(|n| n.phoneme == Phoneme::R)
            {
                tr_dr_affric[i] = true;
            }

            let is_boundary_at = |idx: usize| -> bool {
                scheduled.get(idx).is_none_or(|n| {
                    matches!(n.phoneme, Phoneme::Silence | Phoneme::Breath)
                        || n.director.vocal_kind != VocalEventKind::Speech
                })
            };
            if ev.director.vocal_kind == VocalEventKind::Speech
                && ev.phoneme.is_plosive()
                && ev.phoneme.is_voiceless()
                && !matches!(
                    ev.allophone,
                    Allophone::Unreleased | Allophone::Glottalized | Allophone::Flapped
                )
            {
                let is_final_asp =
                    ev.phase == ArticulationPhase::Aspiration && is_boundary_at(i + 1);
                let is_final_burst = ev.phase == ArticulationPhase::Burst
                    && (is_boundary_at(i + 1)
                        || (scheduled.get(i + 1).is_some_and(|n| {
                            n.phoneme == ev.phoneme
                                && n.phase == ArticulationPhase::Aspiration
                                && n.director.vocal_kind == VocalEventKind::Speech
                        }) && is_boundary_at(i + 2)));
                if is_final_asp || is_final_burst {
                    clause_final_voiceless_release[i] = true;
                }
            }
        }

        // Mark clause-final voiced vowel/sonorant tails immediately preceding a real clause pause
        // or breath (`>= 80 ms`) so they bloom smoothly into a natural ~72 ms breathy release.
        for i in (0..n_ev).rev() {
            let ev = &scheduled[i];
            if ev.director.vocal_kind != VocalEventKind::Speech || !is_sonorant_or_vowel(ev.phoneme)
            {
                continue;
            }
            let at_clause_end = (ev.clause_end_s - ev.end_s).abs() < 0.025;
            let followed_by_real_pause = scheduled.get(i + 1).is_some_and(|next| {
                matches!(next.phoneme, Phoneme::Silence | Phoneme::Breath)
                    && (next.end_s - next.start_s) >= 0.08
            });
            let chains_to_tail = i + 1 < n_ev
                && clause_tail_release[i + 1]
                && (scheduled[i + 1].clause_end_s - ev.clause_end_s).abs() < 1e-4;
            if (at_clause_end && followed_by_real_pause) || chains_to_tail {
                clause_tail_release[i] = true;
            }
        }

        let abduct_ant = sanitize(profile.habits.abduction_anticipation, 0.0, 1.0, 0.55);
        let onset_soft = sanitize(profile.habits.voicing_onset_softness, 0.0, 1.0, 0.35);
        let creak_onset = sanitize(profile.habits.phrase_final_creak_onset, 0.55, 0.95, 0.78);
        let creak_span = (1.0 - creak_onset).max(0.05);
        let asp_soft = sanitize(profile.habits.aspiration_softness, 0.0, 1.0, 0.50);
        let vot_scale = sanitize(profile.habits.vot_scale, 0.65, 1.55, 1.0);
        let vot_burst_gain = vot_scale.sqrt().clamp(0.82, 1.22);
        let vot_asp_gain = (0.35 + 0.65 * vot_scale).clamp(0.75, 1.32);
        let f1_cutback_s = (0.012 + 0.022 * (vot_scale - 1.0)).clamp(0.006, 0.028);
        let breath_lvl = sanitize(profile.habits.breath_intake_level, 0.0, 1.0, 0.35);
        let base_oq = fant_baseline_oq(profile.habits.glottal_rd);
        let abduct_lead_s = 0.025 + 0.020 * abduct_ant;

        let mut frames = Vec::with_capacity(num_frames);
        let mut lip_targets = vec![0.0_f32; num_frames];
        let mut velum_targets = vec![0.0_f32; num_frames];
        let mut ev_idx = 0usize;
        let mut round_cur = 0usize;
        let mut nasal_cur = 0usize;
        let mut voiceless_cur = 0usize;
        let mut last_round_end_s = -1.0_f32;
        let mut last_nasal_end_s = -1.0_f32;

        for fi in 0..num_frames {
            let t_s = ((fi as f32) * hop).min(duration_s);
            while ev_idx + 1 < n_ev && t_s >= scheduled[ev_idx].end_s {
                let finished = &scheduled[ev_idx];
                if matches!(finished.phoneme, Phoneme::Silence | Phoneme::Breath)
                    || finished.director.vocal_kind != VocalEventKind::Speech
                {
                    last_round_end_s = -1.0;
                    last_nasal_end_s = -1.0;
                } else {
                    if is_lip_rounded_target(finished.phoneme) > 0.0 {
                        last_round_end_s = finished.end_s;
                    }
                    if is_nasal(finished.phoneme) {
                        last_nasal_end_s = finished.end_s;
                    }
                }
                ev_idx += 1;
            }
            while round_cur < rounded_events.len()
                && scheduled[rounded_events[round_cur]].start_s <= t_s
            {
                round_cur += 1;
            }
            while nasal_cur < nasal_events.len()
                && scheduled[nasal_events[nasal_cur]].start_s <= t_s
            {
                nasal_cur += 1;
            }
            while voiceless_cur < voiceless_events.len()
                && scheduled[voiceless_events[voiceless_cur]].start_s <= t_s
            {
                voiceless_cur += 1;
            }

            let active = &scheduled[ev_idx];
            let dur = (active.end_s - active.start_s).max(1e-4);
            let since_start = (t_s - active.start_s).max(0.0);
            let until_end = (active.end_s - t_s).max(0.0);
            let u = (since_start / dur).clamp(0.0, 1.0);

            let non_speech = match active.director.vocal_kind {
                VocalEventKind::Speech => None,
                VocalEventKind::Sigh => Some(evaluate_non_speech(
                    NonSpeechKind::Sigh,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::Laugh => Some(evaluate_non_speech(
                    NonSpeechKind::Laugh,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::Grunt => Some(evaluate_non_speech(
                    NonSpeechKind::Grunt,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::ThroatClear => Some(evaluate_non_speech(
                    NonSpeechKind::ThroatClear,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::Gasp => Some(evaluate_non_speech(
                    NonSpeechKind::Gasp,
                    u,
                    profile.habits.base_f0_hz,
                )),
            };

            let mut formant = formant_plan.evaluate(ev_idx, t_s, active, non_speech);
            let multi_word_speech = n_ev > 2;
            let conv_reduction = if non_speech.is_none() {
                conversational_reduction_amount(active, multi_word_speech)
            } else {
                0.0
            };
            let dir_track_state = director.map(|track| track.evaluate(t_s));
            let raw_effort = sanitize(active.director.effort, 0.0, 1.0, 0.50);
            let dir_effort = if let Some(d_state) = dir_track_state {
                (raw_effort + (d_state.effort - 0.50)).clamp(0.0, 1.0)
            } else {
                raw_effort
            };
            let arousal_drive = ((dir_effort - 0.54) / 0.46).clamp(0.0, 1.0);

            // Shape scheduled studio breath intakes into a soft, warm (`-28..-34 dB`) open-pharynx
            // inhalation (`[650, 1250, 2500]`, wide damping `[280, 340, 420]`, smooth `sin²(π u)`
            // attack/release envelope) scaled by `breath_intake_level` without harsh gasps.
            if non_speech.is_none() && active.phoneme == Phoneme::Breath {
                let env = (PI * u).sin();
                let env2 = env * env;
                let breath_gain = 0.35 + 0.95 * breath_lvl;
                formant.f[0] = 650.0;
                formant.f[1] = 1250.0;
                formant.f[2] = 2500.0;
                formant.b[0] = 280.0;
                formant.b[1] = 340.0;
                formant.b[2] = 420.0;
                formant.av = 0.0;
                formant.af = 0.0;
                formant.ah = (0.048 * breath_gain * env2).clamp(0.0, 0.078);
            } else if non_speech.is_none() && clause_final_voiceless_release[ev_idx] {
                let stop_prom = sanitize(active.director.prominence, 0.0, 1.5, 0.75);
                shape_clause_final_voiceless_release(
                    &mut formant,
                    active.phase,
                    (since_start, until_end, u),
                    stop_prom,
                    asp_soft,
                );
            } else if non_speech.is_none()
                && active.phoneme == Phoneme::Silence
                && ev_idx > 0
                && clause_final_voiceless_release[ev_idx - 1]
            {
                // Suppress FormantTrack's midpoint `left_ah` bleed after a tapered release puff.
                formant.ah = 0.0;
                formant.af = 0.0;
            } else if non_speech.is_none()
                && active.phoneme.is_plosive()
                && active.phoneme.is_voiceless()
                && active.allophone != Allophone::Glottalized
            {
                match active.phase {
                    ArticulationPhase::Burst => {
                        formant.af = (formant.af * vot_burst_gain).clamp(0.0, 1.20);
                    }
                    ArticulationPhase::Aspiration => {
                        formant.ah = (formant.ah * vot_asp_gain).clamp(0.0, 0.95);
                        formant.b[0] += 32.0 * (vot_scale - 1.0).max(0.0);
                    }
                    ArticulationPhase::Closure | ArticulationPhase::Normal => {}
                }
            }

            // 1. Sub-phonemic Vowel-Inherent Spectral Change (VISC) + coronal /u/ fronting +
            //    Lindblom (1963/1990) H&H duration/focus vowel dynamics + Stevens F1-cutback.
            if non_speech.is_none() && active.phoneme.is_vowel() {
                let (df1, df2, df3) = visc_offsets_hz(active.phoneme, u, active.stress);
                formant.f[0] = (formant.f[0] + df1).clamp(210.0, 920.0);
                formant.f[1] = (formant.f[1] + df2).clamp(620.0, 2650.0);
                formant.f[2] = (formant.f[2] + df3).clamp(1380.0, 3400.0);

                if coronal_u_front[ev_idx] > 0.01 {
                    let front_env = (1.0 - 0.65 * u).clamp(0.25, 1.0);
                    formant.f[1] = (formant.f[1] + 280.0 * front_env).clamp(720.0, 2200.0);
                }

                apply_lindblom_hh(
                    &mut formant,
                    active,
                    dur,
                    profile.habits.prosodic_dynamics,
                    multi_word_speech,
                    conv_reduction,
                );
                apply_arousal_vowel_expansion(
                    &mut formant,
                    active,
                    u,
                    arousal_drive,
                    multi_word_speech,
                    conv_reduction,
                );

                // Syllable-wide rime coarticulation: pre-/r/ rhotic F3 anticipation across the
                // second half of the vowel and pre-dark-/l/ F2 velarization across the final 55%
                // (never alters isolated single-vowel calibration probes).
                if ev_idx + 1 < n_ev {
                    let next = &scheduled[ev_idx + 1];
                    let same_rime_clause = next.director.vocal_kind == VocalEventKind::Speech
                        && !next.director.word_initial
                        && (next.clause_start_s - active.clause_start_s).abs() < 1e-4;
                    if same_rime_clause {
                        if next.phoneme == Phoneme::R && u > 0.40 && formant.f[2] > 1_680.0 {
                            let blend = 0.42 * smooth_cos((u - 0.40) / 0.60);
                            formant.f[2] =
                                lerp(formant.f[2], 1_680.0, blend).clamp(1_380.0, 3_400.0);
                        } else if next.phoneme == Phoneme::L
                            && next.allophone == Allophone::DarkL
                            && u > 0.45
                            && formant.f[1] > 960.0
                        {
                            let blend = 0.34 * smooth_cos((u - 0.45) / 0.55);
                            formant.f[1] = lerp(formant.f[1], 960.0, blend).clamp(620.0, 2_650.0);
                        }
                    }
                }

                // Crisp Stevens (1998) F1-cutback after voiceless stop VOT into a vowel
                // (12 ms at neutral `vot_scale == 1.0`, scaled proportionally to speaker VOT)
                // without depressing the vowel's open F1 nucleus target.
                if ev_idx > 0
                    && since_start < f1_cutback_s
                    && scheduled[ev_idx - 1].phoneme.is_plosive()
                    && scheduled[ev_idx - 1].phoneme.is_voiceless()
                    && matches!(
                        scheduled[ev_idx - 1].phase,
                        ArticulationPhase::Burst | ArticulationPhase::Aspiration
                    )
                {
                    let u_on = (since_start / f1_cutback_s).clamp(0.0, 1.0);
                    formant.f[0] =
                        lerp(280.0, formant.f[0], 0.55 + 0.45 * u_on).clamp(210.0, 920.0);
                    formant.b[0] += 16.0 * (1.0 - u_on);
                }
            }

            // 1b. Öhman (1966) vowel-to-vowel coarticulation substrate across tongue-free
            //     consonants (`P, B, M, F, V, H`), preserving 35–45% of the labial locus.
            if non_speech.is_none()
                && let Some(span) = v2v_spans[ev_idx]
            {
                let span_dur = (span.span_end_s - span.span_start_s).max(1e-4);
                let u_v2v = ((t_s - span.span_start_s) / span_dur).clamp(0.0, 1.0);
                let ramp = 0.5 - 0.5 * (PI * u_v2v).cos();
                let v2v_f2 = lerp(span.prev_f2, span.next_f2, ramp);
                let v2v_f3 = lerp(span.prev_f3, span.next_f3, ramp);
                let locus_weight = if active.phoneme == Phoneme::H {
                    0.35
                } else {
                    0.40
                };
                formant.f[1] = lerp(v2v_f2, formant.f[1], locus_weight).clamp(580.0, 2700.0);
                formant.f[2] = lerp(v2v_f3, formant.f[2], locus_weight).clamp(1350.0, 3450.0);
            }

            // 2. Tier 4 (Lips / Rounding) & Tier 5 (Velum / Nasality) motor target trajectories
            //    with strict O(1) prefix-sum barrier guards.
            if non_speech.is_none() && !matches!(active.phoneme, Phoneme::Silence | Phoneme::Breath)
            {
                let self_round = is_lip_rounded_target(active.phoneme);
                let mut lip_tgt = self_round;
                if self_round <= 0.0 {
                    if let Some(&r_idx) = rounded_events.get(round_cur)
                        && r_idx > ev_idx
                        && pause_prefix[r_idx] == pause_prefix[ev_idx + 1]
                    {
                        let dist = (scheduled[r_idx].start_s - t_s).max(0.0);
                        if dist < LIP_ANTICIPATION_S {
                            let strength = is_lip_rounded_target(scheduled[r_idx].phoneme);
                            lip_tgt =
                                lip_tgt.max(strength * smooth_cos(1.0 - dist / LIP_ANTICIPATION_S));
                        }
                    }
                    if last_round_end_s >= 0.0 && !active.phoneme.is_vowel() {
                        let since_round = (t_s - last_round_end_s).max(0.0);
                        if since_round < LIP_CARRYOVER_S {
                            lip_tgt =
                                lip_tgt.max(0.45 * smooth_cos(1.0 - since_round / LIP_CARRYOVER_S));
                        }
                    }
                }
                lip_targets[fi] = lip_tgt;

                if is_nasal(active.phoneme) {
                    velum_targets[fi] = formant.velum_open.clamp(0.75, 0.96);
                } else if active.phoneme.is_vowel() {
                    let mut antic_v = 0.0_f32;
                    if let Some(&n_idx) = nasal_events.get(nasal_cur)
                        && n_idx > ev_idx
                        && pause_prefix[n_idx] == pause_prefix[ev_idx + 1]
                        && obstruent_prefix[n_idx] == obstruent_prefix[ev_idx + 1]
                    {
                        let dist = (scheduled[n_idx].start_s - t_s).max(0.0);
                        let velum_win = if n_idx == ev_idx + 1 {
                            VELUM_ANTICIPATION_S.max(dur * 0.62)
                        } else {
                            VELUM_ANTICIPATION_S
                        };
                        if dist < velum_win {
                            let ramp = (1.0 - dist / velum_win).clamp(0.0, 1.0);
                            let prev_is_oral_obs = ev_idx > 0
                                && !is_sonorant_or_vowel(scheduled[ev_idx - 1].phoneme)
                                && !matches!(
                                    scheduled[ev_idx - 1].phoneme,
                                    Phoneme::Silence | Phoneme::Breath
                                );
                            let oral_gate = if prev_is_oral_obs {
                                (since_start / 0.012).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            antic_v = (0.82 * ramp * oral_gate).clamp(0.0, 0.84);
                        }
                    }
                    let mut carry_v = 0.0_f32;
                    if last_nasal_end_s >= 0.0 {
                        let since_nasal = (t_s - last_nasal_end_s).max(0.0);
                        if since_nasal < VELUM_CARRYOVER_S {
                            carry_v = (0.48 * (1.0 - since_nasal / VELUM_CARRYOVER_S).powf(1.35))
                                .clamp(0.0, 0.50);
                        }
                    }
                    velum_targets[fi] = antic_v.max(carry_v);
                }
            }

            // 3. Consonant-cluster physics: /pl, kl, pr, tr, kr, pw, tw, kw/ initial liquid/glide
            //    devoicing & /tr, dr/ postalveolar burst affrication.
            let devoice_span = if active.phoneme == Phoneme::W {
                0.46
            } else {
                0.44
            };
            if non_speech.is_none() && cluster_liquid_devoice[ev_idx] && u < devoice_span {
                let voice_ramp = (u / devoice_span).clamp(0.0, 1.0);
                let breath_part = 1.0 - voice_ramp;
                formant.av *= 0.15 + 0.85 * voice_ramp * voice_ramp;
                formant.ah = formant.ah.max(0.20 * breath_part);
                formant.b[0] += 45.0 * breath_part;
            }
            if non_speech.is_none() && tr_dr_affric[ev_idx] {
                formant.parallel_f[1] = 2_600.0;
                formant.parallel_f[2] = 3_350.0;
                formant.parallel_gains[1] = 0.58;
                formant.parallel_gains[2] = 0.65;
            }

            // 4. Pitch contour (C² QTA + consonantal micro-prosody + non-speech / singing).
            let mut f0_hz = if let Some(ns) = non_speech {
                profile.habits.base_f0_hz * ns.f0_scale
            } else if let Some(sing_hz) = active.director.sing_f0_hz {
                sing_hz.clamp(30.0, 1100.0)
            } else {
                qta.f0_hz_at(t_s, profile.habits.base_f0_hz)
            };
            // Hombert, Ohala & Ewan (1979) / Hanson (2009) consonantal F0 micro-prosody fallback
            // when `qta` was constructed manually without embedded CF0 (avoiding double-counting):
            // - Post-voiceless obstruent lift: exponential decay over 48 ms (~+1.10 st at +2 ms).
            // - Post-voiced obstruent (`B, D, G, V, Dh, Z, Zh`) depression: -0.45 st over 35 ms.
            if !qta.has_embedded_cf0()
                && non_speech.is_none()
                && active.director.sing_f0_hz.is_none()
                && active.phoneme.is_vowel()
                && ev_idx > 0
            {
                let prev_ph = scheduled[ev_idx - 1].phoneme;
                if prev_ph.is_voiceless() && since_start < 0.048 {
                    let u_cf0 = since_start / 0.048;
                    let decay = (-since_start / 0.024).exp() * (1.0 - u_cf0 * u_cf0 * u_cf0);
                    f0_hz *= 2.0_f32.powf((1.20 * decay) / 12.0);
                } else if is_voiced_obstruent(prev_ph) && since_start < 0.035 {
                    let u_cf0 = since_start / 0.035;
                    let decay = (-since_start / 0.020).exp() * (1.0 - u_cf0 * u_cf0 * u_cf0);
                    f0_hz *= 2.0_f32.powf((-0.46 * decay) / 12.0);
                }
            }
            f0_hz = f0_hz.clamp(28.0, 1100.0);

            // 5. Tier 6 (Larynx / Glottal Abduction): personal phrase-final creak onset,
            //    post-voiceless voicing-onset softening, and Löfqvist & McGowan (1992)
            //    pre-voiceless glottal abduction (`OQ`, `tilt_db`, aspiration taper).
            let clause_span = (active.clause_end_s - active.clause_start_s).max(1e-4);
            let clause_progress = ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0);
            let phrase_end_factor = ((clause_progress - creak_onset) / creak_span).clamp(0.0, 1.0);

            // Natural word-initial stressed vowel glottal onset (`ʔ`, e.g. `"The air"`,
            // `"and alive"`, `"every"`, `"over"`, `"actually"`, `"Usually"`): crisp subtle
            // `18 ms` physical glottalized pinch on primary-stressed prominent vowels after a
            // pause/breath or another vowel, falling back to light onset glottalization on
            // moderately stressed vowels.
            let prev_is_pause_or_vowel = ev_idx == 0
                || matches!(
                    scheduled[ev_idx - 1].phoneme,
                    Phoneme::Silence | Phoneme::Breath
                )
                || scheduled[ev_idx - 1].phoneme.is_vowel();
            let prominence = sanitize(active.director.prominence, 0.0, 1.5, 0.75);
            let is_prominent_glottal_attack = non_speech.is_none()
                && active.director.sing_f0_hz.is_none()
                && !active.whisper
                && active.phoneme.is_vowel()
                && active.director.word_initial
                && active.stress >= 0.72
                && prominence >= 0.80
                && !active.director.is_function_word
                && prev_is_pause_or_vowel;
            let onset_glot = if is_prominent_glottal_attack && since_start < 0.018 {
                let g_u = (since_start / 0.018).clamp(0.0, 1.0);
                formant.av *= lerp(0.55, 1.0, smooth_cos(g_u));
                0.52 * (1.0 - g_u)
            } else if non_speech.is_none()
                && active.director.word_initial
                && active.phoneme.is_vowel()
                && active.stress >= 0.45
                && prev_is_pause_or_vowel
                && since_start < 0.014
            {
                0.22 * (1.0 - since_start / 0.014)
            } else {
                0.0
            };
            let end_glot = if active.phoneme.is_vowel() {
                phrase_end_factor * profile.habits.fry_tendency.clamp(0.0, 0.85) * 0.45
            } else {
                0.0
            };

            // Skewed C¹ ballistic intra-syllable aerodynamic arc on spoken multi-segment vowels
            // (excluded on singing and single-phoneme calibration probes where `scheduled.len() <= 2`).
            let (
                ballistic_pressure_scale,
                ballistic_av_scale,
                ballistic_tilt_db,
                ballistic_oq_delta,
            ) = if non_speech.is_none()
                && multi_word_speech
                && active.phoneme.is_vowel()
                && active.director.sing_f0_hz.is_none()
                && !active.whisper
            {
                ballistic_vowel_arc(
                    u,
                    active.stress,
                    prominence,
                    profile.habits.prosodic_dynamics,
                    profile.habits.tempo_elasticity,
                    abduct_ant,
                )
            } else {
                (1.0, 1.0, 0.0, 0.0)
            };
            formant.av *= ballistic_av_scale;

            // Phrase-arc dynamic onset, focal stressed vs. unstressed vowel contrast, and smooth
            // raised-cosine syllable-nucleus breathing in connected multi-word speech.
            let is_voiced_sonorant = non_speech.is_none() && is_sonorant_or_vowel(active.phoneme);
            if is_voiced_sonorant
                && multi_word_speech
                && active.director.sing_f0_hz.is_none()
                && !active.whisper
            {
                let prev_voiced = ev_idx > 0
                    && scheduled[ev_idx - 1].director.vocal_kind == VocalEventKind::Speech
                    && is_sonorant_or_vowel(scheduled[ev_idx - 1].phoneme);
                let next_voiced = ev_idx + 1 < n_ev
                    && scheduled[ev_idx + 1].director.vocal_kind == VocalEventKind::Speech
                    && is_sonorant_or_vowel(scheduled[ev_idx + 1].phoneme);
                let dyn_av_scale = syllable_dynamic_contrast_av_scale(
                    active,
                    u,
                    clause_progress,
                    profile.habits.prosodic_dynamics,
                    conv_reduction,
                    arousal_drive,
                    (prev_voiced, next_voiced),
                );
                formant.av = (formant.av * dyn_av_scale).clamp(0.0, 1.42);
            }

            // Conversational Lindblom (1990) H&H hypo-articulation on unforced function words and
            // deeply unstressed low-prominence syllables in connected speech.
            if conv_reduction > 1e-4 {
                if active.phase != ArticulationPhase::Closure {
                    let is_reduced_fn_v = active.phoneme.is_vowel()
                        && active.director.is_function_word
                        && active.stress < 0.35;
                    let fn_av_cap = if is_reduced_fn_v { 0.94_f32 } else { 1.0_f32 };
                    formant.av *= (1.0 - 0.32 * conv_reduction).min(fn_av_cap);
                }
                if is_voiced_sonorant && !active.whisper {
                    formant.ah = formant
                        .ah
                        .max((formant.ah + 0.032 * conv_reduction).min(0.28));
                }
            }

            let prev_is_voiceless_obs = ev_idx > 0
                && scheduled[ev_idx - 1].director.vocal_kind == VocalEventKind::Speech
                && scheduled[ev_idx - 1].phoneme.is_voiceless()
                && scheduled[ev_idx - 1].allophone != Allophone::Glottalized;
            let prev_is_voiceless_or_pause = ev_idx == 0
                || matches!(
                    scheduled[ev_idx - 1].phoneme,
                    Phoneme::Silence | Phoneme::Breath
                )
                || scheduled[ev_idx - 1].phoneme.is_voiceless();
            let next_is_pause_or_end = ev_idx + 1 >= n_ev
                || matches!(
                    scheduled[ev_idx + 1].phoneme,
                    Phoneme::Silence | Phoneme::Breath
                );
            let next_is_glottalized = scheduled
                .get(ev_idx + 1)
                .is_some_and(|n| n.allophone == Allophone::Glottalized);

            // Post-obstruent breathy voicing bloom (`~26 ms` after voiceless stops/fricatives or
            // `/h/`): smoothly bloom voicing amplitude while decaying residual turbulent air.
            let bloom_s = 0.026_f32.min(dur * 0.65);
            if is_voiced_sonorant
                && !active.whisper
                && active.director.sing_f0_hz.is_none()
                && prev_is_voiceless_obs
                && !cluster_liquid_devoice[ev_idx]
                && bloom_s > 1e-4
                && since_start < bloom_s
            {
                let onset_u = (since_start / bloom_s).clamp(0.0, 1.0);
                let bloom = smooth_cos(onset_u);
                formant.av *= lerp(0.18, 1.0, bloom);
                formant.ah = (formant.ah + 0.052 * (1.0 - bloom)).clamp(0.0, 0.95);
            }

            // Post-voiceless / phrase-start voicing-onset softening (`15–35 ms` smooth `OQ` &
            // `tilt_db` relaxation scaled by `habits.voicing_onset_softness`).
            let entry_adduct_s = (0.015 + 0.020 * onset_soft).min(dur * 0.35);
            let (onset_adduct_tilt, onset_oq_delta) = if non_speech.is_none()
                && active.phoneme.is_vowel()
                && prev_is_voiceless_or_pause
                && entry_adduct_s > 1e-4
                && since_start < entry_adduct_s
            {
                let onset_env = smooth_cos(1.0 - since_start / entry_adduct_s);
                let oq_d = if is_prominent_glottal_attack && since_start < 0.018 {
                    0.0
                } else {
                    0.09 * onset_soft * onset_env
                };
                ((1.4 + 3.4 * onset_soft) * onset_env, oq_d)
            } else {
                (0.0, 0.0)
            };

            // Löfqvist & McGowan (1992) pre-voiceless glottal abduction & aerodynamic dissolve
            // (`25–45 ms` before `/p, t, k, f, θ, s, ʃ, h/`): smooth `OQ` opening, spectral tilt
            // softening, `av` taper over the final `25–35 ms`, and breathy transition airflow so
            // voicing dissolves naturally into turbulent obstruent noise.
            let mut abduct_oq_delta = 0.0_f32;
            let mut abduct_tilt_db = 0.0_f32;
            if is_voiced_sonorant
                && !active.whisper
                && !next_is_glottalized
                && abduct_ant > 0.01
                && let Some(&v_idx) = voiceless_events.get(voiceless_cur)
                && v_idx > ev_idx
                && pause_prefix[v_idx] == pause_prefix[ev_idx + 1]
            {
                let dist = (scheduled[v_idx].start_s - t_s).max(0.0);
                if dist < abduct_lead_s {
                    let abduct_env = smooth_cos(1.0 - dist / abduct_lead_s);
                    let abd_engage = (abduct_ant / 0.55).clamp(0.0, 1.0);
                    abduct_oq_delta = (0.09 * abd_engage + 0.07 * abduct_ant) * abduct_env;
                    abduct_tilt_db = 4.5 * abduct_ant * abduct_env;
                    let base_abduct_ah =
                        0.08 * abduct_ant * (0.70 + 0.30 * asp_soft) * abduct_env * abduct_env;
                    let dissolve_s = (0.025 + 0.010 * abduct_ant).clamp(0.025, 0.035);
                    let add_ah = if dist < dissolve_s {
                        let dis_env = smooth_cos(1.0 - dist / dissolve_s);
                        let dis_w = abd_engage * dis_env;
                        formant.av *= 1.0 - 0.55 * dis_w;
                        (0.055 * dis_w * (0.75 + 0.25 * asp_soft)).max(base_abduct_ah)
                    } else {
                        base_abduct_ah
                    };
                    formant.ah = (formant.ah + add_ah).clamp(0.0, 0.95);
                }
            }

            let tail_abduct_s = 0.020_f32.min(dur * 0.32);
            let pre_pause_tilt = if non_speech.is_none()
                && active.phoneme.is_vowel()
                && next_is_pause_or_end
                && tail_abduct_s > 1e-4
                && until_end < tail_abduct_s
            {
                2.0 * (1.0 - until_end / tail_abduct_s)
            } else {
                0.0
            };

            // Natural phrase-final expiration fade-out on clause-final vowels/sonorants preceding
            // a real clause pause or breath: falling declarative/WH/exclamation clauses smoothly
            // taper `av` (`-9.4 dB`) and lung pressure (`0.62×`) over the final ~115 ms while
            // blooming `OQ` (`+0.09`), warming tilt (`+2.8 dB`), and adding exhale air; rising
            // questions and continuations keep a gentle breathy release so they remain bright.
            let (tail_oq_delta, tail_tilt_db, tail_pressure_scale) = if non_speech.is_none()
                && !active.whisper
                && !next_is_glottalized
                && clause_tail_release[ev_idx]
            {
                let is_falling_final = matches!(
                    active.clause_kind,
                    ClauseKind::Statement | ClauseKind::WhQuestion | ClauseKind::Exclamation
                );
                let release_win_s = if is_falling_final {
                    0.115_f32.min(clause_span * 0.42)
                } else {
                    0.072_f32.min(clause_span * 0.40)
                };
                let until_clause_end = (active.clause_end_s - t_s).max(0.0);
                if release_win_s > 1e-4 && until_clause_end < release_win_s {
                    let tail_u = (1.0 - until_clause_end / release_win_s).clamp(0.0, 1.0);
                    let w = smooth_cos(tail_u);
                    if is_falling_final {
                        formant.av *= lerp(1.0, 0.34, w * w);
                        formant.ah = (formant.ah + 0.060 * w).clamp(0.0, 0.95);
                        (0.09 * w, 2.8 * w, lerp(1.0, 0.62, w))
                    } else {
                        formant.av *= lerp(1.0, 0.78, w * w);
                        formant.ah = (formant.ah + 0.045 * w).clamp(0.0, 0.95);
                        (0.06 * w, 1.8 * w, 1.0)
                    }
                } else {
                    (0.0, 0.0, 1.0)
                }
            } else {
                (0.0, 0.0, 1.0)
            };
            let offset_abduct_tilt = abduct_tilt_db.max(pre_pause_tilt).max(tail_tilt_db);

            let pre_glot_coda = if non_speech.is_none()
                && active.phoneme.is_vowel()
                && next_is_glottalized
                && tail_abduct_s > 1e-4
                && until_end < tail_abduct_s
            {
                0.42 * (1.0 - until_end / tail_abduct_s)
            } else {
                0.0
            };

            let mut glottalization = onset_glot.max(end_glot).max(pre_glot_coda).clamp(0.0, 1.0);

            // Glottally reinforced coda stop `[ʔt̚]` (`Allophone::Glottalized`): strong glottal
            // reinforcement with zero frication/aspiration and steep voicing dip into brief silence.
            if non_speech.is_none() && active.allophone == Allophone::Glottalized {
                glottalization = 0.88;
                formant.af = 0.0;
                formant.ah = 0.0;
                formant.av = if active.phase == ArticulationPhase::Closure {
                    if u < 0.50 {
                        0.08 * (1.0 - u / 0.50)
                    } else {
                        0.0
                    }
                } else if ev_idx > 0
                    && scheduled[ev_idx - 1].allophone == Allophone::Glottalized
                    && scheduled[ev_idx - 1].phase == ArticulationPhase::Closure
                {
                    0.0
                } else if u < 0.35 {
                    0.08 * (1.0 - u / 0.35)
                } else {
                    0.0
                };
            }

            // Unified physiological prominence, discourse-melody, effort, and phonation-tension
            // coupling (strictly neutral when `prominence == 0.75`, `effort == 0.50`,
            // `register_tension == 0.0`, and `discourse_melody == DiscourseMelody::Normal`).
            let dir_tension = sanitize(active.director.register_tension, -1.0, 1.0, 0.0);
            let melody = active.director.discourse_melody;

            let (prom_tilt_db, prom_oq_delta, prom_twang_delta, prom_larynx_delta) =
                if is_voiced_sonorant {
                    if melody == DiscourseMelody::Parenthetical {
                        let lo_w = ((0.75 - prominence).max(0.0) / 0.60).clamp(0.0, 1.0);
                        (1.6 + 1.2 * lo_w, 0.025 * (0.75 + 0.25 * lo_w), -0.05, -0.04)
                    } else if melody == DiscourseMelody::ContrastTarget {
                        let hi_w = ((prominence - 0.75).max(0.0) / 0.60).clamp(0.0, 1.0);
                        (
                            -(1.2 + 1.0 * hi_w),
                            -0.025 * (0.70 + 0.30 * hi_w),
                            0.06 * (0.5 + 0.5 * hi_w),
                            0.0,
                        )
                    } else if prominence > 0.95 {
                        let hi_w = ((prominence - 0.95) / 0.50).clamp(0.0, 1.0);
                        (
                            -(1.2 + 1.0 * hi_w),
                            -0.025 * (0.60 + 0.40 * hi_w),
                            0.05 * hi_w,
                            0.0,
                        )
                    } else if prominence < 0.45 {
                        let lo_w = ((0.45 - prominence) / 0.35).clamp(0.0, 1.0);
                        (
                            1.6 + 1.2 * lo_w,
                            0.025 * (0.60 + 0.40 * lo_w),
                            -0.04 * lo_w,
                            0.0,
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    }
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };

            let (effort_tilt_db, effort_oq_delta, effort_ah_delta, effort_pressure_scale) =
                compute_affective_effort_offsets(dir_effort, melody, is_voiced_sonorant);
            if non_speech.is_none() && !active.whisper && effort_ah_delta > 1e-4 {
                formant.ah = (formant.ah + effort_ah_delta).clamp(0.0, 0.95);
            }
            let affective_tilt_db = (prom_tilt_db + effort_tilt_db).clamp(-3.2, 5.5);
            let affective_oq_delta = (prom_oq_delta + effort_oq_delta).clamp(-0.048, 0.068);

            let (tension_tilt_db, tension_oq_delta) = if dir_tension > 0.005 {
                (-2.5 * dir_tension, -0.06 * dir_tension)
            } else if dir_tension < -0.005 {
                (-3.5 * dir_tension, -0.08 * dir_tension)
            } else {
                (0.0, 0.0)
            };

            // Physiological light automatic spectral tilt above Fant LF `Ra`: avoids double-tilt
            // upper-spectrum collapse while keeping unstressed, phrase-final, calm/intimate, and
            // breathy syllables softly warmed; explicit `[tl:...]` / `--tilt` keeps full 0..28 dB.
            let conv_tilt_db = if is_voiced_sonorant && !active.whisper {
                2.2 * conv_reduction
            } else {
                0.0
            };
            let auto_tilt_db = ((1.0 - active.stress) * 1.3
                + phrase_end_factor * 2.2
                + (profile.habits.breathiness - 0.08).max(0.0) * 8.5
                + onset_adduct_tilt * 0.70
                + offset_abduct_tilt * 0.72
                + affective_tilt_db * 0.85
                + tension_tilt_db
                + ballistic_tilt_db * 0.75
                + conv_tilt_db * 0.75)
                .clamp(0.0, 11.5);
            let tilt_db = active
                .director
                .tilt_db
                .map_or(auto_tilt_db, |v| sanitize(v, 0.0, 28.0, auto_tilt_db));
            let conv_oq_delta = if is_voiced_sonorant && !active.whisper {
                0.045 * conv_reduction
            } else {
                0.0
            };
            let lofqvist_oq_delta = onset_oq_delta
                .max(abduct_oq_delta)
                .max(tail_oq_delta)
                .max(ballistic_oq_delta);
            let net_oq_delta =
                lofqvist_oq_delta + affective_oq_delta + tension_oq_delta + conv_oq_delta;
            let auto_oq = if lofqvist_oq_delta > 0.002
                || affective_oq_delta.abs() > 0.002
                || tension_oq_delta.abs() > 0.002
                || conv_oq_delta > 0.002
            {
                (base_oq + net_oq_delta).clamp(0.25, 0.88)
            } else {
                0.0
            };
            let oq = active
                .director
                .oq
                .map_or(auto_oq, |v| sanitize(v, 0.25, 0.88, 0.56));
            let sq = active
                .director
                .sq
                .map_or(0.0, |v| sanitize(v, 1.0, 5.0, 2.2));

            let mut larynx_offset = (sanitize(active.director.larynx_height, -1.0, 1.0, 0.0)
                + prom_larynx_delta)
                .clamp(-1.0, 1.0);
            let mut twang_offset = (sanitize(active.director.twang, -0.5, 1.0, 0.0)
                + prom_twang_delta)
                .clamp(-0.5, 1.0);
            if let Some(d_state) = dir_track_state {
                larynx_offset = (larynx_offset + d_state.larynx_height_offset).clamp(-1.0, 1.0);
                twang_offset = (twang_offset + d_state.epilarynx_twang_offset).clamp(-0.5, 1.0);
            }

            let base_p = active.phoneme.target().lung_pressure_pa;
            let lung_pressure_pa = if let Some(ns) = non_speech {
                ns.lung_pressure_pa
            } else if active.phoneme == Phoneme::Silence {
                0.0
            } else if active.phoneme == Phoneme::Breath {
                let env = (PI * u).sin();
                let breath_gain = 0.35 + 0.95 * breath_lvl;
                (base_p * breath_gain * env * env).clamp(0.0, 2200.0)
            } else {
                let effort_scale = 0.72 + 0.56 * profile.habits.vocal_effort;
                let arc_scale = subglottal_pressure_arc_scale(
                    active,
                    u,
                    clause_progress,
                    profile.habits.prosodic_dynamics,
                );
                let conv_pressure_scale = if active.phase == ArticulationPhase::Closure {
                    1.0 - 0.22 * conv_reduction
                } else {
                    1.0 - 0.34 * conv_reduction
                };
                (base_p
                    * (0.76 + 0.42 * active.stress)
                    * effort_scale
                    * effort_pressure_scale
                    * arc_scale
                    * ballistic_pressure_scale
                    * conv_pressure_scale
                    * tail_pressure_scale)
                    .clamp(0.0, 2200.0)
            };

            let sharp_boundary = matches!(active.phoneme, Phoneme::Silence | Phoneme::Breath)
                || matches!(
                    active.phase,
                    ArticulationPhase::Closure | ArticulationPhase::Burst
                )
                || active.allophone == Allophone::Glottalized
                || formant.af > 0.05;

            frames.push(TrackFrame {
                time_s: t_s,
                f0_hz,
                formant,
                oq,
                sq,
                tilt_db,
                glottalization,
                larynx_offset,
                twang_offset,
                gravel_boost: active.gravel_boost,
                lung_pressure_pa,
                phrase_end_factor,
                sharp_boundary,
            });
        }

        // Saltzman & Munhall (1989) 6-tier asynchronous biomechanical Task Dynamics passes:
        // Tier 4 (Lips) -> Tier 5 (Velum) -> Tiers 1-3 (Jaw/Tongue Body/Tongue Tip) -> Tier 6 (Larynx),
        // followed by smooth thoracic subglottal pressure smoothing.
        let stiff_hz = profile.habits.articulator_stiffness_hz;
        apply_lips_task_dynamics(&mut frames, &lip_targets, hop, stiff_hz);
        apply_velum_task_dynamics(&mut frames, &velum_targets, hop, stiff_hz);
        smooth_formants_qta_zero_phase(&mut frames, hop, stiff_hz);
        apply_speaker_vot_f1_cutback(&mut frames, scheduled, hop, vot_scale);
        smooth_larynx_task_dynamics(&mut frames, hop, stiff_hz);
        smooth_lung_pressure(&mut frames, hop);

        Self {
            hop_s: hop,
            duration_s,
            frames,
        }
    }

    /// Evaluates the continuously interpolated [`TrackFrame`] at arbitrary time `t_s` (seconds)
    /// using overshoot-free Fritsch–Carlson monotone cubic Hermite splines across all continuous
    /// acoustic trajectories while keeping categorical phoneme and filter-bank states cleanly stepped.
    #[must_use]
    pub fn sample_at(&self, t_s: f32) -> TrackFrame {
        if self.frames.is_empty() {
            return TrackFrame::default();
        }
        if self.frames.len() == 1 || t_s <= 0.0 {
            return self.frames[0];
        }
        let last_idx = self.frames.len() - 1;
        let pos = (t_s / self.hop_s.max(1e-5)).max(0.0);
        let idx1 = (pos.floor() as usize).min(last_idx);
        let idx2 = (idx1 + 1).min(last_idx);
        if idx1 == idx2 {
            return self.frames[idx1];
        }
        let idx0 = idx1.saturating_sub(1);
        let idx3 = (idx2 + 1).min(last_idx);
        let frac = (pos - (idx1 as f32)).clamp(0.0, 1.0);

        let f0 = &self.frames[idx0];
        let f1 = &self.frames[idx1];
        let f2 = &self.frames[idx2];
        let f3 = &self.frames[idx3];

        let cubic = |v0: f32, v1: f32, v2: f32, v3: f32| monotone_cubic(v0, v1, v2, v3, frac);
        let base_discrete = if frac < 0.5 { f1 } else { f2 };
        let formant =
            interpolate_formant_cubic(&f0.formant, &f1.formant, &f2.formant, &f3.formant, frac);

        let oq = if f1.oq > 0.0 && f2.oq > 0.0 {
            let q0 = if f0.oq > 0.0 { f0.oq } else { f1.oq };
            let q3 = if f3.oq > 0.0 { f3.oq } else { f2.oq };
            cubic(q0, f1.oq, f2.oq, q3)
        } else if frac < 0.5 {
            f1.oq
        } else {
            f2.oq
        };
        let sq = if f1.sq > 0.0 && f2.sq > 0.0 {
            let s0 = if f0.sq > 0.0 { f0.sq } else { f1.sq };
            let s3 = if f3.sq > 0.0 { f3.sq } else { f2.sq };
            cubic(s0, f1.sq, f2.sq, s3)
        } else if frac < 0.5 {
            f1.sq
        } else {
            f2.sq
        };

        TrackFrame {
            time_s: t_s,
            f0_hz: cubic(f0.f0_hz, f1.f0_hz, f2.f0_hz, f3.f0_hz),
            formant,
            oq,
            sq,
            tilt_db: cubic(f0.tilt_db, f1.tilt_db, f2.tilt_db, f3.tilt_db),
            glottalization: cubic(
                f0.glottalization,
                f1.glottalization,
                f2.glottalization,
                f3.glottalization,
            ),
            larynx_offset: cubic(
                f0.larynx_offset,
                f1.larynx_offset,
                f2.larynx_offset,
                f3.larynx_offset,
            ),
            twang_offset: cubic(
                f0.twang_offset,
                f1.twang_offset,
                f2.twang_offset,
                f3.twang_offset,
            ),
            gravel_boost: cubic(
                f0.gravel_boost,
                f1.gravel_boost,
                f2.gravel_boost,
                f3.gravel_boost,
            ),
            lung_pressure_pa: cubic(
                f0.lung_pressure_pa,
                f1.lung_pressure_pa,
                f2.lung_pressure_pa,
                f3.lung_pressure_pa,
            ),
            phrase_end_factor: cubic(
                f0.phrase_end_factor,
                f1.phrase_end_factor,
                f2.phrase_end_factor,
                f3.phrase_end_factor,
            ),
            sharp_boundary: base_discrete.sharp_boundary,
        }
    }

    /// Serializes this high-resolution `.gtrack` score to a human-readable, spreadsheet- and
    /// script-editable columnar text format.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::with_capacity(self.frames.len() * 140 + 256);
        let _ = writeln!(
            out,
            "# xovox-track v1 hop_ms={:.3} duration_s={:.4} frames={}",
            self.hop_s * 1000.0,
            self.duration_s,
            self.frames.len()
        );
        let _ = writeln!(
            out,
            "# t_ms f0 f1 f2 f3 f4 b1 b2 b3 av ah af oq sq tilt glot velum fnz larynx twang pressure ph"
        );
        for fr in &self.frames {
            let f = &fr.formant;
            let _ = writeln!(
                out,
                "{:7.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:5.1} {:5.1} {:5.1} {:5.3} {:5.3} {:5.3} {:5.3} {:4.2} {:5.2} {:4.2} {:4.2} {:6.1} {:+5.2} {:+5.2} {:6.1} {}",
                fr.time_s * 1000.0,
                fr.f0_hz,
                f.f[0],
                f.f[1],
                f.f[2],
                f.f[3],
                f.b[0],
                f.b[1],
                f.b[2],
                f.av,
                f.ah,
                f.af,
                fr.oq,
                fr.sq,
                fr.tilt_db,
                fr.glottalization,
                f.velum_open,
                f.fnz,
                fr.larynx_offset,
                fr.twang_offset,
                fr.lung_pressure_pa,
                phoneme_to_code(f.phoneme),
            );
        }
        out
    }

    /// Parses a human-edited `.gtrack` text document back into a playable [`GlottisTrack`].
    ///
    /// # Errors
    /// Returns an error string if the header or any data row is malformed or no frames are found.
    #[allow(clippy::too_many_lines)]
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut hop_s = DEFAULT_TRACK_HOP_S;
        let mut frames = Vec::new();

        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix('#') {
                for tok in comment.split_whitespace() {
                    if let Some(val) = tok.strip_prefix("hop_ms=") {
                        let ms = val.parse::<f32>().map_err(|err| {
                            format!("gtrack line {}: invalid hop_ms `{val}`: {err}", line_no + 1)
                        })?;
                        if !ms.is_finite() || !(0.25..=20.0).contains(&ms) {
                            return Err(format!(
                                "gtrack line {}: hop_ms must be in 0.25..=20.0 ms, got `{val}`",
                                line_no + 1
                            ));
                        }
                        hop_s = ms / 1000.0;
                    }
                }
                continue;
            }
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 22 {
                return Err(format!(
                    "gtrack line {}: expected at least 22 columns, found {}",
                    line_no + 1,
                    cols.len()
                ));
            }
            let parse_col = |idx: usize, name: &str| -> Result<f32, String> {
                cols[idx]
                    .parse::<f32>()
                    .map_err(|e| format!("gtrack line {} invalid {name}: {e}", line_no + 1))
                    .and_then(|v| {
                        if v.is_finite() {
                            Ok(v)
                        } else {
                            Err(format!("gtrack line {} non-finite {name}", line_no + 1))
                        }
                    })
            };

            let raw_time_s = parse_col(0, "t_ms")? / 1000.0;
            if !(0.0..=3600.0).contains(&raw_time_s) {
                return Err(format!(
                    "gtrack line {}: t_ms out of allowed range 0..=3600000 ms",
                    line_no + 1
                ));
            }
            let time_s = raw_time_s;
            let f0_hz = parse_col(1, "f0")?.clamp(28.0, 1100.0);
            let f1 = parse_col(2, "f1")?.clamp(120.0, 1400.0);
            let f2 = parse_col(3, "f2")?.clamp(450.0, 3500.0);
            let f3 = parse_col(4, "f3")?.clamp(1100.0, 4500.0);
            let f4 = parse_col(5, "f4")?.clamp(2200.0, 5500.0);
            let b1 = parse_col(6, "b1")?.clamp(32.0, 500.0);
            let b2 = parse_col(7, "b2")?.clamp(36.0, 600.0);
            let b3 = parse_col(8, "b3")?.clamp(45.0, 800.0);
            let av = parse_col(9, "av")?.clamp(0.0, 1.5);
            let ah = parse_col(10, "ah")?.clamp(0.0, 1.2);
            let af = parse_col(11, "af")?.clamp(0.0, 1.6);
            let oq = parse_col(12, "oq")?.clamp(0.0, 0.88);
            let sq = parse_col(13, "sq")?.clamp(0.0, 5.0);
            let tilt_db = parse_col(14, "tilt")?.clamp(0.0, 28.0);
            let glottalization = parse_col(15, "glot")?.clamp(0.0, 1.0);
            let velum_open = parse_col(16, "velum")?.clamp(0.0, 1.0);
            let fnz = parse_col(17, "fnz")?.clamp(160.0, 3500.0);
            let larynx_offset = parse_col(18, "larynx")?.clamp(-1.0, 1.0);
            let twang_offset = parse_col(19, "twang")?.clamp(-0.5, 1.0);
            let lung_pressure_pa = parse_col(20, "pressure")?.clamp(0.0, 2400.0);
            let phoneme = phoneme_from_code(cols[21]).ok_or_else(|| {
                format!(
                    "gtrack line {}: unknown phoneme `{}`",
                    line_no + 1,
                    cols[21]
                )
            })?;

            // Seed parallel fricative/burst filter bank cleanly from phoneme identity so edited
            // `.gtrack` rows keep crisp place-accurate sibilants and bursts automatically.
            let mut formant = FormantFrame::canonical_for_phoneme(phoneme, false);
            if phoneme.is_plosive() && af > 0.05 {
                // Reconstruct place-accurate plosive burst parallel bands.
                match phoneme {
                    Phoneme::P | Phoneme::B => {
                        formant.parallel_f = [920.0, 1650.0, 2650.0, 3800.0, 5200.0];
                        formant.parallel_b = [260.0, 320.0, 420.0, 600.0, 900.0];
                        formant.parallel_gains = [0.68, 0.36, 0.14, 0.08, 0.06, 0.30];
                    }
                    Phoneme::T | Phoneme::D => {
                        formant.parallel_f = [1800.0, 2750.0, 3550.0, 4550.0, 5800.0];
                        formant.parallel_b = [220.0, 280.0, 360.0, 520.0, 820.0];
                        formant.parallel_gains = [0.06, 0.18, 0.56, 0.68, 0.62, 0.22];
                    }
                    _ => {
                        let vc = (f2 + 220.0).clamp(1250.0, 2950.0);
                        formant.parallel_f = [
                            vc,
                            (vc + 700.0).clamp(2100.0, 3900.0),
                            3400.0,
                            4400.0,
                            5400.0,
                        ];
                        formant.parallel_b = [220.0, 280.0, 380.0, 540.0, 800.0];
                        formant.parallel_gains = [0.82, 0.44, 0.16, 0.08, 0.04, 0.14];
                    }
                }
            }
            formant.f[0] = f1;
            formant.f[1] = f2;
            formant.f[2] = f3;
            formant.f[3] = f4;
            formant.b[0] = b1;
            formant.b[1] = b2;
            formant.b[2] = b3;
            formant.av = av;
            formant.ah = ah;
            formant.af = af;
            formant.velum_open = velum_open;
            formant.fnz = fnz;
            formant.fnp = 275.0;
            formant.bnp = 92.0;
            formant.bnz = if (fnz - 275.0).abs() > 20.0 {
                170.0
            } else {
                92.0
            };
            formant.phoneme = phoneme;

            frames.push(TrackFrame {
                time_s,
                f0_hz,
                formant,
                oq,
                sq,
                tilt_db,
                glottalization,
                larynx_offset,
                twang_offset,
                gravel_boost: 0.0,
                lung_pressure_pa,
                phrase_end_factor: 0.0,
                sharp_boundary: af > 0.05 || av < 0.05,
            });
        }

        if frames.is_empty() {
            return Err(String::from("gtrack file contained no frames"));
        }
        let duration_s = frames.last().map_or(0.0, |fr| fr.time_s) + hop_s;
        Ok(Self {
            hop_s,
            duration_s,
            frames,
        })
    }

    /// Saves this `.gtrack` file to disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if writing fails.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        fs::write(path, self.to_text())
    }

    /// Loads and parses a `.gtrack` file from disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if reading or parsing fails.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_text(&text).map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::schedule_utterance;
    use crate::qta::build_qta_targets_from_scheduled;
    use crate::text::text_to_utterance;

    #[test]
    fn compiles_half_ms_track_and_roundtrips_editable_text_format() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("Hello world! You can speak cleanly.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        assert!(
            track.frames.len() > 2_000,
            "expected dense 0.5 ms track (>2000 frames)"
        );
        assert!((track.hop_s - DEFAULT_TRACK_HOP_S).abs() < 1e-6);

        let text = track.to_text();
        assert!(text.contains("# xovox-track v1 hop_ms=0.500"));
        let parsed = XovoxTrack::from_text(&text).expect("parse xtrack text");
        let ptrack_hdr = text.replacen("# xovox-track v1", "# phonate-track v1", 1);
        assert_eq!(
            XovoxTrack::from_text(&ptrack_hdr)
                .expect("parse legacy phonate-track text")
                .frames
                .len(),
            track.frames.len()
        );
        let legacy_header_text = text.replacen("# xovox-track v1", "# glottis-track v1", 1);
        let parsed_legacy_hdr =
            GlottisTrack::from_text(&legacy_header_text).expect("parse legacy glottis-track text");
        assert_eq!(parsed_legacy_hdr.frames.len(), track.frames.len());
        assert!((parsed.hop_s - DEFAULT_TRACK_HOP_S).abs() < 1e-6);
        assert_eq!(parsed.frames.len(), track.frames.len());
        for (a, b) in track.frames.iter().zip(&parsed.frames) {
            assert!((a.f0_hz - b.f0_hz).abs() < 0.25);
            assert!((a.formant.f[0] - b.formant.f[0]).abs() < 0.25);
            assert!((a.formant.f[1] - b.formant.f[1]).abs() < 0.25);
            assert!((a.tilt_db - b.tilt_db).abs() < 0.05);
            assert_eq!(a.formant.phoneme, b.formant.phoneme);
        }

        // Legacy 2.0 ms `.gtrack` roundtrip compatibility.
        let legacy = GlottisTrack::compile(&sched, &qta, &profile, None, 0.002);
        assert!((legacy.hop_s - 0.002).abs() < 1e-6);
        let legacy_text = legacy.to_text();
        assert!(legacy_text.contains("hop_ms=2.000"));
        let legacy_parsed =
            GlottisTrack::from_text(&legacy_text).expect("parse legacy 2 ms gtrack");
        assert!((legacy_parsed.hop_s - 0.002).abs() < 1e-6);
        assert_eq!(legacy_parsed.frames.len(), legacy.frames.len());
    }

    #[test]
    fn visc_and_coronal_fronting_produce_dynamic_natural_vowel_motion() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("You go cool.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        // Locate `/Oo/` in "You" vs `/Oo/` in "cool": coronal "You" must have higher F2!
        let oo_events: Vec<&ScheduledPhoneme> =
            sched.iter().filter(|e| e.phoneme == Phoneme::Oo).collect();
        if oo_events.len() >= 2 {
            let you_mid = f32::midpoint(oo_events[0].start_s, oo_events[0].end_s);
            let cool_mid = f32::midpoint(oo_events[1].start_s, oo_events[1].end_s);
            let f2_you = track.sample_at(you_mid).formant.f[1];
            let f2_cool = track.sample_at(cool_mid).formant.f[1];
            assert!(
                f2_you > f2_cool + 100.0,
                "coronal /u/ in 'you' ({f2_you:.0} Hz) should front relative to 'cool' ({f2_cool:.0} Hz)"
            );
        }
    }

    #[test]
    fn ohman_v2v_coarticulation_flows_across_labials_and_preserves_lowering() {
        use crate::prosody::{PhonemeEvent, Utterance};

        let profile = SpeakerProfile::neutral_male();
        let make_vcv = |v1: Phoneme, c: Phoneme, v2: Phoneme| {
            let utt = Utterance {
                events: vec![
                    PhonemeEvent::with_duration(v1, 0.85, 0.12),
                    PhonemeEvent::with_duration(c, 0.45, 0.09),
                    PhonemeEvent::with_duration(v2, 0.85, 0.12),
                ],
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &profile.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
            let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);
            (sched, track)
        };

        // 1. /i-m-a/ vs /u-m-a/: preceding vowel /i/ raises F2 across /m/ far above /u-m-a/,
        //    and F2 sweeps downward across /m/ from /i/ toward /a/.
        let (front_back_sched, front_back_track) = make_vcv(Phoneme::Ee, Phoneme::M, Phoneme::Ah);
        let (back_back_sched, back_back_track) = make_vcv(Phoneme::Oo, Phoneme::M, Phoneme::Ah);
        let nasal_front_back = front_back_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::M)
            .expect("m in ima");
        let nasal_back_back = back_back_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::M)
            .expect("m in uma");
        let mid_f2_front_back = front_back_track
            .sample_at(f32::midpoint(
                nasal_front_back.start_s,
                nasal_front_back.end_s,
            ))
            .formant
            .f[1];
        let mid_f2_back_back = back_back_track
            .sample_at(f32::midpoint(
                nasal_back_back.start_s,
                nasal_back_back.end_s,
            ))
            .formant
            .f[1];
        assert!(
            mid_f2_front_back > mid_f2_back_back + 250.0,
            "Öhman V-to-V should raise /m/ F2 in /ima/ ({mid_f2_front_back:.0}) over /uma/ ({mid_f2_back_back:.0})"
        );
        let early_f2_sweep = front_back_track
            .sample_at(nasal_front_back.start_s + 0.010)
            .formant
            .f[1];
        let late_f2_sweep = front_back_track
            .sample_at(nasal_front_back.end_s - 0.010)
            .formant
            .f[1];
        assert!(
            early_f2_sweep > late_f2_sweep + 200.0,
            "/m/ F2 in /ima/ must glide down from /i/ ({early_f2_sweep:.0}) toward /a/ ({late_f2_sweep:.0})"
        );

        // 2. /i-m-i/: bilabial lowering is preserved beneath the /i/-/i/ substrate.
        let (sym_sched, sym_track) = make_vcv(Phoneme::Ee, Phoneme::M, Phoneme::Ee);
        let sym_nasal = sym_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::M)
            .expect("m in imi");
        let sym_m_f2 = sym_track
            .sample_at(f32::midpoint(sym_nasal.start_s, sym_nasal.end_s))
            .formant
            .f[1];
        let sym_vowel_f2 = sym_track
            .sample_at(f32::midpoint(sym_sched[0].start_s, sym_sched[0].end_s))
            .formant
            .f[1];
        assert!(
            sym_m_f2 < sym_vowel_f2 - 200.0,
            "bilabial lowering must remain in /imi/: /m/={sym_m_f2:.0} vs /i/={sym_vowel_f2:.0}"
        );

        // 3. Multi-phase bilabial stop /i-b-a/ vs /a-b-i/ carries V-to-V sweep across Closure..Asp.
        let (falling_stop_sched, falling_stop_track) =
            make_vcv(Phoneme::Ee, Phoneme::B, Phoneme::Ah);
        let (rising_stop_sched, rising_stop_track) = make_vcv(Phoneme::Ah, Phoneme::B, Phoneme::Ee);
        let falling_closure = falling_stop_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::B && e.phase == ArticulationPhase::Closure)
            .expect("b closure in iba");
        let rising_closure = rising_stop_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::B && e.phase == ArticulationPhase::Closure)
            .expect("b closure in abi");
        let falling_f2_start = falling_stop_track
            .sample_at(falling_closure.start_s + 0.006)
            .formant
            .f[1];
        let rising_f2_start = rising_stop_track
            .sample_at(rising_closure.start_s + 0.006)
            .formant
            .f[1];
        assert!(
            falling_f2_start > rising_f2_start + 250.0,
            "Öhman V-to-V must differentiate /iba/ ({falling_f2_start:.0}) vs /abi/ ({rising_f2_start:.0}) closure F2"
        );
    }

    #[test]
    fn zero_phase_qta_smoothing_orders_speeds_preserves_boundaries_and_steady_vowels() {
        use crate::prosody::{PhonemeEvent, Utterance};

        // 1. Direct step test on `smooth_formants_qta_zero_phase`: zero lag, zero overshoot,
        //    strict biomechanical speed ordering F3 > F2 > F1, and exact sharp-boundary snapping.
        let make_step_frames = || {
            let mut frames = Vec::with_capacity(360);
            for i in 0..360 {
                let mut fr = TrackFrame {
                    time_s: (i as f32) * DEFAULT_TRACK_HOP_S,
                    ..TrackFrame::default()
                };
                if !(20..340).contains(&i) {
                    fr.sharp_boundary = true;
                    fr.formant.f = [200.0, 700.0, 1800.0, 3000.0, 4500.0, 5500.0, 6600.0, 7750.0];
                } else if i < 180 {
                    fr.formant.f = [
                        300.0, 1000.0, 2000.0, 3200.0, 4500.0, 5500.0, 6600.0, 7750.0,
                    ];
                } else {
                    fr.formant.f = [
                        700.0, 2000.0, 3000.0, 3600.0, 4500.0, 5500.0, 6600.0, 7750.0,
                    ];
                }
                frames.push(fr);
            }
            frames
        };

        let mut nominal = make_step_frames();
        smooth_formants_qta_zero_phase(&mut nominal, DEFAULT_TRACK_HOP_S, 32.0);

        // Sharp boundary frames remain bit-for-bit untouched.
        for i in [0, 19, 340, 359] {
            assert!((nominal[i].formant.f[0] - 200.0).abs() < 1e-6);
            assert!((nominal[i].formant.f[1] - 700.0).abs() < 1e-6);
            assert!((nominal[i].formant.f[2] - 1800.0).abs() < 1e-6);
        }

        // Zero overshoot across the entire non-sharp region.
        for fr in &nominal[20..340] {
            assert!((300.0..=700.0).contains(&fr.formant.f[0]));
            assert!((1000.0..=2000.0).contains(&fr.formant.f[1]));
            assert!((2000.0..=3000.0).contains(&fr.formant.f[2]));
        }

        // Zero-phase symmetry around the step boundary (179 vs 180) & speed ordering F3 > F2 > F1
        // at +14 ms past step (frame 208).
        let norm_progress = |frames: &[TrackFrame], idx: usize, k: usize, lo: f32, hi: f32| {
            (frames[idx].formant.f[k] - lo) / (hi - lo)
        };
        let p_f1 = norm_progress(&nominal, 208, 0, 300.0, 700.0);
        let p_f2 = norm_progress(&nominal, 208, 1, 1000.0, 2000.0);
        let p_f3 = norm_progress(&nominal, 208, 2, 2000.0, 3000.0);
        assert!(
            p_f3 > p_f2 && p_f2 > p_f1,
            "biomechanical QTA speed must order F3 ({p_f3:.3}) > F2 ({p_f2:.3}) > F1 ({p_f1:.3})"
        );
        // Zero-lag check: symmetric offset (-10 ms vs +10 ms) around step sums to 1.0 cleanly.
        let sym_sum = norm_progress(&nominal, 160, 1, 1000.0, 2000.0)
            + norm_progress(&nominal, 199, 1, 1000.0, 2000.0);
        assert!(
            (sym_sum - 1.0).abs() < 0.04,
            "zero-phase QTA pass must be temporally symmetric (got sym_sum={sym_sum:.3})"
        );

        // Stiffness scaling: crisp (44 Hz) converges faster than sluggish (18 Hz).
        let mut slow = make_step_frames();
        let mut fast = make_step_frames();
        smooth_formants_qta_zero_phase(&mut slow, DEFAULT_TRACK_HOP_S, 18.0);
        smooth_formants_qta_zero_phase(&mut fast, DEFAULT_TRACK_HOP_S, 44.0);
        let slow_p2 = norm_progress(&slow, 208, 1, 1000.0, 2000.0);
        let fast_p2 = norm_progress(&fast, 208, 1, 1000.0, 2000.0);
        assert!(
            fast_p2 > slow_p2 + 0.04,
            "higher stiffness ({fast_p2:.3}) must converge faster than low stiffness ({slow_p2:.3})"
        );

        // 2. Steady-state single-vowel accuracy: compiled track hits canonical F1/F2/F3 within < 5 Hz.
        let profile = SpeakerProfile::neutral_male();
        for vowel in [
            Phoneme::Ee,
            Phoneme::Eh,
            Phoneme::Ae,
            Phoneme::Oo,
            Phoneme::Oh,
        ] {
            let utt = Utterance {
                events: vec![PhonemeEvent::with_duration(vowel, 0.85, 0.30)],
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &profile.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
            let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);
            let mid_t = f32::midpoint(sched[0].start_s, sched[0].end_s);
            let mid = track.sample_at(mid_t).formant;
            let target = FormantFrame::canonical_for_phoneme(vowel, false);
            for k in 0..3 {
                assert!(
                    (mid.f[k] - target.f[k]).abs() < 5.0,
                    "single vowel {vowel:?} F{} drifted: got {:.1} vs target {:.1}",
                    k + 1,
                    mid.f[k],
                    target.f[k]
                );
            }
        }
    }

    #[test]
    fn progressive_velum_ramp_keeps_prenasal_vowel_onset_oral_and_opens_into_nasal() {
        use crate::prosody::{PhonemeEvent, Utterance};

        let profile = SpeakerProfile::neutral_male();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::P, 0.4),
                PhonemeEvent::with_duration(Phoneme::Ae, 0.85, 0.14),
                PhonemeEvent::with_duration(Phoneme::N, 0.45, 0.09),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let ae = sched.iter().find(|e| e.phoneme == Phoneme::Ae).expect("ae");
        let dur = ae.end_s - ae.start_s;
        let early = track.sample_at(ae.start_s + dur * 0.15).formant;
        let early_30 = track.sample_at(ae.start_s + dur * 0.28).formant;
        let mid_65 = track.sample_at(ae.start_s + dur * 0.65).formant;
        let late_92 = track.sample_at(ae.start_s + dur * 0.92).formant;

        assert!(
            early.velum_open < 0.01 && early_30.velum_open < 0.04,
            "first 30% of pre-nasal vowel must stay mostly oral: u=0.15 -> {:.3}, u=0.28 -> {:.3}",
            early.velum_open,
            early_30.velum_open
        );
        assert!(
            late_92.velum_open > mid_65.velum_open
                && mid_65.velum_open > early_30.velum_open + 0.10,
            "velum must ramp progressively into /n/: early={:.3}, mid={:.3}, late={:.3}",
            early_30.velum_open,
            mid_65.velum_open,
            late_92.velum_open
        );
        assert!(
            late_92.fnz > early.fnz + 120.0 && late_92.bnz > early.bnz + 25.0,
            "nasal zero fnz/bnz must open progressively: early=({:.0},{:.0}), late=({:.0},{:.0})",
            early.fnz,
            early.bnz,
            late_92.fnz,
            late_92.bnz
        );
    }

    #[test]
    fn f1_cutback_and_intra_syllable_phonation_arc_shape_vowel_edges_and_preserve_core() {
        use crate::prosody::{PhonemeEvent, Utterance};

        let profile = SpeakerProfile::neutral_male();
        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::P, 0.4),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.90, 0.16),
                PhonemeEvent::with_duration(Phoneme::S, 0.45, 0.09),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let ah = sched.iter().find(|e| e.phoneme == Phoneme::Ah).expect("ah");
        let onset = track.sample_at(ah.start_s + 0.002);
        let core = track.sample_at(f32::midpoint(ah.start_s, ah.end_s));
        let offset = track.sample_at(ah.end_s - 0.002);

        // Stevens (1998) F1-cutback: F1 starts well below vowel target and sweeps up cleanly.
        assert!(
            onset.formant.f[0] < core.formant.f[0] - 200.0,
            "stop-release F1 cutback must lower onset F1 ({:.0}) vs core ({:.0})",
            onset.formant.f[0],
            core.formant.f[0]
        );
        assert!(
            onset.formant.b[0] > core.formant.b[0] + 5.0,
            "stop-release onset B1 ({:.1}) should be slightly wider than core ({:.1})",
            onset.formant.b[0],
            core.formant.b[0]
        );

        // Intra-syllable phonation arc: soft adduction onset -> crisp modal core -> soft abduction offset.
        assert!(
            onset.tilt_db > core.tilt_db + 1.2,
            "onset adduction tilt ({:.2} dB) must exceed crisp core ({:.2} dB)",
            onset.tilt_db,
            core.tilt_db
        );
        assert!(
            offset.tilt_db > core.tilt_db + 1.4,
            "offset abduction tilt ({:.2} dB) must exceed crisp core ({:.2} dB)",
            offset.tilt_db,
            core.tilt_db
        );
    }

    #[test]
    fn glottalized_coda_stop_sculpts_glottal_reinforcement_and_silence_dip() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let make_seg = |phoneme: Phoneme,
                        phase: ArticulationPhase,
                        allophone: Allophone,
                        start_s: f32,
                        end_s: f32,
                        stress: f32| ScheduledPhoneme {
            phoneme,
            phase,
            allophone,
            start_s,
            end_s,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.25,
            clause_kind: ClauseKind::Statement,
            director: EventDirectorMod::neutral(),
        };

        // "button"-like sequence: /ʌ/ -> [ʔt̚] (Glottalized Closure) -> /n/
        let sched = vec![
            make_seg(
                Phoneme::Uh,
                ArticulationPhase::Normal,
                Allophone::Default,
                0.0,
                0.10,
                0.85,
            ),
            make_seg(
                Phoneme::T,
                ArticulationPhase::Closure,
                Allophone::Glottalized,
                0.10,
                0.16,
                0.4,
            ),
            make_seg(
                Phoneme::N,
                ArticulationPhase::Normal,
                Allophone::Default,
                0.16,
                0.25,
                0.35,
            ),
        ];
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let pre_vowel_end = track.sample_at(0.096);
        let glot_start = track.sample_at(0.100);
        let glot_peak = track.sample_at(0.136);

        assert!(
            pre_vowel_end.glottalization > 0.15,
            "vowel approaching [ʔt̚] should show pre-glottalization, got {:.2}",
            pre_vowel_end.glottalization
        );
        assert!((glot_start.glottalization - 0.88).abs() < 1e-3);
        assert!((glot_peak.glottalization - 0.88).abs() < 1e-3);
        assert!(glot_start.formant.af.abs() < 1e-6 && glot_peak.formant.af.abs() < 1e-6);
        assert!(glot_start.formant.ah.abs() < 1e-6 && glot_peak.formant.ah.abs() < 1e-6);
        assert!(
            glot_start.formant.av > 0.04 && glot_start.formant.av <= 0.085,
            "glottalized closure onset av should start near 0.08, got {:.4}",
            glot_start.formant.av
        );
        assert!(
            glot_peak.formant.av.abs() < 1e-6,
            "glottalized closure peak must dip cleanly to 0.0 silence, got {:.4}",
            glot_peak.formant.av
        );
        assert!(glot_peak.sharp_boundary);
    }

    #[test]
    fn lindblom_hh_centralizes_rapid_unstressed_vowels_and_hyperarticulates_nuclear_vowels() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let eval_triplet = |vowel: Phoneme| {
            let mk = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      is_nuclear_accent: bool| ScheduledPhoneme {
                phoneme,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s,
                end_s,
                stress,
                is_nuclear_accent,
                whisper: false,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s: 0.0,
                clause_end_s: 0.50,
                clause_kind: ClauseKind::Statement,
                director: EventDirectorMod::neutral(),
            };
            let sched = vec![
                mk(Phoneme::Silence, 0.00, 0.04, 0.0, false),
                mk(vowel, 0.04, 0.095, 0.25, false),
                mk(Phoneme::Silence, 0.095, 0.135, 0.0, false),
                mk(vowel, 0.135, 0.275, 0.70, false),
                mk(Phoneme::Silence, 0.275, 0.315, 0.0, false),
                mk(vowel, 0.315, 0.455, 0.92, true),
                mk(Phoneme::Silence, 0.455, 0.495, 0.0, false),
            ];
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
            let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);
            (
                track.sample_at(f32::midpoint(0.04, 0.095)).formant,
                track.sample_at(f32::midpoint(0.135, 0.275)).formant,
                track.sample_at(f32::midpoint(0.315, 0.455)).formant,
            )
        };

        // High front /i/ (`[270, 2290]`): short unstressed centralizes toward [500, 1500],
        // stressed (`0.70`) stays exact with 0% undershoot, nuclear expands outward.
        let canon_ee = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        let (unstr_ee, stress_ee, nuc_ee) = eval_triplet(Phoneme::Ee);
        assert!(
            unstr_ee.f[0] > canon_ee.f[0] + 15.0 && unstr_ee.f[1] < canon_ee.f[1] - 50.0,
            "rapid unstressed /i/ must centralize toward [500, 1500]: unstr=({:.1},{:.1}), canon=({:.1},{:.1})",
            unstr_ee.f[0],
            unstr_ee.f[1],
            canon_ee.f[0],
            canon_ee.f[1]
        );
        assert!(
            (stress_ee.f[0] - canon_ee.f[0]).abs() < 3.0
                && (stress_ee.f[1] - canon_ee.f[1]).abs() < 5.0,
            "stressed /i/ must never undershoot: got=({:.1},{:.1}), canon=({:.1},{:.1})",
            stress_ee.f[0],
            stress_ee.f[1],
            canon_ee.f[0],
            canon_ee.f[1]
        );
        assert!(
            nuc_ee.f[0] < canon_ee.f[0] - 4.0 && nuc_ee.f[1] > canon_ee.f[1] + 15.0,
            "nuclear-focused /i/ must expand away from [500, 1500]: nuc=({:.1},{:.1}), canon=({:.1},{:.1})",
            nuc_ee.f[0],
            nuc_ee.f[1],
            canon_ee.f[0],
            canon_ee.f[1]
        );

        // Open back /ɑ/ (`[730, 1090]`): rapid unstressed centralizes, nuclear expands outward.
        let (unstr_ah, stress_ah, nuc_ah) = eval_triplet(Phoneme::Ah);
        assert!(
            unstr_ah.f[0] < stress_ah.f[0] - 15.0 && unstr_ah.f[1] > stress_ah.f[1] + 25.0,
            "rapid unstressed /a/ must centralize toward [500, 1500]: unstr=({:.1},{:.1}), stress=({:.1},{:.1})",
            unstr_ah.f[0],
            unstr_ah.f[1],
            stress_ah.f[0],
            stress_ah.f[1]
        );
        assert!(
            nuc_ah.f[0] > stress_ah.f[0] + 4.0 && nuc_ah.f[1] < stress_ah.f[1] - 8.0,
            "nuclear /a/ must expand F1 up and F2 down away from [500, 1500]: nuc=({:.1},{:.1}), stress=({:.1},{:.1})",
            nuc_ah.f[0],
            nuc_ah.f[1],
            stress_ah.f[0],
            stress_ah.f[1]
        );
    }

    #[test]
    fn hombert_consonantal_f0_microprosody_perturbs_vowel_onset_cleanly() {
        use crate::prosody::{ClauseKind, EventDirectorMod};
        use crate::qta::PitchTarget;

        let profile = SpeakerProfile::neutral_male();
        let flat_qta = QtaContour::from_targets(
            vec![PitchTarget {
                start_s: 0.0,
                end_s: 0.30,
                slope_st_per_s: 0.0,
                intercept_st: 0.0,
                lambda_hz: 24.0,
            }],
            0.0,
        );
        let make_cv = |cons: Phoneme| {
            let mk = |phoneme: Phoneme, start_s: f32, end_s: f32, stress: f32| ScheduledPhoneme {
                phoneme,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s,
                end_s,
                stress,
                is_nuclear_accent: false,
                whisper: false,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s: 0.0,
                clause_end_s: 0.24,
                clause_kind: ClauseKind::Statement,
                director: EventDirectorMod::neutral(),
            };
            let sched = vec![mk(cons, 0.0, 0.08, 0.3), mk(Phoneme::Ah, 0.08, 0.24, 0.85)];
            GlottisTrack::compile(&sched, &flat_qta, &profile, None, DEFAULT_TRACK_HOP_S)
        };

        let tr_m = make_cv(Phoneme::M);
        let tr_v = make_cv(Phoneme::V);
        let tr_f = make_cv(Phoneme::F);
        let onset_t = 0.082_f32;
        let settled_t = 0.130_f32;
        let f0_m_on = tr_m.sample_at(onset_t).f0_hz;
        let v_dip_st = 12.0 * (tr_v.sample_at(onset_t).f0_hz / f0_m_on).log2();
        let f_lift_st = 12.0 * (tr_f.sample_at(onset_t).f0_hz / f0_m_on).log2();
        assert!(
            (v_dip_st - (-0.42)).abs() < 0.08,
            "voiced obstruent onset must dip ~-0.45 st at t+2ms, got {v_dip_st:.3} st"
        );
        assert!(
            (f_lift_st - 1.10).abs() < 0.10,
            "voiceless obstruent onset must lift ~+1.15 st at t+2ms, got {f_lift_st:.3} st"
        );
        assert!(
            (tr_v.sample_at(settled_t).f0_hz - tr_m.sample_at(settled_t).f0_hz).abs() < 0.1,
            "voiced obstruent depression must decay cleanly after 35 ms"
        );
    }

    #[test]
    fn subglottal_pressure_arcs_modulate_syllable_stress_and_phrase_final_decay() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let mk_seg = |phoneme: Phoneme, start_s: f32, end_s: f32, stress: f32| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.68,
            clause_kind: ClauseKind::Statement,
            director: EventDirectorMod::neutral(),
        };
        let phrase_sched = vec![
            mk_seg(Phoneme::M, 0.00, 0.06, 0.30),
            mk_seg(Phoneme::Ah, 0.06, 0.20, 0.85),
            mk_seg(Phoneme::N, 0.20, 0.26, 0.30),
            mk_seg(Phoneme::M, 0.26, 0.32, 0.30),
            mk_seg(Phoneme::Ih, 0.32, 0.40, 0.25),
            mk_seg(Phoneme::N, 0.40, 0.46, 0.30),
            mk_seg(Phoneme::M, 0.46, 0.52, 0.30),
            mk_seg(Phoneme::Ah, 0.52, 0.66, 0.85),
            mk_seg(Phoneme::Silence, 0.66, 0.72, 0.0),
        ];
        let phrase_qta = build_qta_targets_from_scheduled(&phrase_sched, &profile.habits);
        let phrase_track = GlottisTrack::compile(
            &phrase_sched,
            &phrase_qta,
            &profile,
            None,
            DEFAULT_TRACK_HOP_S,
        );

        let p_early_stressed = phrase_track.sample_at(0.13).lung_pressure_pa;
        let p_mid_unstressed = phrase_track.sample_at(0.36).lung_pressure_pa;
        let p_final_stressed = phrase_track.sample_at(0.62).lung_pressure_pa;
        let p_silence = phrase_track.sample_at(0.70).lung_pressure_pa;

        assert!(
            p_early_stressed > p_mid_unstressed + 300.0,
            "stressed syllable swell ({p_early_stressed:.1} Pa) must exceed relaxed unstressed glide ({p_mid_unstressed:.1} Pa)"
        );
        assert!(
            p_final_stressed < p_early_stressed - 150.0 && p_final_stressed > 450.0,
            "phrase-final subglottal pressure ({p_final_stressed:.1} Pa) must taper smoothly below early stressed level ({p_early_stressed:.1} Pa)"
        );
        assert!(
            p_silence.abs() < 1e-6,
            "silence frames must remain at 0 Pa, got {p_silence:.2}"
        );
    }

    #[test]
    fn monotone_cubic_sample_at_is_smooth_and_overshoot_free() {
        let hop = DEFAULT_TRACK_HOP_S;
        let step_vals = [100.0_f32, 100.0, 100.0, 220.0, 220.0, 220.0];
        let mut frames = Vec::with_capacity(step_vals.len());
        for (i, &v) in step_vals.iter().enumerate() {
            let mut fr = TrackFrame {
                time_s: (i as f32) * hop,
                f0_hz: v,
                ..TrackFrame::default()
            };
            fr.formant.f[1] = 1000.0 + (v - 100.0) * 5.0;
            frames.push(fr);
        }
        let track = GlottisTrack {
            hop_s: hop,
            duration_s: (step_vals.len() as f32) * hop,
            frames,
        };

        // Sample densely across the step: strictly bounded in [100, 220] with zero overshoot and
        // smooth cubic S-curve transition (nonzero curvature vs linear midpoint).
        let mut prev_f0 = 100.0_f32;
        for step in 0..=100 {
            let t = (step as f32) * (track.duration_s / 100.0);
            let s = track.sample_at(t);
            assert!(
                (100.0..=220.0).contains(&s.f0_hz),
                "monotone cubic must never overshoot [100, 220]: got {}",
                s.f0_hz
            );
            assert!(
                s.f0_hz >= prev_f0 - 1e-5,
                "step interpolation must remain monotonic: prev={prev_f0}, cur={}",
                s.f0_hz
            );
            prev_f0 = s.f0_hz;
        }

        // On a smooth sine wave, monotone cubic beats piecewise-linear error cleanly at midpoints.
        let n_sin = 40usize;
        let sin_frames: Vec<TrackFrame> = (0..n_sin)
            .map(|i| {
                let phase = (i as f32) * 0.28;
                TrackFrame {
                    time_s: (i as f32) * hop,
                    f0_hz: 150.0 + 30.0 * phase.sin(),
                    ..TrackFrame::default()
                }
            })
            .collect();
        let sin_track = GlottisTrack {
            hop_s: hop,
            duration_s: (n_sin as f32) * hop,
            frames: sin_frames,
        };
        let mut cubic_err = 0.0_f32;
        let mut linear_err = 0.0_f32;
        for i in 4..(n_sin - 5) {
            let t_mid = ((i as f32) + 0.5) * hop;
            let exact = 150.0 + 30.0 * (((i as f32) + 0.5) * 0.28).sin();
            let cubic_val = sin_track.sample_at(t_mid).f0_hz;
            let linear_val =
                f32::midpoint(sin_track.frames[i].f0_hz, sin_track.frames[i + 1].f0_hz);
            cubic_err += (cubic_val - exact).abs();
            linear_err += (linear_val - exact).abs();
        }
        assert!(
            cubic_err < linear_err * 0.35,
            "monotone cubic error ({cubic_err:.4}) must be far smaller than piecewise-linear ({linear_err:.4})"
        );
    }

    #[test]
    fn task_dynamics_anticipatory_velum_and_lip_rounding_start_early() {
        use crate::prosody::{PhonemeEvent, Utterance};

        let profile = SpeakerProfile::neutral_male();

        // 1. Anticipatory velum opening: `velum_open` rises measurably >= 50 ms before `/n/` onset,
        //    and lingers smoothly into a following vowel.
        let nasal_utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.16),
                PhonemeEvent::with_duration(Phoneme::N, 0.45, 0.08),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.14),
            ],
            is_question: false,
        };
        let nasal_sched = schedule_utterance(&nasal_utt, &profile.habits);
        let nasal_qta = build_qta_targets_from_scheduled(&nasal_sched, &profile.habits);
        let nasal_track = GlottisTrack::compile(
            &nasal_sched,
            &nasal_qta,
            &profile,
            None,
            DEFAULT_TRACK_HOP_S,
        );
        let n_seg = nasal_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::N)
            .expect("/n/");
        let vel_early = nasal_track
            .sample_at(n_seg.start_s - 0.130)
            .formant
            .velum_open;
        let vel_55ms_pre = nasal_track
            .sample_at(n_seg.start_s - 0.055)
            .formant
            .velum_open;
        let vel_15ms_post = nasal_track
            .sample_at(n_seg.end_s + 0.015)
            .formant
            .velum_open;
        assert!(
            vel_early < 0.01 && vel_55ms_pre > 0.06,
            "velum must start opening >= 50 ms before /n/ onset: -130ms={vel_early:.3}, -55ms={vel_55ms_pre:.3}"
        );
        assert!(
            vel_15ms_post > 0.10,
            "velum carryover should linger smoothly into following vowel: +15ms={vel_15ms_post:.3}"
        );

        // 2. Anticipatory lip rounding: `/s/` and vowel tail preceding `/u/` lower F2 and F3
        //    compared to the identical carrier preceding unrounded `/i/`.
        let make_round_probe = |target_v: Phoneme| {
            let utt = Utterance {
                events: vec![
                    PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.14),
                    PhonemeEvent::with_duration(Phoneme::S, 0.40, 0.06),
                    PhonemeEvent::with_duration(target_v, 0.85, 0.14),
                ],
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &profile.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
            let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);
            (sched, track)
        };
        let (round_sched, round_track) = make_round_probe(Phoneme::Oo);
        let (spread_sched, spread_track) = make_round_probe(Phoneme::Ee);
        let s_before_round = round_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::S)
            .expect("s before u");
        let s_before_spread = spread_sched
            .iter()
            .find(|e| e.phoneme == Phoneme::S)
            .expect("s before i");
        let form_round = round_track
            .sample_at(f32::midpoint(s_before_round.start_s, s_before_round.end_s))
            .formant;
        let form_spread = spread_track
            .sample_at(f32::midpoint(
                s_before_spread.start_s,
                s_before_spread.end_s,
            ))
            .formant;
        assert!(
            form_round.f[1] < form_spread.f[1] - 60.0 && form_round.f[2] < form_spread.f[2] - 80.0,
            "anticipatory lip rounding before /u/ must lower F2/F3 across preceding /s/: u=({:.0},{:.0}), i=({:.0},{:.0})",
            form_round.f[1],
            form_round.f[2],
            form_spread.f[1],
            form_spread.f[2]
        );
    }

    #[test]
    fn lofqvist_pre_voiceless_abduction_and_creak_onset_track_speaking_habits() {
        use crate::prosody::{PhonemeEvent, Utterance};

        let utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::M, 0.35, 0.06),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.16),
                PhonemeEvent::with_duration(Phoneme::S, 0.45, 0.09),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.14),
            ],
            is_question: false,
        };

        let mut no_abd = SpeakerProfile::neutral_male();
        no_abd.habits.abduction_anticipation = 0.0;
        let mut strong_abd = SpeakerProfile::neutral_male();
        strong_abd.habits.abduction_anticipation = 0.85;

        let sched = schedule_utterance(&utt, &strong_abd.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &strong_abd.habits);
        let track_none = GlottisTrack::compile(&sched, &qta, &no_abd, None, DEFAULT_TRACK_HOP_S);
        let track_strong =
            GlottisTrack::compile(&sched, &qta, &strong_abd, None, DEFAULT_TRACK_HOP_S);

        let s_seg = sched.iter().find(|e| e.phoneme == Phoneme::S).expect("/s/");
        let probe_12ms = s_seg.start_s - 0.012;
        let probe_26ms = s_seg.start_s - 0.026;
        let fr_none = track_none.sample_at(probe_12ms);
        let fr_strong_12 = track_strong.sample_at(probe_12ms);
        let fr_strong_26 = track_strong.sample_at(probe_26ms);

        assert!(
            fr_none.oq < 1e-4 && fr_strong_12.oq > 0.52 && fr_strong_12.oq > fr_strong_26.oq,
            "Löfqvist pre-voiceless abduction must smoothly open OQ in final 30 ms before /s/: none={:.3}, -26ms={:.3}, -12ms={:.3}",
            fr_none.oq,
            fr_strong_26.oq,
            fr_strong_12.oq
        );
        assert!(
            fr_strong_12.tilt_db > fr_none.tilt_db + 1.5,
            "Löfqvist abduction must soften tilt_db before /s/: strong={:.2} dB, none={:.2} dB",
            fr_strong_12.tilt_db,
            fr_none.tilt_db
        );
        assert!(
            fr_strong_12.formant.ah > fr_none.formant.ah + 0.01,
            "Löfqvist abduction must add delicate breathy aspiration taper before /s/: strong={:.4}, none={:.4}",
            fr_strong_12.formant.ah,
            fr_none.formant.ah
        );

        // Personal `phrase_final_creak_onset`: 0.60 starts glottalization well before 0.90.
        let mut early_creak = SpeakerProfile::neutral_male();
        early_creak.habits.fry_tendency = 0.40;
        early_creak.habits.phrase_final_creak_onset = 0.60;
        let mut late_creak = early_creak.clone();
        late_creak.habits.phrase_final_creak_onset = 0.90;

        let tr_early = GlottisTrack::compile(&sched, &qta, &early_creak, None, DEFAULT_TRACK_HOP_S);
        let tr_late = GlottisTrack::compile(&sched, &qta, &late_creak, None, DEFAULT_TRACK_HOP_S);
        let t_75 = sched.last().expect("last").end_s * 0.78;
        assert!(
            tr_early.sample_at(t_75).glottalization > tr_late.sample_at(t_75).glottalization + 0.05,
            "earlier phrase_final_creak_onset must engage creak earlier in the clause"
        );
    }

    #[test]
    fn half_ms_compile_scales_linearly_on_long_four_second_sentence() {
        let profile = SpeakerProfile::neutral_male();
        let text = "The morning sun rose slowly over the quiet green valley while clear water \
                    flowed gently past the ancient stone bridge into the bright open meadow today.";
        let utt = text_to_utterance(text);
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        assert!(
            track.duration_s >= 3.5 && track.frames.len() >= 7_000,
            "expected multi-second 0.5 ms track (>= 7000 frames), got {} frames ({:.2} s)",
            track.frames.len(),
            track.duration_s
        );
        for fr in &track.frames {
            assert!(fr.f0_hz.is_finite() && fr.formant.f[0].is_finite() && fr.tilt_db.is_finite());
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn prominence_coupling_and_rime_rhotic_dark_l_coarticulation_work_cleanly() {
        use crate::prosody::{ClauseKind, EventDirectorMod, PhonemeEvent, Utterance};

        let profile = SpeakerProfile::neutral_male();

        // (a) Unified prominence + affective coupling: high-prominence ContrastTarget gets
        //     brighter spectral tilt, firmer OQ, expanded Lindblom F2, and higher lung pressure
        //     than a Parenthetical aside.
        let mk_seg = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      director: EventDirectorMod| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 1.00,
            clause_kind: ClauseKind::Statement,
            director,
        };

        let mut contrast_dir = EventDirectorMod::neutral();
        contrast_dir.discourse_melody = DiscourseMelody::ContrastTarget;
        contrast_dir.prominence = 1.30;
        contrast_dir.effort = 0.72;

        let mut aside_dir = EventDirectorMod::neutral();
        aside_dir.discourse_melody = DiscourseMelody::Parenthetical;
        aside_dir.prominence = 0.30;
        aside_dir.effort = 0.32;

        let sched_prom = vec![
            mk_seg(
                Phoneme::Silence,
                0.00,
                0.04,
                0.0,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ee, 0.04, 0.18, 0.65, contrast_dir),
            mk_seg(
                Phoneme::Silence,
                0.18,
                0.22,
                0.0,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ee, 0.22, 0.36, 0.65, EventDirectorMod::neutral()),
            mk_seg(
                Phoneme::Silence,
                0.36,
                0.40,
                0.0,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ee, 0.40, 0.54, 0.65, aside_dir),
            mk_seg(
                Phoneme::Silence,
                0.54,
                0.60,
                0.0,
                EventDirectorMod::neutral(),
            ),
        ];
        let qta_prom = build_qta_targets_from_scheduled(&sched_prom, &profile.habits);
        let track_prom =
            GlottisTrack::compile(&sched_prom, &qta_prom, &profile, None, DEFAULT_TRACK_HOP_S);

        let contrast_fr = track_prom.sample_at(f32::midpoint(0.04, 0.18));
        let neutral_fr = track_prom.sample_at(f32::midpoint(0.22, 0.36));
        let aside_fr = track_prom.sample_at(f32::midpoint(0.40, 0.54));

        assert!(
            contrast_fr.tilt_db < neutral_fr.tilt_db - 0.4
                && aside_fr.tilt_db > neutral_fr.tilt_db + 1.4,
            "tilt_db must brighten on ContrastTarget ({:.2}) and soften on Parenthetical ({:.2}) vs neutral ({:.2})",
            contrast_fr.tilt_db,
            aside_fr.tilt_db,
            neutral_fr.tilt_db
        );
        assert!(
            contrast_fr.oq > 0.0 && aside_fr.oq > 0.0 && contrast_fr.oq < aside_fr.oq - 0.025,
            "OQ must firm on ContrastTarget ({:.3}) and open on Parenthetical ({:.3})",
            contrast_fr.oq,
            aside_fr.oq
        );
        assert!(
            contrast_fr.lung_pressure_pa > aside_fr.lung_pressure_pa + 180.0,
            "lung pressure must rise on ContrastTarget ({:.1} Pa) over Parenthetical ({:.1} Pa)",
            contrast_fr.lung_pressure_pa,
            aside_fr.lung_pressure_pa
        );
        assert!(
            contrast_fr.formant.f[1] > aside_fr.formant.f[1] + 60.0,
            "Lindblom H&H must expand /i/ F2 on ContrastTarget ({:.0}) over Parenthetical ({:.0})",
            contrast_fr.formant.f[1],
            aside_fr.formant.f[1]
        );

        // (b) Pre-/r/ rhotic anticipation lowers F3 progressively across the second half of /a/.
        let compile_rime = |vowel: Phoneme, coda: Phoneme| {
            let utt = Utterance {
                events: vec![
                    PhonemeEvent::with_duration(Phoneme::M, 0.35, 0.06),
                    PhonemeEvent::with_duration(vowel, 0.85, 0.16),
                    PhonemeEvent::with_duration(coda, 0.40, 0.09),
                ],
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &profile.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
            let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);
            (sched, track)
        };

        let (rhotic_sched, rhotic_track) = compile_rime(Phoneme::Ah, Phoneme::R);
        let (plain_ah_sched, plain_ah_track) = compile_rime(Phoneme::Ah, Phoneme::N);
        let rhotic_vowel = &rhotic_sched[1];
        let plain_ah_vowel = &plain_ah_sched[1];
        let rhotic_dur = rhotic_vowel.end_s - rhotic_vowel.start_s;
        let rhotic_f3_early = rhotic_track
            .sample_at(rhotic_vowel.start_s + rhotic_dur * 0.25)
            .formant
            .f[2];
        let rhotic_f3_mid = rhotic_track
            .sample_at(rhotic_vowel.start_s + rhotic_dur * 0.68)
            .formant
            .f[2];
        let rhotic_f3_late = rhotic_track
            .sample_at(rhotic_vowel.start_s + rhotic_dur * 0.92)
            .formant
            .f[2];
        let plain_ah_f3 = plain_ah_track
            .sample_at(plain_ah_vowel.start_s + rhotic_dur * 0.92)
            .formant
            .f[2];
        assert!(
            rhotic_f3_early > rhotic_f3_mid + 50.0 && rhotic_f3_mid > rhotic_f3_late + 100.0,
            "pre-/r/ vowel F3 must fall progressively across second half: early={rhotic_f3_early:.0}, mid={rhotic_f3_mid:.0}, late={rhotic_f3_late:.0}"
        );
        assert!(
            rhotic_f3_late < plain_ah_f3 - 250.0,
            "pre-/r/ vowel F3 ({rhotic_f3_late:.0}) must sit well below non-rhotic /n/ control ({plain_ah_f3:.0})"
        );

        // (c) Pre-dark-/l/ velarization lowers F2 progressively across the final 55% of /i/.
        let (dark_l_sched, dark_l_track) = compile_rime(Phoneme::Ee, Phoneme::L);
        let (nasal_ee_sched, nasal_ee_track) = compile_rime(Phoneme::Ee, Phoneme::N);
        assert_eq!(dark_l_sched[2].allophone, Allophone::DarkL);
        let dark_l_vowel = &dark_l_sched[1];
        let nasal_ee_vowel = &nasal_ee_sched[1];
        let dark_l_dur = dark_l_vowel.end_s - dark_l_vowel.start_s;
        let dark_l_f2_early = dark_l_track
            .sample_at(dark_l_vowel.start_s + dark_l_dur * 0.25)
            .formant
            .f[1];
        let dark_l_f2_mid = dark_l_track
            .sample_at(dark_l_vowel.start_s + dark_l_dur * 0.70)
            .formant
            .f[1];
        let dark_l_f2_late = dark_l_track
            .sample_at(dark_l_vowel.start_s + dark_l_dur * 0.92)
            .formant
            .f[1];
        let nasal_ee_f2 = nasal_ee_track
            .sample_at(nasal_ee_vowel.start_s + dark_l_dur * 0.92)
            .formant
            .f[1];
        assert!(
            dark_l_f2_early > dark_l_f2_mid + 80.0 && dark_l_f2_mid > dark_l_f2_late + 150.0,
            "pre-dark-/l/ vowel F2 must fall progressively across final 55%: early={dark_l_f2_early:.0}, mid={dark_l_f2_mid:.0}, late={dark_l_f2_late:.0}"
        );
        assert!(
            dark_l_f2_late < nasal_ee_f2 - 200.0,
            "pre-dark-/l/ vowel F2 ({dark_l_f2_late:.0}) must sit well below /n/ control ({nasal_ee_f2:.0})"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn affective_effort_swings_studio_breath_and_clause_final_release_behave_physically() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let base_oq = fant_baseline_oq(profile.habits.glottal_rd);

        let mk_seg = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      clause_end_s: f32,
                      director: EventDirectorMod| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s,
            clause_kind: ClauseKind::Statement,
            director,
        };

        // 1. Calm (`effort = 0.30`) vs neutral (`0.50`) vs intense (`0.75`) swings shift
        //    `tilt_db`, `oq`, `formant.ah`, and `lung_pressure_pa` while preserving exact
        //    neutral invariance at `effort == 0.50 && prominence == 0.75 && Normal`.
        let compile_effort = |effort: f32| {
            let mut dir = EventDirectorMod::neutral();
            dir.effort = effort;
            let sched = vec![
                mk_seg(
                    Phoneme::Silence,
                    0.00,
                    0.04,
                    0.0,
                    0.40,
                    EventDirectorMod::neutral(),
                ),
                mk_seg(Phoneme::Ee, 0.04, 0.22, 0.65, 0.40, dir),
                mk_seg(
                    Phoneme::Silence,
                    0.22,
                    0.26,
                    0.0,
                    0.40,
                    EventDirectorMod::neutral(),
                ),
            ];
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
            let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);
            track.sample_at(f32::midpoint(0.04, 0.22))
        };

        let calm_fr = compile_effort(0.30);
        let neutral_fr = compile_effort(0.50);
        let intense_fr = compile_effort(0.75);

        // Exact neutral invariance: no OQ override and zero added calm aspiration.
        assert!(
            neutral_fr.oq.abs() < 1e-6 && neutral_fr.formant.ah.abs() < 1e-6,
            "neutral effort=0.50 must stay invariant: oq={:.4}, ah={:.4}",
            neutral_fr.oq,
            neutral_fr.formant.ah
        );
        // Calm clause warms tilt (+2.4..+4.2 dB), opens OQ (+0.045), adds velvety ah, lowers Pa (-16..22%).
        assert!(
            calm_fr.tilt_db > neutral_fr.tilt_db + 3.4
                && calm_fr.tilt_db < neutral_fr.tilt_db + 4.5,
            "calm effort=0.30 must add ~+4.2 dB tilt: calm={:.2}, neutral={:.2}",
            calm_fr.tilt_db,
            neutral_fr.tilt_db
        );
        assert!(
            calm_fr.oq > base_oq + 0.035,
            "calm effort=0.30 must open OQ ~+0.045 above base ({base_oq:.3}), got {:.3}",
            calm_fr.oq
        );
        assert!(
            calm_fr.formant.ah > 0.035 && calm_fr.formant.ah < 0.06,
            "calm effort=0.30 must add velvety breath ah (~0.045), got {:.4}",
            calm_fr.formant.ah
        );
        let calm_p_ratio = calm_fr.lung_pressure_pa / neutral_fr.lung_pressure_pa.max(1.0);
        assert!(
            (0.75..=0.84).contains(&calm_p_ratio),
            "calm effort=0.30 must drop lung pressure -16..22%, got ratio={calm_p_ratio:.3}"
        );
        // Intense clause brightens tilt, firms OQ (-0.035), and swells lung pressure (+18..26%).
        assert!(
            intense_fr.tilt_db < neutral_fr.tilt_db - 0.5,
            "intense effort=0.75 must brighten tilt: intense={:.2}, neutral={:.2}",
            intense_fr.tilt_db,
            neutral_fr.tilt_db
        );
        assert!(
            intense_fr.oq > 0.0 && intense_fr.oq < base_oq - 0.025,
            "intense effort=0.75 must firm OQ ~-0.035 below base ({base_oq:.3}), got {:.3}",
            intense_fr.oq
        );
        let intense_p_ratio = intense_fr.lung_pressure_pa / neutral_fr.lung_pressure_pa.max(1.0);
        assert!(
            (1.18..=1.30).contains(&intense_p_ratio),
            "intense effort=0.75 must swell lung pressure +18..26%, got ratio={intense_p_ratio:.3}"
        );

        // 2. Warm studio `Phoneme::Breath` shaping: open-pharynx `[650, 1250, 2500]` cavity,
        //    zero av/af, and smooth `sin²(π u)` ah peak near `0.048 * 0.6825 ≈ 0.0328`.
        let breath_sched = vec![mk_seg(
            Phoneme::Breath,
            0.00,
            0.19,
            0.35,
            0.19,
            EventDirectorMod::neutral(),
        )];
        let breath_qta = build_qta_targets_from_scheduled(&breath_sched, &profile.habits);
        let breath_track = GlottisTrack::compile(
            &breath_sched,
            &breath_qta,
            &profile,
            None,
            DEFAULT_TRACK_HOP_S,
        );
        let br_mid = breath_track.sample_at(0.095);
        let br_edge = breath_track.sample_at(0.004);
        assert!(
            (br_mid.formant.f[0] - 650.0).abs() < 1.0
                && (br_mid.formant.f[1] - 1250.0).abs() < 1.0
                && (br_mid.formant.f[2] - 2500.0).abs() < 1.0,
            "studio breath must use warm open-pharynx [650, 1250, 2500], got [{:.1}, {:.1}, {:.1}]",
            br_mid.formant.f[0],
            br_mid.formant.f[1],
            br_mid.formant.f[2]
        );
        assert!(
            br_mid.formant.av.abs() < 1e-6 && br_mid.formant.af.abs() < 1e-6,
            "studio breath must keep av=0 and af=0"
        );
        assert!(
            (br_mid.formant.ah - 0.03276).abs() < 0.002 && br_edge.formant.ah < 0.002,
            "studio breath ah must follow smooth sin^2 envelope: mid={:.4}, edge={:.4}",
            br_mid.formant.ah,
            br_edge.formant.ah
        );

        // 3. Clause-final vowel/sonorant breathy release tail (`~72 ms` before a real clause pause)
        //    blooms OQ, warm tilt, and exhale air cleanly without disturbing the mid-vowel core.
        let tail_sched = vec![
            mk_seg(
                Phoneme::M,
                0.00,
                0.06,
                0.30,
                0.38,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Ah,
                0.06,
                0.28,
                0.85,
                0.38,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::N,
                0.28,
                0.38,
                0.35,
                0.38,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Silence,
                0.38,
                0.68,
                0.0,
                0.38,
                EventDirectorMod::neutral(),
            ),
        ];
        let tail_qta = build_qta_targets_from_scheduled(&tail_sched, &profile.habits);
        let tail_track =
            GlottisTrack::compile(&tail_sched, &tail_qta, &profile, None, DEFAULT_TRACK_HOP_S);
        let core_fr = tail_track.sample_at(0.17);
        let tail_fr = tail_track.sample_at(0.372);
        assert!(
            core_fr.oq.abs() < 1e-5 && core_fr.formant.ah.abs() < 1e-5,
            "mid-vowel core must remain crisp and undisturbed: oq={:.4}, ah={:.4}",
            core_fr.oq,
            core_fr.formant.ah
        );
        assert!(
            tail_fr.oq > base_oq + 0.055
                && tail_fr.tilt_db > core_fr.tilt_db + 2.0
                && tail_fr.formant.ah > 0.04,
            "clause-final sonorant tail must bloom OQ, tilt, and exhale air: oq={:.3}, tilt={:.2} (core {:.2}), ah={:.4}",
            tail_fr.oq,
            tail_fr.tilt_db,
            core_fr.tilt_db,
            tail_fr.formant.ah
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn ballistic_vowel_arc_peaks_early_tapers_smoothly_and_leaves_single_probe_clean() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let base_oq = fant_baseline_oq(profile.habits.glottal_rd);
        let mk_seg = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      clause_end_s: f32,
                      director: EventDirectorMod| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s,
            clause_kind: ClauseKind::Statement,
            director,
        };

        // 1. Multi-segment spoken utterance: vowel peaks early around `u ≈ 0.30` and tapers
        //    continuously across `u ≈ 0.90` in lung pressure, `av`, warm tilt, and decaying `OQ`.
        let mut prom_dir = EventDirectorMod::neutral();
        prom_dir.prominence = 0.92;
        let sched = vec![
            mk_seg(
                Phoneme::M,
                0.00,
                0.06,
                0.30,
                0.54,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ah, 0.06, 0.24, 0.90, 0.54, prom_dir),
            mk_seg(
                Phoneme::N,
                0.24,
                0.30,
                0.30,
                0.54,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::M,
                0.30,
                0.36,
                0.30,
                0.54,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Ee,
                0.36,
                0.54,
                0.85,
                0.54,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Silence,
                0.54,
                0.60,
                0.0,
                0.54,
                EventDirectorMod::neutral(),
            ),
        ];
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let ah_dur = 0.18_f32;
        let early_fr = track.sample_at(0.06 + ah_dur * 0.04);
        let peak_fr = track.sample_at(0.06 + ah_dur * 0.30);
        let late_fr = track.sample_at(0.06 + ah_dur * 0.90);

        assert!(
            peak_fr.lung_pressure_pa > early_fr.lung_pressure_pa + 100.0
                && peak_fr.lung_pressure_pa > late_fr.lung_pressure_pa + 200.0,
            "ballistic lung pressure must bloom early (u=0.30: {:.1} Pa) over onset ({:.1} Pa) and taper at tail (u=0.90: {:.1} Pa)",
            peak_fr.lung_pressure_pa,
            early_fr.lung_pressure_pa,
            late_fr.lung_pressure_pa
        );
        assert!(
            peak_fr.formant.av > early_fr.formant.av + 0.05
                && peak_fr.formant.av > late_fr.formant.av + 0.10,
            "ballistic av must peak early ({:.3}) and decay cleanly ({:.3} -> {:.3})",
            peak_fr.formant.av,
            early_fr.formant.av,
            late_fr.formant.av
        );
        assert!(
            late_fr.tilt_db > peak_fr.tilt_db + 0.7,
            "ballistic tail tilt_db ({:.2}) must warm smoothly over early peak ({:.2})",
            late_fr.tilt_db,
            peak_fr.tilt_db
        );
        assert!(
            peak_fr.oq.abs() < 1e-5 && late_fr.oq > base_oq + 0.012,
            "ballistic OQ must keep peak crisp ({:.4}) and softly open on tail ({:.4}, base={base_oq:.3})",
            peak_fr.oq,
            late_fr.oq
        );

        // 2. Single-phoneme calibration probe (`scheduled.len() <= 2`) stays flat and clean.
        let probe_sched = vec![
            mk_seg(
                Phoneme::Breath,
                0.00,
                0.06,
                0.35,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Ee,
                0.06,
                0.36,
                0.85,
                1.20,
                EventDirectorMod::neutral(),
            ),
        ];
        let probe_qta = build_qta_targets_from_scheduled(&probe_sched, &profile.habits);
        let probe_track = GlottisTrack::compile(
            &probe_sched,
            &probe_qta,
            &profile,
            None,
            DEFAULT_TRACK_HOP_S,
        );
        let probe_early = probe_track.sample_at(0.06 + 0.30 * 0.30);
        let probe_mid = probe_track.sample_at(0.06 + 0.30 * 0.50);
        let probe_late = probe_track.sample_at(0.06 + 0.30 * 0.90);
        let canon_ee = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        assert!(
            (probe_early.lung_pressure_pa - probe_late.lung_pressure_pa).abs() < 60.0
                && (probe_early.formant.av - probe_late.formant.av).abs() < 0.08,
            "single-phoneme calibration probe must bypass ballistic arc: p={:.1}->{:.1}, av={:.4}->{:.4}",
            probe_early.lung_pressure_pa,
            probe_late.lung_pressure_pa,
            probe_early.formant.av,
            probe_late.formant.av
        );
        assert!(
            probe_early.oq.abs() < 1e-5 && probe_late.oq.abs() < 1e-5,
            "single-phoneme calibration probe OQ must stay neutral: early={:.4}, late={:.4}",
            probe_early.oq,
            probe_late.oq
        );
        assert!(
            (probe_mid.formant.f[1] - canon_ee.f[1]).abs() < 5.0,
            "calibration probe /i/ F2 must stay near canonical {:.0}, got {:.0}",
            canon_ee.f[1],
            probe_mid.formant.f[1]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn conversational_function_word_reduction_softens_pressure_av_formants_and_opens_glottis() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let base_oq = fant_baseline_oq(profile.habits.glottal_rd);
        let mk_seg = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      is_nuclear_accent: bool,
                      director: EventDirectorMod| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.90,
            clause_kind: ClauseKind::Statement,
            director,
        };

        let mut content_dir = EventDirectorMod::neutral();
        content_dir.prominence = 0.92;

        let mut fn_dir = EventDirectorMod::neutral();
        fn_dir.is_function_word = true;
        fn_dir.prominence = 0.20;

        let mut nuclear_fn_dir = EventDirectorMod::neutral();
        nuclear_fn_dir.is_function_word = true;
        nuclear_fn_dir.prominence = 0.90;

        let sched = vec![
            mk_seg(
                Phoneme::Silence,
                0.00,
                0.04,
                0.0,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ee, 0.04, 0.18, 0.85, false, content_dir),
            mk_seg(
                Phoneme::Silence,
                0.18,
                0.22,
                0.0,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ee, 0.22, 0.34, 0.22, false, fn_dir),
            mk_seg(
                Phoneme::Silence,
                0.34,
                0.38,
                0.0,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ee, 0.38, 0.52, 0.85, true, nuclear_fn_dir),
            mk_seg(
                Phoneme::Silence,
                0.52,
                0.58,
                0.0,
                false,
                EventDirectorMod::neutral(),
            ),
        ];
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let content_fr = track.sample_at(f32::midpoint(0.04, 0.18));
        let func_fr = track.sample_at(f32::midpoint(0.22, 0.34));
        let nuclear_fn_fr = track.sample_at(f32::midpoint(0.38, 0.52));
        let canon_ee = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);

        assert!(
            func_fr.lung_pressure_pa < content_fr.lung_pressure_pa * 0.65,
            "reduced function word lung pressure ({:.1} Pa) must drop well below stressed content ({:.1} Pa)",
            func_fr.lung_pressure_pa,
            content_fr.lung_pressure_pa
        );
        assert!(
            func_fr.formant.av < content_fr.formant.av * 0.82,
            "reduced function word av ({:.3}) must soften below stressed content ({:.3})",
            func_fr.formant.av,
            content_fr.formant.av
        );
        assert!(
            func_fr.formant.ah > content_fr.formant.ah + 0.020
                && func_fr.oq > base_oq + 0.040
                && func_fr.tilt_db > content_fr.tilt_db + 3.0,
            "reduced function word must add breathy openness: ah={:.4}, oq={:.3} (base={base_oq:.3}), tilt={:.2} vs content {:.2}",
            func_fr.formant.ah,
            func_fr.oq,
            func_fr.tilt_db,
            content_fr.tilt_db
        );
        assert!(
            func_fr.formant.f[0] > canon_ee.f[0] + 60.0
                && func_fr.formant.f[1] < canon_ee.f[1] - 220.0,
            "reduced function /i/ must centralize 28-42% toward [500, 1500]: got=({:.0},{:.0}), canon=({:.0},{:.0})",
            func_fr.formant.f[0],
            func_fr.formant.f[1],
            canon_ee.f[0],
            canon_ee.f[1]
        );
        assert!(
            nuclear_fn_fr.formant.ah.abs() < 1e-5
                && nuclear_fn_fr.lung_pressure_pa > func_fr.lung_pressure_pa * 1.8,
            "nuclear-accented function word must bypass conversational reduction: ah={:.4}, Pa={:.1}",
            nuclear_fn_fr.formant.ah,
            nuclear_fn_fr.lung_pressure_pa
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn obstruent_aerodynamic_coproduction_and_glottalized_vowel_onset_behave_smoothly() {
        use crate::prosody::{ClauseKind, EventDirectorMod};

        let profile = SpeakerProfile::neutral_male();
        let base_oq = fant_baseline_oq(profile.habits.glottal_rd);
        let mk_seg = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      clause_end_s: f32,
                      director: EventDirectorMod| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s,
            clause_kind: ClauseKind::Statement,
            director,
        };

        // 1. Pre- and post-obstruent co-production across `/m a s a n/`.
        let obs_sched = vec![
            mk_seg(
                Phoneme::M,
                0.00,
                0.06,
                0.30,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Ah,
                0.06,
                0.22,
                0.85,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::S,
                0.22,
                0.31,
                0.35,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Ah,
                0.31,
                0.47,
                0.85,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::N,
                0.47,
                0.53,
                0.30,
                1.20,
                EventDirectorMod::neutral(),
            ),
        ];
        let obs_qta = build_qta_targets_from_scheduled(&obs_sched, &profile.habits);
        let obs_track =
            GlottisTrack::compile(&obs_sched, &obs_qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let core_pre = obs_track.sample_at(0.140);
        let pre_s = obs_track.sample_at(0.217);
        assert!(
            pre_s.formant.av < core_pre.formant.av * 0.65
                && pre_s.formant.ah > core_pre.formant.ah + 0.030
                && pre_s.oq > base_oq + 0.06,
            "pre-/s/ dissolve must taper av ({:.3} vs {:.3}), bloom ah ({:.4}), and open OQ ({:.3})",
            pre_s.formant.av,
            core_pre.formant.av,
            pre_s.formant.ah,
            pre_s.oq
        );

        let post_s_onset = obs_track.sample_at(0.312);
        let post_s_mid = obs_track.sample_at(0.360);
        assert!(
            post_s_onset.formant.av < post_s_mid.formant.av * 0.55
                && post_s_onset.formant.ah > post_s_mid.formant.ah + 0.035,
            "post-/s/ voicing bloom must rise smoothly in av ({:.3} -> {:.3}) while decaying ah ({:.4} -> {:.4})",
            post_s_onset.formant.av,
            post_s_mid.formant.av,
            post_s_onset.formant.ah,
            post_s_mid.formant.ah
        );

        // Verify click-free frame-to-frame smoothness across both co-production transitions.
        for pair in obs_track.frames.windows(2) {
            if pair[0].formant.phoneme == Phoneme::Ah && pair[1].formant.phoneme == Phoneme::Ah {
                assert!(
                    (pair[1].formant.av - pair[0].formant.av).abs() < 0.08
                        && (pair[1].formant.ah - pair[0].formant.ah).abs() < 0.02,
                    "vowel co-production must transition without clicks: d_av={:.4}, d_ah={:.4}",
                    (pair[1].formant.av - pair[0].formant.av).abs(),
                    (pair[1].formant.ah - pair[0].formant.ah).abs()
                );
            }
        }

        // 2. Word-initial glottalized vowel onset (`ʔ`) after pause and after another vowel.
        let mut init_prom = EventDirectorMod::neutral();
        init_prom.word_initial = true;
        init_prom.prominence = 0.90;

        let mut medial_prom = EventDirectorMod::neutral();
        medial_prom.prominence = 0.90;

        let glot_sched = vec![
            mk_seg(
                Phoneme::Silence,
                0.00,
                0.06,
                0.0,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Eh, 0.06, 0.22, 0.85, 1.20, init_prom),
            mk_seg(Phoneme::Ah, 0.22, 0.38, 0.82, 1.20, init_prom),
            mk_seg(
                Phoneme::M,
                0.38,
                0.44,
                0.30,
                1.20,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ah, 0.44, 0.60, 0.85, 1.20, medial_prom),
        ];
        let glot_qta = build_qta_targets_from_scheduled(&glot_sched, &profile.habits);
        let glot_track =
            GlottisTrack::compile(&glot_sched, &glot_qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let after_pause = glot_track.sample_at(0.061);
        let eh_settled = glot_track.sample_at(0.095);
        let after_vowel = glot_track.sample_at(0.221);
        let after_m = glot_track.sample_at(0.441);

        assert!(
            after_pause.glottalization > 0.45
                && after_pause.formant.av < eh_settled.formant.av * 0.70
                && eh_settled.glottalization < 1e-4,
            "word-initial prominent vowel after pause must pinch smoothly: onset_glot={:.3}, av={:.3}->{:.3}, settled_glot={:.4}",
            after_pause.glottalization,
            after_pause.formant.av,
            eh_settled.formant.av,
            eh_settled.glottalization
        );
        assert!(
            after_vowel.glottalization > 0.45 && after_m.glottalization < 1e-4,
            "glottal attack must engage after hiatus vowel ({:.3}) and stay off after /m/ ({:.4})",
            after_vowel.glottalization,
            after_m.glottalization
        );
    }

    #[test]
    fn voiceless_cluster_glide_devoicing_shapes_kw_in_quiet() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("quiet");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let w_seg = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::W)
            .expect("missing /w/ in `quiet`");
        let dur = (w_seg.end_s - w_seg.start_s).max(1e-4);
        let early = track.sample_at(w_seg.start_s + dur * 0.10).formant;
        let late = track.sample_at(w_seg.start_s + dur * 0.78).formant;

        assert!(
            early.av < late.av * 0.45,
            "/kw/ glide onset av ({:.3}) must be strongly devoiced vs voiced tail ({:.3})",
            early.av,
            late.av
        );
        assert!(
            early.ah > 0.12 && early.ah > late.ah + 0.08,
            "/kw/ glide onset ah ({:.3}) must carry devoiced breath turbulence above tail ({:.3})",
            early.ah,
            late.ah
        );
    }

    #[test]
    fn clause_final_falling_fadeout_tapers_av_and_pressure_while_rising_question_stays_bright() {
        use crate::prosody::EventDirectorMod;

        let profile = SpeakerProfile::by_name("elena").expect("elena");
        let utt = text_to_utterance("Good morning.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let ng_seg = sched
            .iter()
            .rfind(|s| s.phoneme == Phoneme::Ng)
            .expect("missing final /ŋ/ in `Good morning.`");
        let aw_seg = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Aw)
            .expect("missing stressed /ɔ/ in `Good morning.`");
        let core_fr = track.sample_at(f32::midpoint(aw_seg.start_s, aw_seg.end_s));
        let tail_mid_fr = track.sample_at((ng_seg.end_s - 0.055).max(ng_seg.start_s));
        let tail_end_fr = track.sample_at((ng_seg.end_s - 0.004).max(ng_seg.start_s));

        assert!(
            tail_end_fr.formant.av < tail_mid_fr.formant.av
                && tail_end_fr.formant.av < core_fr.formant.av * 0.55,
            "declarative `Good morning.` tail must smoothly taper av: core={:.3}, -55ms={:.3}, end={:.3}",
            core_fr.formant.av,
            tail_mid_fr.formant.av,
            tail_end_fr.formant.av
        );
        assert!(
            tail_end_fr.lung_pressure_pa < core_fr.lung_pressure_pa * 0.65,
            "declarative tail lung pressure ({:.1} Pa) must expire below core ({:.1} Pa)",
            tail_end_fr.lung_pressure_pa,
            core_fr.lung_pressure_pa
        );

        // Compare identical final sonorant tail under Statement vs YesNoQuestion:
        // rising yes/no question must stay substantially brighter in av & lung pressure.
        let compile_clause = |clause_kind: ClauseKind| {
            let mk = |phoneme: Phoneme, start_s: f32, end_s: f32, stress: f32| ScheduledPhoneme {
                phoneme,
                phase: ArticulationPhase::Normal,
                allophone: Allophone::Default,
                start_s,
                end_s,
                stress,
                is_nuclear_accent: false,
                whisper: false,
                nasal_anticipate: 0.0,
                gravel_boost: 0.0,
                clause_start_s: 0.0,
                clause_end_s: 0.42,
                clause_kind,
                director: EventDirectorMod::neutral(),
            };
            let s = vec![
                mk(Phoneme::M, 0.00, 0.06, 0.30),
                mk(Phoneme::Ah, 0.06, 0.28, 0.85),
                mk(Phoneme::N, 0.28, 0.42, 0.35),
                mk(Phoneme::Silence, 0.42, 0.68, 0.0),
            ];
            let q = build_qta_targets_from_scheduled(&s, &profile.habits);
            let tr = GlottisTrack::compile(&s, &q, &profile, None, DEFAULT_TRACK_HOP_S);
            tr.sample_at(0.414)
        };

        let stmt_end = compile_clause(ClauseKind::Statement);
        let q_end = compile_clause(ClauseKind::YesNoQuestion);
        assert!(
            q_end.formant.av > stmt_end.formant.av * 1.6
                && q_end.lung_pressure_pa > stmt_end.lung_pressure_pa * 1.25,
            "rising YesNoQuestion tail (av={:.3}, Pa={:.1}) must stay brighter than falling Statement (av={:.3}, Pa={:.1})",
            q_end.formant.av,
            q_end.lung_pressure_pa,
            stmt_end.formant.av,
            stmt_end.lung_pressure_pa
        );
    }

    #[test]
    fn focal_stressed_vs_unstressed_vowels_exhibit_healthy_dynamic_av_contrast() {
        use crate::prosody::EventDirectorMod;

        let profile = SpeakerProfile::by_name("elena").expect("elena");
        let mk_seg = |phoneme: Phoneme,
                      start_s: f32,
                      end_s: f32,
                      stress: f32,
                      is_nuclear_accent: bool,
                      director: EventDirectorMod| ScheduledPhoneme {
            phoneme,
            phase: ArticulationPhase::Normal,
            allophone: Allophone::Default,
            start_s,
            end_s,
            stress,
            is_nuclear_accent,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.90,
            clause_kind: ClauseKind::Statement,
            director,
        };

        let mut focal_dir = EventDirectorMod::neutral();
        focal_dir.prominence = 1.05;
        let mut unstr_dir = EventDirectorMod::neutral();
        unstr_dir.is_function_word = true;
        unstr_dir.prominence = 0.55;

        let sched = vec![
            mk_seg(
                Phoneme::M,
                0.00,
                0.06,
                0.30,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Ah, 0.06, 0.22, 0.90, true, focal_dir),
            mk_seg(
                Phoneme::N,
                0.22,
                0.28,
                0.30,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(Phoneme::Schwa, 0.28, 0.36, 0.18, false, unstr_dir),
            mk_seg(
                Phoneme::M,
                0.36,
                0.42,
                0.30,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Ee,
                0.42,
                0.58,
                0.85,
                false,
                EventDirectorMod::neutral(),
            ),
            mk_seg(
                Phoneme::Silence,
                0.58,
                0.72,
                0.0,
                false,
                EventDirectorMod::neutral(),
            ),
        ];
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let focal_av = track.sample_at(0.06 + 0.16 * 0.35).formant.av;
        let unstr_av = track.sample_at(f32::midpoint(0.28, 0.36)).formant.av;
        let contrast_db = 20.0 * (focal_av / unstr_av.max(1e-4)).log10();

        assert!(
            contrast_db >= 2.5,
            "focal vs unstressed vowel av contrast must be >= 2.5 dB: focal={focal_av:.3}, unstr={unstr_av:.3}, contrast={contrast_db:.2} dB"
        );
        assert!(
            focal_av <= 1.45 && unstr_av >= 0.25,
            "dynamic vowel av must stay bounded and intelligible: focal={focal_av:.3}, unstr={unstr_av:.3}"
        );
    }

    #[test]
    fn clause_final_voiceless_stop_releases_shape_smooth_pop_free_puffs() {
        let profile = SpeakerProfile::by_name("elena").expect("elena");
        let utt = text_to_utterance("Bright, sharp, and back. How we speak.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        let mut verified = 0_usize;
        for (i, seg) in sched.iter().enumerate() {
            if seg.phoneme.is_plosive()
                && seg.phoneme.is_voiceless()
                && seg.phase == ArticulationPhase::Burst
                && let Some(asp) = sched.get(i + 1)
                && asp.phoneme == seg.phoneme
                && asp.phase == ArticulationPhase::Aspiration
                && sched
                    .get(i + 2)
                    .is_none_or(|n| matches!(n.phoneme, Phoneme::Silence | Phoneme::Breath))
            {
                let mut burst_max_af = 0.0_f32;
                let mut asp_peak_ah = 0.0_f32;
                let mut max_d_af = 0.0_f32;
                let mut prev_af = 0.0_f32;
                for fr in &track.frames {
                    if fr.time_s >= seg.start_s && fr.time_s <= asp.end_s {
                        if fr.time_s < seg.end_s {
                            burst_max_af = burst_max_af.max(fr.formant.af);
                            max_d_af = max_d_af.max((fr.formant.af - prev_af).abs());
                            prev_af = fr.formant.af;
                        } else {
                            asp_peak_ah = asp_peak_ah.max(fr.formant.ah);
                        }
                    }
                }
                let burst_start_af = track.sample_at(seg.start_s).formant.af;
                let asp_tail_ah = track
                    .sample_at((asp.end_s - 0.0005).max(asp.start_s))
                    .formant
                    .ah;
                assert!(
                    burst_start_af < 0.015 && burst_max_af > 0.15 && burst_max_af <= 0.42,
                    "clause-final {:?} burst af must ramp smoothly within <= 0.42: start={burst_start_af:.4}, max={burst_max_af:.4}",
                    seg.phoneme
                );
                assert!(
                    max_d_af < 0.15,
                    "clause-final {:?} burst frame step must stay pop-free: max_d_af={max_d_af:.4}",
                    seg.phoneme
                );
                assert!(
                    (0.28..=0.38).contains(&asp_peak_ah) && asp_tail_ah < 0.02,
                    "clause-final {:?} aspiration puff must peak in 0.28..=0.38 and taper to 0: peak={asp_peak_ah:.4}, tail={asp_tail_ah:.4}",
                    seg.phoneme
                );
                if let Some(sil) = sched.get(i + 2)
                    && sil.phoneme == Phoneme::Silence
                {
                    let sil_ah = track.sample_at(sil.start_s + 0.002).formant.ah;
                    assert!(
                        sil_ah < 1e-4,
                        "silence after tapered release puff must have zero ah bleed, got {sil_ah:.4}"
                    );
                }
                verified += 1;
            }
        }
        assert!(
            verified >= 4,
            "expected >= 4 clause-final voiceless stop releases (`bright,`, `sharp,`, `back.`, `speak.`), verified {verified}"
        );
    }

    #[test]
    fn high_arousal_and_prominence_comodulate_vowel_space_and_diaphragm_dynamics_without_clipping()
    {
        use crate::director::NeuromuscularSynergy;

        let base = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("The clear voice speaks bright and alive.");
        let sched = schedule_utterance(&utt, &base.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &base.habits);

        let neutral_track = GlottisTrack::compile(&sched, &qta, &base, None, DEFAULT_TRACK_HOP_S);
        let urgent = NeuromuscularSynergy {
            arousal: 0.90,
            warmth: 0.25,
            dominance: 0.65,
            vocal_grit: 0.20,
        };
        let urgent_dir = DirectorTrack::constant(urgent.to_director_state());
        let urgent_track =
            GlottisTrack::compile(&sched, &qta, &base, Some(&urgent_dir), DEFAULT_TRACK_HOP_S);

        // Locate front vowel `/i/` in "speaks" (`Ee`) and verify slight F1 jaw opening + F2 fronting.
        let ee_seg = sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Ee && s.stress >= 0.70)
            .expect("stressed /i/ in speaks");
        let ee_mid = f32::midpoint(ee_seg.start_s, ee_seg.end_s);
        let neut_ee = neutral_track.sample_at(ee_mid);
        let urg_ee = urgent_track.sample_at(ee_mid);

        assert!(
            urg_ee.formant.f[0] > neut_ee.formant.f[0] + 10.0,
            "high arousal must slightly open F1 jaw posture: urg={:.1}, neut={:.1}",
            urg_ee.formant.f[0],
            neut_ee.formant.f[0]
        );
        assert!(
            urg_ee.formant.f[1] > neut_ee.formant.f[1] + 20.0,
            "high arousal must subtly front front-vowel F2: urg={:.1}, neut={:.1}",
            urg_ee.formant.f[1],
            neut_ee.formant.f[1]
        );

        // Verify stronger phrase-arc diaphragm dynamics (peak-to-unstressed contrast) with zero clipping.
        let unstr_seg = sched
            .iter()
            .rfind(|s| s.phoneme.is_vowel() && s.director.is_function_word && s.stress < 0.35)
            .expect("unstressed function vowel");
        let unstr_mid = f32::midpoint(unstr_seg.start_s, unstr_seg.end_s);
        let neut_span = neut_ee.formant.av - neutral_track.sample_at(unstr_mid).formant.av;
        let urg_span = urg_ee.formant.av - urgent_track.sample_at(unstr_mid).formant.av;
        assert!(
            urg_span > neut_span + 0.02,
            "high-arousal phrase-arc diaphragm contrast ({urg_span:.3}) must exceed neutral ({neut_span:.3})"
        );
        for fr in &urgent_track.frames {
            assert!(
                fr.formant.av <= 1.42 + 1e-5
                    && fr.lung_pressure_pa <= 2200.0 + 1e-3
                    && fr.formant.f[0].is_finite()
                    && fr.formant.f[1].is_finite(),
                "arousal co-modulation must never clip or produce non-finite frames"
            );
        }
    }

    #[test]
    fn from_text_rejects_unbounded_duration_and_invalid_hop() {
        let huge_time = "# glottis-track v1 hop_ms=0.5\n1e15 120 700 1200 2500 3500 80 100 120 1 0 0 0.5 2 5 0 0 275 0 0 800 AH\n";
        assert!(GlottisTrack::from_text(huge_time).is_err());

        let bad_hop = "# glottis-track v1 hop_ms=NaN\n0.0 120 700 1200 2500 3500 80 100 120 1 0 0 0.5 2 5 0 0 275 0 0 800 AH\n";
        assert!(GlottisTrack::from_text(bad_hop).is_err());
    }

    #[test]
    fn speaker_vot_scale_calibrates_plosive_burst_aspiration_and_f1_cutback_window() {
        use crate::prosody::{PhonemeEvent, Utterance};

        let utt = Utterance {
            events: vec![
                PhonemeEvent::new(Phoneme::T, 0.90),
                PhonemeEvent::new(Phoneme::Ah, 0.90),
            ],
            is_question: false,
        };
        let build_for_vot = |vot_scale: f32| {
            let mut prof = SpeakerProfile::neutral_male();
            prof.habits.vot_scale = vot_scale;
            let sched = schedule_utterance(&utt, &prof.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &prof.habits);
            let track = PhonateTrack::compile(&sched, &qta, &prof, None, DEFAULT_TRACK_HOP_S);
            (sched, track)
        };

        let (sched_lo, track_lo) = build_for_vot(0.68);
        let (sched_hi, track_hi) = build_for_vot(1.42);

        let burst_lo = sched_lo
            .iter()
            .find(|s| s.phoneme == Phoneme::T && s.phase == ArticulationPhase::Burst)
            .expect("low-VOT burst");
        let burst_hi = sched_hi
            .iter()
            .find(|s| s.phoneme == Phoneme::T && s.phase == ArticulationPhase::Burst)
            .expect("high-VOT burst");
        let asp_lo = sched_lo
            .iter()
            .find(|s| s.phoneme == Phoneme::T && s.phase == ArticulationPhase::Aspiration)
            .expect("low-VOT aspiration");
        let asp_hi = sched_hi
            .iter()
            .find(|s| s.phoneme == Phoneme::T && s.phase == ArticulationPhase::Aspiration)
            .expect("high-VOT aspiration");
        let vowel_lo = sched_lo
            .iter()
            .find(|s| s.phoneme.is_vowel())
            .expect("low-VOT vowel");

        assert!(
            (burst_hi.end_s - burst_hi.start_s) > (burst_lo.end_s - burst_lo.start_s) * 1.30,
            "high vot_scale must widen plosive burst duration"
        );
        assert!(
            (asp_hi.end_s - asp_hi.start_s) > (asp_lo.end_s - asp_lo.start_s) * 1.80,
            "high vot_scale must widen plosive aspiration duration"
        );
        assert!(
            track_hi
                .sample_at(f32::midpoint(burst_hi.start_s, burst_hi.end_s))
                .formant
                .af
                > track_lo
                    .sample_at(f32::midpoint(burst_lo.start_s, burst_lo.end_s))
                    .formant
                    .af
                    * 1.25,
            "high vot_scale must strengthen plosive release burst energy"
        );
        assert!(
            track_hi
                .sample_at(f32::midpoint(asp_hi.start_s, asp_hi.end_s))
                .formant
                .ah
                > track_lo
                    .sample_at(f32::midpoint(asp_lo.start_s, asp_lo.end_s))
                    .formant
                    .ah
                    * 1.25,
            "high vot_scale must strengthen plosive aspiration amplitude"
        );

        // Compile against a common scheduled timeline to isolate Stevens F1-cutback duration
        // (~8.6 ms at vot_scale=0.68 vs ~16.6 ms at vot_scale=1.42) from CV jaw-opening lead.
        let mut prof_lo = SpeakerProfile::neutral_male();
        prof_lo.habits.vot_scale = 0.68;
        let mut prof_hi = SpeakerProfile::neutral_male();
        prof_hi.habits.vot_scale = 1.42;
        let qta_ref = build_qta_targets_from_scheduled(&sched_lo, &prof_lo.habits);
        let cut_hi =
            PhonateTrack::compile(&sched_lo, &qta_ref, &prof_hi, None, DEFAULT_TRACK_HOP_S);
        let f1_lo_10ms = track_lo.sample_at(vowel_lo.start_s + 0.010).formant.f[0];
        let f1_hi_10ms = cut_hi.sample_at(vowel_lo.start_s + 0.010).formant.f[0];
        assert!(
            f1_hi_10ms < f1_lo_10ms - 12.0,
            "high vot_scale must extend Stevens F1-cutback window at +10 ms: hi={f1_hi_10ms:.1}, lo={f1_lo_10ms:.1}"
        );
    }
}
