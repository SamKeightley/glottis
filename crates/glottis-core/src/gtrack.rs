//! High-resolution dense 2 ms (`500 Hz`) acoustic parameter trajectory (`GlottisTrack` / `.gtrack`)
//! with sub-phonemic Vowel-Inherent Spectral Change (VISC), Lindblom (1963/1990) H&H duration- and
//! focus-dependent vowel formant dynamics, coronal `/u/` fronting, multi-phoneme anticipatory lip
//! rounding, consonant-cluster liquid devoicing, Hombert (1979) consonantal `F0` micro-prosody,
//! smooth subglottal syllable pressure arcs, word-initial vowel glottalization, and human-editable
//! export/import.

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
    Allophone, ArticulationPhase, Phoneme, ScheduledPhoneme, VocalEventKind,
    subglottal_pressure_arc_scale,
};
use crate::qta::{QtaContour, QtaDimensionFilter};

/// Default frame hop of [`GlottisTrack`] in seconds (`2 ms` = `500 Hz` control resolution).
pub const DEFAULT_TRACK_HOP_S: f32 = 0.002;

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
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

/// Single high-resolution control frame at a discrete `2 ms` timestamp inside [`GlottisTrack`].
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

/// High-resolution (`2 ms` hop) editable acoustic parameter trajectory compiled from an utterance
/// or loaded from a `.gtrack` file.
#[derive(Debug, Clone)]
pub struct GlottisTrack {
    /// Time step between consecutive frames in seconds (default `0.002` s = 2 ms).
    pub hop_s: f32,
    /// Total duration in seconds.
    pub duration_s: f32,
    /// Ordered sequence of high-resolution control frames.
    pub frames: Vec<TrackFrame>,
}

const fn is_rounded_segment(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw | Phoneme::W
    )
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
                let next_v =
                    FormantFrame::canonical_for_phoneme(scheduled[run_end].phoneme, false);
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

/// Sculpts time-varying velopharyngeal opening (`velum_open`, `fnz`, `bnz`) across pre-nasal
/// (and post-nasal carryover) vowels instead of applying flat nasalization over the whole vowel.
fn apply_progressive_velum(
    formant: &mut FormantFrame,
    active: &ScheduledPhoneme,
    prev_is_nasal: bool,
    next_is_nasal: bool,
    u: f32,
) {
    if active.nasal_anticipate <= 0.05 || !active.phoneme.is_vowel() {
        return;
    }
    let base_n = active.nasal_anticipate.clamp(0.0, 0.75);
    let eff_n = if next_is_nasal || !prev_is_nasal {
        // Stay mostly oral across the first 30%, then open progressively over the remaining 70%.
        let ramp = ((u - 0.20) / 0.80).clamp(0.0, 1.0).powf(1.4);
        let antic = (base_n * 1.45).clamp(0.0, 0.78) * ramp;
        let carry = if prev_is_nasal {
            base_n * 0.35 * (1.0 - (u / 0.30).clamp(0.0, 1.0)).powf(1.5)
        } else {
            0.0
        };
        antic.max(carry)
    } else {
        // Pure post-nasal carryover: velum starts partially open and closes cleanly.
        let close_env = (1.0 - (u / 0.42).clamp(0.0, 1.0)).powf(1.5);
        (base_n * 1.15 * close_env).clamp(0.0, 0.65)
    };
    formant.fnp = 285.0;
    formant.bnp = 95.0;
    formant.velum_open = (eff_n * 0.82).clamp(0.0, 0.75);
    formant.fnz = lerp(formant.fnp, 660.0, eff_n);
    formant.bnz = lerp(formant.bnp, 165.0, eff_n);
}

/// Runs a symmetric zero-phase (`0.5 * fwd + 0.5 * bwd`) multi-speed 3rd-order QTA filter pass
/// over continuous voiced formant & bandwidth trajectories (`F1..F4`, `B1..B4`), snapping cleanly
/// at every `sharp_boundary` (stop closures, bursts, fricatives, glottalized codas, silences).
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
    // Crisp biomechanical rounding rates (5–9 ms inertia) that remove trajectory corners while
    // preserving > 92% of Peterson–Barney open-vowel `F1` targets on short running-speech syllables.
    let lambdas = [
        (54.0 * stiff_scale).clamp(34.0, 92.0), // F1: jaw + pharynx
        (64.0 * stiff_scale).clamp(40.0, 108.0), // F2: tongue body
        (72.0 * stiff_scale).clamp(45.0, 118.0), // F3: tongue tip / lips
        (66.0 * stiff_scale).clamp(42.0, 112.0), // F4: epilarynx / upper tract
    ];
    // Convert cyclic articulator rates (Hz) into angular pole rates (rad/s) via `TAU * hop_s`
    // so critically damped 3rd-order QTA curves have realistic 15–30 ms biomechanical smoothing
    // without undershooting short 70–100 ms vowels or clipping QTA's internal lambda ceiling.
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

        for (k, &lam) in lambdas.iter().enumerate() {
            let first_f = frames[run_start].formant.f[k];
            let first_b = frames[run_start].formant.b[k];
            let mut filter_f = QtaDimensionFilter::new(first_f, lam);
            let mut filter_b = QtaDimensionFilter::new(first_b, lam);
            fwd_f[0] = first_f;
            fwd_b[0] = first_b;
            for j in 1..len {
                let fr = &frames[run_start + j].formant;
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

/// Neutral schwa reference `[F1, F2, F3]` (Hz) used as the centralization anchor in
/// Lindblom's (1963/1990) H&H (Hyper- and Hypo-Articulation) model.
const LINDBLOM_NEUTRAL_F_HZ: [f32; 3] = [500.0, 1500.0, 2500.0];

/// Applies Lindblom (1963 Eq. 1 / 1990) H&H duration- and stress-dependent vowel formant
/// dynamics right before zero-phase QTA smoothing:
/// - **Hypo-articulation (reduction)**: short unstressed vowels (`stress < 0.65`, primarily
///   `stress < 0.45` and `dur_s < 0.085 s`) gently centralize toward neutral schwa
///   `[500, 1500, 2500]` via `k_base * exp(-dur_s / 0.055)` (up to `18%`), scaled by
///   `prosodic_dynamics`.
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
) {
    let stress = active.stress.clamp(0.0, 1.0);
    let dyn_w = sanitize(prosodic_dynamics, 0.5, 1.5, 1.0);

    // Lindblom (1990) Hyper-Articulation on nuclear-focused / strongly stressed vowels in
    // connected speech (isolated single-vowel calibration probes stay at canonical targets).
    if connected_speech && (active.is_nuclear_accent || stress >= 0.85) {
        let focus_extra = 0.012 * active.director.focus_boost.clamp(0.0, 1.0);
        let expand = ((0.035 + focus_extra) * dyn_w).clamp(0.0, 0.06);
        formant.f[0] = (formant.f[0] + expand * (formant.f[0] - LINDBLOM_NEUTRAL_F_HZ[0]))
            .clamp(210.0, 920.0);
        formant.f[1] = (formant.f[1] + expand * (formant.f[1] - LINDBLOM_NEUTRAL_F_HZ[1]))
            .clamp(620.0, 2650.0);
        return;
    }

    // Stressed vowels (`stress >= 0.65`) never undergo centralization undershoot.
    if stress >= 0.65 {
        return;
    }

    // Lindblom (1963 Eq. 1) exponential duration-dependent centralization:
    // `centralize = k_base * exp(-dur_s / 0.055)` modulated by syllable stress & dynamics.
    let unstressed_w = ((0.65 - stress) / 0.25).clamp(0.0, 1.0);
    let dur_gate = if dur_s <= 0.085 {
        1.0
    } else if dur_s < 0.115 {
        (0.115 - dur_s) / 0.030
    } else {
        0.0
    };
    let k_base = 0.34_f32;
    let mut centralize =
        (k_base * (-dur_s / 0.055).exp() * unstressed_w * dur_gate * dyn_w).clamp(0.0, 0.18);

    // Unstressed function words ("the", "to", "of", "in") maintain gentle reduction without
    // compounding past the 18% Lindblom cap.
    let is_reduced_fn = active.director.is_function_word && stress < 0.35;
    if is_reduced_fn {
        centralize = centralize.max((0.14 * dyn_w).clamp(0.07, 0.18));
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
        formant.av *= 0.94;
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

impl GlottisTrack {
    /// Compiles a dense `2 ms` [`GlottisTrack`] from a scheduled utterance, exact `C²` QTA pitch
    /// contour, speaker profile, and optional continuous [`DirectorTrack`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compile(
        scheduled: &[ScheduledPhoneme],
        qta: &QtaContour,
        profile: &SpeakerProfile,
        director: Option<&DirectorTrack>,
        hop_s: f32,
    ) -> Self {
        let hop = sanitize(hop_s, 0.0005, 0.020, DEFAULT_TRACK_HOP_S);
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

        // Precompute multi-phoneme contextual cues across the scheduled timeline:
        // 1. Anticipatory lip rounding spreading up to 3 segments ahead of /Oo, Uu, Oh, Aw, W/.
        // 2. Coronal /u/ fronting ("you", "too", "new", "do") unless blocked by dark coda /l/.
        // 3. Voiceless stop + liquid cluster devoicing (/pl, kl, pr, tr, kr/).
        // 4. /tr, dr/ postalveolar burst affrication.
        let n_ev = scheduled.len();
        let mut round_anticipation = vec![0.0_f32; n_ev];
        let mut coronal_u_front = vec![0.0_f32; n_ev];
        let mut cluster_liquid_devoice = vec![false; n_ev];
        let mut tr_dr_affric = vec![false; n_ev];
        let mut nasal_context = vec![(false, false); n_ev];
        let v2v_spans = precompute_v2v_spans(scheduled);

        for i in 0..n_ev {
            let ev = &scheduled[i];
            if !ev.phoneme.is_vowel() && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath) {
                for look in 1..=3 {
                    if let Some(ahead) = scheduled.get(i + look) {
                        if matches!(ahead.phoneme, Phoneme::Silence | Phoneme::Breath) {
                            break;
                        }
                        if is_rounded_segment(ahead.phoneme) {
                            round_anticipation[i] = match look {
                                1 => 0.85,
                                2 => 0.55,
                                _ => 0.30,
                            };
                            break;
                        }
                        if ahead.phoneme.is_vowel() {
                            break;
                        }
                    }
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
            if matches!(ev.phoneme, Phoneme::L | Phoneme::R)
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
            if ev.phoneme.is_vowel() && ev.nasal_anticipate > 0.05 {
                let prev_nasal = i > 0 && is_nasal(scheduled[i - 1].phoneme);
                let next_nasal = scheduled[i + 1..]
                    .iter()
                    .map(|e| e.phoneme)
                    .find(|&p| p != Phoneme::Silence)
                    .is_some_and(is_nasal);
                nasal_context[i] = (prev_nasal, next_nasal);
            }
        }

        let mut frames = Vec::with_capacity(num_frames);
        let mut ev_idx = 0usize;

        for fi in 0..num_frames {
            let t_s = ((fi as f32) * hop).min(duration_s);
            while ev_idx + 1 < n_ev && t_s >= scheduled[ev_idx].end_s {
                ev_idx += 1;
            }
            let active = &scheduled[ev_idx];
            let dur = (active.end_s - active.start_s).max(1e-4);
            let since_start = (t_s - active.start_s).max(0.0);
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

            // 1. Sub-phonemic Vowel-Inherent Spectral Change (VISC) + coronal /u/ fronting +
            //    Lindblom (1963/1990) H&H duration/focus vowel dynamics.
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
                    n_ev > 1,
                );

                // Crisp Stevens (1998) F1-cutback after voiceless stop VOT into a vowel (12 ms)
                // without depressing the vowel's open F1 nucleus target.
                if ev_idx > 0
                    && since_start < 0.012
                    && scheduled[ev_idx - 1].phoneme.is_plosive()
                    && scheduled[ev_idx - 1].phoneme.is_voiceless()
                    && matches!(
                        scheduled[ev_idx - 1].phase,
                        ArticulationPhase::Burst | ArticulationPhase::Aspiration
                    )
                {
                    let u_on = (since_start / 0.012).clamp(0.0, 1.0);
                    formant.f[0] =
                        lerp(280.0, formant.f[0], 0.55 + 0.45 * u_on).clamp(210.0, 920.0);
                    formant.b[0] += 16.0 * (1.0 - u_on);
                }

                // Progressive time-varying velopharyngeal anticipation across pre-nasal vowels.
                let (prev_nasal, next_nasal) = nasal_context[ev_idx];
                apply_progressive_velum(&mut formant, active, prev_nasal, next_nasal, u);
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

            // 2. Multi-phoneme anticipatory lip rounding across consonant clusters.
            let round_amt = round_anticipation[ev_idx];
            if non_speech.is_none() && round_amt > 0.01 {
                formant.f[1] *= 1.0 - 0.08 * round_amt;
                formant.f[2] *= 1.0 - 0.06 * round_amt;
                for pf in &mut formant.parallel_f {
                    *pf *= 1.0 - 0.07 * round_amt;
                }
            }

            // 3. Consonant-cluster physics: /pl, kl, pr, tr, kr/ initial liquid devoicing &
            //    /tr, dr/ postalveolar burst affrication.
            if non_speech.is_none() && cluster_liquid_devoice[ev_idx] && u < 0.44 {
                let voice_ramp = (u / 0.44).clamp(0.0, 1.0);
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
            // Hombert, Ohala & Ewan (1979) consonantal F0 micro-prosody:
            // - Post-voiceless obstruent lift: +1.15 st decaying over 45 ms.
            // - Post-voiced obstruent (`B, D, G, V, Dh, Z, Zh`) depression: -0.45 st over 35 ms.
            if non_speech.is_none()
                && active.director.sing_f0_hz.is_none()
                && active.phoneme.is_vowel()
                && ev_idx > 0
            {
                let prev_ph = scheduled[ev_idx - 1].phoneme;
                if prev_ph.is_voiceless() && since_start < 0.045 {
                    let decay = 1.0 - since_start / 0.045;
                    f0_hz *= 2.0_f32.powf((1.15 * decay) / 12.0);
                } else if is_voiced_obstruent(prev_ph) && since_start < 0.035 {
                    let decay = 1.0 - since_start / 0.035;
                    f0_hz *= 2.0_f32.powf((-0.45 * decay) / 12.0);
                }
            }
            f0_hz = f0_hz.clamp(28.0, 1100.0);

            // 5. Fine-grained Klatt voice quality (`OQ`, `SQ`, `TL` spectral tilt) & glottalization.
            let clause_span = (active.clause_end_s - active.clause_start_s).max(1e-4);
            let clause_progress = ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0);
            let phrase_end_factor = (clause_progress - 0.78).clamp(0.0, 0.22) / 0.22;

            // Natural word-initial stressed vowel glottal onset (`"I'd"`, `"actually"`, `"in"`).
            let prev_is_pause_or_vowel = ev_idx == 0
                || matches!(scheduled[ev_idx - 1].phoneme, Phoneme::Silence | Phoneme::Breath)
                || scheduled[ev_idx - 1].phoneme.is_vowel();
            let onset_glot = if non_speech.is_none()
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

            // Intra-syllable phonation evolution: brief soft adduction over first 16 ms after
            // voiceless/pause -> crisp firm modal core (`u in 0.25..0.68`, 0 dB extra tilt) ->
            // gentle abduction softening over final 20 ms before silence/voiceless obstruent.
            let until_end = (active.end_s - t_s).max(0.0);
            let prev_is_voiceless_or_pause = ev_idx == 0
                || matches!(scheduled[ev_idx - 1].phoneme, Phoneme::Silence | Phoneme::Breath)
                || scheduled[ev_idx - 1].phoneme.is_voiceless();
            let next_is_silence_or_voiceless = ev_idx + 1 >= n_ev
                || matches!(scheduled[ev_idx + 1].phoneme, Phoneme::Silence | Phoneme::Breath)
                || scheduled[ev_idx + 1].phoneme.is_voiceless();
            let entry_adduct_s = 0.016_f32.min(dur * 0.25);
            let onset_adduct_tilt = if non_speech.is_none()
                && active.phoneme.is_vowel()
                && prev_is_voiceless_or_pause
                && entry_adduct_s > 1e-4
                && since_start < entry_adduct_s
            {
                2.2 * (1.0 - since_start / entry_adduct_s)
            } else {
                0.0
            };
            let tail_abduct_s = 0.020_f32.min(dur * 0.32);
            let offset_abduct_tilt = if non_speech.is_none()
                && active.phoneme.is_vowel()
                && next_is_silence_or_voiceless
                && tail_abduct_s > 1e-4
                && until_end < tail_abduct_s
            {
                2.5 * (1.0 - until_end / tail_abduct_s)
            } else {
                0.0
            };
            let pre_glot_coda = if non_speech.is_none()
                && active.phoneme.is_vowel()
                && scheduled
                    .get(ev_idx + 1)
                    .is_some_and(|n| n.allophone == Allophone::Glottalized)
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

            // Default subtle natural spectral tilt: stressed modal vowels stay crisp (`0 dB`
            // extra beyond Fant LF `Ra`), while unstressed, phrase-final, intra-syllable edges,
            // and extra-breathy syllables soften gracefully; overridden by `[tl:...]` or `--tilt`.
            let auto_tilt_db = ((1.0 - active.stress) * 2.2
                + phrase_end_factor * 2.8
                + (profile.habits.breathiness - 0.08).max(0.0) * 14.0
                + onset_adduct_tilt
                + offset_abduct_tilt)
                .clamp(0.0, 14.0);
            let tilt_db = active
                .director
                .tilt_db
                .map_or(auto_tilt_db, |v| sanitize(v, 0.0, 28.0, auto_tilt_db));
            let oq = active
                .director
                .oq
                .map_or(0.0, |v| sanitize(v, 0.25, 0.88, 0.56));
            let sq = active
                .director
                .sq
                .map_or(0.0, |v| sanitize(v, 1.0, 5.0, 2.2));

            let mut larynx_offset = active.director.larynx_height;
            let mut twang_offset = active.director.twang;
            if let Some(track) = director {
                let d_state = track.evaluate(t_s);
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
                (base_p * env * env).clamp(0.0, 2200.0)
            } else {
                let effort_scale = 0.72 + 0.56 * profile.habits.vocal_effort;
                let arc_scale = subglottal_pressure_arc_scale(
                    active,
                    u,
                    clause_progress,
                    profile.habits.prosodic_dynamics,
                );
                (base_p * (0.76 + 0.42 * active.stress) * effort_scale * arc_scale)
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

        // Multi-speed zero-phase 3rd-order QTA biomechanical smoothing pass on continuous voiced
        // formants & bandwidths (snapping cleanly at closures, bursts, fricatives, glottalized
        // codas, and silences so transients stay razor sharp), plus gentle thoracic smoothing on
        // spoken subglottal syllable pressure arcs.
        smooth_formants_qta_zero_phase(&mut frames, hop, profile.habits.articulator_stiffness_hz);
        smooth_lung_pressure(&mut frames, hop);

        Self {
            hop_s: hop,
            duration_s,
            frames,
        }
    }

    /// Evaluates the continuously interpolated [`TrackFrame`] at arbitrary time `t_s` (seconds).
    #[must_use]
    pub fn sample_at(&self, t_s: f32) -> TrackFrame {
        if self.frames.is_empty() {
            return TrackFrame::default();
        }
        if self.frames.len() == 1 || t_s <= 0.0 {
            return self.frames[0];
        }
        let pos = (t_s / self.hop_s.max(1e-5)).max(0.0);
        let idx0 = (pos.floor() as usize).min(self.frames.len() - 1);
        let idx1 = (idx0 + 1).min(self.frames.len() - 1);
        if idx0 == idx1 {
            return self.frames[idx0];
        }
        let frac = (pos - (idx0 as f32)).clamp(0.0, 1.0);
        let a = &self.frames[idx0];
        let b = &self.frames[idx1];

        // Choose nearest discrete phoneme / parallel filter bank without blending incompatible
        // stop-burst vs fricative band frequencies.
        let base_discrete = if frac < 0.5 { a } else { b };
        let mut formant = base_discrete.formant;
        for k in 0..8 {
            formant.f[k] = lerp(a.formant.f[k], b.formant.f[k], frac);
            formant.b[k] = lerp(a.formant.b[k], b.formant.b[k], frac);
        }
        formant.fnz = lerp(a.formant.fnz, b.formant.fnz, frac);
        formant.bnz = lerp(a.formant.bnz, b.formant.bnz, frac);
        formant.fnp = lerp(a.formant.fnp, b.formant.fnp, frac);
        formant.bnp = lerp(a.formant.bnp, b.formant.bnp, frac);
        formant.lateral_mix = lerp(a.formant.lateral_mix, b.formant.lateral_mix, frac);
        formant.av = lerp(a.formant.av, b.formant.av, frac);
        formant.ah = lerp(a.formant.ah, b.formant.ah, frac);
        formant.af = lerp(a.formant.af, b.formant.af, frac);
        formant.velum_open = lerp(a.formant.velum_open, b.formant.velum_open, frac);
        formant.voice_mod_fric = lerp(a.formant.voice_mod_fric, b.formant.voice_mod_fric, frac);
        if a.formant.phoneme == b.formant.phoneme {
            for k in 0..5 {
                formant.parallel_f[k] = lerp(a.formant.parallel_f[k], b.formant.parallel_f[k], frac);
                formant.parallel_b[k] = lerp(a.formant.parallel_b[k], b.formant.parallel_b[k], frac);
            }
            for k in 0..6 {
                formant.parallel_gains[k] =
                    lerp(a.formant.parallel_gains[k], b.formant.parallel_gains[k], frac);
            }
            formant.fric_zero_hz = lerp(a.formant.fric_zero_hz, b.formant.fric_zero_hz, frac);
        }

        let oq = if a.oq > 0.0 && b.oq > 0.0 {
            lerp(a.oq, b.oq, frac)
        } else if frac < 0.5 {
            a.oq
        } else {
            b.oq
        };
        let sq = if a.sq > 0.0 && b.sq > 0.0 {
            lerp(a.sq, b.sq, frac)
        } else if frac < 0.5 {
            a.sq
        } else {
            b.sq
        };

        TrackFrame {
            time_s: t_s,
            f0_hz: lerp(a.f0_hz, b.f0_hz, frac),
            formant,
            oq,
            sq,
            tilt_db: lerp(a.tilt_db, b.tilt_db, frac),
            glottalization: lerp(a.glottalization, b.glottalization, frac),
            larynx_offset: lerp(a.larynx_offset, b.larynx_offset, frac),
            twang_offset: lerp(a.twang_offset, b.twang_offset, frac),
            gravel_boost: lerp(a.gravel_boost, b.gravel_boost, frac),
            lung_pressure_pa: lerp(a.lung_pressure_pa, b.lung_pressure_pa, frac),
            phrase_end_factor: lerp(a.phrase_end_factor, b.phrase_end_factor, frac),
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
            "# glottis-track v1 hop_ms={:.3} duration_s={:.4} frames={}",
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
                    if let Some(val) = tok.strip_prefix("hop_ms=")
                        && let Ok(ms) = val.parse::<f32>()
                        && ms.is_finite()
                        && ms >= 0.5
                    {
                        hop_s = (ms / 1000.0).clamp(0.0005, 0.020);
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

            let time_s = (parse_col(0, "t_ms")? / 1000.0).max(0.0);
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
                format!("gtrack line {}: unknown phoneme `{}`", line_no + 1, cols[21])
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
                        formant.parallel_f = [vc, (vc + 700.0).clamp(2100.0, 3900.0), 3400.0, 4400.0, 5400.0];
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
            formant.bnz = if (fnz - 275.0).abs() > 20.0 { 170.0 } else { 92.0 };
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
    fn compiles_2ms_track_and_roundtrips_editable_text_format() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("Hello world! You can speak cleanly.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        assert!(track.frames.len() > 500, "expected dense 2 ms track (>500 frames)");
        assert!((track.hop_s - 0.002).abs() < 1e-6);

        let text = track.to_text();
        assert!(text.contains("# glottis-track v1"));
        let parsed = GlottisTrack::from_text(&text).expect("parse gtrack text");
        assert_eq!(parsed.frames.len(), track.frames.len());
        for (a, b) in track.frames.iter().zip(&parsed.frames) {
            assert!((a.f0_hz - b.f0_hz).abs() < 0.25);
            assert!((a.formant.f[0] - b.formant.f[0]).abs() < 0.25);
            assert!((a.formant.f[1] - b.formant.f[1]).abs() < 0.25);
            assert!((a.tilt_db - b.tilt_db).abs() < 0.05);
            assert_eq!(a.formant.phoneme, b.formant.phoneme);
        }
    }

    #[test]
    fn visc_and_coronal_fronting_produce_dynamic_natural_vowel_motion() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("You go cool.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        // Locate `/Oo/` in "You" vs `/Oo/` in "cool": coronal "You" must have higher F2!
        let oo_events: Vec<&ScheduledPhoneme> = sched
            .iter()
            .filter(|e| e.phoneme == Phoneme::Oo)
            .collect();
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
            .sample_at(f32::midpoint(nasal_front_back.start_s, nasal_front_back.end_s))
            .formant
            .f[1];
        let mid_f2_back_back = back_back_track
            .sample_at(f32::midpoint(nasal_back_back.start_s, nasal_back_back.end_s))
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
        let (rising_stop_sched, rising_stop_track) =
            make_vcv(Phoneme::Ah, Phoneme::B, Phoneme::Ee);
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
            let mut frames = Vec::with_capacity(90);
            for i in 0..90 {
                let mut fr = TrackFrame {
                    time_s: (i as f32) * DEFAULT_TRACK_HOP_S,
                    ..TrackFrame::default()
                };
                if !(5..85).contains(&i) {
                    fr.sharp_boundary = true;
                    fr.formant.f = [200.0, 700.0, 1800.0, 3000.0, 4500.0, 5500.0, 6600.0, 7750.0];
                } else if i < 45 {
                    fr.formant.f = [300.0, 1000.0, 2000.0, 3200.0, 4500.0, 5500.0, 6600.0, 7750.0];
                } else {
                    fr.formant.f = [700.0, 2000.0, 3000.0, 3600.0, 4500.0, 5500.0, 6600.0, 7750.0];
                }
                frames.push(fr);
            }
            frames
        };

        let mut nominal = make_step_frames();
        smooth_formants_qta_zero_phase(&mut nominal, DEFAULT_TRACK_HOP_S, 32.0);

        // Sharp boundary frames remain bit-for-bit untouched.
        for i in [0, 4, 85, 89] {
            assert!((nominal[i].formant.f[0] - 200.0).abs() < 1e-6);
            assert!((nominal[i].formant.f[1] - 700.0).abs() < 1e-6);
            assert!((nominal[i].formant.f[2] - 1800.0).abs() < 1e-6);
        }

        // Zero overshoot across the entire non-sharp region.
        for fr in &nominal[5..85] {
            assert!((300.0..=700.0).contains(&fr.formant.f[0]));
            assert!((1000.0..=2000.0).contains(&fr.formant.f[1]));
            assert!((2000.0..=3000.0).contains(&fr.formant.f[2]));
        }

        // Zero-phase symmetry around the step boundary (44 vs 45) & speed ordering F3 > F2 > F1.
        let norm_progress = |frames: &[TrackFrame], idx: usize, k: usize, lo: f32, hi: f32| {
            (frames[idx].formant.f[k] - lo) / (hi - lo)
        };
        let p_f1 = norm_progress(&nominal, 52, 0, 300.0, 700.0);
        let p_f2 = norm_progress(&nominal, 52, 1, 1000.0, 2000.0);
        let p_f3 = norm_progress(&nominal, 52, 2, 2000.0, 3000.0);
        assert!(
            p_f3 > p_f2 && p_f2 > p_f1,
            "biomechanical QTA speed must order F3 ({p_f3:.3}) > F2 ({p_f2:.3}) > F1 ({p_f1:.3})"
        );
        // Zero-lag check: symmetric offset before/after step sums to 1.0 within tight tolerance.
        let sym_sum = norm_progress(&nominal, 40, 1, 1000.0, 2000.0)
            + norm_progress(&nominal, 49, 1, 1000.0, 2000.0);
        assert!(
            (sym_sum - 1.0).abs() < 0.04,
            "zero-phase QTA pass must be temporally symmetric (got sym_sum={sym_sum:.3})"
        );

        // Stiffness scaling: crisp (44 Hz) converges faster than sluggish (18 Hz).
        let mut slow = make_step_frames();
        let mut fast = make_step_frames();
        smooth_formants_qta_zero_phase(&mut slow, DEFAULT_TRACK_HOP_S, 18.0);
        smooth_formants_qta_zero_phase(&mut fast, DEFAULT_TRACK_HOP_S, 44.0);
        let slow_p2 = norm_progress(&slow, 52, 1, 1000.0, 2000.0);
        let fast_p2 = norm_progress(&fast, 52, 1, 1000.0, 2000.0);
        assert!(
            fast_p2 > slow_p2 + 0.04,
            "higher stiffness ({fast_p2:.3}) must converge faster than low stiffness ({slow_p2:.3})"
        );

        // 2. Steady-state single-vowel accuracy: compiled track hits canonical F1/F2/F3 within < 5 Hz.
        let profile = SpeakerProfile::neutral_male();
        for vowel in [Phoneme::Ee, Phoneme::Eh, Phoneme::Ae, Phoneme::Oo, Phoneme::Oh] {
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
            late_92.velum_open > mid_65.velum_open && mid_65.velum_open > early_30.velum_open + 0.10,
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
            make_seg(Phoneme::Uh, ArticulationPhase::Normal, Allophone::Default, 0.0, 0.10, 0.85),
            make_seg(Phoneme::T, ArticulationPhase::Closure, Allophone::Glottalized, 0.10, 0.16, 0.4),
            make_seg(Phoneme::N, ArticulationPhase::Normal, Allophone::Default, 0.16, 0.25, 0.35),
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
        let phrase_track =
            GlottisTrack::compile(&phrase_sched, &phrase_qta, &profile, None, DEFAULT_TRACK_HOP_S);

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
}
