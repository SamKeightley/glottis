//! Exact 3rd-order Quantitative Target Approximation (QTA) pitch and articulatory dynamics
//! following Prom-on, Xu & Thipakorn (JASA 2009) and Xu, Birkholz & Xu (2022).
//!
//! Each syllable interval `[t_0, t_1]` approaches a linear communicative pitch target
//! `y(τ) = m τ + b_0` (in semitones relative to speaker baseline `F0`) via the exact
//! analytical solution of the critically damped 3rd-order linear ODE:
//!
//! `(d/dτ + λ)³ [x(τ) - (m τ + b_0)] = 0`
//!
//! carrying exact `(x, dx/dt, d²x/dt²)` across every syllable boundary so the resulting
//! `F0` contour is strictly `C²`-continuous with zero pitch kinks or discontinuities.

use crate::profile::SpeakingHabits;
use crate::prosody::{
    ArticulationPhase, ClauseKind, Phoneme, ScheduledPhoneme, Utterance, VocalEventKind,
    schedule_utterance,
};

/// Minimum allowed QTA approach rate `λ` (s⁻¹) for numerical stability.
const MIN_LAMBDA_HZ: f64 = 1.0;
/// Maximum allowed QTA approach rate `λ` (s⁻¹) for numerical stability.
const MAX_LAMBDA_HZ: f64 = 120.0;
/// Default QTA approach rate `λ` (s⁻¹) when an invalid non-finite value is provided.
const DEFAULT_LAMBDA_HZ: f64 = 20.0;
/// Minimum clamped fundamental frequency in Hz returned by [`QtaContour::f0_hz_at`].
const MIN_F0_HZ: f32 = 24.0;
/// Maximum clamped fundamental frequency in Hz returned by [`QtaContour::f0_hz_at`].
const MAX_F0_HZ: f32 = 1_100.0;

/// Communicative linear pitch target for a single syllable interval in the 3rd-order QTA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchTarget {
    /// Start time of the syllable interval in seconds.
    pub start_s: f32,
    /// End time of the syllable interval in seconds.
    pub end_s: f32,
    /// Linear semitone slope `m` (st/s) of the communicative pitch target.
    pub slope_st_per_s: f32,
    /// Target semitone offset `b` at `end_s` relative to speaker baseline `base_f0_hz`.
    pub intercept_st: f32,
    /// Articulatory approach strength `λ` in s⁻¹ (typically `12.0..=38.0`; higher for
    /// stressed/focused or sung syllables, lower for relaxed unstressed syllables).
    pub lambda_hz: f32,
}

/// Continuous 3rd-order QTA dynamical state `(position, velocity, acceleration)` in semitones.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QtaState {
    /// Position in semitones relative to baseline `F0` (or scalar value in a dimension filter).
    pub x: f32,
    /// First time derivative (velocity) in semitones/s.
    pub dx: f32,
    /// Second time derivative (acceleration) in semitones/s².
    pub ddx: f32,
}

/// Internal high-precision analytical segment for one syllable interval `[start_s, end_s]`.
#[derive(Debug, Clone, Copy)]
struct QtaSegment {
    start_s: f64,
    end_s: f64,
    dur_s: f64,
    slope: f64,
    b0: f64,
    lambda: f64,
    c1: f64,
    c2: f64,
    c3: f64,
}

impl QtaSegment {
    /// Constructs an exact analytical segment starting from entry state `(x0, dx0, ddx0)`.
    fn from_target_and_entry(target: PitchTarget, entry: (f64, f64, f64)) -> Self {
        let start_s = sanitize_f64(target.start_s, 0.0);
        let end_s = sanitize_f64(target.end_s, start_s).max(start_s);
        let dur_s = (end_s - start_s).max(1e-9);
        let slope = sanitize_f64(target.slope_st_per_s, 0.0).clamp(-240.0, 240.0);
        let intercept = sanitize_f64(target.intercept_st, 0.0).clamp(-48.0, 48.0);
        let lambda = sanitize_f64(target.lambda_hz, DEFAULT_LAMBDA_HZ)
            .clamp(MIN_LAMBDA_HZ, MAX_LAMBDA_HZ);

        // Local coordinate target `y(τ) = slope * τ + b0` hits `y(dur_s) = intercept`.
        let b0 = intercept - slope * dur_s;
        let (pos0, vel0, acc0) = entry;
        let c1 = pos0 - b0;
        let c2 = vel0 + lambda * c1 - slope;
        let c3 = 0.5 * acc0 + lambda * c2 - 0.5 * lambda * lambda * c1;

        Self {
            start_s,
            end_s,
            dur_s,
            slope,
            b0,
            lambda,
            c1,
            c2,
            c3,
        }
    }

    /// Evaluates exact `(x, dx, ddx)` at local time `tau` in `[0.0, self.dur_s]`.
    #[inline]
    fn eval_local(&self, tau: f64) -> (f64, f64, f64) {
        eval_qta_analytical(
            tau,
            self.slope,
            self.b0,
            self.lambda,
            self.c1,
            self.c2,
            self.c3,
        )
    }
}

/// Evaluates the exact analytical 3rd-order QTA trajectory `(x, dx, ddx)` at local time `tau >= 0`.
#[inline]
fn eval_qta_analytical(
    tau: f64,
    slope: f64,
    b0: f64,
    lambda: f64,
    c1: f64,
    c2: f64,
    c3: f64,
) -> (f64, f64, f64) {
    let decay = (-lambda * tau).exp();
    let lam2 = lambda * lambda;

    let pos = slope * tau + b0 + (c1 + (c2 + c3 * tau) * tau) * decay;

    let q0 = c2 - lambda * c1;
    let q1 = 2.0 * c3 - lambda * c2;
    let q2 = -lambda * c3;
    let vel = slope + (q0 + (q1 + q2 * tau) * tau) * decay;

    let r0 = 2.0 * c3 - 2.0 * lambda * c2 + lam2 * c1;
    let r1 = lam2 * c2 - 4.0 * lambda * c3;
    let r2 = lam2 * c3;
    let acc = (r0 + (r1 + r2 * tau) * tau) * decay;

    (pos, vel, acc)
}

#[inline]
fn sanitize_f64(value: f32, fallback: f64) -> f64 {
    if value.is_finite() {
        f64::from(value)
    } else {
        fallback
    }
}

/// Precomputed exact `C²`-continuous 3rd-order QTA pitch contour over a sequence of
/// syllable [`PitchTarget`] intervals.
#[derive(Debug, Clone)]
pub struct QtaContour {
    targets: Vec<PitchTarget>,
    segments: Vec<QtaSegment>,
    initial_st: f64,
}

impl QtaContour {
    /// Builds a [`QtaContour`] in `O(N)` time by analytically propagating exact `(x, dx, ddx)`
    /// across every syllable interval so position, velocity, and acceleration are strictly
    /// continuous across all syllable boundaries.
    #[must_use]
    pub fn from_targets(targets: Vec<PitchTarget>, initial_st: f32) -> Self {
        let init = sanitize_f64(initial_st, 0.0).clamp(-48.0, 48.0);
        let mut segments = Vec::with_capacity(targets.len());
        let mut clean_targets = Vec::with_capacity(targets.len());
        let mut state = (init, 0.0_f64, 0.0_f64);

        for target in targets {
            if !target.start_s.is_finite()
                || !target.end_s.is_finite()
                || target.end_s <= target.start_s + 1e-6
            {
                continue;
            }
            let seg = QtaSegment::from_target_and_entry(target, state);
            state = seg.eval_local(seg.dur_s);
            segments.push(seg);
            clean_targets.push(target);
        }

        Self {
            targets: clean_targets,
            segments,
            initial_st: init,
        }
    }

    /// Returns the sanitized syllable [`PitchTarget`] intervals stored in this contour.
    #[must_use]
    pub fn targets(&self) -> &[PitchTarget] {
        &self.targets
    }

    /// Returns the number of active syllable segments in this contour.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.segments.len()
    }

    /// Returns `true` if this contour contains no syllable segments.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Evaluates the full `C²` dynamical state `(x, dx, ddx)` in semitones at `time_s`.
    #[must_use]
    pub fn state_at(&self, time_s: f32) -> QtaState {
        let (x, dx, ddx) = self.eval_f64(time_s);
        QtaState {
            x: x as f32,
            dx: dx as f32,
            ddx: ddx as f32,
        }
    }

    /// Evaluates the pitch offset in semitones relative to baseline `F0` at `time_s`.
    #[must_use]
    pub fn semitones_at(&self, time_s: f32) -> f32 {
        self.eval_f64(time_s).0 as f32
    }

    /// Evaluates the fundamental frequency in Hz at `time_s` relative to `base_f0_hz`,
    /// safely clamped to `24.0..=1100.0` Hz.
    #[must_use]
    pub fn f0_hz_at(&self, time_s: f32, base_f0_hz: f32) -> f32 {
        let base = if base_f0_hz.is_finite() && base_f0_hz > 0.0 {
            base_f0_hz.clamp(MIN_F0_HZ, MAX_F0_HZ)
        } else {
            120.0
        };
        let st = self.semitones_at(time_s).clamp(-36.0, 36.0);
        (base * 2.0_f32.powf(st / 12.0)).clamp(MIN_F0_HZ, MAX_F0_HZ)
    }

    /// Evaluates `(velocity_st_per_s, accel_st_per_s2)` at `time_s`.
    #[must_use]
    pub fn derivative_at(&self, time_s: f32) -> (f32, f32) {
        let (_, dx, ddx) = self.eval_f64(time_s);
        (dx as f32, ddx as f32)
    }

    /// Internal `O(log N)` high-precision evaluation of `(x, dx, ddx)` at `time_s`.
    fn eval_f64(&self, time_s: f32) -> (f64, f64, f64) {
        let Some(first) = self.segments.first() else {
            return (self.initial_st, 0.0, 0.0);
        };
        let t = sanitize_f64(time_s, first.start_s);
        if t <= first.start_s {
            return (self.initial_st, 0.0, 0.0);
        }
        let last = self.segments[self.segments.len() - 1];
        if t >= last.end_s {
            let (x_end, _, _) = last.eval_local(last.dur_s);
            return (x_end, 0.0, 0.0);
        }

        let idx = self
            .segments
            .partition_point(|seg| seg.end_s <= t)
            .min(self.segments.len() - 1);
        let seg = &self.segments[idx];
        let tau = (t - seg.start_s).clamp(0.0, seg.dur_s);
        seg.eval_local(tau)
    }
}

/// Real-time sample-by-sample critically damped 3rd-order QTA filter for smooth continuous
/// articulatory and acting director dimensions (effort, larynx height, vibrato, etc.).
///
/// Advances via the exact closed-form single-step transition matrix over `dt`, guaranteeing
/// unconditional stability at any sample rate or control-rate stride with zero overshoot on
/// step targets.
#[derive(Debug, Clone, Copy)]
pub struct QtaDimensionFilter {
    x: f64,
    dx: f64,
    ddx: f64,
    default_lambda_hz: f64,
}

impl QtaDimensionFilter {
    /// Creates a new 3rd-order dimension filter initialized at rest at `initial` with
    /// default approach strength `lambda_hz` (clamped to `1.0..=120.0` s⁻¹).
    #[must_use]
    pub fn new(initial: f32, lambda_hz: f32) -> Self {
        let x = sanitize_f64(initial, 0.0);
        let lam = sanitize_f64(lambda_hz, DEFAULT_LAMBDA_HZ).clamp(MIN_LAMBDA_HZ, MAX_LAMBDA_HZ);
        Self {
            x,
            dx: 0.0,
            ddx: 0.0,
            default_lambda_hz: lam,
        }
    }

    /// Immediately resets position to `val` with zero velocity and acceleration.
    pub fn reset(&mut self, val: f32) {
        self.x = sanitize_f64(val, 0.0);
        self.dx = 0.0;
        self.ddx = 0.0;
    }

    /// Returns the current filtered scalar value.
    #[must_use]
    pub const fn value(&self) -> f32 {
        self.x as f32
    }

    /// Returns the full continuous `(x, dx, ddx)` state of the filter.
    #[must_use]
    pub const fn state(&self) -> QtaState {
        QtaState {
            x: self.x as f32,
            dx: self.dx as f32,
            ddx: self.ddx as f32,
        }
    }

    /// Advances the filter by one exact closed-form analytical step `dt` (in seconds) toward
    /// a linear target `y(τ) = target + target_slope * τ` with approach rate `lambda_hz`.
    pub fn step(&mut self, target: f32, target_slope: f32, lambda_hz: f32, dt: f32) -> f32 {
        if !dt.is_finite() || dt <= 0.0 {
            return self.x as f32;
        }
        let tau = f64::from(dt);
        let b0 = sanitize_f64(target, self.x);
        let slope = sanitize_f64(target_slope, 0.0);
        let lambda = if lambda_hz.is_finite() && lambda_hz > 0.0 {
            f64::from(lambda_hz).clamp(MIN_LAMBDA_HZ, MAX_LAMBDA_HZ)
        } else {
            self.default_lambda_hz
        };

        let c1 = self.x - b0;
        let c2 = self.dx + lambda * c1 - slope;
        let c3 = 0.5 * self.ddx + lambda * c2 - 0.5 * lambda * lambda * c1;
        let (next_pos, next_vel, next_acc) =
            eval_qta_analytical(tau, slope, b0, lambda, c1, c2, c3);
        self.x = next_pos;
        self.dx = next_vel;
        self.ddx = next_acc;
        self.x as f32
    }
}

/// Internal phonological syllable span extracted from a scheduled clause.
#[derive(Debug, Clone, Copy)]
struct SyllableSpan {
    start_s: f32,
    end_s: f32,
    vowel_start_s: f32,
    stress: f32,
    is_nuclear: bool,
    focus_boost: f32,
    f0_shift_st: f32,
    sing_f0_hz: Option<f32>,
    intrinsic_f0_st: f32,
    voiced_obstruent_onset: bool,
}

/// Whalen & Levitt (1995) intrinsic vowel `F0` perturbation in semitones relative to neutral.
const fn intrinsic_vowel_f0_st(phoneme: Phoneme) -> f32 {
    match phoneme {
        Phoneme::Ee | Phoneme::Oo => 0.80,
        Phoneme::Ih | Phoneme::Uu => 0.40,
        Phoneme::Ah | Phoneme::Ae | Phoneme::Aw => -0.35,
        _ => 0.0,
    }
}

/// Returns `true` for voiced obstruents (`B, D, G, V, Dh, Z, Zh`) that cause a subtle
/// larynx-lowering `F0` dip at syllable entry.
const fn is_voiced_obstruent(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::B
            | Phoneme::D
            | Phoneme::G
            | Phoneme::V
            | Phoneme::Dh
            | Phoneme::Z
            | Phoneme::Zh
    )
}

/// Positional, accent-terracing, and focus flags describing one syllable inside its prosodic clause.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct SyllableRole {
    progress: f32,
    stress: f32,
    accent_index: usize,
    is_nuclear: bool,
    focus_boost: f32,
    post_focus_boost: f32,
    is_first: bool,
    is_last: bool,
    is_single: bool,
    is_focus: bool,
    is_post_focus: bool,
}

const fn is_diphthong_pair(first: Phoneme, second: Phoneme) -> bool {
    matches!(
        (first, second),
        (Phoneme::Ah | Phoneme::Eh | Phoneme::Aw, Phoneme::Ee)
            | (Phoneme::Oh, Phoneme::Uu)
            | (Phoneme::Ah, Phoneme::Oo)
    )
}

const fn is_speech_segment(seg: &ScheduledPhoneme) -> bool {
    matches!(seg.director.vocal_kind, VocalEventKind::Speech)
        && !matches!(seg.phoneme, Phoneme::Silence | Phoneme::Breath)
}

/// Groups a contiguous slice of speech segments inside one clause into phonological syllables
/// (each vowel nucleus — fusing diphthong pairs — plus surrounding onset/coda consonants).
fn syllabify_clause(clause: &[ScheduledPhoneme]) -> Vec<SyllableSpan> {
    if clause.is_empty() {
        return Vec::new();
    }

    // Identify vowel-nucleus index ranges `(nuc_start, nuc_end_exclusive)` fusing diphthongs.
    let mut nuclei: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < clause.len() {
        if clause[i].phoneme.is_vowel() {
            let start = i;
            let mut end = i + 1;
            if end < clause.len()
                && clause[end].phoneme.is_vowel()
                && is_diphthong_pair(clause[i].phoneme, clause[end].phoneme)
                && clause[i].director.sing_f0_hz == clause[end].director.sing_f0_hz
            {
                end += 1;
            }
            nuclei.push((start, end));
            i = end;
        } else {
            i += 1;
        }
    }

    // Fallback for consonant-only utterances (e.g. "shh"): single unstressed span.
    if nuclei.is_empty() {
        let first = &clause[0];
        let last = &clause[clause.len() - 1];
        return vec![SyllableSpan {
            start_s: first.start_s,
            end_s: last.end_s,
            vowel_start_s: first.start_s,
            stress: first.stress,
            is_nuclear: false,
            focus_boost: first.director.focus_boost.clamp(0.0, 1.0),
            f0_shift_st: first.director.f0_shift_st,
            sing_f0_hz: first.director.sing_f0_hz,
            intrinsic_f0_st: 0.0,
            voiced_obstruent_onset: false,
        }];
    }

    // Partition intervening consonants using maximal onset: final consonant before the next
    // vowel joins the next syllable's onset (keeping multi-phase plosive Closure/Burst/Aspiration
    // grouped as one onset consonant); earlier cluster consonants stay in the coda.
    let count = nuclei.len();
    let mut syl_ranges: Vec<(usize, usize)> = Vec::with_capacity(count);
    let mut cur_start = 0usize;
    for (k, &(_, coda_start)) in nuclei.iter().enumerate() {
        let cur_end = if k + 1 < count {
            let next_nuc = nuclei[k + 1].0;
            if next_nuc > coda_start {
                let mut onset_start = next_nuc - 1;
                if clause[onset_start].phoneme.is_plosive() {
                    let plosive = clause[onset_start].phoneme;
                    while onset_start > coda_start
                        && clause[onset_start].phase != ArticulationPhase::Closure
                        && clause[onset_start - 1].phoneme == plosive
                    {
                        onset_start -= 1;
                    }
                }
                onset_start
            } else {
                next_nuc
            }
        } else {
            clause.len()
        };
        let clamped_end = cur_end.max(cur_start + 1);
        syl_ranges.push((cur_start, clamped_end));
        cur_start = clamped_end;
    }

    let mut out = Vec::with_capacity(count);
    for (k, &(s_idx, e_idx)) in syl_ranges.iter().enumerate() {
        let (nuc_start, nuc_end) = nuclei[k];
        let seg_slice = &clause[s_idx..e_idx.min(clause.len())];
        let nuc_slice = &clause[nuc_start..nuc_end];

        let stress = nuc_slice
            .iter()
            .map(|s| s.stress.clamp(0.0, 1.0))
            .fold(0.0_f32, f32::max);
        let is_nuclear = nuc_slice.iter().any(|s| s.is_nuclear_accent);
        let focus_boost = nuc_slice
            .iter()
            .map(|s| s.director.focus_boost.clamp(0.0, 1.0))
            .fold(0.0_f32, f32::max);
        let primary_nuc = &clause[nuc_start];
        let voiced_obstruent_onset =
            nuc_start > 0 && is_voiced_obstruent(clause[nuc_start - 1].phoneme);

        out.push(SyllableSpan {
            start_s: seg_slice[0].start_s,
            end_s: seg_slice[seg_slice.len() - 1].end_s,
            vowel_start_s: primary_nuc.start_s,
            stress,
            is_nuclear,
            focus_boost,
            f0_shift_st: primary_nuc.director.f0_shift_st,
            sing_f0_hz: primary_nuc.director.sing_f0_hz,
            intrinsic_f0_st: intrinsic_vowel_f0_st(primary_nuc.phoneme),
            voiced_obstruent_onset,
        });
    }
    out
}

/// Computes `(slope_st_per_s, intercept_st, lambda_hz)` for a single spoken syllable given its
/// clause contour type, `ToBI` pitch-accent downstep terrace (`H* -> !H* -> !H*`), and Xu (2009)
/// focus / Post-Focus Compression (PFC) role.
#[allow(clippy::too_many_lines)]
fn spoken_syllable_target(
    clause_kind: ClauseKind,
    role: SyllableRole,
    range_scale: f32,
) -> (f32, f32, f32) {
    // ToBI musical downstep terracing: each successive non-nuclear stressed accent steps down
    // smoothly by -1.15 st (bounded at -4.0 st) and resets fresh at each IP / IntermediatePhrase.
    let downstep = if role.stress >= 0.55 && !role.is_nuclear && role.focus_boost <= 0.05 {
        -((role.accent_index as f32) * 1.15).min(4.0)
    } else {
        0.0
    };
    let pfc_boost = role.post_focus_boost;

    match clause_kind {
        ClauseKind::Statement => {
            if role.is_single {
                return (-14.0 * range_scale, -1.6 * range_scale, 28.0);
            }
            let base_decl = 2.2 - 2.6 * role.progress;
            let (slope, intercept, lambda) = if role.is_last {
                (-14.0, -3.2, 24.0)
            } else if role.is_post_focus {
                // Xu (2009) Post-Focus Compression (PFC): lowered, flattened post-focal floor.
                let pfc_target = (base_decl - 2.1 - 1.3 * pfc_boost).min(-1.7 - 0.9 * pfc_boost);
                (-3.0 * (1.0 - 0.4 * pfc_boost), pfc_target, 20.0 + 4.0 * pfc_boost)
            } else if role.is_focus {
                (5.0, base_decl + 2.8, 32.0)
            } else if role.is_first {
                (4.5, 2.2 + 0.8 * role.stress, 25.0)
            } else if role.stress >= 0.55 {
                (3.5, base_decl + 2.1 * role.stress + downstep, 27.0)
            } else {
                (-2.0, base_decl - 0.3, 14.5)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
        ClauseKind::Exclamation => {
            let exc = 1.35 * range_scale;
            let base_decl = 2.8 - 3.2 * role.progress;
            let (slope, intercept, lambda) = if role.is_last {
                if role.is_single {
                    (-16.0, 1.2, 34.0)
                } else {
                    (-18.0, -2.0, 30.0)
                }
            } else if role.is_post_focus {
                let pfc_target = (base_decl - 1.8 - 1.2 * pfc_boost).min(-1.2 - 0.8 * pfc_boost);
                (-4.0 * (1.0 - 0.35 * pfc_boost), pfc_target, 20.0 + 4.0 * pfc_boost)
            } else if role.is_focus {
                (8.0, base_decl + 3.4, 36.0)
            } else if role.is_first {
                (9.0, 3.0 + 0.8 * role.stress, 32.0)
            } else if role.stress >= 0.55 {
                (5.0, base_decl + 2.2 * role.stress + downstep, 30.0)
            } else {
                (-2.5, base_decl, 16.0)
            };
            (slope * exc, intercept * exc, lambda)
        }
        ClauseKind::Continuation | ClauseKind::IntermediatePhrase => {
            let is_ip = clause_kind == ClauseKind::IntermediatePhrase;
            let base_decl = if is_ip {
                1.2 - 1.6 * role.progress
            } else {
                1.6 - 2.2 * role.progress
            };
            let (slope, intercept, lambda) = if role.is_last {
                // Non-final continuation rise (+1.6 st comma, +0.9 st H- intermediate phrase).
                if is_ip { (6.0, 0.9, 23.0) } else { (9.0, 1.6, 25.0) }
            } else if role.is_post_focus {
                (
                    -2.0 * (1.0 - 0.35 * pfc_boost),
                    base_decl - 1.1 - 1.1 * pfc_boost,
                    18.0 + 4.0 * pfc_boost,
                )
            } else if role.is_focus {
                (4.5, base_decl + 2.3, 30.0)
            } else if role.is_first {
                (3.5, 1.8 + 0.6 * role.stress, 24.0)
            } else if role.stress >= 0.55 {
                (3.0, base_decl + 1.6 * role.stress + downstep, 25.0)
            } else {
                (-1.5, base_decl - 0.2, 14.0)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
        ClauseKind::WhQuestion => {
            // Strong focus peak on WH-word + declarative fall + post-focus compression.
            let base_decl = 2.6 - 3.4 * role.progress;
            let (slope, intercept, lambda) = if role.is_last && !role.is_single {
                (-12.0, -3.0, 24.0)
            } else if role.is_first {
                (7.5, 3.4 + 0.6 * role.stress, 34.0)
            } else if role.is_post_focus {
                let pfc_target = (base_decl - 1.8 - 1.2 * pfc_boost).min(-1.2 - 0.8 * pfc_boost);
                (-3.5 * (1.0 - 0.35 * pfc_boost), pfc_target, 19.0 + 4.0 * pfc_boost)
            } else if role.is_focus {
                (4.0, base_decl + 2.6, 32.0)
            } else if role.stress >= 0.55 {
                (2.5, base_decl + 1.6 * role.stress + downstep, 26.0)
            } else {
                (-2.5, base_decl - 0.4, 15.0)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
        ClauseKind::YesNoQuestion => {
            // Polar yes/no question: slight pre-boundary dip into steep final rising target.
            let base_decl = 1.2 - 1.6 * role.progress;
            let (slope, intercept, lambda) = if role.is_last {
                (22.0, 5.5, 33.0)
            } else if role.is_post_focus && pfc_boost > 0.05 {
                (
                    -2.0,
                    (base_decl - 1.4 - 1.0 * pfc_boost).min(-1.0),
                    20.0 + 3.0 * pfc_boost,
                )
            } else if role.is_first {
                (3.0, 1.5 + 0.5 * role.stress, 24.0)
            } else if role.is_focus {
                (4.0, base_decl + 1.8, 28.0)
            } else if role.stress >= 0.55 {
                (2.5, base_decl + 1.4 * role.stress + downstep, 24.0)
            } else {
                (-1.5, base_decl - 0.4, 15.0)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
    }
}

fn push_syllable_target_with_onset_dip(
    syl: &SyllableSpan,
    slope: f32,
    intercept: f32,
    lambda: f32,
    out: &mut Vec<PitchTarget>,
) {
    if syl.voiced_obstruent_onset {
        let dip_end_s = (syl.vowel_start_s + 0.035).min(syl.end_s - 0.035);
        if dip_end_s > syl.start_s + 0.015 && syl.end_s - dip_end_s > 0.015 {
            let y_at_dip_end = intercept - slope * (syl.end_s - dip_end_s);
            out.push(PitchTarget {
                start_s: syl.start_s,
                end_s: dip_end_s,
                slope_st_per_s: slope,
                intercept_st: (y_at_dip_end - 0.45).clamp(-36.0, 36.0),
                lambda_hz: lambda.max(28.0),
            });
            out.push(PitchTarget {
                start_s: dip_end_s,
                end_s: syl.end_s,
                slope_st_per_s: slope,
                intercept_st: intercept,
                lambda_hz: lambda,
            });
        } else {
            out.push(PitchTarget {
                start_s: syl.start_s,
                end_s: syl.end_s,
                slope_st_per_s: slope,
                intercept_st: (intercept - 0.45).clamp(-36.0, 36.0),
                lambda_hz: lambda,
            });
        }
    } else {
        out.push(PitchTarget {
            start_s: syl.start_s,
            end_s: syl.end_s,
            slope_st_per_s: slope,
            intercept_st: intercept,
            lambda_hz: lambda,
        });
    }
}

/// Computes linguistically grounded Xu (2009) & `ToBI` [`PitchTarget`] entries for one clause's
/// syllables, including downstep terracing (`H* -> !H*`), contrastive `L+H*` `[focus]` rises,
/// post-focus compression (PFC), and clean pitch resets across `IntermediatePhrase` boundaries.
fn assign_clause_targets(
    syllables: &[SyllableSpan],
    clause_kind: ClauseKind,
    habits: &SpeakingHabits,
    out: &mut Vec<PitchTarget>,
) {
    let count = syllables.len();
    if count == 0 {
        return;
    }

    let base_f0 = habits.base_f0_hz.clamp(MIN_F0_HZ, MAX_F0_HZ);
    let range_scale = (habits.f0_range_semitones / 7.0).clamp(0.45, 2.2);
    let focus_idx = find_focus_syllable(syllables, clause_kind);
    let clause_focus_boost = focus_idx.map_or(0.0, |f| syllables[f].focus_boost);
    let mut accent_index = 0usize;

    for (idx, syl) in syllables.iter().enumerate() {
        if let Some(sing_hz) = syl.sing_f0_hz {
            let locked_st = 12.0 * (sing_hz.clamp(MIN_F0_HZ, MAX_F0_HZ) / base_f0).log2()
                + syl.f0_shift_st;
            out.push(PitchTarget {
                start_s: syl.start_s,
                end_s: syl.end_s,
                slope_st_per_s: 0.0,
                intercept_st: locked_st.clamp(-36.0, 36.0),
                lambda_hz: 42.0,
            });
            continue;
        }

        let is_stressed_accent = syl.stress >= 0.55;
        let cur_accent_idx = accent_index;
        if is_stressed_accent {
            accent_index += 1;
        }

        let is_focus = focus_idx == Some(idx);
        let is_post_focus = focus_idx.is_some_and(|f| idx > f);
        let role = SyllableRole {
            progress: if count > 1 {
                (idx as f32) / ((count - 1) as f32)
            } else {
                1.0
            },
            stress: syl.stress,
            accent_index: cur_accent_idx,
            is_nuclear: syl.is_nuclear,
            focus_boost: syl.focus_boost,
            post_focus_boost: if is_post_focus {
                clause_focus_boost
            } else {
                0.0
            },
            is_first: idx == 0,
            is_last: idx + 1 == count,
            is_single: count == 1,
            is_focus,
            is_post_focus,
        };
        let (mut slope, mut raw_intercept, mut lambda) =
            spoken_syllable_target(clause_kind, role, range_scale);

        // Narrow contrastive `[focus]` (`L+H*` steep rise + strong prominence).
        let contrastive_active = syl.focus_boost > 0.05 && (is_focus || syl.stress >= 0.55);
        if contrastive_active && role.is_last && clause_kind != ClauseKind::YesNoQuestion {
            let dur = syl.end_s - syl.start_s;
            if dur > 0.06 {
                let peak_end = syl.start_s + dur * 0.58;
                let peak_intercept = (raw_intercept.max(0.0)
                    + 3.2 * syl.focus_boost * range_scale
                    + syl.intrinsic_f0_st
                    + syl.f0_shift_st)
                    .clamp(-36.0, 36.0);
                out.push(PitchTarget {
                    start_s: syl.start_s,
                    end_s: peak_end,
                    slope_st_per_s: 14.0 * syl.focus_boost * range_scale,
                    intercept_st: peak_intercept,
                    lambda_hz: 36.0,
                });
                let tail_intercept =
                    (raw_intercept + syl.intrinsic_f0_st + syl.f0_shift_st).clamp(-36.0, 36.0);
                out.push(PitchTarget {
                    start_s: peak_end,
                    end_s: syl.end_s,
                    slope_st_per_s: slope,
                    intercept_st: tail_intercept,
                    lambda_hz: lambda.max(28.0),
                });
                continue;
            }
        }
        if contrastive_active {
            slope += 14.0 * syl.focus_boost * range_scale;
            raw_intercept += 3.2 * syl.focus_boost * range_scale;
            lambda = lambda.max(36.0);
        }

        let intercept = (raw_intercept + syl.intrinsic_f0_st + syl.f0_shift_st).clamp(-36.0, 36.0);
        push_syllable_target_with_onset_dip(syl, slope, intercept, lambda, out);
    }
}

/// Selects the primary focus syllable index within a clause for peak accent & post-focus
/// compression (PFC).
fn find_focus_syllable(syllables: &[SyllableSpan], clause_kind: ClauseKind) -> Option<usize> {
    if syllables.is_empty() {
        return None;
    }
    if let Some((idx, _)) = syllables
        .iter()
        .enumerate()
        .filter(|(_, s)| s.focus_boost > 0.05)
        .max_by(|(ia, a), (ib, b)| {
            a.stress
                .total_cmp(&b.stress)
                .then_with(|| ia.cmp(ib))
        })
    {
        return Some(idx);
    }
    if let Some(emph) = syllables.iter().position(|s| s.stress >= 0.98) {
        return Some(emph);
    }
    if clause_kind == ClauseKind::WhQuestion {
        return Some(0);
    }
    if let Some(nuc) = syllables.iter().rposition(|s| s.is_nuclear) {
        return Some(nuc);
    }
    syllables
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.stress.total_cmp(&b.stress))
        .map(|(i, _)| i)
}

#[inline]
fn target_midpoint_st(target: &PitchTarget) -> f32 {
    let dur = (target.end_s - target.start_s).max(0.0);
    (target.intercept_st - target.slope_st_per_s * dur * 0.5).clamp(-12.0, 12.0)
}

/// Builds a complete `C²`-continuous 3rd-order [`QtaContour`] directly from an already
/// scheduled phoneme timeline (from [`schedule_utterance`]).
#[must_use]
pub fn build_qta_targets_from_scheduled(
    scheduled: &[ScheduledPhoneme],
    habits: &SpeakingHabits,
) -> QtaContour {
    if scheduled.is_empty() {
        return QtaContour::from_targets(Vec::new(), 0.0);
    }

    // Partition `scheduled` into alternating speech-clause runs and pause/breath/non-speech spans.
    let mut raw_targets: Vec<PitchTarget> = Vec::with_capacity(scheduled.len());
    let mut idx = 0usize;
    while idx < scheduled.len() {
        if !is_speech_segment(&scheduled[idx]) {
            let start_s = scheduled[idx].start_s;
            while idx < scheduled.len() && !is_speech_segment(&scheduled[idx]) {
                idx += 1;
            }
            let end_s = scheduled[idx - 1].end_s;
            // Placeholder bridging target; intercept will be resolved smoothly below.
            raw_targets.push(PitchTarget {
                start_s,
                end_s,
                slope_st_per_s: 0.0,
                intercept_st: f32::NAN,
                lambda_hz: 11.0,
            });
            continue;
        }

        let clause_start = scheduled[idx].clause_start_s;
        let clause_end = scheduled[idx].clause_end_s;
        let clause_kind = scheduled[idx].clause_kind;
        let run_start = idx;
        while idx < scheduled.len()
            && (scheduled[idx].clause_start_s - clause_start).abs() < 1e-4
            && (scheduled[idx].clause_end_s - clause_end).abs() < 1e-4
            && scheduled[idx].clause_kind == clause_kind
            && (is_speech_segment(&scheduled[idx])
                || (scheduled[idx].phoneme == Phoneme::Silence
                    && (scheduled[idx].end_s - scheduled[idx].start_s) < 0.06))
        {
            idx += 1;
        }
        // Trim any trailing hiatus silence back out of the clause run so pauses bridge cleanly.
        while idx > run_start && !is_speech_segment(&scheduled[idx - 1]) {
            idx -= 1;
        }
        let syllables = syllabify_clause(&scheduled[run_start..idx]);
        assign_clause_targets(&syllables, clause_kind, habits, &mut raw_targets);
    }

    let first_speech_st = raw_targets
        .iter()
        .find(|t| t.intercept_st.is_finite())
        .map_or(0.0_f32, target_midpoint_st);

    // Resolve placeholder pause/breath targets in O(N): point toward the upcoming clause onset,
    // or hold the last speech end level on utterance-final trailing silence.
    let mut next_onset: Option<f32> = None;
    for target in raw_targets.iter_mut().rev() {
        if target.intercept_st.is_finite() {
            next_onset = Some(target_midpoint_st(target));
        } else if let Some(onset) = next_onset {
            target.intercept_st = onset;
        }
    }
    let mut last_valid_st = first_speech_st;
    for target in &mut raw_targets {
        if target.intercept_st.is_finite() {
            last_valid_st = target.intercept_st;
        } else {
            target.intercept_st = last_valid_st;
        }
    }

    QtaContour::from_targets(raw_targets, first_speech_st)
}

/// Schedules an [`Utterance`] and constructs its linguistically grounded, `C²`-continuous
/// 3rd-order QTA pitch contour ([`QtaContour`]) following Prom-on, Xu & Thipakorn (JASA 2009).
#[must_use]
pub fn build_qta_targets(utterance: &Utterance, habits: &SpeakingHabits) -> QtaContour {
    let scheduled = schedule_utterance(utterance, habits);
    build_qta_targets_from_scheduled(&scheduled, habits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;
    use crate::prosody::PhonemeEvent;
    use crate::text::text_to_utterance;

    #[test]
    fn exact_c2_continuity_across_every_syllable_boundary() {
        let targets = vec![
            PitchTarget {
                start_s: 0.0,
                end_s: 0.16,
                slope_st_per_s: 12.0,
                intercept_st: 3.2,
                lambda_hz: 26.0,
            },
            PitchTarget {
                start_s: 0.16,
                end_s: 0.34,
                slope_st_per_s: -18.0,
                intercept_st: -2.4,
                lambda_hz: 32.0,
            },
            PitchTarget {
                start_s: 0.34,
                end_s: 0.55,
                slope_st_per_s: 24.0,
                intercept_st: 5.5,
                lambda_hz: 35.0,
            },
            PitchTarget {
                start_s: 0.55,
                end_s: 0.78,
                slope_st_per_s: -10.0,
                intercept_st: -3.5,
                lambda_hz: 16.0,
            },
        ];
        let contour = QtaContour::from_targets(targets, 0.5);
        assert_eq!(contour.len(), 4);

        let eps = 1e-6_f32;
        for pair in contour.targets().windows(2) {
            let boundary = pair[0].end_s;
            let left_pos = contour.semitones_at(boundary - eps);
            let right_pos = contour.semitones_at(boundary + eps);
            let (left_vel, left_acc) = contour.derivative_at(boundary - eps);
            let (right_vel, right_acc) = contour.derivative_at(boundary + eps);

            let pos_jump = (right_pos - left_pos - left_vel * (2.0 * eps)).abs();
            let vel_jump = (right_vel - left_vel - left_acc * (2.0 * eps)).abs();
            let acc_delta = (right_acc - left_acc).abs();

            assert!(
                pos_jump < 1e-3,
                "position discontinuity at t={boundary}: jump={pos_jump}"
            );
            assert!(
                vel_jump < 1e-3,
                "velocity discontinuity at t={boundary}: jump={vel_jump}"
            );
            assert!(
                acc_delta < 1.0,
                "acceleration jump too large across 2e-6 s at t={boundary}: left={left_acc}, right={right_acc}"
            );
        }

        // Exact analytical C² boundary identity directly between adjacent segments (< 1e-7).
        for pair in contour.segments.windows(2) {
            let (end_pos, end_vel, end_acc) = pair[0].eval_local(pair[0].dur_s);
            let (beg_pos, beg_vel, beg_acc) = pair[1].eval_local(0.0);
            assert!((end_pos - beg_pos).abs() < 1e-9);
            assert!((end_vel - beg_vel).abs() < 1e-8);
            assert!((end_acc - beg_acc).abs() < 1e-7);
        }
    }

    #[test]
    fn long_contour_remains_strictly_bounded_and_finite() {
        let mut targets = Vec::with_capacity(200);
        let mut cursor = 0.0_f32;
        for idx in 0_usize..200 {
            let dur = 0.14_f32;
            let sign = if idx.is_multiple_of(2) { 1.0_f32 } else { -1.0_f32 };
            targets.push(PitchTarget {
                start_s: cursor,
                end_s: cursor + dur,
                slope_st_per_s: sign * 25.0,
                intercept_st: sign * 5.0,
                lambda_hz: 15.0 + ((idx % 5) as f32) * 5.0,
            });
            cursor += dur;
        }
        let contour = QtaContour::from_targets(targets, 0.0);
        for step in 0..2_800 {
            let time_s = (step as f32) * 0.01;
            let st = contour.semitones_at(time_s);
            let f0 = contour.f0_hz_at(time_s, 120.0);
            let (vel, acc) = contour.derivative_at(time_s);
            assert!(
                st.is_finite() && st.abs() < 20.0,
                "unstable st={st} at t={time_s}"
            );
            assert!((24.0..=1_100.0).contains(&f0));
            assert!(vel.is_finite() && acc.is_finite());
        }
    }

    #[test]
    fn question_rises_strongly_while_declarative_statement_declines() {
        let habits = SpeakerProfile::neutral_male().habits;
        let stmt_utt = text_to_utterance("The voice is clear today.");
        let ques_utt = text_to_utterance("Is the voice clear today?");

        let stmt_sched = schedule_utterance(&stmt_utt, &habits);
        let ques_sched = schedule_utterance(&ques_utt, &habits);
        let stmt_qta = build_qta_targets(&stmt_utt, &habits);
        let ques_qta = build_qta_targets(&ques_utt, &habits);

        let speech_span = |sched: &[ScheduledPhoneme]| -> (f32, f32) {
            let first = sched
                .iter()
                .find(|s| is_speech_segment(s))
                .expect("first speech");
            let last = sched
                .iter()
                .rfind(|s| is_speech_segment(s))
                .expect("last speech");
            (first.start_s, last.end_s)
        };

        let (stmt_s0, stmt_s1) = speech_span(&stmt_sched);
        let stmt_start = stmt_qta.semitones_at(stmt_s0 + 0.05);
        let stmt_end = stmt_qta.semitones_at(stmt_s1 - 0.02);
        assert!(
            stmt_start > stmt_end + 1.5,
            "declarative statement must decline from onset to end: start={stmt_start:.2}, end={stmt_end:.2}"
        );

        let (ques_s0, ques_s1) = speech_span(&ques_sched);
        let ques_mid = ques_qta.semitones_at(f32::midpoint(ques_s0, ques_s1));
        let ques_end = ques_qta.semitones_at(ques_s1 - 0.01);
        assert!(
            ques_end > ques_mid + 2.0 && ques_end > stmt_end + 4.0,
            "yes/no question must rise steeply at clause end: mid={ques_mid:.2}, q_end={ques_end:.2}, s_end={stmt_end:.2}"
        );
    }

    #[test]
    fn exclamation_continuation_wh_and_post_focus_compression_behave_linguistically() {
        let habits = SpeakerProfile::neutral_male().habits;

        let stmt = build_qta_targets(&text_to_utterance("Hello world."), &habits);
        let excl = build_qta_targets(&text_to_utterance("Hello world!"), &habits);
        let cont = build_qta_targets(&text_to_utterance("Hello world, today."), &habits);

        let max_st = |c: &QtaContour| -> f32 {
            c.targets()
                .iter()
                .map(|t| c.semitones_at(f32::midpoint(t.start_s, t.end_s)))
                .fold(f32::NEG_INFINITY, f32::max)
        };
        assert!(
            max_st(&excl) > max_st(&stmt) + 0.5,
            "exclamation should expand peak pitch range above statement: excl={:.2}, stmt={:.2}",
            max_st(&excl),
            max_st(&stmt)
        );
        assert!(!cont.is_empty());

        // Post-focus compression (PFC): emphasizing early word suppresses later pitch targets.
        let neutral_utt = text_to_utterance("The voice is clear today.");
        let focus_utt = text_to_utterance("The [stress] VOICE is clear today.");
        let neutral = build_qta_targets(&neutral_utt, &habits);
        let early_focus = build_qta_targets(&focus_utt, &habits);
        let clear_seg = schedule_utterance(&neutral_utt, &habits)
            .into_iter()
            .rfind(|s| s.phoneme == Phoneme::Ih)
            .expect("missing /ih/ in clear");
        let t_clear = f32::midpoint(clear_seg.start_s, clear_seg.end_s);
        assert!(
            early_focus.semitones_at(t_clear) < neutral.semitones_at(t_clear) - 1.0,
            "post-focus compression should suppress post-focus syllable pitch: focus={:.2}, neutral={:.2}",
            early_focus.semitones_at(t_clear),
            neutral.semitones_at(t_clear)
        );
    }

    #[test]
    fn singing_lock_and_f0_shift_are_respected_by_qta() {
        let habits = SpeakerProfile::neutral_male().habits;
        let utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.35).with_sing_f0(220.0),
                PhonemeEvent::with_duration(Phoneme::Ee, 0.85, 0.35).with_sing_f0(330.0),
            ],
            is_question: false,
        };
        let sched = schedule_utterance(&utt, &habits);
        let contour = build_qta_targets_from_scheduled(&sched, &habits);
        let pitch_low = contour.f0_hz_at(sched[0].end_s - 0.02, habits.base_f0_hz);
        let pitch_high = contour.f0_hz_at(sched[1].end_s - 0.02, habits.base_f0_hz);
        assert!(
            (pitch_low - 220.0).abs() < 1.5,
            "singing QTA should lock tightly to A3 (220 Hz), got {pitch_low:.2}"
        );
        assert!(
            (pitch_high - 330.0).abs() < 2.0,
            "singing QTA should lock tightly to E4 (330 Hz), got {pitch_high:.2}"
        );

        // Verify `f0_shift_st` shifts spoken targets upward by the requested semitones.
        let base_utt = text_to_utterance("hello world.");
        let mut shifted_utt = base_utt.clone();
        for ev in &mut shifted_utt.events {
            ev.director.f0_shift_st = 4.0;
        }
        let base_sched = schedule_utterance(&base_utt, &habits);
        let mid_t = f32::midpoint(base_sched[1].start_s, base_sched[base_sched.len() - 2].end_s);
        let base_qta = build_qta_targets(&base_utt, &habits);
        let shifted_qta = build_qta_targets(&shifted_utt, &habits);
        let diff = shifted_qta.semitones_at(mid_t) - base_qta.semitones_at(mid_t);
        assert!(
            (diff - 4.0).abs() < 0.25,
            "expected +4 st shift in QTA contour, got {diff:.2}"
        );
    }

    #[test]
    fn dimension_filter_converges_without_overshoot_and_matches_closed_form() {
        let lambda = 24.0_f32;
        let dt = 1.0 / 44_100.0_f32;
        let mut filter = QtaDimensionFilter::new(0.0, lambda);

        let mut max_val = 0.0_f32;
        let mut prev_val = 0.0_f32;
        let steps = 22_050; // 0.5 s -> lambda*T = 12
        for _ in 0..steps {
            let val = filter.step(1.0, 0.0, lambda, dt);
            assert!(val.is_finite());
            assert!(
                val >= prev_val - 1e-6,
                "critically damped 3rd-order step response must be monotonic: prev={prev_val}, cur={val}"
            );
            max_val = max_val.max(val);
            prev_val = val;
        }

        // Exact semigroup analytical value at T = 0.5 s: 1 - (1 + λT + 0.5 (λT)²) exp(-λT).
        let lt = f64::from(lambda) * 0.5_f64;
        let exact = (1.0 - (1.0 + lt + 0.5 * lt * lt) * (-lt).exp()) as f32;
        assert!(
            (filter.value() - exact).abs() < 1e-4,
            "sample-by-sample filter must match closed-form solution: got={}, exact={exact}",
            filter.value()
        );
        assert!(
            max_val <= 1.0 + 1e-5,
            "must not overshoot step target: max={max_val}"
        );

        // Verify reset clears state cleanly.
        filter.reset(-0.5);
        let state = filter.state();
        assert!(
            (state.x - (-0.5)).abs() < 1e-6
                && state.dx.abs() < 1e-6
                && state.ddx.abs() < 1e-6
        );
    }

    #[test]
    fn intrinsic_vowel_f0_raises_high_vowels_and_voiced_obstruent_dips_onset() {
        let habits = SpeakerProfile::neutral_male().habits;

        // Identical carrier frame `[M, vowel, N]` with matched durations isolating Whalen & Levitt IF0.
        let make_vowel_utt = |vowel: Phoneme| Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::M, 0.3, 0.08),
                PhonemeEvent::with_duration(vowel, 0.85, 0.16),
                PhonemeEvent::with_duration(Phoneme::N, 0.3, 0.08),
            ],
            is_question: false,
        };
        let ee_utt = make_vowel_utt(Phoneme::Ee);
        let ih_utt = make_vowel_utt(Phoneme::Ih);
        let ah_utt = make_vowel_utt(Phoneme::Ah);

        let ee_qta = build_qta_targets(&ee_utt, &habits);
        let ih_qta = build_qta_targets(&ih_utt, &habits);
        let ah_qta = build_qta_targets(&ah_utt, &habits);

        let sample_t = 0.22_f32;
        let ee_f0 = ee_qta.f0_hz_at(sample_t, habits.base_f0_hz);
        let ih_f0 = ih_qta.f0_hz_at(sample_t, habits.base_f0_hz);
        let ah_f0 = ah_qta.f0_hz_at(sample_t, habits.base_f0_hz);
        let diff_st = 12.0 * (ee_f0 / ah_f0).log2();
        assert!(
            ee_f0 > ih_f0 && ih_f0 > ah_f0,
            "intrinsic vowel F0 must order /i/ > /ih/ > /a/: ee={ee_f0:.2}, ih={ih_f0:.2}, ah={ah_f0:.2}"
        );
        assert!(
            (diff_st - 1.15).abs() < 0.20,
            "expected ~1.15 st IF0 gap between /i/ (+0.80) and /a/ (-0.35), got {diff_st:.2} st"
        );

        // Voiced obstruent onset (`/b/` before `/a/`) lowers syllable-entry F0 vs. sonorant `/m/`.
        let sonorant_utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::M, 0.3, 0.08),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.14),
                PhonemeEvent::with_duration(Phoneme::M, 0.3, 0.07),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.16),
            ],
            is_question: false,
        };
        let voiced_obs_utt = Utterance {
            events: vec![
                PhonemeEvent::with_duration(Phoneme::M, 0.3, 0.08),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.14),
                PhonemeEvent::new(Phoneme::B, 0.3),
                PhonemeEvent::with_duration(Phoneme::Ah, 0.85, 0.16),
            ],
            is_question: false,
        };
        let son_sched = schedule_utterance(&sonorant_utt, &habits);
        let obs_sched = schedule_utterance(&voiced_obs_utt, &habits);
        let son_qta = build_qta_targets_from_scheduled(&son_sched, &habits);
        let obs_qta = build_qta_targets_from_scheduled(&obs_sched, &habits);

        let son_v2 = son_sched.last().expect("second vowel");
        let obs_v2 = obs_sched.last().expect("second vowel");
        let son_entry = son_qta.semitones_at(son_v2.start_s + 0.03);
        let obs_entry = obs_qta.semitones_at(obs_v2.start_s + 0.03);
        assert!(
            obs_entry < son_entry - 0.10,
            "voiced obstruent onset should dip syllable entry F0: obs={obs_entry:.3}, son={son_entry:.3}"
        );
    }

    #[test]
    fn tobi_downstep_terraces_non_nuclear_peaks_and_resets_across_intermediate_phrases() {
        let habits = SpeakerProfile::neutral_male().habits;

        // Four non-nuclear stressed beats inside one clause terrace smoothly downward (H* -> !H* -> !H*).
        let utt = text_to_utterance("People are talking softly about clear water.");
        let sched = schedule_utterance(&utt, &habits);
        let qta = build_qta_targets_from_scheduled(&sched, &habits);

        // Extract stressed syllable vowel endpoints for the first three non-nuclear beats
        // ("Peo-", "talk-", "soft-").
        let stressed_vowels: Vec<&ScheduledPhoneme> = sched
            .iter()
            .filter(|s| s.phoneme.is_vowel() && s.stress >= 0.55 && !s.is_nuclear_accent)
            .collect();
        assert!(
            stressed_vowels.len() >= 3,
            "expected >= 3 non-nuclear stressed vowels, got {}",
            stressed_vowels.len()
        );
        let peak0 = qta.semitones_at(stressed_vowels[0].end_s - 0.01);
        let peak1 = qta.semitones_at(stressed_vowels[1].end_s - 0.01);
        let peak2 = qta.semitones_at(stressed_vowels[2].end_s - 0.01);
        assert!(
            peak0 > peak1 + 0.5 && peak1 > peak2 + 0.5,
            "ToBI downstep must terrace successive stressed peaks downward: p0={peak0:.2}, p1={peak1:.2}, p2={peak2:.2}"
        );

        // Long unpunctuated sentence with automatic IntermediatePhrase resets pitch into phrase 2.
        let ip_utt = text_to_utterance(
            "I walked through the quiet forest because the morning air felt cool.",
        );
        let ip_sched = schedule_utterance(&ip_utt, &habits);
        assert!(
            ip_sched
                .iter()
                .any(|s| s.clause_kind == ClauseKind::IntermediatePhrase),
            "expected IntermediatePhrase clause in scheduled timeline"
        );
        let ip_qta = build_qta_targets_from_scheduled(&ip_sched, &habits);
        let phrase1_last = ip_sched
            .iter()
            .rfind(|s| is_speech_segment(s) && s.clause_kind == ClauseKind::IntermediatePhrase)
            .expect("phrase 1 end");
        let phrase2_first_stressed = ip_sched
            .iter()
            .find(|s| {
                s.clause_kind == ClauseKind::Statement && s.phoneme.is_vowel() && s.stress >= 0.55
            })
            .expect("phrase 2 stressed onset");
        let ip_end_st = ip_qta.semitones_at(phrase1_last.end_s - 0.01);
        let p2_reset_st = ip_qta.semitones_at(f32::midpoint(
            phrase2_first_stressed.start_s,
            phrase2_first_stressed.end_s,
        ));
        assert!(
            ip_end_st > -1.5 && p2_reset_st > ip_end_st,
            "IntermediatePhrase should stay lifted (H-) and reset upward into phrase 2: ip_end={ip_end_st:.2}, p2_onset={p2_reset_st:.2}"
        );
    }

    #[test]
    fn contrastive_focus_tag_boosts_focused_peak_and_triggers_strong_pfc() {
        let habits = SpeakerProfile::neutral_male().habits;
        let neutral_utt = text_to_utterance("The clear voice spoke slowly today.");
        let focus_utt = text_to_utterance("The [focus] clear [/focus] voice spoke slowly today.");

        let neutral_sched = schedule_utterance(&neutral_utt, &habits);
        let focus_sched = schedule_utterance(&focus_utt, &habits);
        let neutral_qta = build_qta_targets_from_scheduled(&neutral_sched, &habits);
        let focus_qta = build_qta_targets_from_scheduled(&focus_sched, &habits);

        // Focused syllable ("clear") gets steep L+H* peak well above neutral.
        let clear_n = neutral_sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Ih)
            .expect("neutral clear");
        let clear_f = focus_sched
            .iter()
            .find(|s| s.phoneme == Phoneme::Ih)
            .expect("focused clear");
        let st_clear_n = neutral_qta.semitones_at(clear_n.end_s - 0.01);
        let st_clear_f = focus_qta.semitones_at(clear_f.end_s - 0.01);
        assert!(
            st_clear_f > st_clear_n + 2.0,
            "contrastive [focus] must lift focused syllable peak: focus={st_clear_f:.2}, neutral={st_clear_n:.2}"
        );

        // Subsequent stressed word ("slowly" /oh/) undergoes strong Post-Focus Compression (PFC).
        let slowly_n = neutral_sched
            .iter()
            .rfind(|s| s.phoneme == Phoneme::Oh)
            .expect("neutral slowly");
        let slowly_f = focus_sched
            .iter()
            .rfind(|s| s.phoneme == Phoneme::Oh)
            .expect("post-focus slowly");
        let st_post_n = neutral_qta.semitones_at(f32::midpoint(slowly_n.start_s, slowly_n.end_s));
        let st_post_f = focus_qta.semitones_at(f32::midpoint(slowly_f.start_s, slowly_f.end_s));
        assert!(
            st_post_f < st_post_n - 1.5,
            "contrastive [focus] must strongly compress post-focus pitch: post_focus={st_post_f:.2}, neutral={st_post_n:.2}"
        );

        // Verify exact C² continuity across all segments of the focused contour.
        for pair in focus_qta.segments.windows(2) {
            let (ep, ev, ea) = pair[0].eval_local(pair[0].dur_s);
            let (bp, bv, ba) = pair[1].eval_local(0.0);
            assert!((ep - bp).abs() < 1e-8);
            assert!((ev - bv).abs() < 1e-7);
            assert!((ea - ba).abs() < 1e-6);
        }
    }
}
