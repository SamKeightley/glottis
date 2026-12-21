//! Exact 3rd-order Quantitative Target Approximation (QTA) pitch and articulatory dynamics
//! following Prom-on, Xu & Thipakorn (JASA 2009) and Xu, Birkholz & Xu (2022), layered with
//! Fujisaki (1984/2004) analytical phrase commands and Whalen & Levitt (1995) intrinsic vowel
//! pitch (`IF0`).
//!
//! Each syllable interval `[t_0, t_1]` approaches a linear communicative pitch target
//! `y(τ) = m τ + b_0` (in semitones relative to speaker baseline `F0`) via the exact
//! analytical solution of the critically damped 3rd-order linear ODE:
//!
//! `(d/dτ + λ)³ [x(τ) - (m τ + b_0)] = 0`
//!
//! carrying exact `(x, dx/dt, d²x/dt²)` across every syllable boundary so the resulting
//! `F0` contour is strictly `C²`-continuous across interior boundaries, while each clause or
//! `IntermediatePhrase` launches a smooth zero-discontinuity Fujisaki phrase command
//! `G_p(τ) = α² τ exp(-α τ)` (`G_p(0) = 0`, `G_p'(0⁺) > 0`).

use crate::profile::SpeakingHabits;
use crate::prosody::{
    ArticulationPhase, ClauseKind, DiscourseMelody, Phoneme, ScheduledPhoneme, Utterance,
    VocalEventKind, schedule_utterance,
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
/// Default Fujisaki (1984/2004) phrase-control damping rate `α` in s⁻¹
/// (phrase arch peaks at `τ = 1 / α ≈ 0.385 s` after clause onset).
pub const DEFAULT_FUJISAKI_ALPHA_HZ: f32 = 2.6;

/// Analytical Fujisaki (1984/2004) phrase command contributing a smooth critically damped
/// 2nd-order log-`F0` phrase arch `Δst(τ) = A_p · α² · τ · exp(-α · τ)` for `τ = t - start_s >= 0`.
///
/// Because `G_p(0) = 0` and `G_p'(0⁺) = α² > 0`, layering phrase commands onto [`QtaContour`]
/// introduces zero pitch discontinuity while producing an authentic human phrase-onset swell
/// peaking near `1 / α` followed by natural breath-group declination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujisakiPhraseCommand {
    /// Phrase-command onset time `T_0` in seconds (start of a clause or `IntermediatePhrase`).
    pub start_s: f32,
    /// Phrase-command magnitude `A_p` in semitone-seconds (`peak_st = A_p · α / e`).
    pub magnitude: f32,
    /// Natural angular damping rate `α` in s⁻¹ (typically `2.0..=3.5`, default `2.6`).
    pub alpha_hz: f32,
}

impl FujisakiPhraseCommand {
    /// Constructs a [`FujisakiPhraseCommand`] parameterized directly by its peak semitone
    /// excursion `peak_st` at `τ = 1 / alpha_hz` (`A_p = peak_st · e / α`).
    #[must_use]
    pub fn from_peak_st(start_s: f32, peak_st: f32, alpha_hz: f32) -> Self {
        let alpha = if alpha_hz.is_finite() {
            alpha_hz.clamp(0.8, 8.0)
        } else {
            DEFAULT_FUJISAKI_ALPHA_HZ
        };
        let peak = if peak_st.is_finite() {
            peak_st.clamp(-12.0, 12.0)
        } else {
            0.0
        };
        Self {
            start_s: if start_s.is_finite() { start_s } else { 0.0 },
            magnitude: peak * std::f32::consts::E / alpha,
            alpha_hz: alpha,
        }
    }

    /// Evaluates the Fujisaki phrase response `A_p · α² · τ · exp(-α · τ)` in semitones at
    /// `time_s` (`0.0` for `time_s <= start_s`).
    #[must_use]
    pub fn eval_st(self, time_s: f32) -> f32 {
        let t = sanitize_f64(time_s, 0.0);
        self.eval_f64(t).0 as f32
    }

    /// Evaluates exact `(x, dx, ddx)` in `(st, st/s, st/s²)` at high precision.
    #[inline]
    fn eval_f64(self, time_s: f64) -> (f64, f64, f64) {
        let start = sanitize_f64(self.start_s, 0.0);
        let tau = time_s - start;
        if tau <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let alpha =
            sanitize_f64(self.alpha_hz, f64::from(DEFAULT_FUJISAKI_ALPHA_HZ)).clamp(0.8, 8.0);
        let mag = sanitize_f64(self.magnitude, 0.0).clamp(-36.0, 36.0);
        let a2 = alpha * alpha;
        let decay = (-alpha * tau).exp();
        let pos = mag * a2 * tau * decay;
        let vel = mag * a2 * (1.0 - alpha * tau) * decay;
        let acc = mag * a2 * alpha * (alpha * tau - 2.0) * decay;
        (pos, vel, acc)
    }

    /// Computes the exact analytical time integral `∫_{t0}^{t1} A_p α² τ exp(-α τ) dτ` in
    /// semitone-seconds over `[t0_s, t1_s]` using the closed-form antiderivative
    /// `F(τ) = -A_p (1 + α τ) exp(-α τ)`.
    #[inline]
    fn integral_st_s(self, t0_s: f64, t1_s: f64) -> f64 {
        if t1_s <= t0_s {
            return 0.0;
        }
        let start = sanitize_f64(self.start_s, 0.0);
        let a = (t0_s - start).max(0.0);
        let b = (t1_s - start).max(0.0);
        if b <= a {
            return 0.0;
        }
        let alpha =
            sanitize_f64(self.alpha_hz, f64::from(DEFAULT_FUJISAKI_ALPHA_HZ)).clamp(0.8, 8.0);
        let mag = sanitize_f64(self.magnitude, 0.0).clamp(-36.0, 36.0);
        let fa = (1.0 + alpha * a) * (-alpha * a).exp();
        let fb = (1.0 + alpha * b) * (-alpha * b).exp();
        mag * (fa - fb)
    }
}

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

#[inline]
fn sanitize_f32(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Exact `C²`-continuous odd hyperbolic soft-bound centered at `center`: strictly linear (`x`)
/// inside `|x - center| <= limit`, smoothly compressing via `tanh` asymptotically toward
/// `center ± 1.35 * limit` outside, with exact chain-rule derivatives `(x, dx, ddx)`.
#[inline]
fn apply_c2_soft_bound(
    pos: f64,
    vel: f64,
    acc: f64,
    center: f64,
    limit: f64,
) -> (f64, f64, f64) {
    let delta = pos - center;
    let abs_d = delta.abs();
    if abs_d <= limit || limit <= 0.0 {
        return (pos, vel, acc);
    }
    let margin = 0.35 * limit;
    let sign = delta.signum();
    let excess = (abs_d - limit) / margin;
    let tanh_e = excess.tanh();
    let sech2 = (1.0 - tanh_e * tanh_e).max(0.0);
    let mapped_pos = center + sign * (limit + margin * tanh_e);
    let ds_dx = sech2;
    let d2s_dx2 = -sign * (2.0 / margin) * tanh_e * sech2;
    let mapped_vel = ds_dx * vel;
    let mapped_acc = d2s_dx2 * vel * vel + ds_dx * acc;
    (mapped_pos, mapped_vel, mapped_acc)
}

/// Precomputed exact `C²`-continuous 3rd-order QTA pitch contour over a sequence of
/// syllable [`PitchTarget`] intervals, optionally layered with analytical
/// [`FujisakiPhraseCommand`] phrase arches.
#[derive(Debug, Clone)]
pub struct QtaContour {
    targets: Vec<PitchTarget>,
    segments: Vec<QtaSegment>,
    phrase_commands: Vec<FujisakiPhraseCommand>,
    initial_st: f64,
    soft_limit_st: Option<f64>,
    soft_center_st: f64,
}

impl QtaContour {
    /// Builds a [`QtaContour`] in `O(N)` time by analytically propagating exact `(x, dx, ddx)`
    /// across every syllable interval so position, velocity, and acceleration are strictly
    /// continuous across all syllable boundaries.
    #[must_use]
    pub fn from_targets(targets: Vec<PitchTarget>, initial_st: f32) -> Self {
        Self::from_targets_with_phrase_commands(targets, initial_st, Vec::new())
    }

    /// Builds a [`QtaContour`] from syllable [`PitchTarget`] intervals layered with analytical
    /// Fujisaki (1984/2004) [`FujisakiPhraseCommand`] arches triggered at clause and
    /// `IntermediatePhrase` onsets.
    #[must_use]
    pub fn from_targets_with_phrase_commands(
        targets: Vec<PitchTarget>,
        initial_st: f32,
        phrase_commands: Vec<FujisakiPhraseCommand>,
    ) -> Self {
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

        let clean_phrases = phrase_commands
            .into_iter()
            .filter(|c| {
                c.start_s.is_finite()
                    && c.magnitude.is_finite()
                    && c.alpha_hz.is_finite()
                    && c.magnitude.abs() > 1e-6
            })
            .map(|c| FujisakiPhraseCommand {
                start_s: c.start_s,
                magnitude: c.magnitude.clamp(-36.0, 36.0),
                alpha_hz: c.alpha_hz.clamp(0.8, 8.0),
            })
            .collect();

        Self {
            targets: clean_targets,
            segments,
            phrase_commands: clean_phrases,
            initial_st: init,
            soft_limit_st: None,
            soft_center_st: 0.0,
        }
    }

    /// Attaches a `C²`-preserving hyperbolic soft-bound around `center_st` with linear region
    /// `±limit_st` and asymptotic ceiling `±1.35 * limit_st` for conversational speech contours.
    #[must_use]
    const fn with_soft_bound(mut self, center_st: f64, limit_st: f64) -> Self {
        if limit_st > 0.0 {
            self.soft_limit_st = Some(limit_st);
            self.soft_center_st = center_st;
        }
        self
    }

    /// Returns the sanitized syllable [`PitchTarget`] intervals stored in this contour.
    #[must_use]
    pub fn targets(&self) -> &[PitchTarget] {
        &self.targets
    }

    /// Returns the active Fujisaki (1984/2004) [`FujisakiPhraseCommand`] entries layered onto
    /// this contour.
    #[must_use]
    pub fn phrase_commands(&self) -> &[FujisakiPhraseCommand] {
        &self.phrase_commands
    }

    /// Evaluates only the layered Fujisaki (1984/2004) phrase-command contribution in semitones
    /// at `time_s`.
    #[must_use]
    pub fn phrase_semitones_at(&self, time_s: f32) -> f32 {
        let t = sanitize_f64(time_s, 0.0);
        self.eval_phrase_f64(t).0 as f32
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

    #[inline]
    fn eval_phrase_f64(&self, time_s: f64) -> (f64, f64, f64) {
        let mut pos = 0.0_f64;
        let mut vel = 0.0_f64;
        let mut acc = 0.0_f64;
        for &cmd in &self.phrase_commands {
            let (p, v, a) = cmd.eval_f64(time_s);
            pos += p;
            vel += v;
            acc += a;
        }
        (pos, vel, acc)
    }

    /// Internal `O(log N)` high-precision evaluation of `(x, dx, ddx)` at `time_s`.
    fn eval_f64(&self, time_s: f32) -> (f64, f64, f64) {
        let Some(first) = self.segments.first() else {
            let t = sanitize_f64(time_s, 0.0);
            let (p_pos, p_vel, p_acc) = self.eval_phrase_f64(t);
            let raw = (self.initial_st + p_pos, p_vel, p_acc);
            return if let Some(limit) = self.soft_limit_st {
                apply_c2_soft_bound(raw.0, raw.1, raw.2, self.soft_center_st, limit)
            } else {
                raw
            };
        };
        let t = sanitize_f64(time_s, first.start_s);
        let (q_pos, q_vel, q_acc) = if t <= first.start_s {
            (self.initial_st, 0.0, 0.0)
        } else {
            let last = self.segments[self.segments.len() - 1];
            if t >= last.end_s {
                let (x_end, _, _) = last.eval_local(last.dur_s);
                (x_end, 0.0, 0.0)
            } else {
                let idx = self
                    .segments
                    .partition_point(|seg| seg.end_s <= t)
                    .min(self.segments.len() - 1);
                let seg = &self.segments[idx];
                let tau = (t - seg.start_s).clamp(0.0, seg.dur_s);
                seg.eval_local(tau)
            }
        };
        let (p_pos, p_vel, p_acc) = self.eval_phrase_f64(t);
        let (pos, vel, acc) = (q_pos + p_pos, q_vel + p_vel, q_acc + p_acc);
        if let Some(limit) = self.soft_limit_st {
            apply_c2_soft_bound(pos, vel, acc, self.soft_center_st, limit)
        } else {
            (pos, vel, acc)
        }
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
    discourse_melody: DiscourseMelody,
    prominence: f32,
}

/// Whalen & Levitt (1995) intrinsic vowel `F0` perturbation (`IF0`) in semitones relative to
/// neutral, arising from physical tongue-hyoid pull on the thyroid cartilage.
const fn intrinsic_vowel_f0_st(phoneme: Phoneme) -> f32 {
    match phoneme {
        Phoneme::Ee | Phoneme::Oo => 0.80,
        Phoneme::Ih | Phoneme::Uu => 0.55,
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
#[allow(clippy::too_many_lines)]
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
        let prominence = clause
            .iter()
            .map(|s| sanitize_f32(s.director.prominence, 0.0, 1.5, 0.75))
            .reduce(f32::max)
            .unwrap_or(0.75);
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
            discourse_melody: first.director.discourse_melody,
            prominence,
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
        let prominence = seg_slice
            .iter()
            .map(|s| sanitize_f32(s.director.prominence, 0.0, 1.5, 0.75))
            .reduce(f32::max)
            .unwrap_or(0.75);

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
            discourse_melody: primary_nuc.director.discourse_melody,
            prominence,
        });
    }
    out
}

/// Computes `(slope_st_per_s, intercept_st, lambda_hz)` for a single spoken syllable given its
/// clause contour type, centered `ToBI` pitch-accent downstep terrace (`H* -> !H* -> !H*`),
/// midpoint-anchored declination (`decl_slope`), and Xu (2009) focus / Post-Focus Compression
/// (PFC) role.
///
/// Uses sweeping cello-bow QTA approach rates (`14–19 Hz` on routine stressed beats, `11–14 Hz`
/// on unstressed connecting syllables, and unhurried `-7.8 st/s` / `18.5 Hz` declarative settles)
/// while reserving crisp `26–34 Hz` transitions for true nuclear focus, `ContrastTarget`,
/// `TagQuestion`, and `Exclamation` climaxes.
#[allow(clippy::too_many_lines)]
fn spoken_syllable_target(
    clause_kind: ClauseKind,
    role: SyllableRole,
    range_scale: f32,
    decl_slope: f32,
) -> (f32, f32, f32) {
    // Zero-mean-centered ToBI musical downstep terracing: starts lifted on initial `H*`
    // (`+1.00 st`), steps down smoothly by `-0.68 st` per subsequent non-nuclear stressed beat
    // down to `-1.10 st`, keeping long clauses anchored near speaker `base_f0_hz`.
    let downstep = if role.stress >= 0.55 && !role.is_nuclear && role.focus_boost <= 0.05 {
        (1.00 - (role.accent_index as f32) * 0.68).clamp(-1.10, 1.00)
    } else {
        0.0
    };
    let pfc_boost = role.post_focus_boost;
    let centered_u = 0.50 - role.progress;

    match clause_kind {
        ClauseKind::Statement => {
            if role.is_single {
                return (-7.8 * range_scale, -1.2 * range_scale, 18.5);
            }
            let base_decl = centered_u * 2.4 * decl_slope;
            let (slope, intercept, lambda) = if role.is_last {
                let pfc_extra = if role.is_post_focus {
                    0.85 * pfc_boost
                } else {
                    0.0
                };
                let final_drop = (-1.9 - 1.0 * decl_slope - pfc_extra).clamp(-4.4, -1.9);
                let (final_slope, final_lam) = if role.is_post_focus {
                    (-11.0, 29.0)
                } else {
                    (-7.8, 18.5)
                };
                (final_slope, final_drop, final_lam)
            } else if role.is_post_focus {
                // Xu (2009) Post-Focus Compression (PFC): rapid drop onto lowered post-focal floor.
                let pfc_target = (base_decl - 2.1 - 1.5 * pfc_boost).min(-2.0 - 1.5 * pfc_boost);
                (
                    -3.5 * (1.0 - 0.35 * pfc_boost),
                    pfc_target,
                    28.0 + 10.0 * pfc_boost,
                )
            } else if role.is_focus {
                (5.0, base_decl + 2.15, 29.0)
            } else if role.is_first {
                if role.stress >= 0.55 {
                    (3.6, base_decl + 1.30 * role.stress + 1.00, 18.5)
                } else {
                    (1.5, base_decl - 0.25, 13.5)
                }
            } else if role.stress >= 0.55 {
                (2.8, base_decl + 1.30 * role.stress + downstep, 17.5)
            } else {
                (-1.6, base_decl - 0.65, 12.5)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
        ClauseKind::Exclamation => {
            let exc = 1.16 * range_scale;
            let base_decl = centered_u * 2.6 * decl_slope;
            let (slope, intercept, lambda) = if role.is_last {
                if role.is_single {
                    (-10.5, 0.8, 28.0)
                } else {
                    let final_drop = (-1.6 - 0.9 * decl_slope).clamp(-3.4, -1.6);
                    (-10.5, final_drop, 22.0)
                }
            } else if role.is_post_focus {
                let pfc_target = (base_decl - 1.6 - 1.2 * pfc_boost).min(-1.3 - 1.1 * pfc_boost);
                (
                    -3.5 * (1.0 - 0.35 * pfc_boost),
                    pfc_target,
                    22.0 + 5.0 * pfc_boost,
                )
            } else if role.is_focus {
                (6.5, base_decl + 2.35, 32.0)
            } else if role.is_first {
                if role.stress >= 0.55 {
                    (5.2, base_decl + 1.45 * role.stress + 0.90, 21.0)
                } else {
                    (2.6, base_decl + 0.25, 14.0)
                }
            } else if role.stress >= 0.55 {
                (3.4, base_decl + 1.38 * role.stress + downstep, 18.5)
            } else {
                (-1.6, base_decl - 0.65, 13.0)
            };
            (slope * exc, intercept * exc, lambda)
        }
        ClauseKind::Continuation | ClauseKind::IntermediatePhrase => {
            let is_ip = clause_kind == ClauseKind::IntermediatePhrase;
            let base_decl = centered_u * (if is_ip { 1.8 } else { 2.1 }) * decl_slope;
            let (slope, intercept, lambda) = if role.is_last {
                // Non-final continuation rise (+1.65 st comma, +1.05 st H- intermediate phrase).
                if is_ip {
                    (4.8, 1.05, 17.5)
                } else {
                    (6.8, 1.65, 18.5)
                }
            } else if role.is_post_focus {
                (
                    -2.2 * (1.0 - 0.35 * pfc_boost),
                    base_decl - 1.3 - 1.1 * pfc_boost,
                    19.0 + 4.0 * pfc_boost,
                )
            } else if role.is_focus {
                (4.6, base_decl + 1.95, 27.0)
            } else if role.is_first {
                if role.stress >= 0.55 {
                    (3.2, base_decl + 1.25 * role.stress + 0.85, 18.0)
                } else {
                    (1.2, base_decl - 0.20, 13.0)
                }
            } else if role.stress >= 0.55 {
                (2.5, base_decl + 1.25 * role.stress + downstep, 16.5)
            } else {
                (-1.5, base_decl - 0.65, 12.5)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
        ClauseKind::WhQuestion => {
            // Strong focus peak on WH-word + graceful declarative settle + post-focus compression.
            let base_decl = centered_u * 2.6 * decl_slope;
            let (slope, intercept, lambda) = if role.is_last && !role.is_single {
                let pfc_extra = if role.is_post_focus {
                    0.75 * pfc_boost
                } else {
                    0.0
                };
                let final_drop = (-1.9 - 1.0 * decl_slope - pfc_extra).clamp(-4.2, -1.9);
                let (final_slope, final_lam) = if role.is_post_focus && pfc_boost > 0.05 {
                    (-10.5, 28.0)
                } else {
                    (-7.8, 18.5)
                };
                (final_slope, final_drop, final_lam)
            } else if role.is_first {
                (6.5, base_decl + 2.00 + 0.65 * role.stress, 29.0)
            } else if role.is_post_focus {
                let pfc_target = (base_decl - 1.7 - 1.2 * pfc_boost).min(-1.4 - 1.0 * pfc_boost);
                (
                    -3.0 * (1.0 - 0.35 * pfc_boost),
                    pfc_target,
                    18.5 + 5.0 * pfc_boost,
                )
            } else if role.is_focus {
                (4.8, base_decl + 2.15, 28.0)
            } else if role.stress >= 0.55 {
                (2.6, base_decl + 1.25 * role.stress + downstep, 16.5)
            } else {
                (-1.6, base_decl - 0.65, 12.5)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
        ClauseKind::YesNoQuestion => {
            // Polar yes/no question (ToBI `L* H-H%`): smooth pre-boundary dip into bright final rise.
            let base_decl = centered_u * 1.5 * decl_slope;
            let (slope, intercept, lambda) = if role.is_last {
                (28.0, 6.2, 34.0)
            } else if role.progress >= 0.65 && !role.is_first {
                (-4.0, base_decl - 1.45, 21.0)
            } else if role.is_post_focus && pfc_boost > 0.05 {
                (
                    -2.2,
                    (base_decl - 1.4 - 1.0 * pfc_boost).min(-1.1),
                    20.0 + 4.0 * pfc_boost,
                )
            } else if role.is_first {
                if role.stress >= 0.55 {
                    (2.8, base_decl + 1.15 * role.stress + 0.60, 18.0)
                } else {
                    (1.2, base_decl - 0.20, 13.0)
                }
            } else if role.is_focus {
                (4.2, base_decl + 1.65, 27.0)
            } else if role.stress >= 0.55 {
                (2.2, base_decl + 1.15 * role.stress + downstep * 0.75, 16.5)
            } else {
                (-1.5, base_decl - 0.65, 12.5)
            };
            (slope * range_scale, intercept * range_scale, lambda)
        }
    }
}

fn push_syllable_span_with_onset_dip(
    syl: &SyllableSpan,
    end_s: f32,
    slope: f32,
    intercept: f32,
    lambda: f32,
    out: &mut Vec<PitchTarget>,
) {
    if syl.voiced_obstruent_onset {
        let dip_end_s = (syl.vowel_start_s + 0.035).min(end_s - 0.035);
        if dip_end_s > syl.start_s + 0.015 && end_s - dip_end_s > 0.015 {
            let y_at_dip_end = intercept - slope * (end_s - dip_end_s);
            out.push(PitchTarget {
                start_s: syl.start_s,
                end_s: dip_end_s,
                slope_st_per_s: slope,
                intercept_st: (y_at_dip_end - 0.45).clamp(-36.0, 36.0),
                lambda_hz: lambda.max(28.0),
            });
            out.push(PitchTarget {
                start_s: dip_end_s,
                end_s,
                slope_st_per_s: slope,
                intercept_st: intercept,
                lambda_hz: lambda,
            });
        } else {
            out.push(PitchTarget {
                start_s: syl.start_s,
                end_s,
                slope_st_per_s: slope,
                intercept_st: (intercept - 0.45).clamp(-36.0, 36.0),
                lambda_hz: lambda,
            });
        }
    } else {
        out.push(PitchTarget {
            start_s: syl.start_s,
            end_s,
            slope_st_per_s: slope,
            intercept_st: intercept,
            lambda_hz: lambda,
        });
    }
}

/// Computes `(range_scale, if0_scale)` from speaker habits, returning `(0.0, 0.0)` when
/// `f0_range_semitones` is zero/disabled so flat-pitch delivery stays strictly neutral.
#[inline]
fn clause_prosody_scales(habits: &SpeakingHabits) -> (f32, f32) {
    if !habits.f0_range_semitones.is_finite() || habits.f0_range_semitones <= 1e-4 {
        return (0.0, 0.0);
    }
    let if0_scale = if habits.prosodic_dynamics.is_finite() {
        habits.prosodic_dynamics.clamp(0.5, 1.5)
    } else {
        1.0
    };
    let range_scale = ((habits.f0_range_semitones / 5.2) * if0_scale.sqrt()).clamp(0.55, 2.2);
    (range_scale, if0_scale)
}

/// Returns the clause's smooth midpoint-anchored declination baseline (in semitones) matching
/// [`spoken_syllable_target`], used to isolate local accent bumps on subordinated bridge words.
#[inline]
fn clause_base_decl_st(
    clause_kind: ClauseKind,
    progress: f32,
    decl_slope: f32,
    range_scale: f32,
) -> f32 {
    let centered_u = 0.50 - progress;
    match clause_kind {
        ClauseKind::Statement => centered_u * 2.4 * decl_slope * range_scale,
        ClauseKind::Exclamation => centered_u * 2.6 * decl_slope * 1.16 * range_scale,
        ClauseKind::Continuation => centered_u * 2.1 * decl_slope * range_scale,
        ClauseKind::IntermediatePhrase => centered_u * 1.8 * decl_slope * range_scale,
        ClauseKind::WhQuestion => centered_u * 2.6 * decl_slope * range_scale,
        ClauseKind::YesNoQuestion => centered_u * 1.5 * decl_slope * range_scale,
    }
}

/// Computes linguistically grounded Xu (2009), `ToBI`, and discourse-melody [`PitchTarget`] entries
/// for one clause's syllables, including zero-mean Fujisaki baseline anchoring, midpoint-anchored
/// declination (`declination_slope`), unified prominence shaping, discourse contours
/// ([`DiscourseMelody`]), stressed accent peak timing (`accent_peak_alignment`), downstep
/// terracing (`H* -> !H*`), contrastive `L+H*` `[focus]` rises, post-focus compression (PFC),
/// and clean pitch resets across `IntermediatePhrase` boundaries.
#[allow(clippy::too_many_lines)]
fn assign_clause_targets(
    syllables: &[SyllableSpan],
    clause_kind: ClauseKind,
    habits: &SpeakingHabits,
    clause_phrase_mean_st: f32,
    list_item_ordinal: &mut usize,
    out: &mut Vec<PitchTarget>,
) {
    let count = syllables.len();
    if count == 0 {
        return;
    }

    let clause_has_list_item = syllables
        .iter()
        .any(|s| s.discourse_melody == DiscourseMelody::ListItem);
    let clause_has_list_final = syllables
        .iter()
        .any(|s| s.discourse_melody == DiscourseMelody::ListFinal);
    if !clause_has_list_item && !clause_has_list_final {
        *list_item_ordinal = 0;
    }
    let item_ordinal_start = *list_item_ordinal;
    let mut saw_list_item_in_clause = false;

    let base_f0 = habits.base_f0_hz.clamp(MIN_F0_HZ, MAX_F0_HZ);
    let (range_scale, if0_scale) = clause_prosody_scales(habits);
    let decl_slope = sanitize_f32(habits.declination_slope, 0.4, 1.8, 1.0);
    let peak_align = sanitize_f32(habits.accent_peak_alignment, -1.0, 1.0, 0.0);
    let focus_idx = find_focus_syllable(syllables, clause_kind);
    let clause_focus_boost = focus_idx.map_or(0.0, |f| {
        let fb = syllables[f].focus_boost;
        if syllables[f].discourse_melody == DiscourseMelody::ContrastTarget {
            fb.max(0.65)
        } else {
            fb
        }
    });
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
        let is_focus = focus_idx == Some(idx);
        let is_post_focus = focus_idx.is_some_and(|f| idx > f);
        let progress = if count > 1 {
            (idx as f32) / ((count - 1) as f32)
        } else {
            1.0
        };
        let is_first = idx == 0;
        let is_last = idx + 1 == count;
        let is_single = count == 1;
        let is_subordinated_bridge = range_scale > 1e-4
            && syl.discourse_melody == DiscourseMelody::Normal
            && is_stressed_accent
            && !is_focus
            && !is_post_focus
            && !is_first
            && !is_last
            && !is_single
            && syl.prominence < 0.72
            && !(clause_kind == ClauseKind::YesNoQuestion && progress >= 0.65);

        let cur_accent_idx = accent_index;
        if is_stressed_accent && !is_subordinated_bridge {
            accent_index += 1;
        }

        let role = SyllableRole {
            progress,
            stress: syl.stress,
            accent_index: cur_accent_idx,
            is_nuclear: syl.is_nuclear,
            focus_boost: syl.focus_boost,
            post_focus_boost: if is_post_focus {
                clause_focus_boost
            } else {
                0.0
            },
            is_first,
            is_last,
            is_single,
            is_focus,
            is_post_focus,
        };
        let (mut slope, mut raw_intercept, mut lambda) =
            spoken_syllable_target(clause_kind, role, range_scale, decl_slope);

        let syl_dur = (syl.end_s - syl.start_s).max(0.0);
        let if0_st = syl.intrinsic_f0_st * if0_scale;
        let base_decl = (0.50 - role.progress) * 2.4 * decl_slope;
        let dyn_scale = if range_scale > 1e-4 {
            range_scale.clamp(0.65, 1.30)
        } else {
            0.0
        };
        let is_declarative_clause = matches!(
            clause_kind,
            ClauseKind::Statement | ClauseKind::Exclamation | ClauseKind::WhQuestion
        );
        let is_declarative_vocative = syl.discourse_melody == DiscourseMelody::Vocative
            && count >= 2
            && matches!(clause_kind, ClauseKind::Statement | ClauseKind::Exclamation);

        // Subordinated non-anchor bridge syllables (`prominence < 0.72`): softly attenuate
        // repetitive mid-clause pitch bumps and relax stiffness into a sweeping 12.5..=15.0 Hz
        // organic sloping wave (climbing toward an immediately upcoming anchor or coasting
        // smoothly downward from an earlier anchor) so consecutive frames never lock flat.
        if is_subordinated_bridge {
            let bridge_scale = ((syl.prominence - 0.45) / 0.30).clamp(0.35, 1.0);
            let decl_ref =
                clause_base_decl_st(clause_kind, role.progress, decl_slope, range_scale);
            let accent_bump = raw_intercept - decl_ref;
            if accent_bump > 0.0 {
                raw_intercept = decl_ref + accent_bump * bridge_scale;
            }
            let next_is_nearby_anchor = ((idx + 1)..(idx + 3).min(count)).any(|j| {
                syllables[j].stress >= 0.55
                    && (syllables[j].prominence >= 0.90 || syllables[j].is_nuclear)
            });
            let prev_stressed_prom = (0..idx)
                .rev()
                .find(|&j| syllables[j].stress >= 0.55)
                .map_or(0.0, |j| syllables[j].prominence);
            let prev_was_bridge = idx > 1
                && syllables[idx - 1].stress >= 0.55
                && syllables[idx - 1].prominence < 0.72;
            if next_is_nearby_anchor && prev_stressed_prom < 0.90 {
                slope = 16.5 * dyn_scale;
            } else {
                slope = -20.0 * dyn_scale;
                if prev_was_bridge {
                    raw_intercept -= 0.75 * dyn_scale;
                }
            }
            let lam_t = ((bridge_scale - 0.35) / 0.65).clamp(0.0, 1.0);
            lambda = (12.5 + 2.5 * lam_t).clamp(12.5, 15.0);
        }

        // Living unstressed valleys between accents (`!is_stressed_accent && !role.is_last`):
        // clause-initial unstressed pickup syllables (anacrusis, e.g., "The" before "air",
        // "be-" in "because") launch gently upward (+5.5..+8.5 st/s) into the opening stressed
        // beat instead of sitting on a flat plateau, while interior unstressed function-word
        // bridges dip crisply into `L` valleys and scoop briskly into upcoming stressed beats.
        if count >= 2
            && range_scale > 1e-4
            && syl.discourse_melody == DiscourseMelody::Normal
            && !is_stressed_accent
            && !role.is_last
            && !role.is_post_focus
            && !(clause_kind == ClauseKind::YesNoQuestion && progress >= 0.65)
        {
            let has_upcoming_stressed = ((idx + 1)..count).any(|j| syllables[j].stress >= 0.55);
            let is_anacrusis = role.is_first && has_upcoming_stressed;
            let is_valley_scoop_into_accent = idx > 0
                && syllables[idx - 1].stress < 0.55
                && idx + 1 < count
                && syllables[idx + 1].stress >= 0.55;
            let valley_depth = if syl.prominence < 0.40 { 1.26 } else { 0.96 };
            if is_anacrusis {
                let immediate = idx + 1 < count && syllables[idx + 1].stress >= 0.55;
                raw_intercept = (base_decl + 0.65) * dyn_scale;
                slope = (if immediate { 9.5 } else { 7.0 }) * dyn_scale;
                lambda = 32.0;
            } else if is_valley_scoop_into_accent {
                raw_intercept = (base_decl + 1.00) * dyn_scale;
                slope = (84.0 * dyn_scale).min(7.4 * dyn_scale / syl_dur.max(0.048));
                lambda = 49.0;
            } else {
                raw_intercept -= valley_depth * dyn_scale;
                slope = (-116.0 * dyn_scale).max(-8.7 * dyn_scale / syl_dur.max(0.048));
                lambda = 49.0;
            }
        }

        // Unified prominence pitch coupling (default `0.75` stays strictly neutral):
        // lets high-prominence phrase anchors (`>= 0.95`) bloom as rich sweeping waves,
        // lifts moderate focus cleanly, and guides low-prominence given/function syllables
        // into deeper, natural unstressed valleys.
        if range_scale > 1e-4
            && syl.discourse_melody != DiscourseMelody::Parenthetical
            && !role.is_post_focus
            && !role.is_last
        {
            let prom_delta = syl.prominence - 0.75;
            let p_scale = range_scale.clamp(0.80, 1.45);
            let is_phrase_anchor =
                syl.discourse_melody == DiscourseMelody::Normal && syl.prominence >= 0.95;
            if is_phrase_anchor && (is_stressed_accent || is_focus) {
                raw_intercept += 2.05 * prom_delta * p_scale;
                slope += 3.8 * prom_delta * p_scale;
                if syl.focus_boost <= 0.05 {
                    let anchor_lam = 20.0 + 10.0 * (syl.prominence - 0.95).clamp(0.0, 0.60);
                    lambda = anchor_lam.clamp(20.0, 26.0);
                } else {
                    lambda = (lambda + 4.5 * prom_delta).min(42.0);
                }
            } else if prom_delta > 0.01 && (is_stressed_accent || is_focus) {
                raw_intercept += 1.85 * prom_delta * p_scale;
                slope += 3.5 * prom_delta * p_scale;
                lambda = (lambda + 4.5 * prom_delta).min(42.0);
            } else if prom_delta < -0.01 {
                let valley_gain = if is_subordinated_bridge {
                    0.20
                } else if is_stressed_accent {
                    1.40
                } else {
                    1.10
                };
                raw_intercept += valley_gain * prom_delta * p_scale;
            }
        }

        // True linguistic discourse melodies (`DiscourseMelody`): lists, parenthetical asides,
        // tag questions, warm vocatives, and contrastive discourse pivots.
        if range_scale > 1e-4 {
            let melody_scale = range_scale.clamp(0.85, 1.35);
            let is_melody_start =
                idx == 0 || syllables[idx - 1].discourse_melody != syl.discourse_melody;
            let is_melody_end =
                idx + 1 == count || syllables[idx + 1].discourse_melody != syl.discourse_melody;

            match syl.discourse_melody {
                DiscourseMelody::Normal => {}
                DiscourseMelody::ListItem => {
                    // Progressive list crescendo across sequential items anchored on the
                    // vowel nucleus (compensating syllable-coda slope offset so coda-rich
                    // items like "sharp," and "warm," step clearly above earlier items):
                    // item 1 (`~+1.5 st`), item 2 (`~+2.4 st`), item 3+ (`~+3.2 st`).
                    saw_list_item_in_clause = true;
                    let step_idx = item_ordinal_start.min(2) as f32;
                    let step_lift = 1.28 + 0.92 * step_idx;
                    if is_melody_end {
                        slope = (5.4 + 1.2 * step_idx) * melody_scale;
                        raw_intercept = (step_lift + 0.26 * syl.stress.clamp(0.0, 1.0))
                            * melody_scale
                            + 0.42 * slope * syl_dur;
                        lambda = 23.0 + 3.5 * step_idx;
                    } else if is_stressed_accent {
                        slope = (3.4 + 0.8 * step_idx) * melody_scale;
                        raw_intercept =
                            (0.85 + 0.72 * step_idx + 0.26 * syl.stress.clamp(0.0, 1.0))
                                * melody_scale
                                + 0.35 * slope * syl_dur;
                        lambda = 19.0 + 2.5 * step_idx;
                    }
                }
                DiscourseMelody::ListFinal => {
                    let prior_items = item_ordinal_start + usize::from(saw_list_item_in_clause);
                    let list_crescendo = prior_items.min(3) as f32;
                    let is_excl = clause_kind == ClauseKind::Exclamation;
                    let peak_base =
                        (2.3 + 0.45 * list_crescendo + if is_excl { 0.35 } else { 0.0 }).min(3.8);
                    if is_stressed_accent && role.is_last && syl_dur > 0.06 {
                        let peak_end = syl.start_s + syl_dur * 0.48;
                        let peak_st = (peak_base * range_scale - clause_phrase_mean_st
                            + if0_st
                            + syl.f0_shift_st)
                            .clamp(-36.0, 36.0);
                        let drop_st = ((-2.4 - 0.8 * decl_slope).clamp(-4.0, -2.4) * range_scale
                            - clause_phrase_mean_st
                            + if0_st
                            + syl.f0_shift_st)
                            .clamp(-36.0, 36.0);
                        out.push(PitchTarget {
                            start_s: syl.start_s,
                            end_s: peak_end,
                            slope_st_per_s: (7.5 + if is_excl { 1.5 } else { 0.0 }) * range_scale,
                            intercept_st: peak_st,
                            lambda_hz: 32.0,
                        });
                        out.push(PitchTarget {
                            start_s: peak_end,
                            end_s: syl.end_s,
                            slope_st_per_s: -14.5 * range_scale,
                            intercept_st: drop_st,
                            lambda_hz: 28.0,
                        });
                        continue;
                    }
                    if is_stressed_accent {
                        slope = (6.0 + if is_excl { 1.5 } else { 0.0 }) * range_scale;
                        raw_intercept = (0.5 * base_decl + peak_base) * range_scale;
                        lambda = 30.0;
                    } else if role.is_last || is_melody_end {
                        let final_drop = (-2.4 - 1.0 * decl_slope).clamp(-4.2, -2.4);
                        slope = -14.5 * range_scale;
                        raw_intercept = final_drop * range_scale;
                        lambda = 28.0;
                    }
                }
                DiscourseMelody::Parenthetical => {
                    let local_decl = if role.is_single { 0.0 } else { 0.5 * base_decl };
                    let local_accent = if is_stressed_accent {
                        0.75 * syl.stress
                    } else {
                        -0.65
                    };
                    let local_st = (local_decl + local_accent) * range_scale;
                    slope = (slope * 0.58).clamp(-8.0, 6.0);
                    raw_intercept = local_st * 0.58 - 1.8;
                    lambda = lambda.clamp(14.0, 22.0);
                }
                DiscourseMelody::TagQuestion => {
                    if is_melody_end && is_melody_start && syl_dur > 0.06 {
                        let dip_end = syl.start_s + syl_dur * 0.34;
                        let dip_st = (-1.4 * melody_scale - clause_phrase_mean_st
                            + if0_st
                            + syl.f0_shift_st)
                            .clamp(-36.0, 36.0);
                        let rise_st = (5.2 * melody_scale - clause_phrase_mean_st
                            + if0_st
                            + syl.f0_shift_st)
                            .clamp(-36.0, 36.0);
                        out.push(PitchTarget {
                            start_s: syl.start_s,
                            end_s: dip_end,
                            slope_st_per_s: -6.0 * melody_scale,
                            intercept_st: dip_st,
                            lambda_hz: 30.0,
                        });
                        out.push(PitchTarget {
                            start_s: dip_end,
                            end_s: syl.end_s,
                            slope_st_per_s: 26.0 * melody_scale,
                            intercept_st: rise_st,
                            lambda_hz: 34.0,
                        });
                        continue;
                    }
                    if is_melody_end {
                        slope = 26.0 * melody_scale;
                        raw_intercept = 5.2 * melody_scale;
                        lambda = 34.0;
                    } else {
                        slope = -5.0 * melody_scale;
                        raw_intercept = -1.5 * melody_scale;
                        lambda = 28.0;
                    }
                }
                DiscourseMelody::Vocative => {
                    if is_declarative_vocative {
                        let has_later_nuclear = ((idx + 1)..count)
                            .any(|j| syllables[j].is_nuclear || focus_idx == Some(j));
                        if !(role.is_last || syl.is_nuclear || is_focus) && has_later_nuclear {
                            // Living rising pre-nuclear lead-in ("Good" before "MOR-ning."):
                            // glides smoothly upward (+6.2 st/s) into the nuclear scoop instead
                            // of cancelling Fujisaki into a flat horizontal opening shelf.
                            slope = 6.2 * dyn_scale;
                            raw_intercept = (base_decl - 0.40) * dyn_scale;
                            lambda = 28.0;
                        } else if !role.is_last && is_stressed_accent {
                            // Bright nuclear greeting base ("morn-") before two-phase scoop;
                            // expands energetically on exclamations ("Hello world!").
                            let voc_lift = if clause_kind == ClauseKind::Exclamation {
                                2.60
                            } else {
                                2.15
                            };
                            raw_intercept = (base_decl + voc_lift) * dyn_scale;
                        }
                    } else if is_melody_end && !is_melody_start {
                        slope = -3.0 * melody_scale;
                        raw_intercept = 0.55 * melody_scale;
                        lambda = 24.0;
                    } else {
                        slope = slope.max(0.0) + 4.5 * melody_scale;
                        raw_intercept = raw_intercept.max(0.0)
                            + 1.5 * (0.65 + 0.35 * syl.stress.clamp(0.0, 1.0)) * melody_scale;
                        lambda = (lambda * 1.28).clamp(24.0, 34.0);
                    }
                }
                DiscourseMelody::ContrastTarget => {
                    if is_focus || is_stressed_accent || role.is_single {
                        let prom_lift = 1.85
                            * (syl.prominence - 0.75).max(0.0)
                            * range_scale.clamp(0.80, 1.45);
                        slope = (11.5 + 4.0 * syl.focus_boost) * range_scale;
                        raw_intercept =
                            (base_decl + 3.45 + 0.65 * syl.focus_boost) * range_scale + prom_lift;
                        lambda = (42.0 + 4.0 * syl.focus_boost).min(46.0);
                    }
                }
            }
        }

        // Zero-mean anchor: cancel the clause's average Fujisaki phrase lift so phrase-onset
        // swells and declination remain expressive without pushing median `F0` above `base_f0_hz`.
        raw_intercept -= clause_phrase_mean_st;

        // Narrow contrastive `[focus]` (`L+H*` steep rise + strong prominence).
        let contrastive_active = syl.focus_boost > 0.05 && (is_focus || syl.stress >= 0.55);

        // Two-phase Pierrehumbert (1980) / Xu (2009) dynamic pitch-accent gestures for connected
        // multi-syllable speech (`C²`-continuous across every split boundary).
        let is_dynamic_melody =
            syl.discourse_melody == DiscourseMelody::Normal || is_declarative_vocative;
        if count >= 2 && range_scale > 1e-4 && is_dynamic_melody && !contrastive_active {
            // 1. Penultimate stressed nuclear accent followed by unstressed tail syllable(s)
            //    (e.g., "morn-" before "-ing" in "Good morning.", "wa-ter.", "val-ley."):
            //    agile rising scoop over the first 56% followed by crisp crest-over fall.
            let is_penult_nuclear = !role.is_last
                && !role.is_post_focus
                && is_stressed_accent
                && is_declarative_clause
                && syl_dur >= 0.068
                && idx + 1 < count
                && syllables[idx + 1].stress < 0.55
                && (idx + 1 == count - 1
                    || ((syl.is_nuclear || is_focus)
                        && syllables[idx + 1..].iter().all(|s| s.stress < 0.55)));
            if is_penult_nuclear {
                let split_s = syl.start_s + syl_dur * 0.52;
                let dur_2 = (syl.end_s - split_s).max(0.025);
                let exc_w = if clause_kind == ClauseKind::Exclamation {
                    dyn_scale * 1.16
                } else {
                    dyn_scale
                };
                let peak_st =
                    (raw_intercept + 2.24 * exc_w + if0_st + syl.f0_shift_st).clamp(-36.0, 36.0);
                let crest_st = (peak_st - 3.85 * exc_w).clamp(-36.0, 36.0);
                let slope_2 =
                    (-130.0 * exc_w).max((crest_st - (peak_st + 4.6 * exc_w)) / dur_2);
                push_syllable_span_with_onset_dip(syl, split_s, 62.0 * exc_w, peak_st, 47.5, out);
                out.push(PitchTarget {
                    start_s: split_s,
                    end_s: syl.end_s,
                    slope_st_per_s: slope_2,
                    intercept_st: crest_st,
                    lambda_hz: 49.5,
                });
                continue;
            }

            // 2. Clause-final unstressed syllable in declarative / exclamation / WH-question
            //    (e.g., "-ing" in "Good morning."): agile unmistakable declarative plunge.
            if role.is_last && !is_stressed_accent && is_declarative_clause {
                let pfc_extra = if role.is_post_focus {
                    0.45 * role.post_focus_boost
                } else {
                    0.0
                };
                let plunge_st = ((-3.64 - 0.94 * decl_slope - pfc_extra).clamp(-5.25, -3.48)
                    * dyn_scale
                    - clause_phrase_mean_st
                    + if0_st
                    + syl.f0_shift_st)
                    .clamp(-36.0, 36.0);
                let slope_plunge =
                    (-134.0 * dyn_scale).max(-11.8 * dyn_scale / syl_dur.max(0.055));
                push_syllable_span_with_onset_dip(
                    syl,
                    syl.end_s,
                    slope_plunge,
                    plunge_st,
                    50.0,
                    out,
                );
                continue;
            }

            // 3. Clause-final stressed monosyllable (e.g., "wakes.", "stone.", "back.", "speak."):
            //    agile nuclear crest over the first 38% then crisp sentence-final fall over 62%.
            if role.is_last
                && is_stressed_accent
                && !role.is_single
                && is_declarative_clause
                && syl_dur >= 0.075
            {
                if role.is_post_focus && role.post_focus_boost > 0.05 {
                    let pfc_fall = ((-3.90 - 1.05 * decl_slope - 0.55 * role.post_focus_boost)
                        .clamp(-6.0, -3.75)
                        * dyn_scale
                        - clause_phrase_mean_st
                        + if0_st
                        + syl.f0_shift_st)
                        .clamp(-36.0, 36.0);
                    let slope_pfc =
                        (-74.0 * dyn_scale).max(-8.2 * dyn_scale / syl_dur.max(0.055));
                    push_syllable_span_with_onset_dip(
                        syl,
                        syl.end_s,
                        slope_pfc,
                        pfc_fall,
                        47.0,
                        out,
                    );
                    continue;
                }
                let split_s = syl.start_s + syl_dur * 0.38;
                let dur_1 = (split_s - syl.start_s).max(0.025);
                let dur_2 = (syl.end_s - split_s).max(0.035);
                let is_excl = clause_kind == ClauseKind::Exclamation;
                let peak_base = if is_excl {
                    base_decl + 2.85
                } else if is_declarative_vocative {
                    base_decl + 2.15
                } else {
                    base_decl + 1.56
                };
                let peak_st = (peak_base * dyn_scale - clause_phrase_mean_st
                    + if0_st
                    + syl.f0_shift_st)
                    .clamp(-36.0, 36.0);
                let fall_base = if is_excl {
                    (-3.70 - 0.94 * decl_slope).clamp(-5.35, -3.45)
                } else {
                    (-3.58 - 0.92 * decl_slope).clamp(-5.25, -3.45)
                };
                let fall_st = (fall_base * dyn_scale - clause_phrase_mean_st
                    + if0_st
                    + syl.f0_shift_st)
                    .clamp(-36.0, 36.0);
                let slope_1 = (58.0 * dyn_scale).min(4.6 * dyn_scale / dur_1);
                let slope_2 =
                    (-130.0 * dyn_scale).max((fall_st - (peak_st + 2.6 * dyn_scale)) / dur_2);
                push_syllable_span_with_onset_dip(
                    syl,
                    split_s,
                    slope_1,
                    peak_st,
                    46.0,
                    out,
                );
                out.push(PitchTarget {
                    start_s: split_s,
                    end_s: syl.end_s,
                    slope_st_per_s: slope_2,
                    intercept_st: fall_st,
                    lambda_hz: 48.0,
                });
                continue;
            }

            // 4. Pre-nuclear stressed phrase anchors & secondary content-word accents: agile
            //    living L+H* arch split at speaker-DNA `peak_frac`, with crisp dynamic contrast
            //    and feedforward-bounded crest-over recovery into following function-word bridges.
            let is_yn_preboundary = clause_kind == ClauseKind::YesNoQuestion && progress >= 0.65;
            if syl.discourse_melody == DiscourseMelody::Normal
                && is_stressed_accent
                && !role.is_last
                && !is_subordinated_bridge
                && !role.is_post_focus
                && !is_yn_preboundary
                && syl_dur >= 0.068
            {
                let peak_frac = (0.54 + 0.18 * peak_align).clamp(0.36, 0.76);
                let split_s = syl.start_s + syl_dur * peak_frac;
                let dur_2 = (syl.end_s - split_s).max(0.025);
                let prom_boost = (syl.prominence - 0.75).clamp(0.0, 0.55);
                let is_anchor_arch =
                    syl.prominence >= 0.85 || is_focus || role.is_first || syl.is_nuclear;
                let arch_w = if clause_kind == ClauseKind::Exclamation {
                    dyn_scale * 1.16
                } else {
                    dyn_scale
                };
                let (slope_1, peak_lift, lam_1, raw_slope_2, crest_drop, lam_2) = if is_anchor_arch {
                    let rise_lam = if role.is_first || syl.is_nuclear {
                        (42.0 + 3.0 * prom_boost).clamp(42.0, 45.0)
                    } else {
                        (24.6 + 2.4 * prom_boost).clamp(24.6, 26.0)
                    };
                    (
                        (48.0 + 6.5 * prom_boost + 6.8 * peak_align) * arch_w,
                        (0.86 + 0.86 * prom_boost) * arch_w,
                        rise_lam,
                        (-136.0 - 10.0 * prom_boost + 6.0 * peak_align) * arch_w,
                        (2.30 - 0.18 * prom_boost) * arch_w,
                        (49.0 + 1.0 * prom_boost).clamp(49.0, 50.0),
                    )
                } else {
                    (
                        (48.0 + 5.5 * peak_align) * arch_w,
                        0.74 * arch_w,
                        46.5,
                        (-128.0 + 5.5 * peak_align) * arch_w,
                        2.14 * arch_w,
                        50.0,
                    )
                };
                let peak_st =
                    (raw_intercept + peak_lift + if0_st + syl.f0_shift_st).clamp(-36.0, 36.0);
                let crest_st = (peak_st - crest_drop).clamp(-36.0, 36.0);
                let slope_2 = raw_slope_2.max((crest_st - (peak_st + 3.85 * arch_w)) / dur_2);
                push_syllable_span_with_onset_dip(syl, split_s, slope_1, peak_st, lam_1, out);
                out.push(PitchTarget {
                    start_s: split_s,
                    end_s: syl.end_s,
                    slope_st_per_s: slope_2,
                    intercept_st: crest_st,
                    lambda_hz: lam_2,
                });
                continue;
            }

            // 5. Crisp clause-boundary lifts on continuations, intermediate phrases, and polar
            //    questions, plus gentle rising lead-in on any very short clause-initial stressed beat.
            if role.is_last
                && matches!(
                    clause_kind,
                    ClauseKind::Continuation
                        | ClauseKind::IntermediatePhrase
                        | ClauseKind::YesNoQuestion
                )
            {
                lambda = (lambda * 1.30).clamp(23.0, 44.0);
            } else if role.is_first && is_stressed_accent && !role.is_last {
                slope = slope.max(6.2 * dyn_scale);
                lambda = (lambda * 1.32).clamp(24.0, 34.0);
            }
        }

        // Speaker intonation DNA (`accent_peak_alignment` in `-1.0..=1.0`): pivot slope around
        // the syllable midpoint (`intercept += 0.5 * Δslope * dur`) and scale approach strength
        // `λ` so negative alignment yields early punchy peaks and positive alignment yields late
        // relaxed peaks with invariant mean pitch.
        if range_scale > 1e-4
            && peak_align.abs() > 1e-4
            && (is_stressed_accent || is_focus)
            && !role.is_post_focus
            && !role.is_last
            && !role.is_single
            && !matches!(
                syl.discourse_melody,
                DiscourseMelody::Parenthetical | DiscourseMelody::TagQuestion
            )
        {
            let delta_slope = peak_align * 17.5 * range_scale;
            slope += delta_slope;
            raw_intercept += 0.5 * delta_slope * syl_dur;
            lambda = (lambda * (1.0 - 0.20 * peak_align)).clamp(12.0, 48.0);
        }

        if contrastive_active
            && role.is_last
            && clause_kind != ClauseKind::YesNoQuestion
            && syl_dur > 0.06
        {
            let peak_end = syl.start_s + syl_dur * 0.58;
            let focus_lift = if syl.discourse_melody == DiscourseMelody::ContrastTarget {
                0.8 * syl.focus_boost * range_scale
            } else {
                2.8 * syl.focus_boost * range_scale
            };
            let peak_intercept = (raw_intercept.max(-clause_phrase_mean_st)
                + focus_lift
                + if0_st
                + syl.f0_shift_st)
                .clamp(-36.0, 36.0);
            out.push(PitchTarget {
                start_s: syl.start_s,
                end_s: peak_end,
                slope_st_per_s: 12.0 * syl.focus_boost * range_scale,
                intercept_st: peak_intercept,
                lambda_hz: 36.0,
            });
            let tail_intercept = (raw_intercept + if0_st + syl.f0_shift_st).clamp(-36.0, 36.0);
            out.push(PitchTarget {
                start_s: peak_end,
                end_s: syl.end_s,
                slope_st_per_s: slope,
                intercept_st: tail_intercept,
                lambda_hz: lambda.max(28.0),
            });
            continue;
        }
        let auto_list_final =
            syl.discourse_melody == DiscourseMelody::ListFinal && syl.focus_boost <= 0.55;
        if contrastive_active
            && syl.discourse_melody != DiscourseMelody::ContrastTarget
            && !auto_list_final
        {
            slope += 14.0 * syl.focus_boost * range_scale;
            raw_intercept += 3.55 * syl.focus_boost * range_scale;
            lambda = lambda.max(44.0);
        }

        let intercept = (raw_intercept + if0_st + syl.f0_shift_st).clamp(-36.0, 36.0);
        push_syllable_span_with_onset_dip(syl, syl.end_s, slope, intercept, lambda, out);
    }

    if clause_has_list_final
        || !matches!(
            clause_kind,
            ClauseKind::Continuation | ClauseKind::IntermediatePhrase
        )
    {
        *list_item_ordinal = 0;
    } else if saw_list_item_in_clause {
        *list_item_ordinal = item_ordinal_start.saturating_add(1);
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
    if let Some((idx, _)) = syllables
        .iter()
        .enumerate()
        .filter(|(_, s)| s.discourse_melody == DiscourseMelody::ContrastTarget)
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

/// Computes the exact analytical mean Fujisaki phrase lift (in semitones) over `[t0_s, t1_s]`.
fn mean_phrase_lift_st(phrase_commands: &[FujisakiPhraseCommand], t0_s: f32, t1_s: f32) -> f32 {
    let t0 = sanitize_f64(t0_s, 0.0);
    let t1 = sanitize_f64(t1_s, t0);
    let dur = t1 - t0;
    if dur <= 1e-4 || phrase_commands.is_empty() {
        return 0.0;
    }
    let total_area: f64 = phrase_commands
        .iter()
        .map(|cmd| cmd.integral_st_s(t0, t1))
        .sum();
    (total_area / dur) as f32
}

/// Appends a fresh Fujisaki (1984/2004) phrase command at the onset of a spoken clause or
/// `IntermediatePhrase`, conservatively scaled to `~0.18..0.28 * f0_range_semitones` (capped at
/// `2.2 st` declarative / `2.8 st` exclamation), leaving sung or flat-range clauses neutral.
fn push_clause_phrase_command(
    syllables: &[SyllableSpan],
    clause_kind: ClauseKind,
    habits: &SpeakingHabits,
    phrase_commands: &mut Vec<FujisakiPhraseCommand>,
) {
    if !habits.f0_range_semitones.is_finite()
        || habits.f0_range_semitones <= 1e-4
        || syllables.is_empty()
        || syllables.iter().any(|s| s.sing_f0_hz.is_some())
    {
        return;
    }

    let f0_range = habits.f0_range_semitones.clamp(2.0, 16.0);
    let dyn_w = sanitize_f32(habits.prosodic_dynamics, 0.5, 1.5, 1.0);
    let dyn_mod = 0.75 + 0.25 * dyn_w;
    let (range_frac, cap_st) = match clause_kind {
        ClauseKind::Statement => (0.22_f32, 2.2_f32),
        ClauseKind::Exclamation => (0.28_f32, 2.8_f32),
        ClauseKind::WhQuestion => (0.24_f32, 2.4_f32),
        ClauseKind::Continuation => (0.20_f32, 2.0_f32),
        ClauseKind::IntermediatePhrase => (0.19_f32, 1.9_f32),
        ClauseKind::YesNoQuestion => (0.18_f32, 1.8_f32),
    };
    let is_parenthetical_clause = syllables
        .iter()
        .all(|s| s.discourse_melody == DiscourseMelody::Parenthetical);
    let desired_peak = if is_parenthetical_clause {
        (f0_range * range_frac * dyn_mod * 0.35).clamp(0.15, 0.85)
    } else {
        (f0_range * range_frac * dyn_mod).clamp(0.4, cap_st)
    };
    let onset_s = syllables[0].start_s;
    let peak_t = onset_s + 1.0 / DEFAULT_FUJISAKI_ALPHA_HZ;
    let existing_at_peak: f32 = phrase_commands.iter().map(|c| c.eval_st(peak_t)).sum();
    let eff_peak =
        (desired_peak - 0.75 * existing_at_peak).clamp(0.60 * desired_peak, desired_peak);
    phrase_commands.push(FujisakiPhraseCommand::from_peak_st(
        onset_s,
        eff_peak,
        DEFAULT_FUJISAKI_ALPHA_HZ,
    ));
}

/// Resolves placeholder pause/breath targets in `O(N)` so pauses point smoothly toward the
/// upcoming clause onset (or hold the last spoken level on utterance-final silence), returning
/// the initial speech target semitone offset.
fn resolve_pause_targets(raw_targets: &mut [PitchTarget]) -> f32 {
    let first_speech_st = raw_targets
        .iter()
        .find(|t| t.intercept_st.is_finite())
        .map_or(0.0_f32, target_midpoint_st);

    let mut next_onset: Option<f32> = None;
    for target in raw_targets.iter_mut().rev() {
        if target.intercept_st.is_finite() {
            next_onset = Some(target_midpoint_st(target));
        } else if let Some(onset) = next_onset {
            target.intercept_st = onset;
        }
    }
    let mut last_valid_st = first_speech_st;
    for target in raw_targets {
        if target.intercept_st.is_finite() {
            last_valid_st = target.intercept_st;
        } else {
            target.intercept_st = last_valid_st;
        }
    }
    first_speech_st
}

/// Builds a complete `C²`-continuous 3rd-order [`QtaContour`] layered with zero-mean-anchored
/// analytical Fujisaki (1984/2004) phrase commands directly from an already scheduled phoneme
/// timeline (from [`schedule_utterance`]).
#[must_use]
pub fn build_qta_targets_from_scheduled(
    scheduled: &[ScheduledPhoneme],
    habits: &SpeakingHabits,
) -> QtaContour {
    if scheduled.is_empty() {
        return QtaContour::from_targets(Vec::new(), 0.0);
    }

    let f0_range_active =
        habits.f0_range_semitones.is_finite() && habits.f0_range_semitones > 1e-4;

    // Partition `scheduled` into alternating speech-clause runs and pause/breath/non-speech spans.
    let mut raw_targets: Vec<PitchTarget> = Vec::with_capacity(scheduled.len());
    let mut phrase_commands: Vec<FujisakiPhraseCommand> = Vec::new();
    let mut has_singing = false;
    let mut f0_shift_sum = 0.0_f64;
    let mut spoken_syl_count = 0usize;
    let mut list_item_ordinal = 0usize;
    let mut idx = 0usize;
    while idx < scheduled.len() {
        if !is_speech_segment(&scheduled[idx]) {
            let start_s = scheduled[idx].start_s;
            while idx < scheduled.len() && !is_speech_segment(&scheduled[idx]) {
                idx += 1;
            }
            let end_s = scheduled[idx - 1].end_s;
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
        while idx > run_start && !is_speech_segment(&scheduled[idx - 1]) {
            idx -= 1;
        }
        let syllables = syllabify_clause(&scheduled[run_start..idx]);
        if syllables.iter().any(|s| s.sing_f0_hz.is_some()) {
            has_singing = true;
        }
        for syl in &syllables {
            if syl.sing_f0_hz.is_none() {
                f0_shift_sum += sanitize_f64(syl.f0_shift_st, 0.0);
                spoken_syl_count += 1;
            }
        }
        push_clause_phrase_command(&syllables, clause_kind, habits, &mut phrase_commands);
        let clause_phrase_mean = if let (Some(first_syl), Some(last_syl)) =
            (syllables.first(), syllables.last())
            && !syllables.iter().any(|s| s.sing_f0_hz.is_some())
        {
            mean_phrase_lift_st(&phrase_commands, first_syl.start_s, last_syl.end_s)
        } else {
            0.0
        };
        assign_clause_targets(
            &syllables,
            clause_kind,
            habits,
            clause_phrase_mean,
            &mut list_item_ordinal,
            &mut raw_targets,
        );
    }

    let first_speech_st = resolve_pause_targets(&mut raw_targets);
    let contour = QtaContour::from_targets_with_phrase_commands(
        raw_targets,
        first_speech_st,
        phrase_commands,
    );
    if f0_range_active && !has_singing {
        let limit_st = f64::from((1.40 * habits.f0_range_semitones).clamp(8.5, 11.0));
        let center_st = if spoken_syl_count > 0 {
            f0_shift_sum / (spoken_syl_count as f64)
        } else {
            0.0
        };
        contour.with_soft_bound(center_st, limit_st)
    } else {
        contour
    }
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

    #[test]
    fn fujisaki_phrase_command_forms_smooth_arch_and_resets_across_clauses() {
        // 1. Exact analytical impulse response G_p(τ) = α² τ exp(-α τ): zero at onset, smooth
        //    rise with G_p'(0⁺) > 0, peak at τ = 1/α, and exponential decay.
        let alpha = DEFAULT_FUJISAKI_ALPHA_HZ;
        let cmd = FujisakiPhraseCommand::from_peak_st(0.25, 1.8, alpha);
        assert!(cmd.eval_st(0.0).abs() < 1e-6);
        assert!(cmd.eval_st(0.25).abs() < 1e-6);
        assert!(cmd.eval_st(0.25 + 1e-4) > 0.0 && cmd.eval_st(0.25 + 1e-4) < 0.01);

        let peak_t = 0.25 + 1.0 / alpha;
        let peak_val = cmd.eval_st(peak_t);
        let pre_peak = cmd.eval_st(peak_t - 0.16);
        let post_peak = cmd.eval_st(peak_t + 0.35);
        let far_tail = cmd.eval_st(0.25 + 3.0);
        assert!(
            (peak_val - 1.8).abs() < 1e-4,
            "Fujisaki arch must peak at 1.80 st at t=1/alpha, got {peak_val:.4}"
        );
        assert!(
            peak_val > pre_peak + 0.15 && peak_val > post_peak + 0.20,
            "Fujisaki arch must rise into 1/alpha and decay afterward: pre={pre_peak:.3}, peak={peak_val:.3}, post={post_peak:.3}"
        );
        assert!(
            far_tail > 0.0 && far_tail < 0.08,
            "Fujisaki tail must decay smoothly toward zero, got {far_tail:.4}"
        );

        // 2. Multi-clause sentence triggers fresh phrase commands across clause / IP breaks
        //    with zero pitch discontinuity across the reset onset.
        let habits = SpeakerProfile::neutral_male().habits;
        let utt = text_to_utterance(
            "I walked through the quiet forest, and the morning air felt clear today.",
        );
        let contour = build_qta_targets(&utt, &habits);
        let cmds = contour.phrase_commands();
        assert!(
            cmds.len() >= 2,
            "expected at least 2 Fujisaki phrase commands across multi-clause sentence, got {}",
            cmds.len()
        );
        let c0 = cmds[0];
        let c1 = cmds[1];
        assert!(c1.start_s > c0.start_s + 0.5);

        let p0_start = contour.phrase_semitones_at(c0.start_s);
        let p0_peak = contour.phrase_semitones_at(c0.start_s + 1.0 / c0.alpha_hz);
        let p1_start = contour.phrase_semitones_at(c1.start_s);
        let p1_peak = contour.phrase_semitones_at(c1.start_s + 1.0 / c1.alpha_hz);
        assert!(
            p0_start.abs() < 1e-5 && p0_peak > 1.1 && p0_peak < 2.4,
            "clause 1 Fujisaki arch should rise smoothly from 0 to ~1.2..2.2 st: start={p0_start:.3}, peak={p0_peak:.3}"
        );
        assert!(
            p1_start < p0_peak - 0.3 && p1_peak > p1_start + 0.6,
            "clause 2 Fujisaki arch should reset and rise again cleanly: c1_start={p1_start:.3}, c1_peak={p1_peak:.3}, c0_peak={p0_peak:.3}"
        );

        let jump = (contour.semitones_at(c1.start_s + 1e-4)
            - contour.semitones_at(c1.start_s - 1e-4))
        .abs();
        assert!(
            jump < 0.05,
            "Fujisaki clause reset must introduce zero pitch discontinuity: jump={jump:.4}"
        );
    }

    #[test]
    fn whalen_levitt_if0_orders_high_over_low_scales_with_dynamics_and_disables_when_flat_or_sung() {
        let base_habits = SpeakerProfile::neutral_male().habits;
        let make_carrier = |vowel: Phoneme, sing_hz: Option<f32>| {
            let mut v_ev = PhonemeEvent::with_duration(vowel, 0.85, 0.16);
            if let Some(hz) = sing_hz {
                v_ev = v_ev.with_sing_f0(hz);
            }
            Utterance {
                events: vec![
                    PhonemeEvent::with_duration(Phoneme::M, 0.3, 0.08),
                    v_ev,
                    PhonemeEvent::with_duration(Phoneme::N, 0.3, 0.08),
                ],
                is_question: false,
            }
        };

        let sample_t = 0.22_f32;
        let eval_f0 = |vowel: Phoneme, habits: &SpeakingHabits, sing_hz: Option<f32>| {
            let utt = make_carrier(vowel, sing_hz);
            let contour = build_qta_targets(&utt, habits);
            contour.f0_hz_at(sample_t, habits.base_f0_hz)
        };

        // 1. High vowels (/i, ɪ, u, ʊ/) sit measurably higher than low open vowels (/ɑ, æ, ɔ/).
        let high_min = [Phoneme::Ee, Phoneme::Ih, Phoneme::Oo, Phoneme::Uu]
            .into_iter()
            .map(|v| eval_f0(v, &base_habits, None))
            .fold(f32::INFINITY, f32::min);
        let low_max = [Phoneme::Ah, Phoneme::Ae, Phoneme::Aw]
            .into_iter()
            .map(|v| eval_f0(v, &base_habits, None))
            .fold(f32::NEG_INFINITY, f32::max);
        let gap_st = 12.0 * (high_min / low_max).log2();
        assert!(
            gap_st > 0.75,
            "high vowels must sit measurably higher than low vowels via IF0: gap={gap_st:.2} st"
        );

        // 2. Prosodic dynamics scales IF0 cleanly.
        let mut calm = base_habits;
        calm.prosodic_dynamics = 0.6;
        let mut vivid = base_habits;
        vivid.prosodic_dynamics = 1.4;
        let calm_gap = 12.0 * (eval_f0(Phoneme::Oo, &calm, None) / eval_f0(Phoneme::Ae, &calm, None)).log2();
        let vivid_gap = 12.0 * (eval_f0(Phoneme::Oo, &vivid, None) / eval_f0(Phoneme::Ae, &vivid, None)).log2();
        assert!(
            vivid_gap > calm_gap + 0.6,
            "IF0 gap must scale smoothly with prosodic_dynamics: calm={calm_gap:.2}, vivid={vivid_gap:.2}"
        );

        // 3. Flat f0_range_semitones == 0.0 and singing keep IF0 and Fujisaki neutral.
        let mut flat = base_habits;
        flat.f0_range_semitones = 0.0;
        let flat_ee = build_qta_targets(&make_carrier(Phoneme::Ee, None), &flat);
        let flat_ah = build_qta_targets(&make_carrier(Phoneme::Ah, None), &flat);
        assert_eq!(flat_ee.phrase_commands(), []);
        assert!(
            (flat_ee.f0_hz_at(sample_t, flat.base_f0_hz)
                - flat_ah.f0_hz_at(sample_t, flat.base_f0_hz))
            .abs()
                < 1e-3,
            "IF0 must stay neutral when f0_range_semitones == 0.0"
        );

        let sung_ee = build_qta_targets(&make_carrier(Phoneme::Ee, Some(220.0)), &base_habits);
        let sung_ah = build_qta_targets(&make_carrier(Phoneme::Ah, Some(220.0)), &base_habits);
        assert_eq!(sung_ee.phrase_commands(), []);
        assert!(
            (sung_ee.f0_hz_at(sample_t, base_habits.base_f0_hz) - 220.0).abs() < 1.0
                && (sung_ah.f0_hz_at(sample_t, base_habits.base_f0_hz) - 220.0).abs() < 1.0,
            "singing must remain strictly neutral with zero IF0 or phrase-arch detuning"
        );
    }

    #[test]
    fn declarative_and_expressive_pitch_stays_anchored_to_base_f0_without_pitch_explosion() {
        let sample_voiced_f0s = |text: &str, habits: &SpeakingHabits| -> Vec<f32> {
            let utt = text_to_utterance(text);
            let sched = schedule_utterance(&utt, habits);
            let qta = build_qta_targets_from_scheduled(&sched, habits);
            let mut vals = Vec::new();
            for seg in &sched {
                if seg.phoneme.is_vowel() {
                    let dur = (seg.end_s - seg.start_s).max(1e-4);
                    for k in 1..=7 {
                        let t = seg.start_s + dur * ((k as f32) / 8.0);
                        vals.push(qta.f0_hz_at(t, habits.base_f0_hz));
                    }
                }
            }
            vals.sort_by(f32::total_cmp);
            vals
        };

        let percentile = |sorted: &[f32], p: f32| -> f32 {
            let idx = ((sorted.len() - 1) as f32 * p).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        };

        let profiles = [
            SpeakerProfile::neutral_male(),
            SpeakerProfile::neutral_female(),
            SpeakerProfile::by_name("elena").expect("elena profile"),
            SpeakerProfile::by_name("chloe").expect("chloe profile"),
        ];

        let decl_text =
            "The morning sun rose slowly over the quiet valley while clear water flowed below.";
        let excl_text = "Hello world! This is glottis speaking with calibrated vocal tract physics!";
        let ques_text = "Is the vocal tract clear and natural today?";

        for profile in &profiles {
            let habits = &profile.habits;
            let decl_f0 = sample_voiced_f0s(decl_text, habits);
            let median_f0 = percentile(&decl_f0, 0.50);
            let rel_err = ((median_f0 - habits.base_f0_hz) / habits.base_f0_hz).abs();
            let decl_span_st = 12.0 * (percentile(&decl_f0, 0.95) / percentile(&decl_f0, 0.05)).log2();
            assert!(
                rel_err <= 0.08,
                "profile `{}` declarative median F0 drifted: median={median_f0:.1} Hz vs base={:.1} Hz ({:.1}%)",
                profile.name,
                habits.base_f0_hz,
                rel_err * 100.0
            );
            assert!(
                (5.5..=13.0).contains(&decl_span_st),
                "profile `{}` declarative p95-p05 span must stay in 5.5..=13.0 st, got {decl_span_st:.2} st",
                profile.name
            );

            let excl_f0 = sample_voiced_f0s(excl_text, habits);
            let excl_span_st = 12.0 * (percentile(&excl_f0, 0.95) / percentile(&excl_f0, 0.05)).log2();
            assert!(
                (6.0..=15.0).contains(&excl_span_st),
                "profile `{}` exclamation p95-p05 span must stay in 6.0..=15.0 st, got {excl_span_st:.2} st",
                profile.name
            );

            let ques_f0 = sample_voiced_f0s(ques_text, habits);
            let ques_span_st = 12.0 * (percentile(&ques_f0, 0.95) / percentile(&ques_f0, 0.05)).log2();
            assert!(
                (6.0..=15.0).contains(&ques_span_st),
                "profile `{}` question p95-p05 span must stay in 6.0..=15.0 st, got {ques_span_st:.2} st",
                profile.name
            );
        }
    }

    #[test]
    fn declination_slope_and_accent_peak_alignment_sculpt_contour_while_preserving_c2() {
        let base_habits = SpeakerProfile::neutral_male().habits;
        let utt = text_to_utterance("People are talking softly about clear water today.");

        // 1. `declination_slope`: steeper slope starts higher and ends lower than flat slope.
        let mut flat_decl = base_habits;
        flat_decl.declination_slope = 0.45;
        let mut steep_decl = base_habits;
        steep_decl.declination_slope = 1.70;

        let sched = schedule_utterance(&utt, &base_habits);
        let qta_flat = build_qta_targets_from_scheduled(&sched, &flat_decl);
        let qta_steep = build_qta_targets_from_scheduled(&sched, &steep_decl);

        let first_v = sched.iter().find(|s| s.phoneme.is_vowel()).expect("first vowel");
        let last_v = sched.iter().rfind(|s| s.phoneme.is_vowel()).expect("last vowel");
        let flat_drop = qta_flat.semitones_at(f32::midpoint(first_v.start_s, first_v.end_s))
            - qta_flat.semitones_at(last_v.end_s - 0.01);
        let steep_drop = qta_steep.semitones_at(f32::midpoint(first_v.start_s, first_v.end_s))
            - qta_steep.semitones_at(last_v.end_s - 0.01);
        assert!(
            steep_drop > flat_drop + 1.5,
            "steeper declination_slope must deepen clause downtrend: steep={steep_drop:.2} st, flat={flat_drop:.2} st"
        );

        // 2. `accent_peak_alignment`: negative peaks early across stressed syllable; positive peaks late.
        let mut early_align = base_habits;
        early_align.accent_peak_alignment = -0.95;
        let mut late_align = base_habits;
        late_align.accent_peak_alignment = 0.95;

        let qta_early = build_qta_targets_from_scheduled(&sched, &early_align);
        let qta_late = build_qta_targets_from_scheduled(&sched, &late_align);

        // Pick an interior stressed syllable ("talk-").
        let interior_stressed: Vec<&ScheduledPhoneme> = sched
            .iter()
            .filter(|s| s.phoneme.is_vowel() && s.stress >= 0.55 && !s.is_nuclear_accent)
            .collect();
        let talk_v = interior_stressed[1];
        let early_dur = talk_v.end_s - talk_v.start_s;
        let t_onset = talk_v.start_s + early_dur * 0.25;
        let t_tail = talk_v.start_s + early_dur * 0.90;
        let early_slope = qta_early.semitones_at(t_tail) - qta_early.semitones_at(t_onset);
        let late_slope = qta_late.semitones_at(t_tail) - qta_late.semitones_at(t_onset);
        assert!(
            late_slope > early_slope + 0.6,
            "positive accent_peak_alignment must shift peak later across stressed syllable: late_delta={late_slope:.2}, early_delta={early_slope:.2}"
        );

        // 3. Soft-bound preserves exact C² continuity across interior syllable boundaries and
        //    right through the hyperbolic compression knee (`±limit`).
        let eps = 1e-6_f32;
        for pair in qta_steep.targets().windows(2) {
            let b = pair[0].end_s;
            if qta_steep
                .phrase_commands()
                .iter()
                .any(|c| (c.start_s - b).abs() < 1e-4)
            {
                continue;
            }
            let p_l = qta_steep.semitones_at(b - eps);
            let p_r = qta_steep.semitones_at(b + eps);
            let (v_l, a_l) = qta_steep.derivative_at(b - eps);
            let (v_r, a_r) = qta_steep.derivative_at(b + eps);
            assert!((p_r - p_l - v_l * (2.0 * eps)).abs() < 1e-3);
            assert!((v_r - v_l - a_l * (2.0 * eps)).abs() < 1e-3);
            assert!((a_r - a_l).abs() < 1.5);
        }

        let bounded = QtaContour::from_targets(
            vec![
                PitchTarget {
                    start_s: 0.0,
                    end_s: 0.25,
                    slope_st_per_s: 36.0,
                    intercept_st: 9.0,
                    lambda_hz: 24.0,
                },
                PitchTarget {
                    start_s: 0.25,
                    end_s: 0.50,
                    slope_st_per_s: -36.0,
                    intercept_st: -9.0,
                    lambda_hz: 24.0,
                },
            ],
            0.0,
        )
        .with_soft_bound(0.0, 5.0);
        let peak_st = bounded.semitones_at(0.25);
        assert!(
            peak_st > 5.0 && peak_st < 5.0 * 1.35,
            "hyperbolic soft-bound must smoothly cap extreme swing below 1.35*limit: got {peak_st:.2}"
        );
        let b_mid = 0.25_f32;
        let (vl, al) = bounded.derivative_at(b_mid - eps);
        let (vr, ar) = bounded.derivative_at(b_mid + eps);
        assert!((vr - vl - al * (2.0 * eps)).abs() < 1e-3);
        assert!((ar - al).abs() < 1.5);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn discourse_melodies_shape_parentheticals_lists_contrast_and_tag_questions() {
        use crate::prosody::EventDirectorMod;

        let habits = SpeakerProfile::neutral_male().habits;
        let push_syl = |events: &mut Vec<PhonemeEvent>,
                        vowel: Phoneme,
                        stress: f32,
                        melody: DiscourseMelody,
                        prominence: f32| {
            let mut dir = EventDirectorMod::neutral();
            dir.discourse_melody = melody;
            dir.prominence = prominence;
            events.push(PhonemeEvent::with_duration(Phoneme::M, 0.30, 0.05).with_director(dir));
            events.push(PhonemeEvent::with_duration(vowel, stress, 0.14).with_director(dir));
            events.push(PhonemeEvent::with_duration(Phoneme::N, 0.30, 0.05).with_director(dir));
        };

        // (a) Parenthetical drops median F0 cleanly below surrounding main-clause words.
        let mut paren_events = Vec::new();
        push_syl(&mut paren_events, Phoneme::Ah, 0.85, DiscourseMelody::Normal, 0.85);
        push_syl(&mut paren_events, Phoneme::Eh, 0.85, DiscourseMelody::Normal, 0.85);
        paren_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14)
                .with_clause_kind(ClauseKind::Continuation),
        );
        push_syl(&mut paren_events, Phoneme::Ah, 0.85, DiscourseMelody::Parenthetical, 0.40);
        push_syl(&mut paren_events, Phoneme::Eh, 0.75, DiscourseMelody::Parenthetical, 0.40);
        paren_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14)
                .with_clause_kind(ClauseKind::Continuation),
        );
        push_syl(&mut paren_events, Phoneme::Ah, 0.85, DiscourseMelody::Normal, 0.85);
        push_syl(&mut paren_events, Phoneme::Eh, 0.85, DiscourseMelody::Normal, 0.85);
        paren_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                .with_clause_kind(ClauseKind::Statement),
        );
        let paren_utt = Utterance {
            events: paren_events,
            is_question: false,
        };
        let paren_sched = schedule_utterance(&paren_utt, &habits);
        let paren_qta = build_qta_targets_from_scheduled(&paren_sched, &habits);
        let paren_vowels: Vec<&ScheduledPhoneme> = paren_sched
            .iter()
            .filter(|s| s.phoneme.is_vowel())
            .collect();
        let mid_f0 = |seg: &ScheduledPhoneme| {
            paren_qta.f0_hz_at(f32::midpoint(seg.start_s, seg.end_s), habits.base_f0_hz)
        };
        let main_before_f0 = f32::midpoint(mid_f0(paren_vowels[0]), mid_f0(paren_vowels[1]));
        let aside_f0 = f32::midpoint(mid_f0(paren_vowels[2]), mid_f0(paren_vowels[3]));
        let main_after_onset_f0 = mid_f0(paren_vowels[4]);
        let drop_before_st = 12.0 * (aside_f0 / main_before_f0).log2();
        let drop_after_st = 12.0 * (aside_f0 / main_after_onset_f0).log2();
        assert!(
            drop_before_st < -1.5 && drop_after_st < -1.5,
            "parenthetical must drop below surrounding main clauses: before={main_before_f0:.1} Hz, aside={aside_f0:.1} Hz ({drop_before_st:+.2} st), after={main_after_onset_f0:.1} Hz ({drop_after_st:+.2} st)"
        );

        // (b) ListItem rises cleanly above preceding baseline with H- continuation step.
        let mut list_events = Vec::new();
        push_syl(&mut list_events, Phoneme::Ah, 0.85, DiscourseMelody::Normal, 0.75);
        push_syl(&mut list_events, Phoneme::Eh, 0.85, DiscourseMelody::ListItem, 0.90);
        list_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14)
                .with_clause_kind(ClauseKind::Continuation),
        );
        push_syl(&mut list_events, Phoneme::Ah, 0.85, DiscourseMelody::ListItem, 0.90);
        list_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14)
                .with_clause_kind(ClauseKind::Continuation),
        );
        push_syl(&mut list_events, Phoneme::Ah, 0.85, DiscourseMelody::ListFinal, 1.05);
        push_syl(&mut list_events, Phoneme::Eh, 0.30, DiscourseMelody::ListFinal, 0.75);
        list_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                .with_clause_kind(ClauseKind::Statement),
        );
        let list_utt = Utterance {
            events: list_events,
            is_question: false,
        };
        let list_sched = schedule_utterance(&list_utt, &habits);
        let list_qta = build_qta_targets_from_scheduled(&list_sched, &habits);
        let list_vowels: Vec<&ScheduledPhoneme> = list_sched
            .iter()
            .filter(|s| s.phoneme.is_vowel())
            .collect();
        let list_item_tail_st = list_qta.semitones_at(list_vowels[2].end_s - 0.01);
        let list_final_peak_st = list_qta.semitones_at(list_vowels[3].end_s - 0.01);
        let list_final_drop_st = list_qta.semitones_at(list_vowels[4].end_s - 0.01);
        assert!(
            list_item_tail_st > 1.2,
            "ListItem must rise crisply above baseline: got {list_item_tail_st:+.2} st"
        );
        assert!(
            list_final_peak_st > 1.0 && list_final_drop_st < -1.5,
            "ListFinal must deliver nuclear peak then declarative drop: peak={list_final_peak_st:+.2} st, drop={list_final_drop_st:+.2} st"
        );

        // (c) ContrastTarget peaks above neutral content words and compresses post-focal tail.
        let build_contrast_case = |melody: DiscourseMelody, prom: f32| {
            let mut evs = Vec::new();
            push_syl(&mut evs, Phoneme::Ah, 0.85, DiscourseMelody::Normal, 0.75);
            push_syl(&mut evs, Phoneme::Eh, 0.85, melody, prom);
            push_syl(&mut evs, Phoneme::Ah, 0.85, DiscourseMelody::Normal, 0.75);
            push_syl(&mut evs, Phoneme::Eh, 0.85, DiscourseMelody::Normal, 0.75);
            evs.push(
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            );
            let utt = Utterance {
                events: evs,
                is_question: false,
            };
            let sched = schedule_utterance(&utt, &habits);
            let qta = build_qta_targets_from_scheduled(&sched, &habits);
            let vowels: Vec<ScheduledPhoneme> = sched
                .into_iter()
                .filter(|s| s.phoneme.is_vowel())
                .collect();
            (qta, vowels)
        };
        let (neut_qta, neut_v) = build_contrast_case(DiscourseMelody::Normal, 0.75);
        let (cont_qta, cont_v) = build_contrast_case(DiscourseMelody::ContrastTarget, 1.20);
        let neut_target_st = neut_qta.semitones_at(neut_v[1].end_s - 0.01);
        let cont_target_st = cont_qta.semitones_at(cont_v[1].end_s - 0.01);
        let neut_post_st = neut_qta.semitones_at(f32::midpoint(neut_v[2].start_s, neut_v[2].end_s));
        let cont_post_st = cont_qta.semitones_at(f32::midpoint(cont_v[2].start_s, cont_v[2].end_s));
        assert!(
            cont_target_st > neut_target_st + 1.0,
            "ContrastTarget must peak clearly above neutral word: contrast={cont_target_st:+.2} st, neutral={neut_target_st:+.2} st"
        );
        assert!(
            cont_post_st < neut_post_st - 1.2,
            "ContrastTarget must trigger post-focal compression: contrast_post={cont_post_st:+.2} st, neutral_post={neut_post_st:+.2} st"
        );

        // (d) TagQuestion dips briefly then rises strongly at sentence end.
        let mut tag_events = Vec::new();
        push_syl(&mut tag_events, Phoneme::Ah, 0.85, DiscourseMelody::Vocative, 0.90);
        push_syl(&mut tag_events, Phoneme::Eh, 0.40, DiscourseMelody::Vocative, 0.80);
        tag_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14)
                .with_clause_kind(ClauseKind::Continuation),
        );
        push_syl(&mut tag_events, Phoneme::Ah, 0.85, DiscourseMelody::TagQuestion, 1.00);
        tag_events.push(
            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                .with_clause_kind(ClauseKind::YesNoQuestion),
        );
        let tag_utt = Utterance {
            events: tag_events,
            is_question: true,
        };
        let tag_sched = schedule_utterance(&tag_utt, &habits);
        let tag_qta = build_qta_targets_from_scheduled(&tag_sched, &habits);
        let tag_vowels: Vec<&ScheduledPhoneme> = tag_sched
            .iter()
            .filter(|s| s.phoneme.is_vowel())
            .collect();
        let voc_onset_st = tag_qta.semitones_at(tag_vowels[0].end_s - 0.01);
        let voc_settle_st = tag_qta.semitones_at(tag_vowels[1].end_s - 0.01);
        let tag_pre_st = tag_qta.semitones_at(tag_vowels[2].start_s + 0.02);
        let tag_end_st = tag_qta.semitones_at(tag_vowels[2].end_s - 0.01);
        assert!(
            voc_onset_st > 1.0 && voc_settle_st > -1.0,
            "Vocative must open warmly and settle smoothly: onset={voc_onset_st:+.2} st, settle={voc_settle_st:+.2} st"
        );
        assert!(
            tag_end_st > 2.8 && tag_end_st > tag_pre_st + 2.5,
            "TagQuestion must dip then rise brightly at sentence end: pre={tag_pre_st:+.2} st, end={tag_end_st:+.2} st"
        );
    }

    #[test]
    fn sweeping_phrase_waves_and_graceful_sentence_finales() {
        let base_role = SyllableRole {
            progress: 0.5,
            stress: 0.85,
            accent_index: 1,
            is_nuclear: false,
            focus_boost: 0.0,
            post_focus_boost: 0.0,
            is_first: false,
            is_last: false,
            is_single: false,
            is_focus: false,
            is_post_focus: false,
        };

        let (stmt_slope, _, stmt_lam) = spoken_syllable_target(
            ClauseKind::Statement,
            SyllableRole {
                progress: 1.0,
                is_nuclear: true,
                is_last: true,
                ..base_role
            },
            1.0,
            1.0,
        );
        assert!(
            (stmt_slope + 7.8).abs() < 1e-4 && (stmt_lam - 18.5).abs() < 1e-4,
            "Statement finale must settle gracefully at -7.8 st/s and 18.5 Hz: got ({stmt_slope}, {stmt_lam})"
        );

        let (wh_slope, _, wh_lam) = spoken_syllable_target(
            ClauseKind::WhQuestion,
            SyllableRole {
                progress: 1.0,
                is_last: true,
                is_post_focus: true,
                ..base_role
            },
            1.0,
            1.0,
        );
        assert!(
            (wh_slope + 7.8).abs() < 1e-4 && (wh_lam - 18.5).abs() < 1e-4,
            "WhQuestion finale must settle gracefully at -7.8 st/s and 18.5 Hz: got ({wh_slope}, {wh_lam})"
        );

        let (_, unstressed_int, unstressed_lam) = spoken_syllable_target(
            ClauseKind::Statement,
            SyllableRole {
                stress: 0.20,
                ..base_role
            },
            1.0,
            1.0,
        );
        assert!(
            (11.0..=14.0).contains(&unstressed_lam) && (unstressed_int + 0.65).abs() < 1e-4,
            "Unstressed connecting syllables must glide softly (-0.65 st, 11..=14 Hz): got ({unstressed_int}, {unstressed_lam})"
        );

        let (_, _, stressed_lam) = spoken_syllable_target(ClauseKind::Statement, base_role, 1.0, 1.0);
        assert!(
            (14.0..=19.0).contains(&stressed_lam),
            "Routine non-focal stressed beats must use sweeping 14..=19 Hz stiffness, got {stressed_lam}"
        );
    }

    #[test]
    fn progressive_emphatic_list_crescendo_steps_upward_and_preserves_c2() {
        let habits = SpeakerProfile::neutral_male().habits;
        let list_utt = text_to_utterance("Make it bright, sharp, and alive!");
        let list_sched = schedule_utterance(&list_utt, &habits);
        let list_qta = build_qta_targets_from_scheduled(&list_sched, &habits);

        let mut item_peaks: Vec<f32> = Vec::new();
        let mut idx = 0usize;
        while idx < list_sched.len() {
            if list_sched[idx].director.discourse_melody == DiscourseMelody::ListItem
                && list_sched[idx].phoneme.is_vowel()
            {
                let clause_start = list_sched[idx].clause_start_s;
                let mut peak = f32::NEG_INFINITY;
                while idx < list_sched.len()
                    && (list_sched[idx].clause_start_s - clause_start).abs() < 1e-4
                {
                    if list_sched[idx].director.discourse_melody == DiscourseMelody::ListItem
                        && list_sched[idx].phoneme.is_vowel()
                    {
                        let s = &list_sched[idx];
                        let dur = (s.end_s - s.start_s).max(1e-4);
                        for k in 1..=7 {
                            let t = s.start_s + dur * ((k as f32) / 8.0);
                            peak = peak.max(list_qta.semitones_at(t));
                        }
                    }
                    idx += 1;
                }
                item_peaks.push(peak);
            } else {
                idx += 1;
            }
        }
        assert!(
            item_peaks.len() >= 2,
            "expected at least 2 ListItem peaks in emphatic list, got {item_peaks:?}"
        );
        assert!(
            item_peaks[1] > item_peaks[0] + 0.35,
            "item 2 ('sharp') must step cleanly above item 1 ('bright'): item1={:.2}, item2={:.2}",
            item_peaks[0],
            item_peaks[1]
        );

        let final_stressed = list_sched
            .iter()
            .rfind(|s| {
                s.director.discourse_melody == DiscourseMelody::ListFinal
                    && s.phoneme.is_vowel()
                    && s.stress >= 0.55
            })
            .expect("ListFinal stressed vowel in 'alive!'");
        let f_dur = (final_stressed.end_s - final_stressed.start_s).max(1e-4);
        let climax_peak = (1..=6)
            .map(|k| list_qta.semitones_at(final_stressed.start_s + f_dur * ((k as f32) / 10.0)))
            .fold(f32::NEG_INFINITY, f32::max);
        let climax_tail = list_qta.semitones_at(final_stressed.end_s - 0.005);
        assert!(
            climax_peak > item_peaks[1] + 0.15 && climax_peak > climax_tail + 1.5,
            "ListFinal climax ('alive!') must rise above item 2 then drop richly: item2={:.2}, peak={climax_peak:.2}, tail={climax_tail:.2}",
            item_peaks[1]
        );

        for pair in list_qta.segments.windows(2) {
            let (ep, ev, ea) = pair[0].eval_local(pair[0].dur_s);
            let (bp, bv, ba) = pair[1].eval_local(0.0);
            assert!((ep - bp).abs() < 1e-8);
            assert!((ev - bv).abs() < 1e-7);
            assert!((ea - ba).abs() < 1e-6);
        }
    }

    #[test]
    fn subordinated_bridges_glide_smoothly_between_phrase_anchors_with_full_span_and_c2() {
        use crate::prosody::EventDirectorMod;

        let habits = SpeakerProfile::neutral_male().habits;
        let build_phrase = |proms: [f32; 5]| {
            let mut events = Vec::new();
            for (i, prom) in proms.into_iter().enumerate() {
                let mut dir = EventDirectorMod::neutral();
                dir.prominence = prom;
                let stress = if i == 0 { 0.20 } else { 0.85 };
                events.push(PhonemeEvent::with_duration(Phoneme::M, 0.30, 0.05).with_director(dir));
                events.push(
                    PhonemeEvent::with_duration(Phoneme::Eh, stress, 0.14).with_director(dir),
                );
                events.push(PhonemeEvent::with_duration(Phoneme::N, 0.30, 0.05).with_director(dir));
            }
            events.push(
                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
                    .with_clause_kind(ClauseKind::Statement),
            );
            let sched = schedule_utterance(&Utterance { events, is_question: false }, &habits);
            let qta = build_qta_targets_from_scheduled(&sched, &habits);
            let vowels: Vec<ScheduledPhoneme> =
                sched.into_iter().filter(|s| s.phoneme.is_vowel()).collect();
            (qta, vowels)
        };
        let target_for = |qta: &QtaContour, seg: &ScheduledPhoneme| -> PitchTarget {
            let mid = f32::midpoint(seg.start_s, seg.end_s);
            *qta.targets()
                .iter()
                .find(|t| t.start_s <= mid && mid <= t.end_s)
                .expect("pitch target covering vowel midpoint")
        };

        let (uniform_qta, uniform_v) = build_phrase([0.25, 0.85, 0.85, 0.85, 1.05]);
        let (arched_qta, arched_v) = build_phrase([0.25, 0.60, 1.02, 0.58, 1.05]);

        let uniform_bridge_tgt = target_for(&uniform_qta, &uniform_v[1]);
        let arched_bridge_tgt = target_for(&arched_qta, &arched_v[1]);
        let arched_anchor_tgt = target_for(&arched_qta, &arched_v[2]);
        assert!(
            (12.5..=15.0).contains(&arched_bridge_tgt.lambda_hz)
                && arched_bridge_tgt.lambda_hz < uniform_bridge_tgt.lambda_hz - 2.0,
            "bridge must relax lambda into 12.5..=15.0 Hz: arched={:.2}, uniform={:.2}",
            arched_bridge_tgt.lambda_hz,
            uniform_bridge_tgt.lambda_hz
        );
        assert!(
            (20.0..=26.0).contains(&arched_anchor_tgt.lambda_hz),
            "phrase anchor must bloom at 20..=26 Hz, got {:.2}",
            arched_anchor_tgt.lambda_hz
        );

        let uniform_bridge_st = uniform_qta.semitones_at(uniform_v[1].end_s - 0.01);
        let arched_bridge_st = arched_qta.semitones_at(arched_v[1].end_s - 0.01);
        let uniform_anchor_st = uniform_qta.semitones_at(uniform_v[2].end_s - 0.01);
        let arched_anchor_st = arched_qta.semitones_at(arched_v[2].end_s - 0.01);
        assert!(
            arched_bridge_st < uniform_bridge_st - 0.6,
            "bridge must attenuate bump: arched={arched_bridge_st:+.2}, uniform={uniform_bridge_st:+.2}"
        );
        assert!(
            arched_anchor_st > arched_bridge_st + 0.6 && arched_anchor_st > uniform_anchor_st + 0.3,
            "anchor must bloom above bridge/uniform: anchor={arched_anchor_st:+.2}, bridge={arched_bridge_st:+.2}, uniform={uniform_anchor_st:+.2}"
        );

        // Multi-clause expressive speech preserves >= 6.0 st span and exact C² continuity.
        let elena = SpeakerProfile::by_name("elena").expect("elena profile");
        let multi = text_to_utterance(
            "Good morning. Listen closely to the quiet wind moving through the blue valley before the world wakes. You let the sound ring out bright, sharp, and alive!",
        );
        let sched = schedule_utterance(&multi, &elena.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &elena.habits);
        let mut f0s: Vec<f32> = sched
            .iter()
            .filter(|s| s.phoneme.is_vowel())
            .flat_map(|seg| {
                let dur = (seg.end_s - seg.start_s).max(1e-4);
                (1..=7).map(move |k| seg.start_s + dur * ((k as f32) / 8.0))
            })
            .map(|t| qta.f0_hz_at(t, elena.habits.base_f0_hz))
            .collect();
        f0s.sort_by(f32::total_cmp);
        let p05 = f0s[((f0s.len() - 1) as f32 * 0.05).round() as usize];
        let p95 = f0s[((f0s.len() - 1) as f32 * 0.95).round() as usize];
        let span_st = 12.0 * (p95 / p05).log2();
        assert!(span_st >= 6.0, "expected >= 6.0 st span, got {span_st:.2} st");

        for contour in [&arched_qta, &qta] {
            for pair in contour.segments.windows(2) {
                let (ep, ev, ea) = pair[0].eval_local(pair[0].dur_s);
                let (bp, bv, ba) = pair[1].eval_local(0.0);
                assert!((ep - bp).abs() < 1e-8);
                assert!((ev - bv).abs() < 1e-7);
                assert!((ea - ba).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn living_human_pitch_agility_eliminates_monotone_shelves_and_shapes_good_morning() {
        let script = "Good morning. Listen closely to the quiet wind moving through the blue valley before the world wakes.";
        let utt = text_to_utterance(script);

        for name in ["elena", "david"] {
            let profile = SpeakerProfile::by_name(name).expect("speaker profile");
            let sched = schedule_utterance(&utt, &profile.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);

            // Exact C² continuity across every split sub-target boundary.
            for pair in qta.segments.windows(2) {
                let (ep, ev, ea) = pair[0].eval_local(pair[0].dur_s);
                let (bp, bv, ba) = pair[1].eval_local(0.0);
                assert!((ep - bp).abs() < 1e-8);
                assert!((ev - bv).abs() < 1e-7);
                assert!((ea - ba).abs() < 1e-6);
            }

            // Sample voiced F0 on a 50 ms grid for agility, span, and anti-monotone checks.
            let end_s = sched.last().map_or(0.0, |s| s.end_s);
            let mut voiced_sts: Vec<f32> = Vec::new();
            let mut step_deltas: Vec<f32> = Vec::new();
            let mut prev_voiced_st: Option<f32> = None;
            let (mut flat_run, mut max_flat_run) = (0usize, 0usize);
            let mut t = 0.025_f32;
            while t < end_s {
                let voiced = sched.iter().any(|s| {
                    s.start_s <= t
                        && t <= s.end_s
                        && s.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(s.phoneme, Phoneme::Silence | Phoneme::Breath)
                        && !s.phoneme.is_voiceless()
                });
                if voiced {
                    let st = qta.semitones_at(t);
                    voiced_sts.push(st);
                    if let Some(prev) = prev_voiced_st {
                        let d = (st - prev).abs();
                        step_deltas.push(d);
                        flat_run = if d < 0.15 { flat_run + 1 } else { 0 };
                        max_flat_run = max_flat_run.max(flat_run);
                    }
                    prev_voiced_st = Some(st);
                } else {
                    prev_voiced_st = None;
                    flat_run = 0;
                }
                t += 0.05;
            }

            voiced_sts.sort_by(f32::total_cmp);
            step_deltas.sort_by(f32::total_cmp);
            let p05 = voiced_sts[((voiced_sts.len() - 1) as f32 * 0.05).round() as usize];
            let p95 = voiced_sts[((voiced_sts.len() - 1) as f32 * 0.95).round() as usize];
            let span_st = p95 - p05;
            let med_step = step_deltas[step_deltas.len() / 2];

            assert!(
                med_step >= 0.65,
                "{name}: expected lively pitch agility med |dF0 / 50ms| >= 0.65 st, got {med_step:.3} st"
            );
            assert!(
                span_st >= 8.5,
                "{name}: expected expressive pitch span >= 8.5 st, got {span_st:.2} st"
            );
            assert!(
                max_flat_run < 5,
                "{name}: found >= 250 ms flat monotone shelf (run={max_flat_run})"
            );

            // Verify "Good morning." rises onto "morn-" and plunges >= 3.0 st onto "-ing".
            let first_clause_end = sched
                .iter()
                .find(|s| s.phoneme.is_vowel())
                .expect("first vowel")
                .clause_end_s;
            let gm_vowels: Vec<&ScheduledPhoneme> = sched
                .iter()
                .filter(|s| s.phoneme.is_vowel() && s.end_s <= first_clause_end + 1e-4)
                .collect();
            assert!(gm_vowels.len() >= 3);
            let good_tail = qta.semitones_at(gm_vowels[0].end_s - 0.01);
            let morn_v = gm_vowels[1];
            let morn_peak = (1..=9)
                .map(|k| {
                    let u = (k as f32) / 10.0;
                    qta.semitones_at(morn_v.start_s + (morn_v.end_s - morn_v.start_s) * u)
                })
                .fold(f32::NEG_INFINITY, f32::max);
            let ing_tail = qta.semitones_at(gm_vowels[2].end_s - 0.005);
            assert!(
                morn_peak > good_tail + 1.0,
                "{name}: 'morn-' must rise above 'Good': good={good_tail:+.2}, morn={morn_peak:+.2}"
            );
            assert!(
                morn_peak - ing_tail >= 3.0,
                "{name}: '-ing' must plunge >= 3.0 st below 'morn-': morn={morn_peak:+.2}, ing={ing_tail:+.2}"
            );
        }
    }

    #[test]
    fn agile_10ms_pitch_dynamics_rising_openings_and_marcus_span_bounds() {
        let script = "Good morning. Listen closely to the quiet wind moving through the blue valley before the world wakes.";
        let utt = text_to_utterance(script);

        for name in ["elena", "david"] {
            let profile = SpeakerProfile::by_name(name).expect("profile");
            let sched = schedule_utterance(&utt, &profile.habits);
            let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);

            // Sample voiced |dF0|/10ms on a 10 ms grid matching the forensic X-ray.
            let end_s = sched.last().map_or(0.0, |s| s.end_s);
            let mut deltas_10ms: Vec<f32> = Vec::new();
            let mut prev_st: Option<f32> = None;
            let mut t = 0.005_f32;
            while t < end_s {
                let voiced = sched.iter().any(|s| {
                    s.start_s <= t
                        && t <= s.end_s
                        && s.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(s.phoneme, Phoneme::Silence | Phoneme::Breath)
                        && !s.phoneme.is_voiceless()
                });
                if voiced {
                    let st = qta.semitones_at(t);
                    if let Some(p) = prev_st {
                        deltas_10ms.push((st - p).abs());
                    }
                    prev_st = Some(st);
                } else {
                    prev_st = None;
                }
                t += 0.010;
            }
            deltas_10ms.sort_by(f32::total_cmp);
            let med_10ms = deltas_10ms[deltas_10ms.len() / 2];
            let p90_10ms = deltas_10ms[((deltas_10ms.len() - 1) as f32 * 0.90).round() as usize];
            let good_v = sched.iter().find(|s| s.phoneme.is_vowel()).expect("good vowel");
            let good_start = qta.semitones_at(good_v.start_s + 0.005);
            let good_end = qta.semitones_at(good_v.end_s - 0.005);
            println!(
                "[qta:{name}] med_dF0_10ms={med_10ms:.3}st, p90_dF0_10ms={p90_10ms:.3}st, good_rise={:+.2}st ({good_start:+.2}->{good_end:+.2})",
                good_end - good_start
            );
            assert!(
                med_10ms >= 0.25 && p90_10ms >= 0.80,
                "{name}: expected agile QTA pitch rate med>=0.25 & p90>=0.80 st/10ms, got med={med_10ms:.3}, p90={p90_10ms:.3}"
            );

            // Opening pre-nuclear "Good" rises briskly instead of sitting on a flat plateau.
            assert!(
                good_end > good_start + 0.35,
                "{name}: opening 'Good' must glide upward into 'MOR-ning' (no flat shelf): start={good_start:+.2}, end={good_end:+.2}"
            );
        }

        // Clause-initial unstressed pickup ("The" before "air") glides upward into "air".
        let elena = SpeakerProfile::by_name("elena").expect("elena");
        let air_utt = text_to_utterance("The air felt cool.");
        let air_sched = schedule_utterance(&air_utt, &elena.habits);
        let air_qta = build_qta_targets_from_scheduled(&air_sched, &elena.habits);
        let the_v = air_sched.iter().find(|s| s.phoneme.is_vowel()).expect("the vowel");
        let the_start = air_qta.semitones_at(the_v.start_s + 0.003);
        let the_end = air_qta.semitones_at(the_v.end_s - 0.003);
        assert!(
            the_end > the_start + 0.15,
            "anacrusis 'The' before 'air' must rise smoothly: start={the_start:+.2}, end={the_end:+.2}"
        );

        // Marcus pitch span remains strictly within conversational bounds (<= 15.0 st).
        let marcus = SpeakerProfile::by_name("marcus").expect("marcus");
        let m_utt = text_to_utterance("I'd pay. But where's the guarantee you actually let my men go?");
        let m_sched = schedule_utterance(&m_utt, &marcus.habits);
        let m_qta = build_qta_targets_from_scheduled(&m_sched, &marcus.habits);
        let mut m_sts: Vec<f32> = m_sched
            .iter()
            .filter(|s| s.phoneme.is_vowel())
            .flat_map(|seg| {
                let dur = (seg.end_s - seg.start_s).max(1e-4);
                (1..=7).map(move |k| seg.start_s + dur * ((k as f32) / 8.0))
            })
            .map(|ts| m_qta.semitones_at(ts))
            .collect();
        m_sts.sort_by(f32::total_cmp);
        let m_p05 = m_sts[((m_sts.len() - 1) as f32 * 0.05).round() as usize];
        let m_p95 = m_sts[((m_sts.len() - 1) as f32 * 0.95).round() as usize];
        let m_span = m_p95 - m_p05;
        println!("[qta:marcus] p95-p05_span={m_span:.2}st, the_rise={:+.2}st", the_end - the_start);
        assert!(
            (6.0..=15.0).contains(&m_span),
            "marcus pitch span must remain in 6.0..=15.0 st, got {m_span:.2} st"
        );
    }
}
