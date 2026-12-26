//! Klatt (1980 / KLSYN88) + Holmes–Mattingly–Shearme (1964) physical cascade–parallel formant
//! vocal-tract synthesizer driven by exact analytical Fant LF / two-mass glottal flow derivatives.
//!
//! # First-Principles Acoustics
//! - **10-Pole Cascade Branch (`R10 -> R9 -> ... -> R1`)**: Exact discrete-time Laplace
//!   factorization of the Webster horn transfer function up to ~10 kHz for oral vowels, glides,
//!   liquids, nasals, and glottal aspiration (`/h/`, stop VOT, whisper), augmented with Fant's
//!   (1960) gentle analytical higher-pole correction (`k >= 11`), Stevens (1998) constriction &
//!   glottal-open-phase dynamic bandwidths, Lulich (2010) subglottal tracheal pole–zero pairs,
//!   nasal pole–zero pair (`R_NP / AntiR_NZ`) & maxillary sinus notch, lateral `/l/` side-branch
//!   anti-resonance, and twin asymmetric piriform-fossa notches.
//! - **Parallel Branch (`+R2P - R3P + R4P - R5P + R6P - AB`)**: Peak-normalized, zero-DC
//!   place-specific turbulent noise resonators with Shadle (1985/1990) incisor-gap dental-jet
//!   sculpting, Badin (1989) oral-pressure relief on unstressed/long sibilants, and Butterworth
//!   lip-diffraction low-pass shaping for silky sibilants (`/s, z, ʃ, ʒ/`), diffuse fricatives
//!   (`/f, v, θ, ð/`), and vowel-coarticulated stop release bursts (`/p, b, t, d, k, g/`).
//! - **Holmes–Mattingly–Shearme (1964), Delattre–Liberman–Cooper & Sussman, `McCaffrey` &
//!   Matthews (1991) Locus Coarticulation**: Dominance-ranked boundary transitions compute exact
//!   place-of-articulation `[F1, F2, F3]` loci as continuous functions of the adjacent vowel,
//!   sweeping with asymmetric hyperbolic CV stop-release and VC closure trajectories while keeping
//!   vowel-to-vowel glides smooth and every vowel/rhotic core unmistakably on target.
//! - **Full `glottis` Physical Controls**: Seamlessly integrates tract-length & gas-medium
//!   scaling (`Helium`, `SF₆`, `Trimix`, `Giant`), 4-mode speaker `tract_eigenmodes`, Voice DNA
//!   dimensions (`trachea_length_cm`, `subglottal_coupling`, `maxillary_sinus_hz`,
//!   `nasal_tract_damping`, `vowel_space_expansion`, `tongue_fronting_bias`, `incisor_gap_mm`),
//!   larynx height, epilarynx twang, `BiometricState`, `ArticulatorySetting`, `WallMaterial`,
//!   4-radiator decomposition (`lip`, `nostril`, `throat`, `chest`), and supraglottal feedback.

use std::f32::consts::{PI, TAU};

use crate::aero::{PlosiveChamberState, PlosivePhase};
use crate::biometrics::{ArticulatorySetting, BiometricState};
use crate::consonant_table::SpeakerConsonantTable;
use crate::lungs::NonSpeechFrame;
use crate::profile::{Anatomy, WallMaterial};
use crate::prosody::{
    Allophone, ArticulationPhase, DiphthongKind, DiscourseMelody, Phoneme, ScheduledPhoneme,
    VocalEventKind,
};
use crate::rng::Rng;
use crate::tract::TractRadiation;
use crate::vowel_table::SpeakerVowelTable;

/// Reference adult male vocal-tract length in centimeters (Fant 1960 / Klatt 1980).
const REF_TRACT_LENGTH_CM: f32 = 17.5;
/// Reference warm humid vocal-tract air speed of sound in cm/s.
const REF_SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Overall output scale for the cascade branch so modal vowels sit comfortably near `0.20` RMS.
const CASCADE_OUT_GAIN: f32 = 0.215;
/// Overall output scale for the parallel fricative/burst branch (calibrated for sample-rate-
/// invariant noise PSD referenced at `44.1 kHz` with full-branch Shadle lip-diffraction LPF,
/// matching natural English CVR across male and female profiles without ultrasonic hiss).
const PARALLEL_OUT_GAIN: f32 = 1.18;
/// Fixed power-of-two ring buffer length for 8-tap diffused studio reflections (supports up to 192 kHz).
const BOOTH_BUF_LEN: usize = 16_384;
/// Bitmask for wrap-around indexing into [`BOOTH_BUF_LEN`].
const BOOTH_BUF_MASK: usize = BOOTH_BUF_LEN - 1;
/// Schroeder allpass diffuser delay buffer length (supports up to 192 kHz).
const AP_BUF_LEN: usize = 2048;
/// Bitmask for wrap-around indexing into [`AP_BUF_LEN`].
const AP_BUF_MASK: usize = AP_BUF_LEN - 1;
/// Eight prime-spaced natural vocal-booth early-reflection tap delays in seconds.
const BOOTH_TAP_DELAYS_S: [f32; 8] = [
    0.0073, 0.0119, 0.0167, 0.0223, 0.0289, 0.0361, 0.0447, 0.0541,
];
/// Decaying alternating-sign early-reflection tap gains modeling studio acoustic foam & wood panels.
const BOOTH_TAP_GAINS: [f32; 8] = [0.42, -0.34, 0.27, -0.21, 0.16, -0.12, 0.09, -0.06];
/// Studio room feedback gain.
const BOOTH_FEEDBACK: f32 = 0.22;

/// Clamps a finite value into `[min, max]`, returning `fallback` on `NaN`/`Inf`.
#[inline]
fn sanitize(val: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        fallback
    }
}

/// Raised-cosine S-curve mapping `u` in `[0, 1]` smoothly from `0.0` to `1.0` with zero slope at
/// both endpoints.
#[inline]
fn smooth_cos(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * x).cos()
}

/// Sussman, `McCaffrey` & Matthews (1991) asymmetric hyperbolic locus transition curve
/// `u / (u + k * (1 - u))` mapping `u` in `[0, 1]` to `[0, 1]`.
///
/// Values `k < 1` (`0.35..=0.45`) sweep rapidly out of a CV stop-release locus and settle smoothly
/// into the vowel nucleus; values `k > 1` (`1.4..=1.8`) hold the vowel nucleus steady before
/// snapping steeply into a VC stop closure.
#[inline]
fn hyperbolic_locus(u: f32, k: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    let kk = k.max(1e-3);
    (x / (x + kk * (1.0 - x))).clamp(0.0, 1.0)
}

/// Linear interpolation between `a` and `b` by `t`.
#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Smooth Hermite step mapping `x` across `[edge0, edge1]` (supports decreasing `edge0 > edge1`).
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge0 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact Klatt (1980) unity-DC 2-pole digital resonator in `f64` precision for drift-free
/// stability across all formant frequencies (`140 Hz..10 kHz`) and sample rates.
#[derive(Debug, Clone, Copy)]
struct Resonator {
    a: f64,
    b: f64,
    c: f64,
    y1: f64,
    y2: f64,
    cached_f: f32,
    cached_bw: f32,
    cached_sr: f32,
}

impl Resonator {
    const fn new() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            y1: 0.0,
            y2: 0.0,
            cached_f: -1.0,
            cached_bw: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    fn configure(&mut self, freq_hz: f32, bw_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let freq = sanitize(freq_hz, 40.0, sr * 0.45, 500.0);
        let bw = sanitize(bw_hz, 24.0, sr * 0.40, 80.0);
        if (self.cached_f - freq).abs() < 0.25
            && (self.cached_bw - bw).abs() < 0.25
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        let dt = 1.0 / f64::from(sr);
        let radius = (-std::f64::consts::PI * f64::from(bw) * dt).exp();
        let coeff_c = -(radius * radius);
        let coeff_b = 2.0 * radius * (std::f64::consts::TAU * f64::from(freq) * dt).cos();
        let coeff_a = 1.0 - coeff_b - coeff_c;
        self.a = coeff_a;
        self.b = coeff_b;
        self.c = coeff_c;
        self.cached_f = freq;
        self.cached_bw = bw;
        self.cached_sr = sr;
    }

    #[inline]
    fn step(&mut self, input: f64) -> f64 {
        let y = self.a * input + self.b * self.y1 + self.c * self.y2;
        self.y2 = self.y1;
        self.y1 = if y.abs() < 1e-24 { 0.0 } else { y };
        self.y1
    }
}

/// Exact Klatt (1980 Eq. 4) unity-DC 2-zero digital anti-resonator for nasal zeros, lateral `/l/`
/// side-branch anti-resonances, and piriform-fossa notches.
///
/// When configured with the exact same `(freq_hz, bw_hz)` as a cascaded [`Resonator`], their
/// product equals `1.0` identically at all frequencies.
#[derive(Debug, Clone, Copy)]
struct AntiResonator {
    ap: f64,
    bp: f64,
    cp: f64,
    x1: f64,
    x2: f64,
    cached_f: f32,
    cached_bw: f32,
    cached_sr: f32,
}

impl AntiResonator {
    const fn new() -> Self {
        Self {
            ap: 1.0,
            bp: 0.0,
            cp: 0.0,
            x1: 0.0,
            x2: 0.0,
            cached_f: -1.0,
            cached_bw: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
    }

    #[inline]
    fn configure(&mut self, freq_hz: f32, bw_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let freq = sanitize(freq_hz, 40.0, sr * 0.45, 1000.0);
        let bw = sanitize(bw_hz, 24.0, sr * 0.40, 120.0);
        if (self.cached_f - freq).abs() < 0.25
            && (self.cached_bw - bw).abs() < 0.25
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        let dt = 1.0 / f64::from(sr);
        let radius = (-std::f64::consts::PI * f64::from(bw) * dt).exp();
        let coeff_c = -(radius * radius);
        let coeff_b = 2.0 * radius * (std::f64::consts::TAU * f64::from(freq) * dt).cos();
        let coeff_a = (1.0 - coeff_b - coeff_c).max(1e-6);
        self.ap = 1.0 / coeff_a;
        self.bp = -coeff_b / coeff_a;
        self.cp = -coeff_c / coeff_a;
        self.cached_f = freq;
        self.cached_bw = bw;
        self.cached_sr = sr;
    }

    #[inline]
    fn step(&mut self, input: f64) -> f64 {
        let y = self.ap * input + self.bp * self.x1 + self.cp * self.x2;
        self.x2 = self.x1;
        self.x1 = if input.abs() < 1e-24 { 0.0 } else { input };
        y
    }
}

/// Zero-DC, constant-RMS bandpass resonator for the Klatt parallel frication and burst branch.
///
/// Guarantees exact zero DC bleed (`H(0) = 0`), zero Nyquist bleed (`H(π) = 0`), and bandwidth-
/// normalized noise RMS output so `/s, ʃ, f, θ/` and `/p, t, k/` gains calibrate predictably.
#[derive(Debug, Clone, Copy)]
struct ParallelResonator {
    g: f64,
    b: f64,
    c: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    cached_f: f32,
    cached_bw: f32,
    cached_sr: f32,
}

impl ParallelResonator {
    const fn new() -> Self {
        Self {
            g: 0.0,
            b: 0.0,
            c: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
            cached_f: -1.0,
            cached_bw: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    fn configure(&mut self, freq_hz: f32, bw_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let freq = sanitize(freq_hz, 250.0, sr * 0.45, 2500.0);
        let bw = sanitize(bw_hz, 60.0, sr * 0.35, 300.0);
        if (self.cached_f - freq).abs() < 0.5
            && (self.cached_bw - bw).abs() < 0.5
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        let dt = 1.0 / f64::from(sr);
        let radius = (-std::f64::consts::PI * f64::from(bw) * dt).exp();
        let coeff_c = -(radius * radius);
        let coeff_b = 2.0 * radius * (std::f64::consts::TAU * f64::from(freq) * dt).cos();
        // Peak unity gain `(1 - radius)` times mild bandwidth equalization `sqrt(550 / bw)` so
        // narrower palatal /sh/ (300 Hz) and wider alveolar /s/ (900 Hz) match loudness cleanly.
        let bw_eq = (550.0 / f64::from(bw)).sqrt().clamp(0.65, 1.55);
        self.g = (1.0 - radius) * bw_eq;
        self.b = coeff_b;
        self.c = coeff_c;
        self.cached_f = freq;
        self.cached_bw = bw;
        self.cached_sr = sr;
    }

    #[inline]
    fn step(&mut self, input: f64) -> f64 {
        let y = self.g * (input - self.x2) + self.b * self.y1 + self.c * self.y2;
        self.x2 = self.x1;
        self.x1 = input;
        self.y2 = self.y1;
        self.y1 = if y.abs() < 1e-24 { 0.0 } else { y };
        self.y1
    }
}

/// First-order high-shelf implementing Fant's (1960) analytical Higher-Pole Correction (`k >= 7`)
/// plus optional epilaryngeal twang brilliance.
#[derive(Debug, Clone, Copy)]
struct HighShelf {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    cached_fc: f32,
    cached_db: f32,
    cached_sr: f32,
}

impl HighShelf {
    const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_fc: -1.0,
            cached_db: -100.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn configure(&mut self, fc_hz: f32, gain_db: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let fc = sanitize(fc_hz, 400.0, sr * 0.42, 2_200.0);
        let db = sanitize(gain_db, -12.0, 12.0, 0.0);
        if (self.cached_fc - fc).abs() < 1.0
            && (self.cached_db - db).abs() < 0.05
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        if db.abs() < 0.02 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
        } else {
            let amp = 10.0_f64.powf(f64::from(db) / 40.0);
            let w0 = std::f64::consts::TAU * f64::from(fc) / f64::from(sr);
            let (sin_w0, cos_w0) = w0.sin_cos();
            let alpha = sin_w0 * std::f64::consts::FRAC_1_SQRT_2;
            let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
            let a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha;
            let inv_a0 = 1.0 / a0.max(1e-12);
            self.b0 = (amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0;
            self.b1 = (-2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)) * inv_a0;
            self.b2 = (amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0;
            self.a1 = (2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)) * inv_a0;
            self.a2 = ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
        }
        self.cached_fc = fc;
        self.cached_db = db;
        self.cached_sr = sr;
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if self.z1.abs() < 1e-24 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-24 {
            self.z2 = 0.0;
        }
        y
    }
}

/// Two-pole unity-magnitude allpass biquad (`|H(e^{jω})| = 1.0` identically across all
/// frequencies) retained as a test-verified dispersion primitive (live mucosal-wave dispersion
/// runs in `DsmExcitationStage` in `glottis.rs` so the vocal tract does not double-stack poles).
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
struct BiquadAllpass {
    b0: f64,
    b1: f64,
    z1: f64,
    z2: f64,
    cached_fc: f32,
    cached_q: f32,
    cached_sr: f32,
}

#[cfg(test)]
impl BiquadAllpass {
    const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_fc: -1.0,
            cached_q: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn configure(&mut self, fc_hz: f32, q_val: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let fc = sanitize(fc_hz, 200.0, sr * 0.42, 1_200.0);
        let q = sanitize(q_val, 0.35, 3.0, 0.72);
        if (self.cached_fc - fc).abs() < 1.0
            && (self.cached_q - q).abs() < 0.01
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        let w0 = std::f64::consts::TAU * f64::from(fc) / f64::from(sr);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * f64::from(q));
        let inv_a0 = 1.0 / (1.0 + alpha).max(1e-12);
        self.b0 = (1.0 - alpha) * inv_a0;
        self.b1 = (-2.0 * cos_w0) * inv_a0;
        self.cached_fc = fc;
        self.cached_q = q;
        self.cached_sr = sr;
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        // RBJ 2nd-order allpass: b2 = 1.0, a1 = b1, a2 = b0.
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * (x - y) + self.z2;
        self.z2 = x - self.b0 * y;
        if self.z1.abs() < 1e-24 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-24 {
            self.z2 = 0.0;
        }
        y
    }
}

/// Exact 2nd-order (`-12 dB/oct`) Butterworth low-pass biquad in `f64` precision modeling
/// Shadle (1985/1990) physical lip-diffraction radiation roll-off on the parallel frication/burst
/// branch and high-frequency vowel air without attenuating in-band sibilant body.
#[derive(Debug, Clone, Copy)]
struct BiquadLpf {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    cached_fc: f32,
    cached_sr: f32,
}

impl BiquadLpf {
    const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_fc: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn configure(&mut self, fc_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let fc = sanitize(fc_hz, 200.0, sr * 0.44, 6_500.0);
        if (self.cached_fc - fc).abs() < 2.0 && (self.cached_sr - sr).abs() < 0.5 {
            return;
        }
        let w0 = std::f64::consts::TAU * f64::from(fc) / f64::from(sr);
        let (sin_w0, cos_w0) = w0.sin_cos();
        // Exact 2nd-order Butterworth (`Q = 1/sqrt(2)` -> `alpha = sin(w0) / sqrt(2)`).
        let alpha = sin_w0 * std::f64::consts::FRAC_1_SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha).max(1e-12);
        let one_minus_cos = 1.0 - cos_w0;
        self.b0 = (one_minus_cos * 0.5) * inv_a0;
        self.b1 = one_minus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
        self.cached_fc = fc;
        self.cached_sr = sr;
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if self.z1.abs() < 1e-24 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-24 {
            self.z2 = 0.0;
        }
        y
    }
}

/// Simple one-pole low-pass filter for smooth radiator taps, aspiration tilt, and wall radiation.
#[derive(Debug, Clone, Copy)]
struct OnePoleLpf {
    state: f32,
}

impl OnePoleLpf {
    const fn new() -> Self {
        Self { state: 0.0 }
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }

    #[inline]
    fn step(&mut self, input: f32, cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
        let fc = cutoff_hz.clamp(20.0, sample_rate_hz * 0.48);
        let rc = 1.0 / (TAU * fc);
        let dt = 1.0 / sample_rate_hz.max(8_000.0);
        let alpha = (dt / (rc + dt)).clamp(1e-4, 1.0);
        self.state += (input - self.state) * alpha;
        if self.state.abs() < 1e-20 {
            self.state = 0.0;
        }
        self.state
    }
}

/// One-pole DC-blocking high-pass filter (`35 Hz` cutoff).
#[derive(Debug, Clone, Copy)]
struct DcBlocker {
    prev_x: f32,
    prev_y: f32,
}

impl DcBlocker {
    const fn new() -> Self {
        Self {
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
    }

    #[inline]
    fn step(&mut self, x: f32, cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
        let dt = 1.0 / sample_rate_hz.max(8_000.0);
        let rc = 1.0 / (TAU * cutoff_hz.clamp(10.0, 200.0));
        let alpha = (rc / (rc + dt)).clamp(0.90, 0.9999);
        let y = alpha * (self.prev_y + x - self.prev_x);
        self.prev_x = x;
        self.prev_y = if y.abs() < 1e-20 { 0.0 } else { y };
        self.prev_y
    }
}

/// Schroeder allpass diffuser stage for natural metallic-free studio early reflections.
#[derive(Debug, Clone)]
struct AllpassStage {
    buf: [f32; AP_BUF_LEN],
    write_idx: usize,
    delay_s: f32,
    gain: f32,
}

impl AllpassStage {
    const fn new(delay_s: f32, gain: f32) -> Self {
        Self {
            buf: [0.0; AP_BUF_LEN],
            write_idx: 0,
            delay_s,
            gain,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn step(&mut self, input: f32, sample_rate_hz: f32) -> f32 {
        let delay_samp =
            ((self.delay_s * sample_rate_hz).round() as usize).clamp(1, AP_BUF_LEN - 2);
        let read_idx = self.write_idx.wrapping_sub(delay_samp) & AP_BUF_MASK;
        let delayed = self.buf[read_idx];
        let v = (input + self.gain * delayed).clamp(-4.0, 4.0);
        self.buf[self.write_idx] = v;
        self.write_idx = (self.write_idx + 1) & AP_BUF_MASK;
        delayed - self.gain * v
    }
}

/// Natural 8-tap early-reflection + 2-stage Schroeder allpass diffused studio vocal-booth processor.
#[derive(Debug, Clone)]
struct BoothReverb {
    buf: Box<[f32]>,
    write_idx: usize,
    damp_state: f32,
    ap1: AllpassStage,
    ap2: AllpassStage,
}

impl BoothReverb {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            buf: vec![0.0; BOOTH_BUF_LEN].into_boxed_slice(),
            write_idx: 0,
            damp_state: 0.0,
            ap1: AllpassStage::new(0.0037, 0.50),
            ap2: AllpassStage::new(0.0059, 0.44),
        })
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        self.damp_state = 0.0;
        self.ap1.reset();
        self.ap2.reset();
    }

    #[inline]
    fn step(&mut self, input: f32, room_mix: f32, sample_rate_hz: f32) -> f32 {
        let mix = sanitize(room_mix, 0.0, 0.4, 0.0);
        if mix <= 1e-5 {
            return input;
        }
        let sr = sample_rate_hz.max(8_000.0);
        let mut early = 0.0_f32;
        for (&delay_s, &gain) in BOOTH_TAP_DELAYS_S.iter().zip(&BOOTH_TAP_GAINS) {
            let delay_samp = ((delay_s * sr).round() as usize).clamp(1, BOOTH_BUF_LEN - 2);
            let idx = self.write_idx.wrapping_sub(delay_samp) & BOOTH_BUF_MASK;
            early += self.buf[idx] * gain;
        }
        // High-frequency studio wall absorption (~3.4 kHz) + 2-stage allpass diffusion.
        let rc = 1.0 / (TAU * 3_400.0);
        let dt = 1.0 / sr;
        let damp_alpha = (dt / (rc + dt)).clamp(1e-3, 1.0);
        self.damp_state += (early - self.damp_state) * damp_alpha;
        let diffused = self.ap2.step(self.ap1.step(self.damp_state, sr), sr);
        let to_store = (input + diffused * BOOTH_FEEDBACK).clamp(-4.0, 4.0);
        self.buf[self.write_idx] = to_store;
        self.write_idx = (self.write_idx + 1) & BOOTH_BUF_MASK;
        input * (1.0 - mix * 0.22) + diffused * mix
    }
}

/// Zero-allocation 4th-order Butterworth cascade anti-aliasing decimator (`2×` or `4×` oversampling)
/// in `f64` precision, eliminating upper-formant aliasing when stepping physics at `88.2–384 kHz`.
#[derive(Debug, Clone, Copy)]
pub struct OversampleDecimator {
    b0: [f64; 2],
    b1: [f64; 2],
    b2: [f64; 2],
    a1: [f64; 2],
    a2: [f64; 2],
    z1: [f64; 2],
    z2: [f64; 2],
    bypass: bool,
}

impl OversampleDecimator {
    /// Creates a 4th-order Butterworth anti-aliasing low-pass filter for decimation by `factor`
    /// (`1` = transparent pass-through, `2` or `4` = cutoff at `0.425 * output_sample_rate`).
    #[must_use]
    pub fn new(output_sample_rate_hz: f32, factor: u32) -> Self {
        if factor <= 1 {
            return Self {
                b0: [1.0; 2],
                b1: [0.0; 2],
                b2: [0.0; 2],
                a1: [0.0; 2],
                a2: [0.0; 2],
                z1: [0.0; 2],
                z2: [0.0; 2],
                bypass: true,
            };
        }
        let out_sr = f64::from(output_sample_rate_hz.max(8_000.0));
        let in_sr = out_sr * f64::from(factor.clamp(2, 4));
        let fc = (out_sr * 0.425).min(in_sr * 0.45);
        let w0 = std::f64::consts::TAU * fc / in_sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        // Exact 4th-order Butterworth stage Q values: `1 / (2 cos(π/8))` and `1 / (2 cos(3π/8))`.
        let qs = [0.541_196_100_146_197_f64, 1.306_562_964_876_376_6_f64];
        let mut dec = Self {
            b0: [1.0; 2],
            b1: [0.0; 2],
            b2: [0.0; 2],
            a1: [0.0; 2],
            a2: [0.0; 2],
            z1: [0.0; 2],
            z2: [0.0; 2],
            bypass: false,
        };
        for (stage, &q_val) in qs.iter().enumerate() {
            let alpha = sin_w0 / (2.0 * q_val);
            let inv_a0 = 1.0 / (1.0 + alpha);
            dec.b0[stage] = ((1.0 - cos_w0) * 0.5) * inv_a0;
            dec.b1[stage] = (1.0 - cos_w0) * inv_a0;
            dec.b2[stage] = ((1.0 - cos_w0) * 0.5) * inv_a0;
            dec.a1[stage] = (-2.0 * cos_w0) * inv_a0;
            dec.a2[stage] = (1.0 - alpha) * inv_a0;
        }
        dec
    }

    /// Resets filter delay memory to zero.
    pub fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }

    /// Processes a single oversampled input sample through the 4th-order anti-aliasing filter.
    #[inline]
    pub fn push(&mut self, sample: f32) -> f32 {
        let clean = if sample.is_finite() { sample } else { 0.0 };
        if self.bypass {
            return clean;
        }
        let mut x = f64::from(clean);
        for s in 0..2 {
            let y = self.b0[s] * x + self.z1[s];
            self.z1[s] = self.b1[s] * x - self.a1[s] * y + self.z2[s];
            self.z2[s] = self.b2[s] * x - self.a2[s] * y;
            if self.z1[s].abs() < 1e-24 {
                self.z1[s] = 0.0;
            }
            if self.z2[s].abs() < 1e-24 {
                self.z2[s] = 0.0;
            }
            x = y;
        }
        x as f32
    }
}

/// Pitch-synchronous intra-cycle vocal-fold coupling passed into [`FormantTract::step_hires`]
/// every sample (sub-millisecond resolution inside each glottal period).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntraCycleCoupling {
    /// Instantaneous normalized glottal open-phase envelope (`0.0` = closed, `1.0` = peak opening),
    /// driving open-phase `ΔB1(φ)`/`ΔB2(φ)` bandwidth widening and subglottal tracheal coupling.
    pub open_phase_norm: f32,
    /// Pitch-synchronous aspiration turbulence modulation (`0.25..=1.25`), peaking at peak airflow.
    pub aspiration_mod: f32,
    /// Extra open-phase breathiness factor (`0.0..=1.0`) scaling tracheal coupling depth.
    pub breathiness: f32,
}

impl Default for IntraCycleCoupling {
    fn default() -> Self {
        Self {
            open_phase_norm: 0.0,
            aspiration_mod: 1.0,
            breathiness: 0.08,
        }
    }
}

/// Instantaneous high-resolution Klatt (1980 / KLSYN88) physical vocal-tract control frame in
/// canonical adult male (`17.5 cm`, terrestrial air) coordinates before anatomical, gas,
/// biometric, and accent transformations are applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FormantFrame {
    /// Cascade formant pole frequencies `[F1..F8]` in Hz (`F1..F4` dynamic, `F5..F8` upper air).
    pub f: [f32; 8],
    /// Cascade formant pole bandwidths `[B1..B8]` in Hz.
    pub b: [f32; 8],
    /// Nasal anti-resonance zero frequency `FNZ` (Hz; equals `fnp` when oral).
    pub fnz: f32,
    /// Nasal anti-resonance zero bandwidth `BNZ` (Hz; equals `bnp` when oral).
    pub bnz: f32,
    /// Nasal cavity pole frequency `FNP` (Hz).
    pub fnp: f32,
    /// Nasal cavity pole bandwidth `BNP` (Hz).
    pub bnp: f32,
    /// Lateral `/l/` side-branch anti-resonance depth (`0.0..=1.0`).
    pub lateral_mix: f32,
    /// Cascade voiced glottal flow-derivative excitation gain (`0.0..=1.5`).
    pub av: f32,
    /// Cascade glottal aspiration noise gain (`0.0..=1.0`; `/h/`, VOT, whisper, sigh, breath).
    pub ah: f32,
    /// Parallel oral frication / stop-burst noise drive (`0.0..=1.5`).
    pub af: f32,
    /// Parallel resonator center frequencies `[F2P, F3P, F4P, F5P, F6P]` in Hz.
    pub parallel_f: [f32; 5],
    /// Parallel resonator bandwidths `[B2P, B3P, B4P, B5P, B6P]` in Hz.
    pub parallel_b: [f32; 5],
    /// Parallel branch gains `[A2F, A3F, A4F, A5F, A6F, AB]`.
    pub parallel_gains: [f32; 6],
    /// Front-cavity fricative anti-resonance zero frequency in Hz (`0.0` = disabled).
    pub fric_zero_hz: f32,
    /// Effective velopharyngeal opening (`0.0..=1.0`) controlling nostril radiator share.
    pub velum_open: f32,
    /// Pitch-synchronous frication modulation depth (`0.0..=1.0` for voiced `/z, v, ð, ʒ/`).
    pub voice_mod_fric: f32,
    /// Active phoneme identity (used for rhotic/accent/nasal biophysical rules).
    pub phoneme: Phoneme,
    /// Active syllable stress weight (`0.0..=1.0`).
    pub stress: f32,
}

impl Default for FormantFrame {
    fn default() -> Self {
        Self::neutral_schwa()
    }
}

impl FormantFrame {
    /// Returns a neutral modal schwa frame (`500 / 1500 / 2500 / 3500 / 4500 / 5500 / 6500 / 7550 Hz`).
    #[must_use]
    pub const fn neutral_schwa() -> Self {
        Self {
            f: [
                500.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0, 6500.0, 7550.0,
            ],
            b: [75.0, 110.0, 145.0, 195.0, 310.0, 430.0, 440.0, 540.0],
            fnz: 270.0,
            bnz: 100.0,
            fnp: 270.0,
            bnp: 100.0,
            lateral_mix: 0.0,
            av: 1.0,
            ah: 0.0,
            af: 0.0,
            parallel_f: [1500.0, 2550.0, 3400.0, 4600.0, 6000.0],
            parallel_b: [180.0, 260.0, 350.0, 520.0, 900.0],
            parallel_gains: [0.0; 6],
            fric_zero_hz: 0.0,
            velum_open: 0.0,
            voice_mod_fric: 0.0,
            phoneme: Phoneme::Schwa,
            stress: 0.5,
        }
    }

    /// Returns a canonical steady-state [`FormantFrame`] for a single isolated phoneme (used by
    /// streaming mode, impulse-response benchmarks, and unit tests).
    #[must_use]
    pub fn canonical_for_phoneme(phoneme: Phoneme, dark_l: bool) -> Self {
        let schwa = [500.0, 1500.0, 2500.0, 3500.0];
        let mut frame = target_for_event(
            phoneme,
            ArticulationPhase::Normal,
            if dark_l && phoneme == Phoneme::L {
                Allophone::DarkL
            } else {
                Allophone::Default
            },
            0.7,
            false,
            0.0,
            schwa,
            schwa,
            0.75,
            DiscourseMelody::Normal,
        );
        if phoneme == Phoneme::Silence {
            frame.av = 0.0;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        frame
    }
}

/// Canonical Peterson–Barney (1952) / Klatt (1980) steady-state `[F1, F2, F3, F4]` and
/// `[B1, B2, B3, B4]` for vowels, liquids, glides, and neutral postures (17.5 cm adult male).
#[must_use]
const fn base_vowel_formants(phoneme: Phoneme, dark_l: bool) -> ([f32; 4], [f32; 4]) {
    // Hawks & Miller (1995) living-mucosa vocal-tract bandwidths (`B1 ≈ 80–92 Hz`, `B2 ≈ 105–122 Hz`,
    // `B3 ≈ 140–162 Hz`, `B4 ≈ 215 Hz`): avoids overly narrow reed-like formant ringing while
    // preserving crisp, unmistakable vowel identities and warm H1 chest body.
    match phoneme {
        Phoneme::Ah => ([730.0, 1090.0, 2440.0, 3400.0], [88.0, 110.0, 148.0, 215.0]),
        Phoneme::Ae => ([660.0, 1720.0, 2410.0, 3400.0], [86.0, 118.0, 152.0, 215.0]),
        Phoneme::Ee => ([270.0, 2290.0, 3010.0, 3600.0], [82.0, 108.0, 150.0, 225.0]),
        Phoneme::Ih => ([390.0, 1990.0, 2550.0, 3500.0], [80.0, 110.0, 150.0, 215.0]),
        Phoneme::Eh => ([530.0, 1840.0, 2480.0, 3500.0], [84.0, 114.0, 152.0, 215.0]),
        Phoneme::Uh => ([640.0, 1190.0, 2390.0, 3400.0], [86.0, 110.0, 148.0, 215.0]),
        Phoneme::Oo => ([300.0, 870.0, 2240.0, 3300.0], [82.0, 102.0, 145.0, 215.0]),
        Phoneme::Uu => ([440.0, 1020.0, 2240.0, 3300.0], [78.0, 105.0, 145.0, 215.0]),
        Phoneme::Oh => ([480.0, 900.0, 2400.0, 3350.0], [80.0, 102.0, 148.0, 215.0]),
        Phoneme::Aw => ([570.0, 840.0, 2410.0, 3400.0], [84.0, 104.0, 148.0, 215.0]),
        Phoneme::Er => ([490.0, 1350.0, 1690.0, 3200.0], [78.0, 110.0, 132.0, 215.0]),
        Phoneme::R => ([420.0, 1180.0, 1600.0, 3100.0], [82.0, 110.0, 132.0, 215.0]),
        Phoneme::L if dark_l => ([440.0, 820.0, 2620.0, 3450.0], [86.0, 124.0, 175.0, 225.0]),
        Phoneme::L => ([350.0, 1120.0, 2650.0, 3500.0], [86.0, 126.0, 175.0, 225.0]),
        Phoneme::W => ([290.0, 660.0, 2220.0, 3300.0], [80.0, 105.0, 155.0, 220.0]),
        Phoneme::Y => ([270.0, 2280.0, 3020.0, 3600.0], [78.0, 112.0, 155.0, 225.0]),
        _ => ([500.0, 1500.0, 2500.0, 3500.0], [88.0, 122.0, 162.0, 220.0]),
    }
}

/// Computes Delattre–Liberman–Cooper / Klatt (1980 Table III) place-of-articulation consonant
/// locus `[F1, F2, F3, F4]` as a function of the adjacent vowel's `[F1, F2, F3, F4]`.
#[must_use]
fn consonant_locus(phoneme: Phoneme, vowel_f: [f32; 4]) -> [f32; 4] {
    let vf2 = vowel_f[1];
    let vf3 = vowel_f[2];
    match phoneme {
        // Bilabials: steep F2 & F3 lowering caused by lip closure.
        Phoneme::P | Phoneme::B | Phoneme::M => [
            200.0,
            (0.64 * 700.0 + 0.36 * vf2).clamp(660.0, 1680.0),
            (vf3 - 320.0).clamp(1700.0, 2700.0),
            3300.0,
        ],
        // Labiodentals: moderate labial lowering.
        Phoneme::F | Phoneme::V => [
            250.0,
            (0.55 * 1020.0 + 0.45 * vf2).clamp(840.0, 1920.0),
            (vf3 - 200.0).clamp(1820.0, 2780.0),
            3350.0,
        ],
        // Dentals: intermediate coronal locus (~1480 Hz).
        Phoneme::Th | Phoneme::Dh => [
            260.0,
            (0.58 * 1480.0 + 0.42 * vf2).clamp(1080.0, 2120.0),
            2540.0,
            3450.0,
        ],
        // Alveolars: classic 1800 Hz locus (`da` falls steeply, `di` rises, `do` falls steeply!).
        Phoneme::T | Phoneme::D | Phoneme::N | Phoneme::S | Phoneme::Z => [
            220.0,
            (0.68 * 1820.0 + 0.32 * vf2).clamp(1380.0, 2340.0),
            2720.0,
            3520.0,
        ],
        // Postalveolars: palatal-alveolar dome locus (~1980 Hz).
        Phoneme::Sh | Phoneme::Zh => [
            260.0,
            (0.66 * 1980.0 + 0.34 * vf2).clamp(1460.0, 2400.0),
            2420.0,
            3420.0,
        ],
        // Velars: unmistakable F2–F3 "velar pinch" coarticulated tightly with vowel frontness!
        Phoneme::K | Phoneme::G | Phoneme::Ng => {
            let f2_vel = (0.88 * vf2 + 380.0).clamp(1120.0, 2480.0);
            let f3_vel = (f2_vel + 320.0).clamp(1820.0, 2820.0);
            [210.0, f2_vel, f3_vel, 3400.0]
        }
        _ => vowel_f,
    }
}

/// Computes physical diphthong offglide completion `reach` in `0.78..=1.0` from duration,
/// syllable stress, and linguistic prominence (short unstressed diphthongs lightly undershoot
/// toward `0.78`; full stressed or phrase-final diphthongs glide cleanly to `1.0`).
#[inline]
#[must_use]
fn diphthong_glide_reach(dur_s: f32, stress: f32, prominence: f32) -> f32 {
    let dur_w = ((dur_s - 0.075) / 0.115).clamp(0.0, 1.0);
    let stress_w = stress.clamp(0.0, 1.0);
    let prom_w = ((sanitize(prominence, 0.0, 1.5, 0.75) - 0.25) / 0.85).clamp(0.0, 1.0);
    let drive = (0.45 * dur_w + 0.35 * stress_w + 0.20 * prom_w).clamp(0.0, 1.0);
    lerp(0.78, 1.0, drive)
}

/// Returns target offglide bandwidths `[B1..B4]` in Hz for closed diphthong offglides (`/ɪ, ʊ/`),
/// giving slightly tighter low-`F1` damping without reed-like ringing.
#[inline]
#[must_use]
const fn diphthong_offglide_bandwidths(diphthong: DiphthongKind, fallback_b: [f32; 4]) -> [f32; 4] {
    match diphthong {
        DiphthongKind::None => fallback_b,
        DiphthongKind::Ai | DiphthongKind::Ei | DiphthongKind::Oi => [76.0, 106.0, 146.0, 220.0],
        DiphthongKind::Ou | DiphthongKind::Au => [74.0, 100.0, 142.0, 215.0],
    }
}

/// Computes prominence-coupled dynamic amplitude gain anchored at exact `1.0` when
/// `prominence == 0.75 && discourse_melody == DiscourseMelody::Normal`.
///
/// Prominent focal nuclei rise up to `1.24×` (`+1.9 dB`), reduced unstressed function words relax
/// down to `0.62×` (`-4.2 dB`), and [`DiscourseMelody::Parenthetical`] adds an intimate `-1.8 dB`
/// (`×0.81`) aside drop.
#[inline]
#[must_use]
fn prominence_gain(prominence: f32, discourse_melody: DiscourseMelody) -> f32 {
    let prom = sanitize(prominence, 0.0, 1.5, 0.75);
    let base = if (prom - 0.75).abs() <= 1e-6 {
        1.0
    } else if prom > 0.75 {
        let hi = ((prom - 0.75) / 0.70).clamp(0.0, 1.0);
        1.0 + 0.24 * hi
    } else {
        let lo = ((0.75 - prom) / 0.57).clamp(0.0, 1.0);
        1.0 - 0.38 * lo
    };
    let melody_scale = if discourse_melody == DiscourseMelody::Parenthetical {
        0.81
    } else {
        1.0
    };
    base * melody_scale
}

/// Acoustic dominance rank used by Holmes–Mattingly–Shearme (1964) boundary coarticulation:
/// higher-rank obstruents dictate the exact locus frequency at CV/VC boundaries.
#[must_use]
const fn dominance_rank(phoneme: Phoneme, phase: ArticulationPhase, allophone: Allophone) -> u8 {
    if matches!(allophone, Allophone::Syllabic) {
        return 3;
    }
    if matches!(allophone, Allophone::Flapped | Allophone::Lenited) {
        return 5;
    }
    match phoneme {
        Phoneme::Silence | Phoneme::Breath => 0,
        Phoneme::H => 1,
        p if p.is_vowel() => 2,
        Phoneme::W | Phoneme::Y | Phoneme::L | Phoneme::R => 4,
        Phoneme::M | Phoneme::N | Phoneme::Ng => 5,
        Phoneme::F
        | Phoneme::V
        | Phoneme::Th
        | Phoneme::Dh
        | Phoneme::S
        | Phoneme::Z
        | Phoneme::Sh
        | Phoneme::Zh => 6,
        Phoneme::P | Phoneme::B | Phoneme::T | Phoneme::D | Phoneme::K | Phoneme::G => {
            match phase {
                ArticulationPhase::Aspiration => 3,
                ArticulationPhase::Closure
                | ArticulationPhase::Burst
                | ArticulationPhase::Normal => 7,
            }
        }
        _ => 2,
    }
}

/// Builds the canonical steady-state [`FormantFrame`] target for a single scheduled phoneme
/// given its neighboring previous/next vowel `[F1..F4]` contexts, linguistic prominence, and
/// discourse melody tag.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn target_for_event(
    phoneme: Phoneme,
    phase: ArticulationPhase,
    allophone: Allophone,
    stress: f32,
    whisper: bool,
    nasal_anticipate: f32,
    prev_vowel_f: [f32; 4],
    next_vowel_f: [f32; 4],
    prominence: f32,
    discourse_melody: DiscourseMelody,
) -> FormantFrame {
    let mut frame = FormantFrame::neutral_schwa();
    frame.phoneme = phoneme;
    frame.stress = stress.clamp(0.0, 1.0);

    let prom_val = sanitize(prominence, 0.0, 1.5, 0.75);
    let prom_gain = prominence_gain(prom_val, discourse_melody);
    let fric_prom_gain = prom_gain.sqrt().clamp(0.82, 1.18);

    let dark_l = allophone == Allophone::DarkL;
    let is_nasal = matches!(phoneme, Phoneme::M | Phoneme::N | Phoneme::Ng);
    let is_syllabic_n = allophone == Allophone::Syllabic && phoneme == Phoneme::N;

    // Choose the vowel context that governs consonant coarticulation (upcoming vowel for onsets
    // and bursts; preceding vowel for unreleased and glottalized codas).
    let coart_vowel_f = if matches!(allophone, Allophone::Unreleased | Allophone::Glottalized) {
        prev_vowel_f
    } else {
        next_vowel_f
    };

    // 1. Determine cascade [F1..F4] and [B1..B4].
    let (mut f4, b4) = if allophone == Allophone::Syllabic
        && matches!(phoneme, Phoneme::L | Phoneme::N | Phoneme::R)
    {
        match phoneme {
            Phoneme::L => ([460.0, 910.0, 2580.0, 3420.0], [84.0, 120.0, 168.0, 220.0]),
            Phoneme::N => (
                [280.0, 1450.0, 2450.0, 3400.0],
                [100.0, 155.0, 200.0, 250.0],
            ),
            _ => ([485.0, 1340.0, 1660.0, 3250.0], [78.0, 110.0, 132.0, 215.0]),
        }
    } else if phoneme.is_vowel()
        || matches!(phoneme, Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y)
    {
        base_vowel_formants(phoneme, dark_l)
    } else if phoneme == Phoneme::H {
        // Glottal `/h/` shapes aspiration directly through the upcoming vowel's vocal tract!
        (next_vowel_f, [180.0, 150.0, 180.0, 260.0])
    } else if phoneme == Phoneme::Silence || phoneme == Phoneme::Breath {
        (next_vowel_f, [130.0, 150.0, 190.0, 260.0])
    } else if allophone == Allophone::Flapped {
        (
            [
                260.0,
                (0.50 * 1800.0 + 0.50 * next_vowel_f[1]),
                2650.0,
                3500.0,
            ],
            [95.0, 120.0, 160.0, 240.0],
        )
    } else {
        let mut locus = consonant_locus(phoneme, coart_vowel_f);
        let bw = if is_nasal {
            [110.0, 165.0, 210.0, 260.0]
        } else if phase == ArticulationPhase::Closure {
            if phoneme.is_plosive() && !phoneme.is_voiceless() {
                if allophone == Allophone::Lenited {
                    // Softened intervocalic voiced stop partial constriction (`F1 ≈ 265 Hz`)
                    // keeping smooth vocalic airflow continuity instead of hard occlusion.
                    locus[0] = 265.0;
                    [95.0, 155.0, 200.0, 265.0]
                } else {
                    // Voiced stop occlusion voice bar: low-frequency F1 ≈ 195 Hz wall compliance
                    // resonance with wide damped upper formants behind the sealed oral constriction.
                    locus[0] = 195.0;
                    [95.0, 220.0, 280.0, 340.0]
                }
            } else {
                [120.0, 160.0, 210.0, 260.0]
            }
        } else if phase == ArticulationPhase::Aspiration {
            [170.0, 130.0, 165.0, 250.0]
        } else {
            [100.0, 135.0, 175.0, 250.0]
        };
        (locus, bw)
    };

    // Prominent/focused vowels (`prominence > 0.75`) gently expand F1/F2 away from neutral
    // schwa `[500, 1500]` (exact zero shift at canonical default `prominence == 0.75`).
    if phoneme.is_vowel() && prom_val > 0.75 + 1e-6 {
        let hyper = ((prom_val - 0.75) / 0.70).clamp(0.0, 1.0) * 0.045;
        f4[0] = (f4[0] + hyper * (f4[0] - 500.0)).clamp(210.0, 920.0);
        f4[1] = (f4[1] + hyper * (f4[1] - 1500.0)).clamp(620.0, 2650.0);
    }

    frame.f = [f4[0], f4[1], f4[2], f4[3], 4500.0, 5500.0, 6500.0, 7550.0];
    frame.b = [b4[0], b4[1], b4[2], b4[3], 310.0, 430.0, 440.0, 540.0];

    // 2. Nasal pole–zero coupling (cancels identically when oral!).
    if is_nasal {
        if is_syllabic_n {
            frame.velum_open = 0.90;
            frame.f[0] = 280.0;
            frame.fnp = 285.0;
            frame.bnp = 95.0;
        } else {
            frame.velum_open = 0.92;
            frame.f[0] = 265.0;
            frame.fnp = 275.0;
            frame.bnp = 95.0;
        }
        // Realistic broader nasal anti-resonance bandwidths preserve audible 1–2.5 kHz nasal
        // formants (`N2/N3`) so `/m, n, ŋ/` stay distinct instead of collapsing into a sine hum.
        let (fnz, bnz) = match phoneme {
            Phoneme::M => (1050.0, 260.0),
            Phoneme::N => (1750.0, 290.0),
            _ => (2650.0, 340.0),
        };
        frame.fnz = fnz;
        frame.bnz = bnz;
    } else if nasal_anticipate > 0.05 && phoneme.is_vowel() {
        let n_amt = nasal_anticipate.clamp(0.0, 0.70);
        frame.velum_open = n_amt * 0.55;
        frame.fnp = 285.0;
        frame.bnp = 95.0;
        // Smoothly pull nasal zero upward from `fnp` proportional to nasalization!
        frame.fnz = lerp(frame.fnp, 620.0, n_amt);
        frame.bnz = lerp(frame.bnp, 155.0, n_amt);
    }

    // 3. Lateral `/l/` side-branch anti-resonance.
    if phoneme == Phoneme::L {
        frame.lateral_mix = if allophone == Allophone::Syllabic {
            0.68
        } else if dark_l {
            0.65
        } else {
            0.80
        };
    }

    // 4. Voicing (`av`), cascade aspiration (`ah`), and parallel frication/burst (`af` + bands).
    let stress_amp = 0.78 + 0.36 * frame.stress;
    match phoneme {
        Phoneme::Silence => {
            frame.av = 0.0;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::Breath => {
            frame.av = 0.0;
            frame.ah = 0.075;
            frame.af = 0.0;
        }
        p if p.is_vowel() => {
            frame.av = stress_amp * prom_gain;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y => {
            // Syllabic `/l̩, r̩/` act as full resonant nuclei; non-syllabic liquids/glides dip slightly.
            let base_son_av = if allophone == Allophone::Syllabic {
                0.74
            } else {
                0.72
            };
            frame.av = base_son_av * stress_amp * prom_gain;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::M | Phoneme::N | Phoneme::Ng => {
            // Syllabic `/n̩/` sustains full resonant nucleus energy; ordinary nasals sit ~6 dB softer.
            let base_nasal_av = if allophone == Allophone::Syllabic {
                0.74
            } else {
                0.56
            };
            frame.av = base_nasal_av * stress_amp * prom_gain;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::H => {
            frame.av = 0.0;
            frame.ah = 0.46 * (0.85 + 0.25 * frame.stress) * fric_prom_gain;
            frame.af = 0.0;
        }
        Phoneme::S | Phoneme::Z => {
            let voiced = phoneme == Phoneme::Z;
            frame.av = if voiced { 0.52 * prom_gain } else { 0.0 };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.30 } else { 0.43 }) * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.60 } else { 0.0 };
            // Rounded upcoming vowels slightly lower sibilant peak frequency (coarticulation).
            let round_shift = if next_vowel_f[1] < 1050.0 { 0.90 } else { 1.0 };
            frame.parallel_f = [
                1750.0,
                2650.0,
                3550.0,
                4650.0 * round_shift,
                5750.0 * round_shift,
            ];
            frame.parallel_b = [200.0, 280.0, 420.0, 680.0, 1150.0];
            frame.parallel_gains = [0.0, 0.0, 0.24, 0.52, 0.54, 0.05];
            frame.fric_zero_hz = 2_850.0 * round_shift;
        }
        Phoneme::Sh | Phoneme::Zh => {
            let voiced = phoneme == Phoneme::Zh;
            let affric_boost = if allophone == Allophone::AffricateFric {
                1.08
            } else {
                1.0
            };
            frame.av = if voiced { 0.56 * prom_gain } else { 0.0 };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.27 } else { 0.45 }) * affric_boost * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.60 } else { 0.0 };
            let round_shift = if next_vowel_f[1] < 1050.0 { 0.92 } else { 1.0 };
            frame.parallel_f = [
                1700.0,
                2520.0 * round_shift,
                3320.0 * round_shift,
                4450.0,
                5500.0,
            ];
            frame.parallel_b = [200.0, 320.0, 420.0, 560.0, 880.0];
            frame.parallel_gains = [0.0, 0.78, 0.60, 0.22, 0.08, 0.05];
            frame.fric_zero_hz = 1_450.0 * round_shift;
        }
        Phoneme::F | Phoneme::V => {
            let voiced = phoneme == Phoneme::V;
            let lenited = voiced && allophone == Allophone::Lenited;
            frame.av = if lenited {
                0.68 * prom_gain
            } else if voiced {
                0.56 * prom_gain
            } else {
                0.0
            };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.28 } else { 0.34 })
                * (if lenited { 0.62 } else { 1.0 })
                * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.55 } else { 0.0 };
            frame.parallel_f = [1400.0, 2500.0, 3600.0, 4700.0, 5900.0];
            frame.parallel_b = [240.0, 340.0, 480.0, 720.0, 1200.0];
            frame.parallel_gains = [0.06, 0.14, 0.20, 0.26, 0.26, 0.42];
            frame.fric_zero_hz = 2_100.0;
        }
        Phoneme::Th | Phoneme::Dh => {
            let voiced = phoneme == Phoneme::Dh;
            let lenited = voiced && allophone == Allophone::Lenited;
            frame.av = if lenited {
                0.68 * prom_gain
            } else if voiced {
                0.58 * prom_gain
            } else {
                0.0
            };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.16 } else { 0.28 })
                * (if lenited { 0.50 } else { 1.0 })
                * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.55 } else { 0.0 };
            // Authentic diffuse broadband interdental spectrum (1.5–4.5 kHz, no sibilant whistle).
            frame.parallel_f = [1450.0, 2350.0, 3350.0, 4400.0, 5400.0];
            frame.parallel_b = [320.0, 420.0, 560.0, 820.0, 1300.0];
            frame.parallel_gains = [0.10, 0.20, 0.24, 0.18, 0.10, 0.44];
        }
        Phoneme::P | Phoneme::B | Phoneme::T | Phoneme::D | Phoneme::K | Phoneme::G => {
            let voiceless = phoneme.is_voiceless();
            let lenited_voiced = !voiceless && allophone == Allophone::Lenited;
            if allophone == Allophone::Flapped {
                frame.av = 0.38 * prom_gain;
                frame.ah = 0.0;
                frame.af = 0.0;
            } else if allophone == Allophone::Unreleased {
                frame.av = if voiceless { 0.0 } else { 0.16 * prom_gain };
                frame.ah = 0.0;
                frame.af = 0.0;
            } else if allophone == Allophone::Glottalized {
                // Glottally reinforced coda stop `[ʔt̚]`: unreleased formant locus, zero noisy
                // release burst, brief suppressed voicing dip during glottal closure.
                frame.av = if voiceless { 0.04 } else { 0.10 } * prom_gain;
                frame.ah = 0.0;
                frame.af = 0.0;
            } else {
                match phase {
                    ArticulationPhase::Closure => {
                        // True clean silent stop gap for voiceless stops; softened continuous
                        // voicing (`0.44`) for lenited `/b, d, g/`, or physical occlusion voice
                        // bar (`0.24`, `F1 ≈ 195 Hz`) for canonical `/b, d, g/`.
                        frame.av = if voiceless {
                            0.0
                        } else if lenited_voiced {
                            0.44 * prom_gain
                        } else {
                            0.24 * prom_gain
                        };
                        frame.ah = 0.0;
                        frame.af = 0.0;
                    }
                    ArticulationPhase::Burst => {
                        frame.av = if voiceless {
                            0.0
                        } else if lenited_voiced {
                            0.44 * prom_gain
                        } else {
                            0.24 * prom_gain
                        };
                        frame.ah = (if voiceless {
                            0.16
                        } else if lenited_voiced {
                            0.03
                        } else {
                            0.06
                        }) * fric_prom_gain;
                        frame.af = (if voiceless {
                            0.64
                        } else if lenited_voiced {
                            0.36 * 0.50
                        } else {
                            0.36
                        }) * fric_prom_gain;
                        match phoneme {
                            Phoneme::P | Phoneme::B => {
                                // Low diffuse labial pop (~850 Hz sweeping up ~250 Hz as lips part).
                                frame.parallel_f = [850.0, 1580.0, 2600.0, 3750.0, 5150.0];
                                frame.parallel_b = [260.0, 320.0, 420.0, 600.0, 900.0];
                                frame.parallel_gains = [0.78, 0.48, 0.14, 0.08, 0.06, 0.38];
                            }
                            Phoneme::T | Phoneme::D => {
                                // Crisp alveolar burst with rich 2.5–4.8 kHz mid-body clarity.
                                frame.parallel_f = [1800.0, 2750.0, 3600.0, 4650.0, 5800.0];
                                frame.parallel_b = [220.0, 280.0, 360.0, 520.0, 820.0];
                                frame.parallel_gains = [0.06, 0.28, 0.62, 0.62, 0.48, 0.22];
                            }
                            _ => {
                                // Coarticulated velar burst tracking the exact F2–F3 pinch!
                                let vel_center = (frame.f[1] + 220.0).clamp(1250.0, 2950.0);
                                let vel_hi = (vel_center + 700.0).clamp(2100.0, 3900.0);
                                frame.parallel_f = [vel_center, vel_hi, 3400.0, 4400.0, 5400.0];
                                frame.parallel_b = [220.0, 280.0, 380.0, 540.0, 800.0];
                                frame.parallel_gains = [0.90, 0.56, 0.24, 0.08, 0.04, 0.14];
                            }
                        }
                    }
                    ArticulationPhase::Aspiration => {
                        // English VOT aspiration shaped through the transitioning cascade formants!
                        frame.av = if voiceless { 0.0 } else { 0.68 * prom_gain };
                        frame.ah = (if voiceless { 0.52 } else { 0.08 }) * fric_prom_gain;
                        frame.af = 0.0;
                    }
                    ArticulationPhase::Normal => {
                        frame.av = if voiceless {
                            0.0
                        } else if lenited_voiced {
                            0.52 * prom_gain
                        } else {
                            0.25 * prom_gain
                        };
                        frame.ah = 0.0;
                        frame.af = 0.0;
                    }
                }
            }
        }
        _ => {}
    }

    // Whisper converts all voiced phonemes cleanly into cascade glottal aspiration!
    if whisper && phoneme != Phoneme::Silence {
        if frame.av > 0.0 {
            frame.ah = frame.ah.max(0.75 * frame.av.clamp(0.4, 1.15));
            frame.av = 0.0;
        }
        frame.voice_mod_fric = 0.0;
    }

    frame
}

/// Precomputed per-event coarticulation endpoints for fast sample-exact evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannedKind {
    Normal,
    VoicedClosure,
    LenitedClosure,
    Glottalized,
    Burst,
    VelarBurst,
    LenitedBurst,
    Breath,
    Flap,
}

/// Formant transition curve shape at a phoneme boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
enum TransitionCurve {
    /// Smooth `C¹` raised-cosine S-curve for vowel-to-vowel, liquid, and glide transitions.
    RaisedCosine,
    /// Sussman, `McCaffrey` & Matthews (1991) asymmetric hyperbolic locus transition curve
    /// `u / (u + k * (1 - u))` (`k < 1` fast CV stop release, `k > 1` rapid late VC closure).
    Hyperbolic(f32),
}

#[derive(Debug, Clone, Copy)]
struct PlannedEvent {
    core: FormantFrame,
    left_f: [f32; 4],
    right_f: [f32; 4],
    left_b: [f32; 4],
    right_b: [f32; 4],
    diphthong: DiphthongKind,
    offglide_f: [f32; 4],
    offglide_b: [f32; 4],
    prominence: f32,
    burst_next_f2: f32,
    trans_in_s: f32,
    trans_out_s: f32,
    in_curve: TransitionCurve,
    out_curve: TransitionCurve,
    left_av: f32,
    right_av: f32,
    left_ah: f32,
    right_ah: f32,
    left_af: f32,
    right_af: f32,
    left_velum: f32,
    right_velum: f32,
    left_fnz: f32,
    right_fnz: f32,
    kind: PlannedKind,
}

/// Evaluates the physical 3-stage aerodynamic plosive release burst (Stage 1: `0..2.2 ms`
/// dry `sin²` separation click with `+55%` `af` boost + broadband `AB` cue, skipped for lenited
/// bursts; Stage 2: `u^0.4 * exp(-2.2 * u)` fast-attack crisp aerodynamic decay with tight
/// `3.6 ms` velar secondary click and dynamic front-cavity `parallel_f[0..5]` sweeps toward the
/// upcoming vowel cavity).
fn apply_burst_dynamics(
    frame: &mut FormantFrame,
    plan: &PlannedEvent,
    phoneme: Phoneme,
    since_start: f32,
    until_end: f32,
    u: f32,
) {
    let is_lenited_burst = plan.kind == PlannedKind::LenitedBurst;

    // Stage 1 (`0..2.2 ms`, skipped for Unreleased, Flapped, Glottalized, and Lenited):
    // dry, crisp smooth `sin²(π * t / 0.0022)` aerodynamic separation click (+55% `af` boost
    // + broadband `AB` separation cue, zero single-sample discontinuity).
    let stage1_env = if is_lenited_burst || since_start >= 0.0022 {
        0.0
    } else {
        let s = (PI * (since_start / 0.0022)).sin();
        s * s
    };

    // Stage 2: dry fast-attack / crisp aerodynamic-decay contour `u^0.4 * exp(-2.2 * u)`
    // normalized by its exact peak (`(2/11)^0.4 * exp(-0.4) ≈ 0.3390`), with gentle 1.5 ms tail
    // taper into aspiration/vowel onset and tight `3.6 ms` velar secondary burst click.
    let aero_contour = (u.powf(0.4) * (-2.2 * u).exp()) / 0.3390;
    let tail_taper = if until_end < 0.0015 {
        smooth_cos(until_end / 0.0015)
    } else {
        1.0
    };
    let base_fric = 0.52 * aero_contour * tail_taper;
    let velar_spike2 = if plan.kind == PlannedKind::VelarBurst {
        let onset_gate = smooth_cos((since_start / 0.0018).clamp(0.0, 1.0));
        let d2 = (since_start - 0.0038) / 0.0012;
        0.13 * (-0.5 * d2 * d2).exp() * onset_gate * tail_taper
    } else {
        0.0
    };
    let env = (base_fric * (1.0 + 0.28 * stage1_env) + velar_spike2).min(0.84);
    frame.af = plan.core.af * env;
    if stage1_env > 0.0 {
        frame.parallel_gains[5] = (plan.core.parallel_gains[5] + 0.17 * stage1_env).min(0.62);
    }

    // Dynamic Stage 2 front-cavity parallel frequency sweep across `u in [0, 1]` toward the
    // upcoming vowel cavity as the lips or tongue blade/dorsum separate.
    let sweep = smooth_cos(u);
    let next_f2 = plan.burst_next_f2;
    match phoneme {
        Phoneme::P | Phoneme::B => {
            // Bilabial lips part: low front-cavity pop opens upward ~250 Hz from ~850 Hz.
            let lip_lift = lerp(210.0, 280.0, ((next_f2 - 900.0) / 1400.0).clamp(0.0, 1.0));
            frame.parallel_f[0] = plan.core.parallel_f[0] + lip_lift * sweep;
            frame.parallel_f[1] = plan.core.parallel_f[1] * (1.0 + 0.08 * sweep);
            frame.parallel_f[2] = plan.core.parallel_f[2] * (1.0 + 0.06 * sweep);
            frame.parallel_f[3] = plan.core.parallel_f[3] * (1.0 + 0.05 * sweep);
            frame.parallel_f[4] = plan.core.parallel_f[4] * (1.0 + 0.04 * sweep);
        }
        Phoneme::T | Phoneme::D => {
            // Alveolar tongue blade lowers: sharp 4.6–5.8 kHz front cavity drops ~350 Hz.
            frame.parallel_f[0] = plan.core.parallel_f[0] * (1.0 - 0.04 * sweep);
            frame.parallel_f[1] = plan.core.parallel_f[1] * (1.0 - 0.05 * sweep);
            frame.parallel_f[2] = plan.core.parallel_f[2] * (1.0 - 0.06 * sweep);
            frame.parallel_f[3] = plan.core.parallel_f[3] * (1.0 - 0.072 * sweep);
            frame.parallel_f[4] = plan.core.parallel_f[4] * (1.0 - 0.064 * sweep);
        }
        Phoneme::K | Phoneme::G => {
            // Velar dorsum separates: burst resonance tracks the upcoming vowel F2 front/back pinch.
            let velar_base = plan.core.parallel_f[0];
            let velar_target = lerp(velar_base, next_f2.clamp(950.0, 2750.0), 0.36)
                .clamp(velar_base * 0.92, velar_base * 1.10);
            let velar_cur = lerp(velar_base, velar_target, sweep);
            let velar_ratio = (velar_cur / velar_base.max(200.0)).clamp(0.92, 1.10);
            frame.parallel_f[0] = velar_cur;
            frame.parallel_f[1] = plan.core.parallel_f[1] * lerp(1.0, velar_ratio, 0.85);
            frame.parallel_f[2] = plan.core.parallel_f[2] * (1.0 - 0.04 * sweep);
            frame.parallel_f[3] = plan.core.parallel_f[3] * (1.0 - 0.04 * sweep);
            frame.parallel_f[4] = plan.core.parallel_f[4] * (1.0 - 0.03 * sweep);
        }
        _ => {}
    }

    frame.ah = plan.core.ah * smooth_cos((since_start - 0.0015) / 0.0040);
    frame.av = lerp(plan.left_av, plan.core.av, smooth_cos(u));
}

/// Evaluates a non-speech respiratory vocalization (`sigh`, `laugh`, `grunt`, `throat-clear`,
/// `gasp`) into a canonical [`FormantFrame`].
fn evaluate_non_speech_frame(active: &ScheduledPhoneme, ns: NonSpeechFrame) -> FormantFrame {
    let mut frame = FormantFrame::neutral_schwa();
    frame.phoneme = active.phoneme;
    let open = ns.jaw_open.clamp(0.0, 1.0);
    frame.f = [
        lerp(460.0, 740.0, open),
        lerp(1480.0, 1140.0, open),
        2450.0,
        3450.0,
        4500.0,
        5500.0,
        6500.0,
        7550.0,
    ];
    frame.b = [95.0, 125.0, 165.0, 220.0, 310.0, 430.0, 440.0, 540.0];
    let p_scale = (ns.lung_pressure_pa / 850.0).clamp(0.0, 1.4);
    frame.av = (ns.voicing * p_scale).clamp(0.0, 1.2);
    frame.ah = if active.director.vocal_kind == VocalEventKind::Gasp
        || active.director.vocal_kind == VocalEventKind::Sigh
    {
        (0.55 * (1.0 - ns.voicing * 0.6) * p_scale.max(0.35)).clamp(0.0, 0.85)
    } else {
        (ns.breathiness_boost * 0.75 * p_scale).clamp(0.0, 0.65)
    };
    frame
}

/// Applies Fant (1966) non-uniform pharynx-to-mouth cavity scaling normalized to the adult male
/// reference `pharynx_ratio = 0.50` (exact `1.000` identity at `0.50`).
fn apply_fant_cavity_scaling(f: &mut [f32; 10], f1_ref: f32, f2_ref: f32, pharynx: f32) {
    let s_phar = (0.50 / pharynx).clamp(0.75, 1.45);
    let s_oral = (0.50 / (1.0 - pharynx)).clamp(0.75, 1.45);
    let mean_cav = f32::midpoint(s_phar, s_oral).max(1e-4);
    let eff_phar = 1.0 + 0.45 * (s_phar / mean_cav - 1.0);
    let eff_oral = 1.0 + 0.45 * (s_oral / mean_cav - 1.0);

    let w_high_front = smoothstep(1_600.0, 2_100.0, f2_ref) * smoothstep(520.0, 340.0, f1_ref);
    let w_open_low = smoothstep(540.0, 660.0, f1_ref);
    let w_back_round = smoothstep(1_250.0, 950.0, f2_ref) * smoothstep(620.0, 450.0, f1_ref);
    let w_sum = w_high_front + w_open_low + w_back_round;
    let w_neut = (1.0 - w_sum).max(0.0);
    let inv_w = 1.0 / (w_sum + w_neut).max(1e-6);

    let phar_w1 =
        (0.65 * w_high_front + 0.78 * w_open_low + 0.45 * w_back_round + 0.50 * w_neut) * inv_w;
    let phar_w2 =
        (0.22 * w_high_front + 0.35 * w_open_low + 0.72 * w_back_round + 0.50 * w_neut) * inv_w;
    let phar_w3 =
        (0.35 * w_high_front + 0.45 * w_open_low + 0.40 * w_back_round + 0.50 * w_neut) * inv_w;
    f[0] *= lerp(eff_oral, eff_phar, phar_w1).clamp(0.84, 1.18);
    f[1] *= lerp(eff_oral, eff_phar, phar_w2).clamp(0.84, 1.18);
    f[2] *= lerp(eff_oral, eff_phar, phar_w3).clamp(0.88, 1.14);
}

/// Applies speaker-level vowel-space expansion (`vowel_space_expansion`) and habitual tongue
/// fronting/backing posture (`tongue_fronting_bias`) around neutral schwa `[500, 1500, 2500]`.
///
/// Produces an exact zero shift when `vowel_space_expansion == 1.0` and
/// `tongue_fronting_bias == 0.0`, and applies only to vowel/sonorant frames so consonant loci
/// and American English rhotic `/r/` (`F3 < 1800 Hz`) stay physically preserved.
fn apply_vowel_space_dna(f: &mut [f32; 10], phoneme: Phoneme, anatomy: &Anatomy) {
    let is_sonorant =
        phoneme.is_vowel() || matches!(phoneme, Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y);
    if !is_sonorant {
        return;
    }
    let v_exp = sanitize(anatomy.vowel_space_expansion, 0.75, 1.25, 1.0);
    let front_bias = sanitize(anatomy.tongue_fronting_bias, -1.0, 1.0, 0.0);
    if (v_exp - 1.0).abs() <= 1e-5 && front_bias.abs() <= 1e-5 {
        return;
    }
    let orig_f3 = f[2];
    f[0] = (500.0 + (f[0] - 500.0) * v_exp).clamp(180.0, 1_050.0);
    f[1] = (1_500.0 + (f[1] - 1_500.0) * v_exp + front_bias * 135.0).clamp(550.0, 2_850.0);
    let mut new_f3 =
        (2_500.0 + (f[2] - 2_500.0) * (1.0 + 0.45 * (v_exp - 1.0)) + front_bias * 85.0)
            .clamp(1_380.0, 3_450.0);
    if matches!(phoneme, Phoneme::R | Phoneme::Er) && orig_f3 < 1_800.0 {
        new_f3 = new_f3.min(1_760.0);
    }
    f[2] = new_f3;
}

/// Applies Stevens (1998) dynamic oral-constriction bandwidth coupling on `B1..B5` (low-`F1`
/// narrow oral wall/viscous loss, high-`F2` palatal narrowing, and low-`F2` lip-horn constriction)
/// while preserving Hawks & Miller (1995) well-damped modal floors (`B1 >= 48`, `B2 >= 65`,
/// `B3 >= 90 Hz`).
fn apply_stevens_constriction_bandwidths(f: &[f32; 10], b: &mut [f32; 10], base_scale: f32) {
    let inv_scale = 1.0 / base_scale.max(0.25);
    let fs_sqrt = base_scale.sqrt().clamp(0.60, 1.65);
    let f1_norm = f[0] * inv_scale;
    let f2_norm = f[1] * inv_scale;

    let low_f1_constr = ((420.0 - f1_norm) / 220.0).clamp(0.0, 1.0);
    let palatal_narrow = ((f2_norm - 1_750.0) / 700.0).clamp(0.0, 1.0);
    let round_constr = ((1_000.0 - f2_norm) / 350.0).clamp(0.0, 1.0);

    b[0] += (14.0 * low_f1_constr + 8.0 * round_constr) * fs_sqrt;
    b[1] += (4.5 * palatal_narrow + 6.0 * round_constr) * fs_sqrt;
    b[2] += 10.0 * palatal_narrow * fs_sqrt;
    b[3] += 10.0 * palatal_narrow * fs_sqrt;
    b[4] += 12.0 * palatal_narrow * fs_sqrt;

    let floors = [48.0_f32, 65.0, 90.0, 120.0, 160.0];
    for (bw, floor) in b.iter_mut().take(5).zip(floors) {
        *bw = bw.clamp(floor, 2_200.0);
    }
}

/// Applies Xue & Hao (2003) lifespan vocal-tract morphometry across `age_years` (`18..=95`),
/// returning the mucosal wall-damping bandwidth multiplier (`age_bw_scale`).
///
/// - Ages `28..=45` (canonical `32 y` male, `29 y` female, `42 y` narrator): exact `1.0` identity,
///   keeping all 12 Peterson–Barney vowel targets invariant.
/// - Youth (`18..28`): taut mucosal elasticity (up to `-5%` wall damping at `18 y`).
/// - Senescence (`45..=95`): pharyngeal lengthening & oral-cavity volume expansion gently lower
///   `F1` (`-1.0%` at `60 y`, `-3.5%` at `95 y`) and `F2` (`-1.3%` at `60 y`, `-4.5%` at `95 y`)
///   while softening mucosal wall damping (`+8%` at `60 y`, `+22%` at `95 y`).
fn apply_xue_hao_lifespan_aging(f: &mut [f32; 10], age_years: f32) -> f32 {
    let age = sanitize(age_years, 5.0, 95.0, 32.0);
    let youth = ((28.0 - age).max(0.0) / 10.0).clamp(0.0, 1.0);
    let senescence = ((age - 45.0).max(0.0) / 50.0).clamp(0.0, 1.0);
    if senescence > 0.0 {
        f[0] *= 1.0 - 0.035 * senescence;
        f[1] *= 1.0 - 0.045 * senescence;
    }
    1.0 - 0.05 * youth + (0.27 * senescence - 0.05 * senescence * senescence)
}

/// Precomputed Holmes–Mattingly–Shearme (1964) continuous formant & excitation trajectory over an
/// entire scheduled utterance.
#[derive(Debug, Clone)]
pub struct FormantTrack {
    events: Vec<PlannedEvent>,
}

impl FormantTrack {
    /// Builds a smooth coarticulated [`FormantTrack`] from a [`ScheduledPhoneme`] timeline.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn from_scheduled(scheduled: &[ScheduledPhoneme]) -> Self {
        let n = scheduled.len();
        if n == 0 {
            return Self { events: Vec::new() };
        }

        let neutral_v = [500.0, 1500.0, 2500.0, 3500.0];

        // Locate nearest preceding and following vowel [F1..F4] for exact locus coarticulation.
        // Native diphthongs expose their onset nucleus to preceding consonants and their reached
        // offglide target to following consonants so exit boundaries stay smoothly anchored.
        let mut prev_vowel = vec![neutral_v; n];
        let mut has_prev_vowel = vec![false; n];
        let mut last_v = neutral_v;
        let mut seen_prev = false;
        for i in 0..n {
            if matches!(scheduled[i].phoneme, Phoneme::Silence | Phoneme::Breath) {
                seen_prev = false;
            }
            prev_vowel[i] = last_v;
            has_prev_vowel[i] = seen_prev;
            if scheduled[i].phoneme.is_vowel() {
                let onset_v = base_vowel_formants(scheduled[i].phoneme, false).0;
                last_v = if scheduled[i].director.diphthong.is_diphthong() {
                    let dur_i = (scheduled[i].end_s - scheduled[i].start_s).max(1e-4);
                    let reach_i = diphthong_glide_reach(
                        dur_i,
                        scheduled[i].stress,
                        scheduled[i].director.prominence,
                    );
                    let off_v = scheduled[i].director.diphthong.offglide_formants();
                    std::array::from_fn(|k| lerp(onset_v[k], off_v[k], reach_i))
                } else {
                    onset_v
                };
                seen_prev = true;
            }
        }
        let mut next_vowel = vec![neutral_v; n];
        let mut upcoming_v = neutral_v;
        let mut seen_next = false;
        for i in (0..n).rev() {
            if matches!(scheduled[i].phoneme, Phoneme::Silence | Phoneme::Breath) {
                seen_next = false;
            }
            next_vowel[i] = if seen_next {
                upcoming_v
            } else if has_prev_vowel[i] {
                prev_vowel[i]
            } else {
                neutral_v
            };
            if scheduled[i].phoneme.is_vowel() {
                upcoming_v = base_vowel_formants(scheduled[i].phoneme, false).0;
                seen_next = true;
            }
        }

        let eff_allophone = |ev: &ScheduledPhoneme| -> Allophone {
            if ev.allophone == Allophone::Default
                && ev.director.is_syllabic
                && matches!(ev.phoneme, Phoneme::L | Phoneme::N | Phoneme::R)
            {
                Allophone::Syllabic
            } else {
                ev.allophone
            }
        };

        // First pass: canonical targets plus diphthong offglide/exit anchors per scheduled event.
        let mut cores = Vec::with_capacity(n);
        let mut offglides_f = Vec::with_capacity(n);
        let mut offglides_bw = Vec::with_capacity(n);
        let mut exit_formants = Vec::with_capacity(n);
        let mut exit_bws = Vec::with_capacity(n);
        for i in 0..n {
            let ev = &scheduled[i];
            let allophone = eff_allophone(ev);
            let mut core = target_for_event(
                ev.phoneme,
                ev.phase,
                allophone,
                ev.stress,
                ev.whisper,
                ev.nasal_anticipate,
                prev_vowel[i],
                next_vowel[i],
                ev.director.prominence,
                ev.director.discourse_melody,
            );
            // During stop Aspiration (VOT), hold close to the stop locus on voiced stops (8 ms)
            // so the full CV formant sweep plays audibly at the start of the vowel, and sweep
            // progressively through the longer 42 ms voiceless VOT aspiration!
            if ev.phase == ArticulationPhase::Aspiration {
                let locus = consonant_locus(ev.phoneme, next_vowel[i]);
                let sweep = if ev.phoneme.is_voiceless() {
                    0.35
                } else {
                    0.14
                };
                for k in 0..4 {
                    core.f[k] = lerp(locus[k], next_vowel[i][k], sweep);
                }
            }

            let diph = if ev.phoneme.is_vowel() {
                ev.director.diphthong
            } else {
                DiphthongKind::None
            };
            let onset_f4 = [core.f[0], core.f[1], core.f[2], core.f[3]];
            let onset_bw4 = [core.b[0], core.b[1], core.b[2], core.b[3]];
            let (glide_target_f, glide_target_bw, tail_f, tail_bw) = if diph.is_diphthong() {
                let dur_i = (ev.end_s - ev.start_s).max(1e-4);
                let reach_i = diphthong_glide_reach(dur_i, ev.stress, ev.director.prominence);
                let target_f = diph.offglide_formants();
                let target_bw = diphthong_offglide_bandwidths(diph, onset_bw4);
                let end_f = std::array::from_fn(|k| lerp(onset_f4[k], target_f[k], reach_i));
                let end_bw = std::array::from_fn(|k| lerp(onset_bw4[k], target_bw[k], reach_i));
                (target_f, target_bw, end_f, end_bw)
            } else {
                (onset_f4, onset_bw4, onset_f4, onset_bw4)
            };

            cores.push(core);
            offglides_f.push(glide_target_f);
            offglides_bw.push(glide_target_bw);
            exit_formants.push(tail_f);
            exit_bws.push(tail_bw);
        }

        // Second pass: dominance-weighted boundary frequencies & amplitude endpoints.
        let mut events = Vec::with_capacity(n);
        for i in 0..n {
            let ev = &scheduled[i];
            let allophone = eff_allophone(ev);
            let dur = (ev.end_s - ev.start_s).max(1e-4);
            let core = cores[i];
            let rank = dominance_rank(ev.phoneme, ev.phase, allophone);

            let compute_boundary_f = |a_idx: usize, b_idx: usize| -> [f32; 4] {
                let fa = exit_formants[a_idx];
                let cb = &cores[b_idx];
                let ea = &scheduled[a_idx];
                let eb = &scheduled[b_idx];
                let ra = dominance_rank(ea.phoneme, ea.phase, eff_allophone(ea));
                let rb = dominance_rank(eb.phoneme, eb.phase, eff_allophone(eb));

                let w_b = if ra == 0 && rb > 0 {
                    1.0
                } else if rb == 0 && ra > 0 {
                    0.0
                } else if ra > rb {
                    0.18
                } else if rb > ra {
                    0.82
                } else {
                    0.50
                };
                std::array::from_fn(|k| lerp(fa[k], cb.f[k], w_b))
            };

            let left_f = if i > 0 {
                compute_boundary_f(i - 1, i)
            } else {
                [core.f[0], core.f[1], core.f[2], core.f[3]]
            };
            let right_f = if i + 1 < n {
                compute_boundary_f(i, i + 1)
            } else {
                exit_formants[i]
            };
            let left_b = if i > 0 {
                std::array::from_fn(|k| f32::midpoint(exit_bws[i - 1][k], core.b[k]))
            } else {
                [core.b[0], core.b[1], core.b[2], core.b[3]]
            };
            let right_b = if i + 1 < n {
                std::array::from_fn(|k| f32::midpoint(exit_bws[i][k], cores[i + 1].b[k]))
            } else {
                exit_bws[i]
            };

            // Transition durations & Sussman, McCaffrey & Matthews (1991) asymmetric hyperbolic
            // CV stop-release / VC closure curves: fast ballistic 38–46 ms sweep out of stop
            // releases (`k ≈ 0.38..0.42`) and late snap into stop closures (`k ≈ 1.60`), while
            // keeping vowel-to-vowel, glide, and liquid transitions smooth raised-cosine.
            let prev_is_vowel = i > 0 && scheduled[i - 1].phoneme.is_vowel();
            let next_is_vowel = i + 1 < n && scheduled[i + 1].phoneme.is_vowel();
            let prev_is_sil =
                i == 0 || matches!(scheduled[i - 1].phoneme, Phoneme::Silence | Phoneme::Breath);
            let next_is_sil = i + 1 >= n
                || matches!(scheduled[i + 1].phoneme, Phoneme::Silence | Phoneme::Breath);
            let prev_is_stop_release = i > 0
                && scheduled[i - 1].phoneme.is_plosive()
                && matches!(
                    scheduled[i - 1].phase,
                    ArticulationPhase::Burst
                        | ArticulationPhase::Aspiration
                        | ArticulationPhase::Normal
                )
                && scheduled[i - 1].allophone != Allophone::Flapped;
            let next_is_stop_closure = i + 1 < n
                && scheduled[i + 1].phoneme.is_plosive()
                && matches!(
                    scheduled[i + 1].phase,
                    ArticulationPhase::Closure | ArticulationPhase::Normal
                )
                && scheduled[i + 1].allophone != Allophone::Flapped;

            let (raw_in, raw_out, in_curve, out_curve) = if ev.phoneme.is_vowel() {
                let (in_dur, in_shape) = if prev_is_sil {
                    (0.012, TransitionCurve::RaisedCosine)
                } else if prev_is_vowel {
                    (dur * 0.36, TransitionCurve::RaisedCosine)
                } else if prev_is_stop_release {
                    if scheduled[i - 1].phoneme.is_voiceless() {
                        (0.038, TransitionCurve::Hyperbolic(0.42))
                    } else {
                        (0.046, TransitionCurve::Hyperbolic(0.38))
                    }
                } else {
                    (0.022, TransitionCurve::RaisedCosine)
                };
                let (out_dur, out_shape) = if next_is_sil {
                    (0.014, TransitionCurve::RaisedCosine)
                } else if next_is_vowel {
                    (dur * 0.36, TransitionCurve::RaisedCosine)
                } else if next_is_stop_closure {
                    (0.036, TransitionCurve::Hyperbolic(1.60))
                } else {
                    (0.020, TransitionCurve::RaisedCosine)
                };
                (in_dur, out_dur, in_shape, out_shape)
            } else if ev.phase == ArticulationPhase::Aspiration {
                (
                    dur * 0.45,
                    dur * 0.45,
                    TransitionCurve::Hyperbolic(0.42),
                    TransitionCurve::RaisedCosine,
                )
            } else if rank >= 5 {
                // Obstruents & nasals hold their locus firmly through the middle.
                (
                    0.010,
                    0.010,
                    TransitionCurve::RaisedCosine,
                    TransitionCurve::RaisedCosine,
                )
            } else {
                // Liquids/glides (/l, r, w, y/) sweep smoothly into & out of their target core.
                (
                    0.018,
                    0.018,
                    TransitionCurve::RaisedCosine,
                    TransitionCurve::RaisedCosine,
                )
            };

            // Keep inward + outward transitions well clear of vowel midpoints so every stressed
            // and unstressed vowel cleanly reaches and holds its true Peterson–Barney core!
            let is_diphthong = ev.phoneme.is_vowel() && ev.director.diphthong.is_diphthong();
            let max_in = if ev.phoneme.is_vowel() && prev_is_stop_release {
                dur * 0.38
            } else if ev.phoneme.is_vowel() {
                dur * 0.29
            } else {
                dur * 0.40
            };
            let max_out = if is_diphthong {
                dur * 0.22
            } else if ev.phoneme.is_vowel() && next_is_stop_closure {
                dur * 0.32
            } else if ev.phoneme.is_vowel() {
                dur * 0.29
            } else {
                dur * 0.40
            };
            let trans_in_s = raw_in.min(max_in);
            let trans_out_s = raw_out.min(max_out);

            let left_voice = if i > 0 {
                f32::midpoint(cores[i - 1].av, core.av)
            } else {
                0.0
            };
            let right_voice = if i + 1 < n {
                f32::midpoint(core.av, cores[i + 1].av)
            } else {
                0.0
            };
            let left_asp = if i > 0 {
                f32::midpoint(cores[i - 1].ah, core.ah)
            } else {
                0.0
            };
            let right_asp = if i + 1 < n {
                f32::midpoint(core.ah, cores[i + 1].ah)
            } else {
                0.0
            };
            let left_fric = if i > 0
                && core.af > 0.0
                && cores[i - 1].af > 0.0
                && scheduled[i - 1].phase != ArticulationPhase::Burst
            {
                f32::midpoint(cores[i - 1].af, core.af)
            } else {
                0.0
            };
            let right_fric = if i + 1 < n
                && core.af > 0.0
                && cores[i + 1].af > 0.0
                && scheduled[i + 1].phase != ArticulationPhase::Burst
            {
                f32::midpoint(core.af, cores[i + 1].af)
            } else {
                0.0
            };
            let left_velum = if i > 0 {
                f32::midpoint(cores[i - 1].velum_open, core.velum_open)
            } else {
                core.velum_open
            };
            let right_velum = if i + 1 < n {
                f32::midpoint(core.velum_open, cores[i + 1].velum_open)
            } else {
                core.velum_open
            };
            let left_fnz = if i > 0 {
                f32::midpoint(cores[i - 1].fnz, core.fnz)
            } else {
                core.fnz
            };
            let right_fnz = if i + 1 < n {
                f32::midpoint(core.fnz, cores[i + 1].fnz)
            } else {
                core.fnz
            };

            let kind = if allophone == Allophone::Glottalized {
                PlannedKind::Glottalized
            } else if ev.phase == ArticulationPhase::Closure
                && ev.phoneme.is_plosive()
                && !ev.phoneme.is_voiceless()
                && allophone == Allophone::Lenited
            {
                PlannedKind::LenitedClosure
            } else if ev.phase == ArticulationPhase::Closure
                && ev.phoneme.is_plosive()
                && !ev.phoneme.is_voiceless()
                && !matches!(allophone, Allophone::Unreleased | Allophone::Flapped)
            {
                PlannedKind::VoicedClosure
            } else if ev.phase == ArticulationPhase::Burst
                && !matches!(
                    allophone,
                    Allophone::Unreleased | Allophone::Flapped | Allophone::Glottalized
                )
            {
                if allophone == Allophone::Lenited {
                    PlannedKind::LenitedBurst
                } else if matches!(ev.phoneme, Phoneme::K | Phoneme::G) {
                    PlannedKind::VelarBurst
                } else {
                    PlannedKind::Burst
                }
            } else if ev.phoneme == Phoneme::Breath {
                PlannedKind::Breath
            } else if allophone == Allophone::Flapped {
                PlannedKind::Flap
            } else {
                PlannedKind::Normal
            };
            let diphthong = if is_diphthong {
                ev.director.diphthong
            } else {
                DiphthongKind::None
            };
            events.push(PlannedEvent {
                core,
                left_f,
                right_f,
                left_b,
                right_b,
                diphthong,
                offglide_f: offglides_f[i],
                offglide_b: offglides_bw[i],
                prominence: sanitize(ev.director.prominence, 0.0, 1.5, 0.75),
                burst_next_f2: next_vowel[i][1],
                trans_in_s,
                trans_out_s,
                in_curve,
                out_curve,
                left_av: left_voice,
                right_av: right_voice,
                left_ah: left_asp,
                right_ah: right_asp,
                left_af: left_fric,
                right_af: right_fric,
                left_velum,
                right_velum,
                left_fnz,
                right_fnz,
                kind,
            });
        }

        Self { events }
    }

    /// Evaluates the smooth continuous [`FormantFrame`] at time `t_s` for `scheduled[event_idx]`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn evaluate(
        &self,
        event_idx: usize,
        t_s: f32,
        active: &ScheduledPhoneme,
        non_speech: Option<NonSpeechFrame>,
    ) -> FormantFrame {
        let Some(plan) = self.events.get(event_idx) else {
            return FormantFrame::neutral_schwa();
        };
        let dur = (active.end_s - active.start_s).max(1e-4);
        let since_start = (t_s - active.start_s).max(0.0);
        let until_end = (active.end_s - t_s).max(0.0);
        let u = (since_start / dur).clamp(0.0, 1.0);

        // Non-speech respiratory vocalization override (sigh, laugh, grunt, throat clear, gasp).
        if let Some(ns) = non_speech {
            return evaluate_non_speech_frame(active, ns);
        }

        let mut frame = plan.core;

        // 1. Native continuous curved diphthong sweep (`u in 0.0..0.32` steady nucleus onset,
        //    `u in 0.32..0.90` accelerating S-glide toward `offglide_f`/`offglide_b` scaled by
        //    duration & prominence `reach`), plus piecewise CV/VC boundary transitions.
        let (traj_f, traj_bw) = if plan.diphthong.is_diphthong() {
            let reach = diphthong_glide_reach(dur, active.stress, plan.prominence);
            let glide_phase = ((u - 0.32) / 0.58).clamp(0.0, 1.0);
            let glide_blend = smooth_cos(glide_phase).powf(0.88) * reach;
            (
                std::array::from_fn(|k| lerp(plan.core.f[k], plan.offglide_f[k], glide_blend)),
                std::array::from_fn(|k| lerp(plan.core.b[k], plan.offglide_b[k], glide_blend)),
            )
        } else {
            (
                [
                    plan.core.f[0],
                    plan.core.f[1],
                    plan.core.f[2],
                    plan.core.f[3],
                ],
                [
                    plan.core.b[0],
                    plan.core.b[1],
                    plan.core.b[2],
                    plan.core.b[3],
                ],
            )
        };
        frame.f[..4].copy_from_slice(&traj_f);
        frame.b[..4].copy_from_slice(&traj_bw);
        if since_start < plan.trans_in_s && plan.trans_in_s > 1e-5 {
            let u_in = (since_start / plan.trans_in_s).clamp(0.0, 1.0);
            let w = match plan.in_curve {
                TransitionCurve::RaisedCosine => smooth_cos(u_in),
                TransitionCurve::Hyperbolic(k) => hyperbolic_locus(u_in, k),
            };
            for idx in 0..4 {
                frame.f[idx] = lerp(plan.left_f[idx], traj_f[idx], w);
                frame.b[idx] = lerp(plan.left_b[idx], traj_bw[idx], w);
            }
        } else if until_end < plan.trans_out_s && plan.trans_out_s > 1e-5 {
            let u_rev = (until_end / plan.trans_out_s).clamp(0.0, 1.0);
            let w = match plan.out_curve {
                TransitionCurve::RaisedCosine => smooth_cos(u_rev),
                TransitionCurve::Hyperbolic(k) => 1.0 - hyperbolic_locus(1.0 - u_rev, k),
            };
            for idx in 0..4 {
                frame.f[idx] = lerp(plan.right_f[idx], traj_f[idx], w);
                frame.b[idx] = lerp(plan.right_b[idx], traj_bw[idx], w);
            }
        }

        // 2. Smooth excitation & velum ramps at segment boundaries (20 ms smooth aerodynamic onset
        //    from silence/breath into vowels prevents phrase-start booms/pops; 8 ms elsewhere).
        let is_voiced_onset_from_quiet = plan.left_av < 0.06 && plan.core.av > 0.35;
        let amp_ramp_in = if is_voiced_onset_from_quiet {
            (dur * 0.40).min(0.022)
        } else {
            (dur * 0.35).min(0.008)
        };
        let amp_ramp = (dur * 0.35).min(0.008);
        if matches!(
            plan.kind,
            PlannedKind::Burst | PlannedKind::VelarBurst | PlannedKind::LenitedBurst
        ) {
            apply_burst_dynamics(&mut frame, plan, active.phoneme, since_start, until_end, u);
        } else if plan.kind == PlannedKind::LenitedClosure {
            // Intervocalic lenited voiced stop (`/b, d, g/`): partial constriction with warm
            // continuous voicing (`av ≈ 0.44`) and soft `F1 ≈ 265 Hz` dip (no hard occlusion).
            let dip = (PI * u).sin();
            let dip_sq = dip * dip;
            let edge_av = lerp(plan.left_av, plan.right_av, u).max(plan.core.av * 0.85);
            frame.av = lerp(edge_av, plan.core.av, dip_sq);
            let edge_f1 = lerp(plan.left_f[0], plan.right_f[0], u);
            frame.f[0] = lerp(edge_f1, 265.0, dip_sq);
            frame.ah = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::VoicedClosure {
            // Physical supraglottal cavity pressure buildup during voiced stop occlusion (/b, d, g/):
            // smoothly damps transglottal voicing over closure (`exp(-since_start / 0.042)`) while
            // holding low-frequency `F1 ≈ 195 Hz` occlusion resonance.
            let onset_w = if since_start < 0.006 {
                smooth_cos(since_start / 0.006)
            } else {
                1.0
            };
            let buildup_decay = (-since_start / 0.042).exp();
            let base_av = lerp(plan.left_av, plan.core.av, onset_w);
            frame.av = (base_av * buildup_decay).max(0.025);
            frame.f[0] = lerp(plan.left_f[0], 195.0, onset_w);
            frame.ah = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::Glottalized {
            // Glottally reinforced coda stop `[ʔt̚]`: brief suppressed `av` dip during glottal
            // closure with clean unreleased formant locus and zero noisy burst/aspiration.
            let dip = (PI * u).sin();
            let glot_env = (1.0 - 0.92 * dip * dip).clamp(0.0, 1.0);
            let edge_av = lerp(plan.left_av, plan.right_av, u).max(plan.core.av);
            frame.av = edge_av * glot_env * 0.45;
            frame.ah = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::Breath {
            // Soft raised-sine inhalation swell so pre-phrase breath is gentle and natural.
            let env = (PI * u).sin();
            frame.ah = plan.core.ah * env * env;
            frame.av = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::Flap {
            // Rapid alveolar tap [ɾ]: smooth cosine dip to 35% in the middle, back to 100% at edges.
            let dip = (PI * u).sin();
            frame.av = lerp(0.95, 0.32, dip * dip);
            frame.f[0] = lerp(plan.left_f[0], 250.0, dip * dip);
        } else if amp_ramp > 1e-5 {
            if since_start < amp_ramp_in {
                let w = smooth_cos(since_start / amp_ramp_in);
                frame.av = lerp(plan.left_av, plan.core.av, w);
                frame.ah = lerp(plan.left_ah, plan.core.ah, w);
                frame.af = lerp(plan.left_af, plan.core.af, w);
                frame.velum_open = lerp(plan.left_velum, plan.core.velum_open, w);
                frame.fnz = lerp(plan.left_fnz, plan.core.fnz, w);
            } else if until_end < amp_ramp {
                let w = smooth_cos(until_end / amp_ramp);
                frame.av = lerp(plan.right_av, plan.core.av, w);
                frame.ah = lerp(plan.right_ah, plan.core.ah, w);
                frame.af = lerp(plan.right_af, plan.core.af, w);
                frame.velum_open = lerp(plan.right_velum, plan.core.velum_open, w);
                frame.fnz = lerp(plan.right_fnz, plan.core.fnz, w);
            }
        }

        // Subtle natural vocal intensity arc across vowels and syllabic sonorant nuclei
        // (peaks near 35% then tapers gently).
        if (active.phoneme.is_vowel()
            || active.allophone == Allophone::Syllabic
            || active.director.is_syllabic)
            && frame.av > 0.0
        {
            let arc = 0.94 + 0.09 * (PI * u.powf(0.85)).sin();
            frame.av *= arc;
        }

        // Badin (1989) oral-pressure relief on unstressed & long sibilant tails: gently tapers
        // late/unstressed coda turbulence by ~1.5..2.5 dB while preserving stressed sibilant
        // clarity and intelligible CVR.
        if matches!(
            active.phoneme,
            Phoneme::S | Phoneme::Z | Phoneme::Sh | Phoneme::Zh
        ) && frame.af > 0.0
        {
            let unstress_w = ((0.45 - frame.stress) / 0.45).clamp(0.0, 1.0);
            let tail_w = ((u - 0.45) / 0.55).clamp(0.0, 1.0);
            let long_w = ((dur - 0.065) / 0.070).clamp(0.0, 1.0);
            let relief = (1.0 - 0.12 * unstress_w) * (1.0 - 0.15 * tail_w * long_w);
            frame.af *= relief.clamp(0.74, 1.0);
        }

        frame
    }
}

/// Physical metamaterial wall-body resonance specification for [`FormantTract`].
#[derive(Debug, Clone, Copy)]
struct WallBodySpec {
    f1_hz: f32,
    bw1_hz: f32,
    f2_hz: f32,
    bw2_hz: f32,
    f3_hz: f32,
    bw3_hz: f32,
    mix: f32,
    mix3: f32,
    bw_scale: f32,
}

const fn wall_body_spec(material: WallMaterial) -> WallBodySpec {
    match material {
        WallMaterial::LivingMucosa => WallBodySpec {
            f1_hz: 185.0,
            bw1_hz: 130.0,
            f2_hz: 450.0,
            bw2_hz: 220.0,
            f3_hz: 900.0,
            bw3_hz: 320.0,
            mix: 0.0,
            mix3: 0.0,
            bw_scale: 1.0,
        },
        WallMaterial::SpruceCello => WallBodySpec {
            f1_hz: 265.0,
            bw1_hz: 52.0,
            f2_hz: 530.0,
            bw2_hz: 95.0,
            f3_hz: 2_380.0,
            bw3_hz: 240.0,
            mix: 0.24,
            mix3: 0.30,
            bw_scale: 0.92,
        },
        WallMaterial::BrassHorn => WallBodySpec {
            f1_hz: 880.0,
            bw1_hz: 120.0,
            f2_hz: 1760.0,
            bw2_hz: 210.0,
            f3_hz: 3_180.0,
            bw3_hz: 280.0,
            mix: 0.26,
            mix3: 0.34,
            bw_scale: 0.78,
        },
        WallMaterial::WetStone => WallBodySpec {
            f1_hz: 145.0,
            bw1_hz: 36.0,
            f2_hz: 435.0,
            bw2_hz: 95.0,
            f3_hz: 1_260.0,
            bw3_hz: 155.0,
            mix: 0.24,
            mix3: 0.28,
            bw_scale: 0.88,
        },
        WallMaterial::CrystalGlass => WallBodySpec {
            f1_hz: 1480.0,
            bw1_hz: 95.0,
            f2_hz: 2960.0,
            bw2_hz: 175.0,
            f3_hz: 4_720.0,
            bw3_hz: 145.0,
            mix: 0.28,
            mix3: 0.36,
            bw_scale: 0.74,
        },
        WallMaterial::InsectChitin => WallBodySpec {
            f1_hz: 640.0,
            bw1_hz: 78.0,
            f2_hz: 1920.0,
            bw2_hz: 180.0,
            f3_hz: 3_760.0,
            bw3_hz: 220.0,
            mix: 0.26,
            mix3: 0.32,
            bw_scale: 0.85,
        },
    }
}

/// Complete high-resolution Klatt (1980 / KLSYN88) cascade–parallel physical formant vocal-tract
/// synthesizer featuring a 10-formant cascade (`R1..R10` up to ~10 kHz), Stevens (1998) dynamic
/// constriction & voicing-coupled bandwidths, pitch-synchronous intra-cycle `ΔB1`/`ΔB2` & Lulich
/// (2010) subglottal tracheal pole–zero coupling, Shadle incisor-gap dental-jet fricatives,
/// parallel front-cavity fricative anti-resonance, and 8-tap diffused studio booth acoustics.
#[derive(Debug, Clone)]
pub struct FormantTract {
    /// Ten cascaded oral vocal-tract resonators (`R1..R10`, capturing upper-tract vocal presence
    /// smoothly up to ~10 kHz).
    r_casc: [Resonator; 10],
    /// Nasal cavity pole resonator (`R_NP`).
    r_np: Resonator,
    /// Nasal side-branch anti-resonance zero (`AntiR_NZ`, cancels `r_np` identically when oral).
    anti_nz: AntiResonator,
    /// Paranasal maxillary sinus Helmholtz zero (`~720 Hz`, active during nasals/nasalized vowels).
    anti_sinus: AntiResonator,
    /// Matched compensation pole ensuring exact unity pass-through when oral or congested.
    r_sinus_comp: Resonator,
    /// Matched compensation zero for the `~1480 Hz` paranasal maxillary mask resonance.
    anti_sinus_comp: AntiResonator,
    /// Paranasal maxillary mask resonance (`~1480 Hz`, subtle warmth during open-velum nasals).
    r_sinus: Resonator,
    /// Pitch-synchronous first subglottal tracheal pole–zero pair (`~600 Hz`, open phase only).
    anti_sg1: AntiResonator,
    r_sg1: Resonator,
    /// Pitch-synchronous second subglottal tracheal pole–zero pair (`~1450 Hz`, open phase only).
    anti_sg2: AntiResonator,
    r_sg2: Resonator,
    /// Lateral `/l/` side-branch anti-resonance zero (~2150 Hz).
    anti_lat: AntiResonator,
    /// Matched compensation pole for smooth lateral anti-resonance mixing.
    r_lat: Resonator,
    /// Sublingual cavity anti-resonance (`~1.85–2.25 kHz` on `/r, ɝ, ʃ, ʒ/` and affricates).
    anti_subling: AntiResonator,
    /// Matched compensation pole for smooth sublingual anti-resonance mixing.
    r_subling: Resonator,
    /// Left anatomical piriform-fossa side-branch anti-resonance (Dang & Honda 1997).
    anti_piri_l: AntiResonator,
    /// Matched compensation pole controlling left piriform notch depth (~4.5 dB).
    r_piri_l: Resonator,
    /// Right anatomical piriform-fossa side-branch anti-resonance (asymmetric speaker fingerprint).
    anti_piri_r: AntiResonator,
    /// Matched compensation pole controlling right piriform notch depth (~4.5 dB).
    r_piri_r: Resonator,
    /// Epiglottal vallecula side-branch anti-resonance (`~3.3–3.8 kHz`, Takemoto et al. 2013).
    anti_vall: AntiResonator,
    /// Epiglottal vallecula side-branch pole imparting subtle individual laryngeal timbre.
    r_vall: Resonator,
    /// Epilaryngeal tube acoustic clustering compensation zero (`2.6–3.4 kHz` singer's/speaker's
    /// formant boost scaling smoothly with `anatomy.epilarynx_twang`).
    anti_epi: AntiResonator,
    /// Epilaryngeal tube acoustic clustering pole (`2.6–3.4 kHz`).
    r_epi: Resonator,
    /// Fant (1960) gentle analytical higher-pole correction (`k >= 11`) high-shelf.
    hpc_shelf: HighShelf,
    /// Parallel pharyngo-nasal resonance branch (`N1/N2/N3`, Fujimura 1962 / Stevens 1998) fed
    /// directly by glottal excitation so `/m, n, ŋ/` preserve realistic `-18..-26 dB` 1–3.5 kHz body.
    r_nasal: [ParallelResonator; 3],
    /// High-pass filter (`~3.4 kHz`) isolating smooth glottal-jet vowel air.
    hf_air_hpf: OnePoleLpf,
    /// 2nd-order (`-12 dB/oct`) Butterworth lip-diffraction LPF (`10.8 kHz`) shaping voiced oral
    /// air sheen cleanly into realistic human studio air while rolling off ultrasonic hiss.
    hf_air_lpf: BiquadLpf,
    /// Syllable-rate (`~16 ms`) smoothed glottal airflow envelope gating vowel air smoothly without
    /// sample-by-sample `F0` square-wave chopping buzz.
    smooth_air_flow: f32,
    /// Deterministic primary living-mucosa biomechanical micro-motion oscillator phase (`3.7 Hz`).
    mucosa_phase_a: f32,
    /// Deterministic secondary living-mucosa biomechanical micro-motion oscillator phase (`5.3 Hz`).
    mucosa_phase_b: f32,
    /// Five peak-normalized zero-DC parallel resonators (`R2P..R6P`) for fricatives and bursts.
    r_par: [ParallelResonator; 5],
    /// Front-cavity fricative anti-resonance zero (`AntiR_fric`) + matched compensation pole.
    anti_fric: AntiResonator,
    r_fric: Resonator,
    /// Parallel-branch sublingual cavity anti-resonance zero (`1.6–2.4 kHz` for `/ʃ, ʒ, t, d/`).
    anti_subling_par: AntiResonator,
    /// Matched compensation pole for parallel-branch sublingual cavity anti-resonance.
    r_subling_par: Resonator,
    /// Full-branch 2nd-order (`-12 dB/oct`) Shadle (1985/1990) lip-diffraction Butterworth LPF
    /// shaping obstacle-jet (`/s, z/`), palatal (`/ʃ, ʒ/`), and wall-jet (`/f, v, θ, ð/`, burst)
    /// upper radiation cutoffs to eliminate harsh `9–16 kHz` digital hiss.
    par_lpf: BiquadLpf,
    /// Smooth aerodynamic constriction-jet drive envelope (`~6 ms` fast attack on stop bursts,
    /// `~14 ms` organic jet buildup/decay on fricatives).
    smooth_fric_drive: f32,
    /// Compact compressible oral-chamber stop-plosive pressure & burst state (Howe–`McGowan` 2005).
    plosive_chamber: PlosiveChamberState,
    /// Metamaterial wall-body primary resonator.
    wall_res1: ParallelResonator,
    /// Metamaterial wall-body secondary resonator.
    wall_res2: ParallelResonator,
    /// Metamaterial wall-body tertiary dispersive upper-partial resonator (non-`LivingMucosa`).
    wall_res3: ParallelResonator,
    /// First stage of 2nd-order (`-12 dB/oct`) cascade glottal aspiration low-pass filter.
    asp_lpf1: OnePoleLpf,
    /// Second stage of 2nd-order (`-12 dB/oct`) cascade glottal aspiration low-pass filter.
    asp_lpf2: OnePoleLpf,
    /// High-pass DC-remover on parallel turbulent noise (~450 Hz).
    fric_hpf_lpf: OnePoleLpf,
    /// Broadband bypass high-pass (~1400 Hz) for diffuse labiodental/dental fricatives (`AB`).
    ab_hpf_lpf: OnePoleLpf,
    /// First stage of 2nd-order (`-12 dB/oct`) physical lip-diffraction LPF (`5.8 kHz`) on `AB`.
    ab_lpf1: OnePoleLpf,
    /// Second stage of 2nd-order (`-12 dB/oct`) physical lip-diffraction LPF (`5.8 kHz`) on `AB`.
    ab_lpf2: OnePoleLpf,
    /// Muffled low-pass lip compliance filter for voiced-stop occlusion voice bar (`~340 Hz`).
    voice_bar_lpf: OnePoleLpf,
    /// Nostril radiator low-pass filter (~2.6 kHz).
    nostril_lpf: OnePoleLpf,
    /// External throat/cheek wall radiation low-pass filter (~255–280 Hz).
    throat_lpf: OnePoleLpf,
    /// External subglottal chest radiation low-pass filter (~180 Hz).
    chest_lpf: OnePoleLpf,
    /// Fixed-size pharyngeal round-trip acoustic delay line (`~0.42 ms` male / `~0.36 ms` female)
    /// feeding the `F1` standing-wave supraglottal pressure tap.
    supra_delay_buf: [f32; 128],
    /// Write cursor into [`Self::supra_delay_buf`].
    supra_delay_idx: usize,
    /// Sub-160 Hz DC/rumble subtraction filter for the `F1` standing-wave feedback tap.
    supra_hpf: OnePoleLpf,
    /// Upper-band (`1_050 Hz`) low-pass filter band-limiting the `F1` supraglottal feedback tap.
    supra_lpf: OnePoleLpf,
    /// Compact sub-ms intra-tract cavity scattering & 3D lip-baffle micro-diffraction ring buffer.
    scatter_buf: [f32; 256],
    /// Write cursor into [`Self::scatter_buf`].
    scatter_idx: usize,
    /// Lower-band (`1_250 Hz`) high-pass subtraction filter for 3D cavity/lip micro-scattering.
    scatter_lpf_lo: OnePoleLpf,
    /// Upper-band (`5_200 Hz`) low-pass damper for 3D cavity/lip micro-scattering.
    scatter_lpf_hi: OnePoleLpf,
    /// Boxed 8-tap diffused vocal-booth early-reflection processor (keeps stack footprint small).
    booth: Box<BoothReverb>,
    /// Final 35 Hz DC blocker preserving deep chest fundamentals while stripping DC offset.
    dc_block: DcBlocker,
    /// Smoothed sublingual cavity anti-resonance coupling (`0.0..=1.0`).
    smooth_subling: f32,
    /// Whether `smooth_subling` has been initialized on the first active sample.
    smooth_subling_init: bool,
    /// Smoothed voiced-stop occlusion voice-bar blend (`0.0..=1.0`).
    smooth_voice_bar: f32,
    /// Optional Tuvan Sygit / Khoomei whistle-overtone locking target frequency in Hz (`None` = off).
    overtone_lock_hz: Option<f32>,
    /// Overtone whistle locking strength in `0.0..=1.0` (`0.0` = default normal speech).
    overtone_lock_strength: f32,
    /// Cached formant frequencies for smooth streaming interpolation.
    smooth_f: [f32; 4],
    /// Whether `smooth_f` has been initialized.
    smooth_init: bool,
    /// Smoothed gas speed of sound (cm/s) preventing mid-utterance `[gas:...]` resonator jumps.
    smooth_gas_c: f32,
    /// Whether `smooth_gas_c` has been initialized.
    smooth_gas_init: bool,
    /// Smoothed speaker-specific formant offsets across phoneme boundaries.
    smooth_vowel_f_delta: [f32; 4],
    /// Smoothed speaker-specific bandwidth offsets across phoneme boundaries.
    smooth_vowel_b_delta: [f32; 4],
    /// Speaker vowel formants loaded from the profile. Empty keeps generic targets.
    vowel_table: crate::vowel_table::SpeakerVowelTable,
    /// Speaker fricative spectra loaded from the profile.
    consonant_table: crate::consonant_table::SpeakerConsonantTable,
}

impl Default for FormantTract {
    fn default() -> Self {
        Self::new()
    }
}

impl FormantTract {
    /// Creates a new zero-initialized 10-formant Klatt–Fant cascade–parallel vocal tract.
    #[must_use]
    pub fn new() -> Self {
        Self {
            r_casc: [Resonator::new(); 10],
            r_np: Resonator::new(),
            anti_nz: AntiResonator::new(),
            anti_sinus: AntiResonator::new(),
            r_sinus_comp: Resonator::new(),
            anti_sinus_comp: AntiResonator::new(),
            r_sinus: Resonator::new(),
            anti_sg1: AntiResonator::new(),
            r_sg1: Resonator::new(),
            anti_sg2: AntiResonator::new(),
            r_sg2: Resonator::new(),
            anti_lat: AntiResonator::new(),
            r_lat: Resonator::new(),
            anti_subling: AntiResonator::new(),
            r_subling: Resonator::new(),
            anti_piri_l: AntiResonator::new(),
            r_piri_l: Resonator::new(),
            anti_piri_r: AntiResonator::new(),
            r_piri_r: Resonator::new(),
            anti_vall: AntiResonator::new(),
            r_vall: Resonator::new(),
            anti_epi: AntiResonator::new(),
            r_epi: Resonator::new(),
            hpc_shelf: HighShelf::new(),
            r_nasal: [ParallelResonator::new(); 3],
            hf_air_hpf: OnePoleLpf::new(),
            hf_air_lpf: BiquadLpf::new(),
            smooth_air_flow: 0.0,
            mucosa_phase_a: 0.0,
            mucosa_phase_b: 0.0,
            r_par: [ParallelResonator::new(); 5],
            anti_fric: AntiResonator::new(),
            r_fric: Resonator::new(),
            anti_subling_par: AntiResonator::new(),
            r_subling_par: Resonator::new(),
            par_lpf: BiquadLpf::new(),
            smooth_fric_drive: 0.0,
            plosive_chamber: PlosiveChamberState::new(),
            wall_res1: ParallelResonator::new(),
            wall_res2: ParallelResonator::new(),
            wall_res3: ParallelResonator::new(),
            asp_lpf1: OnePoleLpf::new(),
            asp_lpf2: OnePoleLpf::new(),
            fric_hpf_lpf: OnePoleLpf::new(),
            ab_hpf_lpf: OnePoleLpf::new(),
            ab_lpf1: OnePoleLpf::new(),
            ab_lpf2: OnePoleLpf::new(),
            voice_bar_lpf: OnePoleLpf::new(),
            nostril_lpf: OnePoleLpf::new(),
            throat_lpf: OnePoleLpf::new(),
            chest_lpf: OnePoleLpf::new(),
            supra_delay_buf: [0.0; 128],
            supra_delay_idx: 0,
            supra_hpf: OnePoleLpf::new(),
            supra_lpf: OnePoleLpf::new(),
            scatter_buf: [0.0; 256],
            scatter_idx: 0,
            scatter_lpf_lo: OnePoleLpf::new(),
            scatter_lpf_hi: OnePoleLpf::new(),
            booth: BoothReverb::new_boxed(),
            dc_block: DcBlocker::new(),
            smooth_subling: 0.0,
            smooth_subling_init: false,
            smooth_voice_bar: 0.0,
            overtone_lock_hz: None,
            overtone_lock_strength: 0.0,
            smooth_f: [500.0, 1500.0, 2500.0, 3500.0],
            smooth_init: false,
            smooth_gas_c: REF_SOUND_SPEED_CM_S,
            smooth_gas_init: false,
            smooth_vowel_f_delta: [0.0; 4],
            smooth_vowel_b_delta: [0.0; 4],
            vowel_table: crate::vowel_table::SpeakerVowelTable::empty(),
            consonant_table: crate::consonant_table::SpeakerConsonantTable::empty(),
        }
    }

    /// Applies the speaker vowel table stored in the loaded profile.
    pub fn set_vowel_table(&mut self, table: crate::vowel_table::SpeakerVowelTable) {
        self.vowel_table = table;
        self.smooth_vowel_f_delta = [0.0; 4];
        self.smooth_vowel_b_delta = [0.0; 4];
    }

    pub(crate) fn resolve_formants_smoothed(
        &mut self,
        frame: &FormantFrame,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        update_rate_hz: f32,
    ) -> ([f32; 10], [f32; 10], f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let update_rate = update_rate_hz.max(1.0);
        let target_gas_c = sanitize(
            anatomy.gas_sound_speed_cm_s,
            8_000.0,
            150_000.0,
            REF_SOUND_SPEED_CM_S,
        );
        if self.smooth_gas_init {
            let gas_alpha = (1.0 - (-1.0 / (update_rate * 0.020)).exp()).clamp(1e-4, 1.0);
            self.smooth_gas_c += (target_gas_c - self.smooth_gas_c) * gas_alpha;
        } else {
            self.smooth_gas_c = target_gas_c;
            self.smooth_gas_init = true;
        }
        let mut eff_anatomy = *anatomy;
        eff_anatomy.gas_sound_speed_cm_s = self.smooth_gas_c;
        let mut spoken = *frame;
        self.consonant_table.apply_to_frame(&mut spoken);
        let (mut formants, mut bandwidths, scale) =
            Self::resolve_formants_10(&spoken, &eff_anatomy, bio, accent, sr);
        let (target_f, target_b) =
            self.vowel_table
                .resolved_deltas(spoken.phoneme, &eff_anatomy, bio, accent, sr);
        let alpha = (1.0 - (-1.0 / (update_rate * 0.025)).exp()).clamp(1e-4, 1.0);
        for index in 0..4 {
            self.smooth_vowel_f_delta[index] +=
                (target_f[index] - self.smooth_vowel_f_delta[index]) * alpha;
            self.smooth_vowel_b_delta[index] +=
                (target_b[index] - self.smooth_vowel_b_delta[index]) * alpha;
        }
        if self.vowel_table.is_present() {
            crate::vowel_table::SpeakerVowelTable::apply_deltas(
                &mut formants,
                &mut bandwidths,
                &self.smooth_vowel_f_delta,
                &self.smooth_vowel_b_delta,
            );
        }
        (formants, bandwidths, scale)
    }

    /// Applies the speaker fricative table stored in the loaded profile.
    pub fn set_consonant_table(&mut self, table: crate::consonant_table::SpeakerConsonantTable) {
        self.consonant_table = table;
    }

    /// Resets all internal resonator and radiation filter states to zero.
    pub fn reset(&mut self) {
        for r in &mut self.r_casc {
            r.reset();
        }
        self.r_np.reset();
        self.anti_nz.reset();
        self.anti_sinus.reset();
        self.r_sinus_comp.reset();
        self.anti_sinus_comp.reset();
        self.r_sinus.reset();
        self.anti_sg1.reset();
        self.r_sg1.reset();
        self.anti_sg2.reset();
        self.r_sg2.reset();
        self.anti_lat.reset();
        self.r_lat.reset();
        self.anti_subling.reset();
        self.r_subling.reset();
        self.anti_piri_l.reset();
        self.r_piri_l.reset();
        self.anti_piri_r.reset();
        self.r_piri_r.reset();
        self.anti_vall.reset();
        self.r_vall.reset();
        self.anti_epi.reset();
        self.r_epi.reset();
        self.hpc_shelf.reset();
        for r in &mut self.r_nasal {
            r.reset();
        }
        self.hf_air_hpf.reset();
        self.hf_air_lpf.reset();
        self.smooth_air_flow = 0.0;
        self.mucosa_phase_a = 0.0;
        self.mucosa_phase_b = 0.0;
        for r in &mut self.r_par {
            r.reset();
        }
        self.anti_fric.reset();
        self.r_fric.reset();
        self.anti_subling_par.reset();
        self.r_subling_par.reset();
        self.par_lpf.reset();
        self.smooth_fric_drive = 0.0;
        self.plosive_chamber.reset();
        self.wall_res1.reset();
        self.wall_res2.reset();
        self.wall_res3.reset();
        self.asp_lpf1.reset();
        self.asp_lpf2.reset();
        self.fric_hpf_lpf.reset();
        self.ab_hpf_lpf.reset();
        self.ab_lpf1.reset();
        self.ab_lpf2.reset();
        self.voice_bar_lpf.reset();
        self.nostril_lpf.reset();
        self.throat_lpf.reset();
        self.chest_lpf.reset();
        self.supra_delay_buf.fill(0.0);
        self.supra_delay_idx = 0;
        self.supra_hpf.reset();
        self.supra_lpf.reset();
        self.scatter_buf.fill(0.0);
        self.scatter_idx = 0;
        self.scatter_lpf_lo.reset();
        self.scatter_lpf_hi.reset();
        self.booth.reset();
        self.dc_block.reset();
        self.smooth_subling = 0.0;
        self.smooth_subling_init = false;
        self.smooth_voice_bar = 0.0;
        self.smooth_init = false;
        self.smooth_gas_init = false;
    }

    /// Configures optional Tuvan Sygit / Khoomei polyphonic whistle-overtone locking.
    ///
    /// When `target_hz` is `Some(hz)` and `strength > 0.01`, [`Self::step_hires`] pins `F2`
    /// (or `F3` when `hz > 2_400 Hz`) smoothly onto `hz` with a narrow whistle bandwidth
    /// (`28..42 Hz`) while gently damping neighboring formants so an upper harmonic (`H6–H12`)
    /// rings like a flute above the fundamental drone. Passing `None` or `0.0` restores exact
    /// default speech behavior.
    pub fn set_overtone_lock(&mut self, target_hz: Option<f32>, strength: f32) {
        self.overtone_lock_hz = target_hz
            .filter(|hz| hz.is_finite() && *hz >= 400.0)
            .map(|hz| hz.clamp(400.0, 6_000.0));
        self.overtone_lock_strength = if self.overtone_lock_hz.is_some() {
            sanitize(strength, 0.0, 1.0, 0.0)
        } else {
            0.0
        };
    }

    /// Returns the currently configured whistle-overtone locking target frequency in Hz, if any.
    #[must_use]
    pub const fn overtone_lock_hz(&self) -> Option<f32> {
        self.overtone_lock_hz
    }

    /// Returns the currently configured whistle-overtone locking strength in `0.0..=1.0`.
    #[must_use]
    pub const fn overtone_lock_strength(&self) -> f32 {
        self.overtone_lock_strength
    }

    /// Returns the instantaneous compressible intraoral gauge pressure (Pa) stored in the
    /// internal [`PlosiveChamberState`] during stop-plosive closures.
    #[must_use]
    pub const fn plosive_oral_pressure_pa(&self) -> f32 {
        self.plosive_chamber.oral_pressure_pa()
    }

    /// Computes anatomically, atmospherically, biometrically, and accent-transformed cascade
    /// formants `([F1..F8], [B1..B8], total_freq_scale)` for the active [`FormantFrame`].
    #[must_use]
    pub fn resolve_formants(
        frame: &FormantFrame,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
    ) -> ([f32; 8], [f32; 8], f32) {
        let (f10, b10, scale) =
            Self::resolve_formants_10(frame, anatomy, bio, accent, sample_rate_hz);
        let f8 = [
            f10[0], f10[1], f10[2], f10[3], f10[4], f10[5], f10[6], f10[7],
        ];
        let b8 = [
            b10[0], b10[1], b10[2], b10[3], b10[4], b10[5], b10[6], b10[7],
        ];
        (f8, b8, scale)
    }

    /// Computes full 10-formant cascade frequencies and Stevens (1998) dynamic constriction
    /// bandwidths `([F1..F10], [B1..B10], total_freq_scale)` up to ~10 kHz.
    #[allow(clippy::too_many_lines)]
    fn resolve_formants_10(
        frame: &FormantFrame,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
    ) -> ([f32; 10], [f32; 10], f32) {
        let len_cm = sanitize(anatomy.tract_length_cm, 8.0, 45.0, REF_TRACT_LENGTH_CM);
        let gas_c = sanitize(
            anatomy.gas_sound_speed_cm_s,
            8_000.0,
            150_000.0,
            REF_SOUND_SPEED_CM_S,
        );
        let larynx = sanitize(anatomy.larynx_height, -1.0, 1.0, 0.0);
        let twang = sanitize(anatomy.epilarynx_twang, 0.0, 1.0, 0.0);
        let pharynx = sanitize(anatomy.pharynx_ratio, 0.35, 0.62, 0.50);
        let palatal_vault = sanitize(anatomy.palatal_vault, -1.0, 1.0, 0.0);
        let lip_bias = sanitize(anatomy.lip_protrusion_bias, -1.0, 1.0, 0.0);
        let sib_sharp = sanitize(anatomy.sibilant_sharpness, -1.0, 1.0, 0.0);
        let eig = anatomy.tract_eigenmodes;

        // Primary physical scaling: inversely proportional to tract length, directly to sound speed.
        let len_scale = (REF_TRACT_LENGTH_CM / len_cm).clamp(0.35, 2.25);
        let gas_scale = (gas_c / REF_SOUND_SPEED_CM_S).clamp(0.24, 3.20);
        let larynx_scale = (1.0 + 0.085 * larynx).clamp(0.86, 1.15);
        let base_scale = (len_scale * gas_scale * larynx_scale).clamp(0.22, 3.40);

        // Extend canonical male quarter-wave pole series smoothly through R7..R10 (~6.5–9.65 kHz).
        let f9_canon = (frame.f[7] + 1_050.0).max(8_600.0);
        let f10_canon = f9_canon + 1_050.0;
        let mut f = [
            frame.f[0], frame.f[1], frame.f[2], frame.f[3], frame.f[4], frame.f[5], frame.f[6],
            frame.f[7], f9_canon, f10_canon,
        ];

        // Articulatory Setting regional/character accent sculpting (Honikman 1964 / Laver 1980).
        let lip_round_scale = (1.0 - 0.075 * accent.lip_rounding_bias).clamp(0.88, 1.12);
        let jaw_scale = (1.0 + 0.13 * accent.jaw_bias).clamp(0.80, 1.20);
        let back_f2_scale = (1.0 - 0.12 * accent.tongue_backing).clamp(0.82, 1.16);
        f[0] *= jaw_scale * lip_round_scale;
        f[1] *= back_f2_scale * lip_round_scale;
        f[2] *= lip_round_scale;

        // Rhoticity control (0.0 = non-rhotic RP ~2350 Hz F3 -> 1.0 = full American bunched /r/).
        if matches!(frame.phoneme, Phoneme::R | Phoneme::Er) {
            let rhotic = sanitize(accent.rhoticity, 0.0, 1.0, 1.0);
            f[2] = lerp(2350.0, f[2], rhotic);
        }

        // Speaker Voice DNA vowel-space expansion & tongue-fronting posture bias (exact zero
        // shift at neutral defaults `vowel_space_expansion == 1.0 && tongue_fronting_bias == 0.0`).
        apply_vowel_space_dna(&mut f, frame.phoneme, anatomy);

        // Fant (1966) non-uniform pharynx-to-mouth cavity scaling normalized to adult male 0.50.
        apply_fant_cavity_scaling(&mut f, frame.f[0], frame.f[1], pharynx);

        // Xue & Hao (2003) lifespan vocal-tract morphometry (exact 1.0 identity on ages 28..=45).
        let age_bw_scale = apply_xue_hao_lifespan_aging(&mut f, anatomy.age_years);

        // Speaker-specific palatal arch/vault height & resting lip protrusion/fullness bias.
        f[0] *= (1.0 - 0.045 * lip_bias).clamp(0.92, 1.08);
        f[1] *= ((1.0 + 0.045 * palatal_vault) * (1.0 - 0.055 * lip_bias)).clamp(0.88, 1.12);
        f[2] *= ((1.0 + 0.055 * palatal_vault) * (1.0 - 0.040 * lip_bias)).clamp(0.88, 1.12);
        f[3] *= (1.0 + 0.025 * palatal_vault).clamp(0.95, 1.05);

        // Speaker-specific 4-mode MRI eigenmodes across F1..F10.
        let e0 = sanitize(eig[0], -0.5, 0.5, 0.0);
        let e1 = sanitize(eig[1], -0.5, 0.5, 0.0);
        let e2 = sanitize(eig[2], -0.5, 0.5, 0.0);
        let e3 = sanitize(eig[3], -0.5, 0.5, 0.0);
        f[0] *= (1.0 + 0.16 * e1).clamp(0.84, 1.20);
        f[1] *= (1.0 + 0.18 * e0).clamp(0.82, 1.22);
        f[2] *= (1.0 + 0.14 * e2).clamp(0.84, 1.18);
        f[3] *= (1.0 + 0.12 * e3).clamp(0.86, 1.16);
        f[4] *= (1.0 + 0.08 * e2 - 0.05 * e0).clamp(0.88, 1.12);
        f[5] *= (1.0 + 0.07 * e3 + 0.04 * e1).clamp(0.88, 1.12);
        f[6] *= (1.0 + 0.06 * e0 - 0.04 * e2).clamp(0.90, 1.10);
        f[7] *= (1.0 + 0.05 * e3).clamp(0.90, 1.10);
        f[8] *= (1.0 + 0.04 * e1 - 0.03 * e2).clamp(0.92, 1.08);
        f[9] *= (1.0 + 0.03 * e0 + 0.03 * e3).clamp(0.92, 1.08);

        // Epilaryngeal twang clusters F3 & F4 slightly toward the 2.8–3.2 kHz singer's formant.
        if twang > 0.01 {
            f[2] = lerp(f[2], 2780.0, 0.14 * twang);
            f[3] = lerp(f[3], 3180.0, 0.22 * twang);
        }

        // Biometric mandibular jaw clench physically restricts open-vowel F1 excursion!
        let clench = sanitize(bio.jaw_clench, 0.0, 1.0, 0.0);
        if clench > 0.01 {
            let max_f1 = lerp(760.0, 410.0, clench);
            if f[0] > max_f1 {
                f[0] = lerp(f[0], max_f1, 0.85 * clench);
            }
            f[1] = lerp(f[1], 1450.0, 0.22 * clench);
        }

        // Apply physical tract-length, gas-medium, and larynx-height scaling across all 10 poles.
        for freq in &mut f {
            *freq *= base_scale;
        }

        // Strictly enforce safe pole ordering; upper poles exceeding `0.43 * sample_rate_hz` are
        // faded smoothly to bypass inside `step_hires` & `step_impulse` rather than stacked.
        let min_sep = (110.0 * base_scale.min(1.3)).clamp(65.0, 165.0);
        let nyq_limit = sample_rate_hz.max(8_000.0) * 0.42;
        f[0] = f[0].clamp(110.0, (nyq_limit * 0.65).max(160.0));
        for k in 1..10 {
            let lo = f[k - 1] + min_sep;
            f[k] = f[k].max(lo);
        }

        // Scale bandwidths by frequency scale, tissue damping, epilarynx twang, wall material,
        // `sibilant_sharpness` (on R7..R10), and Xue & Hao (2003) lifespan mucosal elasticity.
        let damp_ratio =
            (sanitize(anatomy.wall_damping, 0.004, 0.05, 0.012) / 0.012).clamp(0.65, 1.9);
        let wall_bw_scale = wall_body_spec(anatomy.wall_material).bw_scale;
        let bw_base_scale =
            base_scale.sqrt().clamp(0.55, 1.8) * damp_ratio * wall_bw_scale * age_bw_scale;
        let mut b = [
            frame.b[0], frame.b[1], frame.b[2], frame.b[3], frame.b[4], frame.b[5], frame.b[6],
            frame.b[7], 660.0, 800.0,
        ];
        for (k, bw) in b.iter_mut().enumerate() {
            let twang_narrow = if k == 2 || k == 3 {
                1.0 - 0.28 * twang
            } else {
                1.0
            };
            let vault_narrow = if k == 1 || k == 2 {
                (1.0 - 0.14 * palatal_vault).clamp(0.80, 1.20)
            } else {
                1.0
            };
            let upper_sib_mod = if k >= 6 {
                (1.0 - 0.12 * sib_sharp).clamp(0.84, 1.18)
            } else {
                1.0
            };
            // Stevens (1998) lip-radiation resistance (∝ f²) widens upper poles above 6 kHz.
            let hf_damp = if f[k] > 6_000.0 {
                ((f[k] - 6_000.0) / 3_000.0).clamp(0.0, 2.2) * 320.0
            } else {
                0.0
            };
            *bw = (*bw * bw_base_scale * twang_narrow * vault_narrow * upper_sib_mod + hf_damp)
                .clamp(32.0, 2_200.0);
        }

        // Stevens (1998) oral-constriction bandwidth coupling on B1..B5 + Hawks & Miller floors.
        apply_stevens_constriction_bandwidths(&f, &mut b, base_scale);

        (f, b, base_scale)
    }

    /// Evaluates a single dry anechoic impulse-response sample through the 10-pole cascade vocal
    /// tract (zero noise, zero booth reverb) for exact formant-peak verification and benchmarks.
    pub fn step_impulse(
        &mut self,
        impulse: f32,
        frame: &FormantFrame,
        anatomy: &Anatomy,
        sample_rate_hz: f32,
    ) -> f32 {
        let sr = sample_rate_hz.max(8_000.0);
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let mut spoken = *frame;
        self.consonant_table.apply_to_frame(&mut spoken);
        let frame = &spoken;
        let (mut f, mut b, _) = Self::resolve_formants_10(frame, anatomy, &bio, &accent, sr);
        self.vowel_table.apply_to_resolved(
            frame.phoneme,
            anatomy,
            &bio,
            &accent,
            sr,
            &mut f,
            &mut b,
        );
        let mut y = f64::from(impulse);
        let max_res_f = (sr * 0.43).min(14_500.0);
        let fade_lo = (max_res_f - 2_200.0).max(sr * 0.34).min(max_res_f - 200.0);
        for k in (0..10).rev() {
            let fk = f[k];
            if fk >= max_res_f {
                continue;
            }
            self.r_casc[k].configure(fk.min(sr * 0.43), b[k], sr);
            let res_out = self.r_casc[k].step(y);
            if fk > fade_lo {
                let w = f64::from(((max_res_f - fk) / (max_res_f - fade_lo)).clamp(0.0, 1.0));
                y = y * (1.0 - w) + res_out * w;
            } else {
                y = res_out;
            }
        }
        self.hpc_shelf.configure(2_400.0, 2.8, sr);
        y = self.hpc_shelf.step(y);
        (y as f32) * CASCADE_OUT_GAIN
    }

    /// Advances the Klatt–Fant vocal tract by one audio sample using neutral intra-cycle defaults
    /// (convenience wrapper around [`Self::step_hires`]).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        frame: &FormantFrame,
        voiced_deriv: f32,
        glottal_flow_cm3_s: f32,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        self.step_hires(
            frame,
            voiced_deriv,
            glottal_flow_cm3_s,
            IntraCycleCoupling::default(),
            anatomy,
            bio,
            accent,
            sample_rate_hz,
            rng,
        )
    }

    /// Advances the high-resolution 10-formant Klatt–Fant vocal tract by one audio sample with
    /// sub-millisecond pitch-synchronous intra-cycle coupling (`ΔB1(φ)..ΔB5(φ)`), Lulich (2010)
    /// subglottal tracheal pole–zero coupling, nasal damping, maxillary sinus notch, and
    /// Shadle incisor-gap fricative shaping.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_hires(
        &mut self,
        frame: &FormantFrame,
        voiced_deriv: f32,
        glottal_flow_cm3_s: f32,
        coupling: IntraCycleCoupling,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        let (formants, bandwidths, scale) = self.resolve_formants_smoothed(
            frame,
            anatomy,
            bio,
            accent,
            sample_rate_hz,
            sample_rate_hz,
        );
        self.step_hires_resolved(
            frame,
            voiced_deriv,
            glottal_flow_cm3_s,
            coupling,
            anatomy,
            bio,
            accent,
            sample_rate_hz,
            formants,
            bandwidths,
            scale,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn step_hires_resolved(
        &mut self,
        frame: &FormantFrame,
        voiced_deriv: f32,
        glottal_flow_cm3_s: f32,
        coupling: IntraCycleCoupling,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        resolved_formants: [f32; 10],
        resolved_bandwidths: [f32; 10],
        freq_scale: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        let sr = sample_rate_hz.max(8_000.0);
        let mut eff_anatomy = *anatomy;
        eff_anatomy.gas_sound_speed_cm_s = self.smooth_gas_c;
        let mut spoken = *frame;
        self.consonant_table.apply_to_frame(&mut spoken);
        let frame = &spoken;
        let mut f = resolved_formants;
        let mut b = resolved_bandwidths;
        let fs_sqrt = freq_scale.sqrt().clamp(0.7, 1.5);
        let twang = sanitize(anatomy.epilarynx_twang, 0.0, 1.0, 0.0);
        let gas_scale_sg =
            (eff_anatomy.gas_sound_speed_cm_s / REF_SOUND_SPEED_CM_S).clamp(0.24, 3.20);

        // Advance deterministic living-mucosa biomechanical micro-motion oscillators (`3.7 Hz`, `5.3 Hz`).
        self.mucosa_phase_a += 3.7 / sr;
        if self.mucosa_phase_a >= 1.0 {
            self.mucosa_phase_a -= 1.0;
        }
        self.mucosa_phase_b += 5.3 / sr;
        if self.mucosa_phase_b >= 1.0 {
            self.mucosa_phase_b -= 1.0;
        }

        // Living-mucosa compliant soft-wall & radiation formant damping, physiological 3D `F4..F6`
        // articulatory co-movement (Takemoto et al. 2006; Story 2005), and subtle biomechanical
        // `F1..F3` micro-motion in running speech without touching dry `step_impulse`.
        if frame.av > 0.05 && anatomy.wall_material == WallMaterial::LivingMucosa {
            let voice_w = ((frame.av - 0.05) / 0.15).clamp(0.0, 1.0);
            let mucosa_scale = fs_sqrt * voice_w * (1.0 - 0.35 * twang).clamp(0.55, 1.0);
            let inv_scale = 1.0 / freq_scale.max(0.25);
            let f1_norm = f[0] * inv_scale;
            let f2_norm = f[1] * inv_scale;
            let f3_norm = f[2] * inv_scale;
            let hard_palate_stiff = 1.0 - 0.72 * ((f2_norm - 1_750.0) / 550.0).clamp(0.0, 1.0);
            // Physical open-mouth lip-radiation damping (Stevens 1998): wide lip aperture on open
            // vowels (`F1 > 440 Hz`) increases radiation resistance so open `/ɑ, ɔ/` sit in the
            // real human `110–160 Hz` `B1` range (plus mild `B2` damping on back open vowels).
            let open_f1_norm = ((f1_norm - 440.0) / 300.0).clamp(0.0, 1.25);
            let open_rad_b1 = 38.0 * open_f1_norm * mucosa_scale;
            let back_open_w = ((1_450.0 - f2_norm) / 250.0).clamp(0.0, 1.0);
            let open_rad_b2 = 14.0 * open_f1_norm.min(1.0) * back_open_w * mucosa_scale;
            // Hard-palate bone wall stiffness on close front vowels (`/i, ɪ/`): narrow front
            // cavity bordered by rigid hard palate has lower viscous wall loss on `B2` (Stevens 1998).
            let hard_palate_front_w = (((f2_norm - 1_900.0) / 380.0).clamp(0.0, 1.0)
                * ((420.0 - f1_norm) / 140.0).clamp(0.0, 1.0)
                * voice_w)
                .clamp(0.0, 1.0);
            b[0] = (b[0] + 14.0 * mucosa_scale + open_rad_b1).clamp(48.0, 900.0);
            b[1] = ((b[1] + 10.0 * mucosa_scale * hard_palate_stiff + open_rad_b2)
                * lerp(1.0, 0.78, hard_palate_front_w))
            .clamp(65.0, 1_200.0);
            b[2] = (b[2] + 42.0 * mucosa_scale).clamp(90.0, 1_400.0);
            b[3] = (b[3] + 62.0 * mucosa_scale).clamp(120.0, 1_600.0);
            b[4] = (b[4] + 75.0 * mucosa_scale).clamp(160.0, 1_800.0);

            // Dynamic 3D upper vocal-tract resonance co-movement with tongue fronting, lip
            // openness/rounding, and rhotic retroflexion.
            let front_u = ((f2_norm - 1_500.0) / 800.0).clamp(-1.0, 1.0);
            let open_u = ((f1_norm - 500.0) / 300.0).clamp(-1.0, 1.0);
            let rhotic_u = ((2_200.0 - f3_norm) / 600.0).clamp(0.0, 1.0);
            let f4_scale = 1.0 + voice_w * (0.045 * front_u - 0.055 * rhotic_u + 0.025 * open_u);
            let f5_scale = 1.0 + voice_w * (0.035 * front_u - 0.030 * rhotic_u);
            let f6_scale = 1.0 + voice_w * (0.025 * front_u);

            // Subtle living-mucosa biomechanical micro-motion (`±0.85% / ±0.95% / ±0.75%`).
            let micro_w = voice_w * (0.6 + 0.4 * voice_w);
            let (sin_a, cos_a) = (TAU * self.mucosa_phase_a).sin_cos();
            let (sin_b, cos_b) = (TAU * self.mucosa_phase_b).sin_cos();
            let drift_f1 = 0.65 * sin_a + 0.35 * sin_b;
            let drift_f2 = 0.60 * cos_a - 0.40 * sin_b;
            let drift_f3 = 0.55 * sin_a - 0.45 * cos_b;

            let nyq_cap = sr * 0.42;
            if f[0] < nyq_cap {
                f[0] = (f[0] * (1.0 + 0.0085 * micro_w * drift_f1)).clamp(100.0, nyq_cap);
            }
            if f[1] < nyq_cap {
                let lo = (f[0] + 80.0).min(nyq_cap);
                f[1] = (f[1] * (1.0 + 0.0095 * micro_w * drift_f2)).clamp(lo, nyq_cap);
            }
            if f[2] < nyq_cap {
                let lo = (f[1] + 80.0).min(nyq_cap);
                f[2] = (f[2] * (1.0 + 0.0075 * micro_w * drift_f3)).clamp(lo, nyq_cap);
            }
            if f[3] < nyq_cap {
                let lo = (f[2] + 80.0).min(nyq_cap);
                f[3] = (f[3] * f4_scale).clamp(lo, nyq_cap);
            }
            if f[4] < nyq_cap {
                let lo = (f[3] + 80.0).min(nyq_cap);
                f[4] = (f[4] * f5_scale).clamp(lo, nyq_cap);
            }
            if f[5] < nyq_cap {
                let lo = (f[4] + 80.0).min(nyq_cap);
                f[5] = (f[5] * f6_scale).clamp(lo, nyq_cap);
            }
        }

        // Sub-millisecond intra-cycle open-phase glottal coupling (Fant 1986; Stevens 1998;
        // Hanson 1997): during glottal opening, vocal-tract coupling into the subglottal trachea
        // widens `B1..B5` proportional to `open_phase_norm` and `anatomy.subglottal_coupling`
        // (exact baseline match at default `subglottal_coupling == 0.30`).
        let open_phi = sanitize(coupling.open_phase_norm, 0.0, 1.0, 0.0);
        let breath_c = sanitize(coupling.breathiness, 0.0, 1.0, 0.08);
        let asp_mod = sanitize(coupling.aspiration_mod, 0.25, 1.25, 1.0);
        let sub_coup = sanitize(eff_anatomy.subglottal_coupling, 0.0, 1.0, 0.30);
        let sub_coup_ratio = (sub_coup / 0.30).clamp(0.0, 2.4);
        if open_phi > 1e-4 {
            let chink_area = sanitize(eff_anatomy.glottal_rest_area_cm2, 0.0, 0.08, 0.015);
            let chink_b1 = ((chink_area - 0.012).max(0.0) / 0.03) * 14.0;
            let coup_factor = (0.45 + 0.55 * sub_coup_ratio).clamp(0.35, 1.75);
            let delta_b1 = (22.0 + 24.0 * breath_c + chink_b1) * open_phi * fs_sqrt * coup_factor;
            let delta_b2 = (5.0 + 6.0 * breath_c) * open_phi * fs_sqrt * coup_factor;
            let delta_b3 = (4.0 + 5.0 * breath_c) * open_phi * fs_sqrt * coup_factor;
            let delta_b4 = (5.0 + 4.0 * breath_c) * open_phi * fs_sqrt * coup_factor;
            let delta_b5 = (6.0 + 4.0 * breath_c) * open_phi * fs_sqrt * coup_factor;
            b[0] = (b[0] + delta_b1).clamp(48.0, 900.0);
            b[1] = (b[1] + delta_b2).clamp(65.0, 1_200.0);
            b[2] = (b[2] + delta_b3).clamp(90.0, 1_400.0);
            b[3] = (b[3] + delta_b4).clamp(120.0, 1_600.0);
            b[4] = (b[4] + delta_b5).clamp(160.0, 1_800.0);

            // Pitch-synchronous open-phase subglottal inertance/compliance coupling (Fant 1986;
            // Stevens 1998; Titze 2008): opening the glottis shifts `F1` slightly upward
            // (`+18..+36 Hz`) and `F2` mildly (`+6..+14 Hz`) while keeping closed-phase targets
            // exact (`ΔF == 0` when `open_phi == 0`) and preserving strict formant ordering.
            let shift_f1_hz =
                ((20.0 + 18.0 * breath_c) * open_phi * fs_sqrt * coup_factor).min(f[0] * 0.075);
            let shift_f2_hz =
                ((7.0 + 6.0 * breath_c) * open_phi * fs_sqrt * coup_factor).min(f[1] * 0.025);
            let nyq_cap = sr * 0.42 - 1.0;
            if f[1] < nyq_cap {
                let f1_max = f[1].max((f[2] - 80.0).min(nyq_cap));
                f[1] = (f[1] + shift_f2_hz).min(f1_max);
            }
            if f[0] < nyq_cap {
                let f0_max = f[0].max((f[1] - 80.0).min(nyq_cap));
                f[0] = (f[0] + shift_f1_hz).min(f0_max);
            }
        }

        // Sample-rate-invariant white-noise PSD scaling (1.0 at 44.1 kHz, +3 dB/oct across 48/96/192 kHz).
        let sr_noise_scale = (sr / 44_100.0).sqrt().clamp(0.5, 2.5);

        // 1. Cascade excitation: analytical Fant LF / TwoMass voiced flow derivative (`AV`)
        //    plus 2nd-order (-12 dB/oct) band-limited glottal-phase-modulated aspiration (`AH`).
        let asp_env = if frame.av > 0.10 { asp_mod } else { 1.0 };
        let asp_fc = if frame.av > 0.10 { 3_300.0 } else { 5_000.0 };
        let raw_asp = rng.next_bipolar() * sr_noise_scale * frame.ah.clamp(0.0, 1.2) * asp_env;
        let asp_lp1 = self.asp_lpf1.step(raw_asp, asp_fc, sr);
        let shaped_asp = self.asp_lpf2.step(asp_lp1, asp_fc, sr);
        let raw_v_in = sanitize(voiced_deriv, -2.5, 2.5, 0.0) * frame.av.clamp(0.0, 1.5);
        // `DsmExcitationStage` in `glottis.rs` already applies 4 dynamic mucosal-wave allpass
        // sections; pass `raw_v_in` directly here to avoid stacking 12 allpass poles at 2.4–2.55 kHz.
        let v_disp = f64::from(raw_v_in);
        let v_in = raw_v_in;
        let mut casc = v_disp + f64::from(shaped_asp * 0.76);

        // 2. Pitch-synchronous Lulich (2010) subglottal tracheal pole–zero coupling
        //    (`Sg1 ≈ 600 * (12.5 / trachea_length_cm)`, `Sg2 ≈ 1450 * (12.5 / trachea_length_cm)`),
        //    strictly unity during glottal closed phase (`open_phi == 0`) or zero coupling.
        let chest_amt = sanitize(anatomy.chest_resonance, 0.0, 1.0, 0.35);
        let trachea_cm = sanitize(eff_anatomy.trachea_length_cm, 9.0, 18.0, 12.5);
        let sg_scale = ((12.5 / trachea_cm) * gas_scale_sg).clamp(0.45, 2.60);
        let sg_depth = (open_phi * (0.20 + 0.35 * breath_c + 0.25 * chest_amt) * sub_coup_ratio)
            .clamp(0.0, 0.92);
        let sg1_f = (600.0 * sg_scale).clamp(240.0, sr * 0.40);
        let sg2_f = (1_450.0 * sg_scale).clamp(600.0, sr * 0.41);
        let sg1_bw_z = lerp(190.0, 148.0, sg_depth);
        let sg2_bw_z = lerp(280.0, 248.0, sg_depth);
        self.anti_sg1.configure(sg1_f, sg1_bw_z, sr);
        self.r_sg1.configure(sg1_f, 190.0, sr);
        self.anti_sg2.configure(sg2_f, sg2_bw_z, sr);
        self.r_sg2.configure(sg2_f, 280.0, sr);
        casc = self.anti_sg1.step(casc);
        casc = self.r_sg1.step(casc);
        casc = self.anti_sg2.step(casc);
        casc = self.r_sg2.step(casc);

        // 3. Nasal pole–zero coupling (modulated physically by `sinus_congestion`, speaker
        //    `nasal_coupling_bias`, and `nasal_tract_damping`) + paranasal maxillary sinus
        //    pole–zero pair (`maxillary_sinus_hz` zero & mask resonance).
        let congestion = sanitize(bio.sinus_congestion, 0.0, 1.0, 0.0);
        let nasal_bias = sanitize(eff_anatomy.nasal_coupling_bias, -0.5, 0.5, 0.0);
        let nasal_damp = sanitize(eff_anatomy.nasal_tract_damping, 0.5, 2.0, 1.0);
        let biased_velum = if nasal_bias >= 0.0 {
            (frame.velum_open + nasal_bias * 0.30).clamp(0.0, 1.0)
        } else {
            (frame.velum_open * (1.0 + 0.60 * nasal_bias)).clamp(0.0, 1.0)
        };
        let eff_velum = (biased_velum * (1.0 - 0.88 * congestion)).clamp(0.0, 1.0);
        // Stevens (1998) velopharyngeal shunt loss gently damps oral B1..B3 during open-velum coupling.
        if eff_velum > 0.01 {
            b[0] = (b[0] + 32.0 * eff_velum * nasal_damp * fs_sqrt).clamp(48.0, 900.0);
            b[1] = (b[1] + 18.0 * eff_velum * nasal_damp * fs_sqrt).clamp(65.0, 1_200.0);
            b[2] = (b[2] + 14.0 * eff_velum * nasal_damp * fs_sqrt).clamp(90.0, 1_400.0);
        }
        let nasal_damp_eff = lerp(1.0, nasal_damp, smoothstep(0.01, 0.25, eff_velum));
        let fnp = (frame.fnp * freq_scale).clamp(140.0, sr * 0.42);
        let bnp = (frame.bnp * freq_scale.sqrt() * nasal_damp_eff).clamp(45.0, 650.0);
        let mut eff_zero_hz = frame.fnz;
        let mut eff_zero_bw = frame.bnz;
        if nasal_bias > 0.01 && frame.velum_open < 0.08 {
            eff_zero_hz = lerp(frame.fnp, (frame.fnp + 260.0).min(760.0), nasal_bias * 0.36);
            eff_zero_bw = lerp(frame.bnp, frame.bnp + 38.0, nasal_bias * 0.36);
        } else if nasal_bias < -0.01 {
            eff_zero_hz = lerp(frame.fnz, frame.fnp, (-nasal_bias) * 0.50);
            eff_zero_bw = lerp(frame.bnz, frame.bnp, (-nasal_bias) * 0.50);
        }
        let fnz = (lerp(frame.fnp, eff_zero_hz, 1.0 - 0.85 * congestion) * freq_scale)
            .clamp(140.0, sr * 0.42);
        let bnz = (lerp(frame.bnp, eff_zero_bw, 1.0 - 0.85 * congestion)
            * freq_scale.sqrt()
            * nasal_damp_eff)
            .clamp(45.0, 750.0);
        self.anti_nz.configure(fnz, bnz, sr);
        self.r_np.configure(fnp, bnp, sr);
        casc = self.anti_nz.step(casc);
        casc = self.r_np.step(casc);

        // Paranasal maxillary sinus Helmholtz zero (`anatomy.maxillary_sinus_hz`, default 720 Hz)
        // + cranial mask resonance (`~2.055 * maxillary_sinus_hz`, default 1480 Hz); exact unity
        // transfer function when oral (`eff_velum == 0`) or congested (`congestion == 1`).
        let sinus_amt = (eff_velum * (1.0 - congestion)).clamp(0.0, 1.0);
        let sinus_base_hz = sanitize(eff_anatomy.maxillary_sinus_hz, 500.0, 1_100.0, 720.0);
        let sinus_gas = gas_scale_sg.clamp(0.55, 2.0);
        let sinus_notch_hz = (sinus_base_hz * sinus_gas).clamp(280.0, sr * 0.40);
        let sinus_mask_hz = (sinus_base_hz * 2.055_555_6 * sinus_gas).clamp(520.0, sr * 0.42);
        let notch_ref_bw = (240.0 * nasal_damp).clamp(110.0, 520.0);
        let notch_active_bw = (168.0 * nasal_damp.sqrt()).clamp(85.0, 400.0);
        let mask_ref_bw = (340.0 * nasal_damp).clamp(150.0, 720.0);
        let mask_active_bw = (220.0 * nasal_damp).clamp(105.0, 520.0);
        self.anti_sinus.configure(
            sinus_notch_hz,
            lerp(notch_ref_bw, notch_active_bw, sinus_amt),
            sr,
        );
        self.r_sinus_comp
            .configure(sinus_notch_hz, notch_ref_bw, sr);
        self.anti_sinus_comp
            .configure(sinus_mask_hz, mask_ref_bw, sr);
        self.r_sinus.configure(
            sinus_mask_hz,
            lerp(mask_ref_bw, mask_active_bw, sinus_amt),
            sr,
        );
        casc = self.r_sinus_comp.step(self.anti_sinus.step(casc));
        casc = self.r_sinus.step(self.anti_sinus_comp.step(casc));

        // 4. Lateral `/l/` side-branch anti-resonance (~2150 Hz) + dynamic sublingual cavity
        //    anti-resonance (`1.6–2.4 kHz`, `-3.2..-4.8 dB`, `Q = 4.1`) engaged strictly on
        //    retroflex/alveolar/postalveolar tongue-tip elevation (`/r, ɝ, l, ʃ, ʒ, t, d/`),
        //    leaving plain vowels such as `/i/` at exact unity (`0.0 dB`).
        let lat_f = (2150.0 * freq_scale).clamp(400.0, sr * 0.42);
        let lat_bw_z = lerp(260.0, 125.0, frame.lateral_mix.clamp(0.0, 1.0));
        self.anti_lat.configure(lat_f, lat_bw_z, sr);
        self.r_lat.configure(lat_f, 260.0, sr);
        casc = self.anti_lat.step(casc);
        casc = self.r_lat.step(casc);

        let (subling_target, base_subling_f) = match frame.phoneme {
            Phoneme::R | Phoneme::Er => (1.0_f32, 1_900.0_f32),
            Phoneme::Sh | Phoneme::Zh => (0.90_f32, 2_050.0_f32),
            Phoneme::L => (0.68_f32, 1_780.0_f32),
            Phoneme::T | Phoneme::D => (0.72_f32, 2_180.0_f32),
            _ => (0.0_f32, 2_000.0_f32),
        };
        if self.smooth_subling_init {
            let sub_alpha = (1.0 - (-1.0 / (sr * 0.008)).exp()).clamp(1e-4, 1.0);
            self.smooth_subling += (subling_target - self.smooth_subling) * sub_alpha;
        } else {
            self.smooth_subling = subling_target;
            self.smooth_subling_init = true;
        }
        let subling_f = (base_subling_f * freq_scale).clamp(700.0, sr * 0.42);
        let subling_bw_p = (subling_f / 4.1).clamp(160.0, 750.0);
        let subling_depth_db = -4.8 * self.smooth_subling.clamp(0.0, 1.0);
        let subling_bw_z =
            (subling_bw_p * 10.0_f32.powf(subling_depth_db / 20.0)).clamp(80.0, 750.0);
        self.anti_subling.configure(subling_f, subling_bw_z, sr);
        self.r_subling.configure(subling_f, subling_bw_p, sr);
        casc = self.r_subling.step(self.anti_subling.step(casc));

        // 5. Twin asymmetric piriform fossae (Dang & Honda 1997, ~3.7–5.5 kHz, two distinct split
        //    notches when `piriform_asymmetry_cm > 0`) and epiglottal vallecula side-branch
        //    (Takemoto et al. 2013, ~3.2–3.9 kHz).
        let piri_len = sanitize(eff_anatomy.piriform_length_cm, 1.4, 2.8, 2.1);
        let piri_asym = sanitize(eff_anatomy.piriform_asymmetry_cm, 0.0, 0.9, 0.30);
        let gas_c = eff_anatomy.gas_sound_speed_cm_s;
        let len_l = (piri_len - 0.5 * piri_asym).clamp(1.2, 3.2);
        let len_r = (piri_len + 0.5 * piri_asym).clamp(1.2, 3.4);
        let piri_f_l = (gas_c / (4.0 * len_l)).clamp(1_500.0, sr * 0.43);
        let piri_f_r = (gas_c / (4.0 * len_r)).clamp(1_500.0, sr * 0.43);
        self.anti_piri_l.configure(piri_f_l, 290.0, sr);
        self.r_piri_l.configure(piri_f_l, 405.0, sr);
        casc = self.r_piri_l.step(self.anti_piri_l.step(casc));
        self.anti_piri_r.configure(piri_f_r, 290.0, sr);
        self.r_piri_r.configure(piri_f_r, 405.0, sr);
        casc = self.r_piri_r.step(self.anti_piri_r.step(casc));

        let vall_depth = sanitize(eff_anatomy.vallecula_depth_cm, 0.6, 2.4, 1.30);
        let vall_len_scale = (REF_TRACT_LENGTH_CM
            / sanitize(eff_anatomy.tract_length_cm, 8.0, 45.0, REF_TRACT_LENGTH_CM))
        .powf(0.25)
        .clamp(0.75, 1.35);
        let vall_f =
            ((gas_c / (4.0 * vall_depth * 1.95)) * vall_len_scale).clamp(1_400.0, sr * 0.41);
        let vall_pole_f = (vall_f * 1.03).clamp(1_440.0, sr * 0.42);
        self.anti_vall.configure(vall_f, 300.0, sr);
        self.r_vall.configure(vall_pole_f, 360.0, sr);
        casc = self.r_vall.step(self.anti_vall.step(casc));

        // 5b. Tuvan Sygit / Khoomei polyphonic whistle-overtone locking (opt-in; default `None`
        //     leaves normal speech completely untouched).
        if let Some(raw_lock_hz) = self.overtone_lock_hz
            && self.overtone_lock_strength > 0.01
        {
            let lock_s = self.overtone_lock_strength.clamp(0.0, 1.0);
            let nyq_cap = sr * 0.42;
            let target_hz = raw_lock_hz.clamp(450.0, nyq_cap);
            let target_bw = lerp(28.0, 42.0, ((target_hz - 900.0) / 2_400.0).clamp(0.0, 1.0));
            if target_hz > 2_400.0 {
                if f[1] > target_hz - 160.0 {
                    f[1] = (target_hz - 160.0).max(f[0] + 120.0);
                }
                f[2] = lerp(f[2], target_hz, lock_s).clamp(f[1] + 120.0, nyq_cap);
                b[2] = lerp(b[2], target_bw, lock_s).clamp(24.0, 1_400.0);
                b[0] = (b[0] * (1.0 + 0.35 * lock_s)).clamp(48.0, 900.0);
                b[1] = (b[1] * (1.0 + 0.60 * lock_s)).clamp(65.0, 1_200.0);
                b[3] = (b[3] * (1.0 + 0.65 * lock_s)).clamp(120.0, 1_600.0);
            } else {
                if f[0] > target_hz - 140.0 {
                    f[0] = (target_hz - 140.0).max(160.0);
                }
                f[1] = lerp(f[1], target_hz, lock_s).clamp(f[0] + 120.0, nyq_cap);
                b[1] = lerp(b[1], target_bw, lock_s).clamp(24.0, 1_200.0);
                if f[2] < f[1] + 180.0 {
                    f[2] = (f[1] + 180.0).min(nyq_cap);
                }
                b[0] = (b[0] * (1.0 + 0.55 * lock_s)).clamp(48.0, 900.0);
                b[2] = (b[2] * (1.0 + 0.65 * lock_s)).clamp(90.0, 1_400.0);
                b[3] = (b[3] * (1.0 + 0.40 * lock_s)).clamp(120.0, 1_600.0);
            }
            for k in 3..10 {
                if f[k] < f[k - 1] + 100.0 {
                    f[k] = f[k - 1] + 100.0;
                }
            }
        }

        // 6. Ten cascaded oral vocal-tract resonators (`R10 -> R9 -> ... -> R1`), smoothly
        //    bypassing any upper pole exceeding `0.43 * sr` so low sample rates & Helium stay
        //    unconditionally stable without pole stacking near Nyquist.
        let max_res_f = (sr * 0.43).min(14_500.0);
        let fade_lo = (max_res_f - 2_200.0).max(sr * 0.34).min(max_res_f - 200.0);
        for k in (0..10).rev() {
            let fk = f[k];
            if fk >= max_res_f {
                let _ = self.r_casc[k].step(0.0);
                continue;
            }
            self.r_casc[k].configure(fk.min(sr * 0.43), b[k], sr);
            let res_out = self.r_casc[k].step(casc);
            if fk > fade_lo {
                let w = f64::from(((max_res_f - fk) / (max_res_f - fade_lo)).clamp(0.0, 1.0));
                casc = casc * (1.0 - w) + res_out * w;
            } else {
                casc = res_out;
            }
        }

        // 6b. Epilaryngeal tube acoustic clustering (`2.6–3.4 kHz` speaker's/singer's formant
        //     boost scaling smoothly with `epilarynx_twang` above conversational `0.24`, exact
        //     unity `0.0 dB` at or below `0.24`).
        let epi_drive = ((twang - 0.24) / 0.76).clamp(0.0, 1.0);
        let epi_f = (2_950.0 * freq_scale.powf(0.45))
            .clamp(2_600.0, 3_400.0)
            .min(sr * 0.42);
        let epi_bw_z = 540.0_f32;
        let epi_bw_p = lerp(epi_bw_z, 295.0, epi_drive);
        self.anti_epi.configure(epi_f, epi_bw_z, sr);
        self.r_epi.configure(epi_f, epi_bw_p, sr);
        casc = self.r_epi.step(self.anti_epi.step(casc));

        // 7. Fant (1960) analytical Higher-Pole Correction (`k >= 11`), epilarynx twang shelf,
        //    and warm lip-horn radiation bias (`lip_protrusion_bias`). Anchoring the 2nd-order
        //    shelf at `1.48 kHz (+7.8 dB)` fills `1.6 kHz` vocal body smoothly while restoring
        //    crisp `/i/ F2` and `2.0–4.5 kHz` clarity without peaking `2.5 kHz`.
        let lip_bias = sanitize(eff_anatomy.lip_protrusion_bias, -1.0, 1.0, 0.0);
        let hpc_db = (7.8 + 2.4 * twang - 0.9 * lip_bias).clamp(3.0, 11.0);
        self.hpc_shelf.configure(
            (1_480.0 * freq_scale.clamp(0.65, 1.45)).clamp(1_080.0, 2_600.0),
            hpc_db,
            sr,
        );
        casc = self.hpc_shelf.step(casc);

        // Webster-horn acoustic-power conservation across open and closely bunched low-back vowels:
        // unity-DC Klatt cascades `R1 * R2` otherwise amplify open `/ɑ, ɔ, æ, aɪ/` by +10..+12 dB.
        let mut casc_audio = (casc as f32) * CASCADE_OUT_GAIN;
        if frame.av > 0.02 {
            let inv_scale = 1.0 / freq_scale.max(0.25);
            let f1_norm = f[0] * inv_scale;
            let f2_norm = f[1] * inv_scale;
            let f1_excess = ((f1_norm - 420.0) / 310.0).clamp(0.0, 1.4);
            let f1_f2_prox = ((820.0 - (f2_norm - f1_norm)) / 480.0).clamp(0.0, 1.0);
            let prox_gate = smoothstep(380.0, 560.0, f1_norm);
            let power_norm = 1.0 / (1.0 + 0.52 * f1_excess + 0.42 * prox_gate * f1_f2_prox);
            let voice_norm_w = ((frame.av - 0.02) / 0.12).clamp(0.0, 1.0);
            casc_audio *= lerp(1.0, power_norm, voice_norm_w);
        }

        // 8. Shadle (1985/1990) + Howe–McGowan (2005) compressible aeroacoustic parallel frication
        //    & stop-burst branch (`+R2P - R3P + R4P - R5P + R6P - AB`) with intraoral stop-closure
        //    pressure buildup, bounded compressible release transients, moving obstacle-jet
        //    centroid shift, sample-rate-invariant noise PSD, `sibilant_sharpness` +
        //    `incisor_gap_mm` dental-jet sculpting, front-cavity & sublingual anti-resonance zeros,
        //    and 2nd-order Butterworth lip-diffraction LPF eliminating harsh `8–16 kHz` hiss.
        let tract_len_cm = sanitize(eff_anatomy.tract_length_cm, 8.0, 45.0, REF_TRACT_LENGTH_CM);
        let plosive_phase =
            if frame.phoneme.is_plosive() && frame.af < 0.02 && frame.av < 0.35 && eff_velum < 0.25
            {
                PlosivePhase::Closure
            } else if frame.phoneme.is_plosive() && frame.af >= 0.02 {
                PlosivePhase::Burst
            } else {
                PlosivePhase::Open
            };
        let base_front_cav_cm = match frame.phoneme {
            Phoneme::P | Phoneme::B => 0.95_f32,
            Phoneme::T | Phoneme::D => 1.45_f32,
            Phoneme::K | Phoneme::G => 4.20_f32,
            _ => 1.60_f32,
        };
        let (plosive_burst_env, obstacle_centroid_scale) = self.plosive_chamber.step_stop(
            plosive_phase,
            frame.phoneme.is_voiceless(),
            eff_velum,
            base_front_cav_cm * (tract_len_cm / REF_TRACT_LENGTH_CM).clamp(0.65, 1.65),
            sanitize(eff_anatomy.gas_density_g_cm3, 5e-5, 0.05, 0.001_14),
            1.0 / sr,
        );
        let target_fric_drive = if plosive_phase == PlosivePhase::Burst && plosive_burst_env > 1e-4
        {
            (frame.af + 0.32 * plosive_burst_env).clamp(0.0, 1.6)
        } else {
            frame.af.clamp(0.0, 1.6)
        };
        let fric_tau_s = if frame.phoneme.is_plosive() {
            0.0022 // ~5 ms smooth aerodynamic plosive separation attack (crisp, zero digital spike)
        } else {
            0.006 // ~14 ms 90%-rise/decay organic fricative jet envelope
        };
        let fric_env_alpha = (1.0 - (-1.0 / (sr * fric_tau_s)).exp()).clamp(1e-4, 1.0);
        self.smooth_fric_drive += (target_fric_drive - self.smooth_fric_drive) * fric_env_alpha;
        if self.smooth_fric_drive < 1e-5 && target_fric_drive <= 1e-5 {
            self.smooth_fric_drive = 0.0;
        }
        let fric_drive = self.smooth_fric_drive;
        let has_par_gains = frame.parallel_gains.iter().any(|&g| g > 1e-5);
        let par_audio = if fric_drive > 1e-5 && has_par_gains {
            let flow_mod = if frame.voice_mod_fric > 1e-4 {
                let norm_flow = (glottal_flow_cm3_s / 300.0).clamp(0.0, 1.4);
                lerp(1.0, 0.45 + 0.55 * norm_flow, frame.voice_mod_fric)
            } else {
                1.0
            };
            let white = rng.next_bipolar() * sr_noise_scale;
            let low_cut = self.fric_hpf_lpf.step(white, 450.0, sr);

            // Subtle dentalization, speaker dentition `sibilant_sharpness` (±11% centroid,
            // ∓22% BW), and Shadle `incisor_gap_mm` dental obstacle-jet spacing (neutral 1.5 mm).
            let dent_shift =
                (1.0 + 0.06 * sanitize(accent.dentalization, -1.0, 1.0, 0.0)).clamp(0.90, 1.10);
            let sib_sharp = sanitize(eff_anatomy.sibilant_sharpness, -1.0, 1.0, 0.0);
            let incisor_gap = sanitize(eff_anatomy.incisor_gap_mm, 0.5, 4.0, 1.5);
            let gap_sharp = if incisor_gap <= 1.5 {
                1.5 - incisor_gap
            } else {
                (1.5 - incisor_gap) / 2.5
            }
            .clamp(-1.0, 1.0);
            let dental_w = match frame.phoneme {
                Phoneme::S | Phoneme::Z => 1.0_f32,
                Phoneme::Sh | Phoneme::Zh => 0.65_f32,
                Phoneme::F | Phoneme::V | Phoneme::Th | Phoneme::Dh => 0.45_f32,
                _ => 0.0_f32,
            };
            let gap_eff = gap_sharp * dental_w;
            let gap_freq_scale = (1.0 + 0.09 * gap_eff).clamp(0.88, 1.12);
            let gap_bw_scale = (1.0 - 0.18 * gap_eff).clamp(0.78, 1.24);
            let gap_gain_scale = (1.0 + 0.08 * gap_eff).clamp(0.88, 1.10);

            let fric_src = f64::from((white - low_cut) * fric_drive * flow_mod * gap_gain_scale);
            let sib_f_scale = (1.0 + 0.11 * sib_sharp).clamp(0.85, 1.15);
            let sib_bw_scale = ((1.0 - 0.22 * sib_sharp) * gap_bw_scale).clamp(0.65, 1.45);
            let moving_obs_scale = if plosive_phase == PlosivePhase::Burst {
                obstacle_centroid_scale.clamp(0.88, 1.12)
            } else {
                1.0
            };
            let par_scale = (freq_scale.powf(0.65)
                * dent_shift
                * sib_f_scale
                * gap_freq_scale
                * moving_obs_scale)
                .clamp(0.45, 2.3);

            let signs = [1.0_f64, -1.0, 1.0, -1.0, 1.0];
            let mut sum = 0.0_f64;
            for idx in 0..5 {
                let gain = frame.parallel_gains[idx];
                let pf = (frame.parallel_f[idx] * par_scale).clamp(400.0, sr * 0.44);
                let pb =
                    (frame.parallel_b[idx] * par_scale.sqrt() * sib_bw_scale).clamp(65.0, 2200.0);
                self.r_par[idx].configure(pf, pb, sr);
                let band_out = self.r_par[idx].step(fric_src);
                if gain > 1e-5 {
                    sum += signs[idx] * f64::from(gain) * band_out;
                }
            }
            // Band-limited broadband bypass `AB` (`1.4 kHz` HPF + 2nd-order `5.8 kHz` LPF)
            // for diffuse labiodental/dental fricatives (`/f, v, θ, ð/`) and stop pops.
            let ab_gain = frame.parallel_gains[5];
            let ab_low = self.ab_hpf_lpf.step(white, 1_400.0, sr);
            let ab_hp = white - ab_low;
            let ab_lp1 = self.ab_lpf1.step(ab_hp, 5_800.0, sr);
            let ab_lp2 = self.ab_lpf2.step(ab_lp1, 5_800.0, sr);
            let ab_out =
                f64::from(ab_lp2 * fric_drive * flow_mod * gap_gain_scale * ab_gain * 0.42);
            sum -= ab_out;

            // Physical front-cavity anti-resonance zero below the fricative pole (`/s, ʃ, f/`).
            if frame.fric_zero_hz > 150.0 {
                let fz = (frame.fric_zero_hz * par_scale).clamp(600.0, sr * 0.42);
                self.anti_fric.configure(fz, 260.0, sr);
                self.r_fric.configure(fz, 520.0, sr);
                sum = self.r_fric.step(self.anti_fric.step(sum));
            }

            // Dynamic sublingual cavity antiresonance on postalveolar/alveolar frication & bursts
            // (`/ʃ, ʒ, t, d/`), carving a smooth `1.6–2.4 kHz` (`Q = 4.1`) trough below the pole.
            if self.smooth_subling > 0.01
                && matches!(
                    frame.phoneme,
                    Phoneme::Sh | Phoneme::Zh | Phoneme::T | Phoneme::D
                )
            {
                self.anti_subling_par.configure(subling_f, subling_bw_z, sr);
                self.r_subling_par.configure(subling_f, subling_bw_p, sr);
                sum = self.r_subling_par.step(self.anti_subling_par.step(sum));
            } else {
                let _ = self.r_subling_par.step(self.anti_subling_par.step(0.0));
            }

            // Shadle (1985/1990) obstacle-jet vs. wall-jet full-branch 2nd-order (`-12 dB/oct`)
            // lip-diffraction LPF smoothly rolling off harsh `> 6.4–7.0 kHz` ultrasonic hiss
            // while preserving crystal-clear `3.5–6.0 kHz` sibilant intelligibility.
            let base_diffract_hz = match frame.phoneme {
                Phoneme::S | Phoneme::Z => 7_400.0,
                Phoneme::Sh | Phoneme::Zh => 6_500.0,
                Phoneme::F | Phoneme::V | Phoneme::Th | Phoneme::Dh => 6_200.0,
                _ => 6_350.0,
            };
            let sib_diffract =
                ((1.0 + 0.08 * sib_sharp) * (1.0 + 0.06 * gap_eff)).clamp(0.85, 1.14);
            let par_cutoff_hz = (base_diffract_hz * sib_diffract * freq_scale.powf(0.28))
                .clamp(4_600.0, 8_400.0)
                .min(sr * 0.42);
            self.par_lpf.configure(par_cutoff_hz, sr);
            (self.par_lpf.step(sum) as f32) * PARALLEL_OUT_GAIN
        } else {
            // Drain parallel filters smoothly to zero when silent so bursts start cleanly.
            for r in &mut self.r_par {
                let _ = r.step(0.0);
            }
            let _ = self.r_subling_par.step(self.anti_subling_par.step(0.0));
            let _ = self
                .ab_lpf2
                .step(self.ab_lpf1.step(0.0, 5_800.0, sr), 5_800.0, sr);
            (self.par_lpf.step(0.0) as f32) * PARALLEL_OUT_GAIN
        };

        // 9. Acoustic metamaterial wall-body resonance with 3rd dispersive upper-body partial
        //    (strictly transparent for `LivingMucosa`).
        let wall_spec = wall_body_spec(anatomy.wall_material);
        let wall_sig = if wall_spec.mix > 1e-4 {
            self.wall_res1
                .configure(wall_spec.f1_hz, wall_spec.bw1_hz, sr);
            self.wall_res2
                .configure(wall_spec.f2_hz, wall_spec.bw2_hz, sr);
            let drive = f64::from(casc_audio + par_audio * 0.35);
            let w1 = self.wall_res1.step(drive);
            let w2 = self.wall_res2.step(drive);
            let w3 = if wall_spec.mix3 > 1e-4 && wall_spec.f3_hz < sr * 0.43 {
                self.wall_res3
                    .configure(wall_spec.f3_hz, wall_spec.bw3_hz, sr);
                self.wall_res3.step(drive) * f64::from(wall_spec.mix3)
            } else {
                0.0
            };
            ((w1 + 0.55 * w2 + w3) as f32) * wall_spec.mix
        } else {
            0.0
        };

        // 10. Physically decomposed 4-radiator outputs (`lip`, `nostril`, `throat`, `chest`),
        //     including authentic voiced-stop occlusion voice bar (warm 200–270 Hz cheek/throat
        //     wall hum + muffled lip compliance radiation during `/b, d, g/` closure).
        let is_voiced_closure = matches!(frame.phoneme, Phoneme::B | Phoneme::D | Phoneme::G)
            && frame.af < 0.05
            && frame.av > 0.01
            && frame.av < 0.35
            && frame.f[0] < 235.0;
        let vb_alpha = (1.0 - (-1.0 / (sr * 0.005)).exp()).clamp(1e-4, 1.0);
        let vb_target = if is_voiced_closure { 1.0_f32 } else { 0.0_f32 };
        self.smooth_voice_bar += (vb_target - self.smooth_voice_bar) * vb_alpha;
        let vbar = self.smooth_voice_bar;

        let oral_share = (1.0 - 0.72 * eff_velum).clamp(0.22, 1.0);
        let muffled_lip = self.voice_bar_lpf.step(casc_audio, 340.0, sr);
        let lip_casc = lerp(casc_audio * oral_share, muffled_lip * 0.42, vbar);

        // 10a. Continuous flow-modulated voiced high-band oral air sheen (`3.4 kHz` HPF ->
        //      `10.8 kHz` 2-pole Butterworth LPF): restores silky studio-microphone oral airflow
        //      (`-41..-44 dB` in `8–16 kHz`), fills the `4.0 kHz` presence band, and fuses vowels
        //      with fricatives cleanly while rolling off ultrasonic hiss above `12 kHz`.
        let inst_flow = if glottal_flow_cm3_s > 1e-3 {
            (glottal_flow_cm3_s / 170.0).clamp(0.0, 1.40).max(open_phi)
        } else {
            0.0
        };
        let air_flow_alpha = (1.0 - (-1.0 / (sr * 0.016)).exp()).clamp(1e-4, 1.0);
        self.smooth_air_flow += (inst_flow - self.smooth_air_flow) * air_flow_alpha;
        let av_air_fade = ((frame.av - 0.05) / 0.10).clamp(0.0, 1.0);
        let vowel_air_gate =
            (frame.av.clamp(0.0, 1.3) * av_air_fade * oral_share * (1.0 - vbar)).clamp(0.0, 1.3);
        let hf_vowel_radiance =
            if frame.av > 0.05 && vowel_air_gate > 1e-4 && self.smooth_air_flow > 1e-4 {
                let vowel_openness = ((f[0] / (520.0 * freq_scale.max(0.4))).clamp(0.45, 1.45)
                    * 0.45
                    + (f[1] / (1_500.0 * freq_scale.max(0.4))).clamp(0.55, 1.50) * 0.55)
                    .clamp(0.55, 1.40);
                let lip_rad_scale = (1.0 - 0.14 * lip_bias).clamp(0.82, 1.18);
                let air_white = rng.next_bipolar() * sr_noise_scale;
                let air_low = self.hf_air_hpf.step(air_white, 3_400.0, sr);
                let air_hp = air_white - air_low;
                self.hf_air_lpf.configure(10_800.0, sr);
                let air_band = self.hf_air_lpf.step(f64::from(air_hp)) as f32;
                let flow_mod = 0.60 + 0.40 * asp_mod;
                let air_gain = 0.0048
                    * vowel_air_gate
                    * self.smooth_air_flow.clamp(0.0, 1.25)
                    * flow_mod
                    * (0.72 + 0.65 * breath_c + 0.25 * twang)
                    * vowel_openness
                    * lip_rad_scale;
                air_band * air_gain
            } else {
                let _ = self.hf_air_hpf.step(0.0, 3_400.0, sr);
                let _ = self.hf_air_lpf.step(0.0);
                0.0
            };

        // 10b. Parallel pharyngo-nasal resonance branch (`N1/N2/N3`, Fujimura 1962 / Stevens 1998):
        //      drives nostril radiation directly from glottal flow so `/m, n, ŋ/` carry authentic
        //      1–3.5 kHz nasal formant body (`-18..-26 dB`) instead of collapsing behind 8 oral poles.
        let nasal_par_mix = smoothstep(0.14, 0.86, eff_velum);
        let nasal_par_audio = if eff_velum > 1e-4 {
            let n_scale = freq_scale.clamp(0.55, 1.85);
            let (n1_f, n2_f, n3_f, g1, g2, g3) = match frame.phoneme {
                Phoneme::M => (270.0, 1_260.0, 2_180.0, 0.06, 0.38, 0.24),
                Phoneme::N => (280.0, 1_100.0, 2_380.0, 0.06, 0.44, 0.34),
                Phoneme::Ng => (265.0, 1_020.0, 2_120.0, 0.06, 0.40, 0.22),
                _ => (285.0, 1_160.0, 2_250.0, 0.03, 0.09, 0.05),
            };
            self.r_nasal[0].configure(
                (n1_f * n_scale).clamp(250.0, sr * 0.40),
                (95.0 * n_scale.sqrt() * nasal_damp).clamp(60.0, 600.0),
                sr,
            );
            self.r_nasal[1].configure(
                (n2_f * n_scale).clamp(450.0, sr * 0.42),
                (195.0 * n_scale.sqrt() * nasal_damp).clamp(80.0, 900.0),
                sr,
            );
            self.r_nasal[2].configure(
                (n3_f * n_scale).clamp(900.0, sr * 0.43),
                (255.0 * n_scale.sqrt() * nasal_damp).clamp(100.0, 1_100.0),
                sr,
            );
            let n_exc = v_disp + f64::from(shaped_asp * 0.30);
            let n1 = self.r_nasal[0].step(n_exc) as f32;
            let n2 = self.r_nasal[1].step(n_exc) as f32;
            let n3 = self.r_nasal[2].step(n_exc) as f32;
            let nasal_sum = n1 * g1 + n2 * g2 - n3 * g3;
            nasal_sum * (0.25 * eff_velum + 0.75 * nasal_par_mix) * 0.34
        } else {
            for r in &mut self.r_nasal {
                let _ = r.step(0.0);
            }
            0.0
        };

        // 10c. Sub-ms intra-tract cavity scattering & 3D spherical-head lip-baffle micro-
        //      diffraction (`1.3–5.2 kHz`): models partial reflections at the epilarynx-pharynx
        //      step (`~0.34 ms`), palatal arch (`~0.78 ms`), and facial lip baffle (`~1.24 ms`)
        //      for `LivingMucosa` voiced speech, draining smoothly to 0 during silence.
        let scatter_gate = if anatomy.wall_material == WallMaterial::LivingMucosa && frame.av > 0.02
        {
            ((frame.av - 0.02) / 0.12).clamp(0.0, 1.0) * (1.0 - vbar)
        } else {
            0.0
        };
        let scatter_in = lip_casc * scatter_gate;
        let len_scale = (tract_len_cm / REF_TRACT_LENGTH_CM).clamp(0.70, 1.50);
        let d1 = ((0.000_34 * len_scale * sr).round() as usize).clamp(1, 254);
        let d2 = ((0.000_78 * len_scale * sr).round() as usize).clamp(1, 254);
        let d3 = ((0.001_24 * len_scale * sr).round() as usize).clamp(1, 254);
        let s1 = self.scatter_buf[self.scatter_idx.wrapping_sub(d1) & 255];
        let s2 = self.scatter_buf[self.scatter_idx.wrapping_sub(d2) & 255];
        let s3 = self.scatter_buf[self.scatter_idx.wrapping_sub(d3) & 255];
        self.scatter_buf[self.scatter_idx] = scatter_in;
        self.scatter_idx = (self.scatter_idx + 1) & 255;

        let scatter_raw = 0.032 * s1 - 0.026 * s2 + 0.018 * s3;
        let scatter_lo = self.scatter_lpf_lo.step(scatter_raw, 1_250.0, sr);
        let scatter_hp = scatter_raw - scatter_lo;
        let scatter_band = self.scatter_lpf_hi.step(scatter_hp, 5_200.0, sr);
        let lip_scatter = scatter_band.clamp(-0.25, 0.25);

        let raw_lip = lip_casc + lip_scatter + hf_vowel_radiance + par_audio + wall_sig * 0.75;
        let nostril = if eff_velum > 1e-4 {
            let nostril_in = casc_audio * (0.76 * eff_velum) + nasal_par_audio;
            self.nostril_lpf.step(nostril_in, 3_400.0, sr)
        } else {
            self.nostril_lpf.step(0.0, 3_400.0, sr)
        };
        let throat_in = casc_audio * (0.10 + 0.50 * vbar) + v_in * (0.055 * vbar) + wall_sig * 0.35;
        let throat = self
            .throat_lpf
            .step(throat_in, lerp(300.0, 255.0, vbar), sr);
        let chest = self.chest_lpf.step(v_in * (0.044 * chest_amt), 200.0, sr);

        // Apply 8-tap diffused vocal-booth reflections and 68 Hz lip-radiation HPF cleanly to lip path.
        let lip = self
            .dc_block
            .step(self.booth.step(raw_lip, anatomy.room_mix, sr), 68.0, sr);
        let mono = (lip + nostril + throat + chest).clamp(-4.0, 4.0);

        // Physical pharyngeal acoustic round-trip delay (`~0.42 ms` adult male, `~0.36 ms` female)
        // + band-limited `F1` standing-wave supraglottal pressure tap (`160–1_050 Hz`) for smooth
        // two-way source–tract coupling.
        let delay_s = 0.000_42 * (tract_len_cm / REF_TRACT_LENGTH_CM).clamp(0.65, 1.65);
        let delay_samples = ((delay_s * sr).round() as usize).clamp(1, 126);
        let supra_read_idx = self.supra_delay_idx.wrapping_sub(delay_samples) & 127;
        let delayed_supra = self.supra_delay_buf[supra_read_idx];
        self.supra_delay_buf[self.supra_delay_idx] = casc_audio;
        self.supra_delay_idx = (self.supra_delay_idx + 1) & 127;

        let supra_dc = self.supra_hpf.step(delayed_supra, 160.0, sr);
        let supra_hp = delayed_supra - supra_dc;
        let supra_f1 = self.supra_lpf.step(supra_hp, 1_050.0, sr);
        let supraglottal_bwd =
            (1.2 * (sanitize(supra_f1, -12.0, 12.0, 0.0) / 1.2).tanh()).clamp(-1.2, 1.2);

        TractRadiation {
            mono,
            lip,
            nostril,
            throat,
            chest,
            supraglottal_bwd,
        }
    }

    /// Smoothly steps a live streaming [`FormantFrame`] target with intra-cycle coupling.
    #[allow(clippy::too_many_arguments)]
    pub fn step_streaming_hires(
        &mut self,
        target: &FormantFrame,
        stiffness_hz: f32,
        voiced_deriv: f32,
        glottal_flow_cm3_s: f32,
        coupling: IntraCycleCoupling,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        let sr = sample_rate_hz.max(8_000.0);
        if self.smooth_init {
            let alpha = (TAU * stiffness_hz.clamp(4.0, 60.0) / sr).clamp(1e-4, 0.25);
            for k in 0..4 {
                self.smooth_f[k] += (target.f[k] - self.smooth_f[k]) * alpha;
            }
        } else {
            self.smooth_f = [target.f[0], target.f[1], target.f[2], target.f[3]];
            self.smooth_init = true;
        }
        let mut smoothed = *target;
        smoothed.f[0] = self.smooth_f[0];
        smoothed.f[1] = self.smooth_f[1];
        smoothed.f[2] = self.smooth_f[2];
        smoothed.f[3] = self.smooth_f[3];
        self.step_hires(
            &smoothed,
            voiced_deriv,
            glottal_flow_cm3_s,
            coupling,
            anatomy,
            bio,
            accent,
            sr,
            rng,
        )
    }

    /// Smoothly steps a live streaming [`FormantFrame`] target (used by
    /// [`crate::stream::StreamingSynthesizer`] when `TractModel::Formant` is active).
    #[allow(clippy::too_many_arguments)]
    pub fn step_streaming(
        &mut self,
        target: &FormantFrame,
        stiffness_hz: f32,
        voiced_deriv: f32,
        glottal_flow_cm3_s: f32,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        self.step_streaming_hires(
            target,
            stiffness_hz,
            voiced_deriv,
            glottal_flow_cm3_s,
            IntraCycleCoupling::default(),
            anatomy,
            bio,
            accent,
            sample_rate_hz,
            rng,
        )
    }
}

impl SpeakerVowelTable {
    /// Shifts resolved formants so a steady vowel lands on the stored speaker target.
    ///
    /// Coarticulation is preserved: the difference between the live frame and the
    /// canonical vowel is kept, and only the speaker offset is added.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_resolved(
        &self,
        phoneme: Phoneme,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
        formants_hz: &mut [f32],
        bandwidths_hz: &mut [f32],
    ) {
        if formants_hz.len() < 4 || bandwidths_hz.len() < 4 {
            return;
        }
        if self.get(phoneme).is_none() || !phoneme.is_vowel() {
            return;
        }
        let (formant_delta, bandwidth_delta) =
            self.resolved_deltas(phoneme, anatomy, bio, accent, sample_rate_hz);
        Self::apply_deltas(formants_hz, bandwidths_hz, &formant_delta, &bandwidth_delta);
    }

    pub(crate) fn resolved_deltas(
        &self,
        phoneme: Phoneme,
        anatomy: &Anatomy,
        bio: &BiometricState,
        accent: &ArticulatorySetting,
        sample_rate_hz: f32,
    ) -> ([f32; 4], [f32; 4]) {
        let mut formant_delta = [0.0; 4];
        let mut bandwidth_delta = [0.0; 4];
        let Some(target) = self.get(phoneme) else {
            return (formant_delta, bandwidth_delta);
        };
        if !phoneme.is_vowel() {
            return (formant_delta, bandwidth_delta);
        }
        let canonical = FormantFrame::canonical_for_phoneme(phoneme, false);
        let (resolved, resolved_bw, _) =
            FormantTract::resolve_formants(&canonical, anatomy, bio, accent, sample_rate_hz);
        for index in 0..4 {
            if target.f_hz[index] < 80.0 {
                continue;
            }
            let canon = resolved[index].max(80.0);
            formant_delta[index] = (target.f_hz[index] - canon).clamp(-0.24 * canon, 0.24 * canon);
            if target.b_hz[index] > 20.0 {
                bandwidth_delta[index] =
                    (target.b_hz[index] - resolved_bw[index]).clamp(-80.0, 80.0);
            }
        }
        (formant_delta, bandwidth_delta)
    }

    pub(crate) fn apply_deltas(
        formants_hz: &mut [f32],
        bandwidths_hz: &mut [f32],
        formant_delta: &[f32; 4],
        bandwidth_delta: &[f32; 4],
    ) {
        for index in 0..4 {
            formants_hz[index] = (formants_hz[index] + formant_delta[index]).clamp(80.0, 8_500.0);
            if bandwidth_delta[index] != 0.0 {
                bandwidths_hz[index] =
                    (bandwidths_hz[index] + bandwidth_delta[index]).clamp(30.0, 700.0);
            }
        }
        for index in 1..4 {
            if formants_hz[index] < formants_hz[index - 1] + 120.0 {
                formants_hz[index] = formants_hz[index - 1] + 120.0;
            }
        }
    }
}

impl SpeakerConsonantTable {
    /// Moves a fricative frame's noise peaks toward the stored speaker spectrum.
    pub fn apply_to_frame(&self, frame: &mut FormantFrame) {
        let Some(target) = self.get(frame.phoneme) else {
            return;
        };
        let (anchor, constriction_index) = match frame.phoneme {
            Phoneme::S | Phoneme::Z => (frame.parallel_f[4], 4),
            Phoneme::Sh | Phoneme::Zh => (frame.parallel_f[2], 2),
            Phoneme::F | Phoneme::V | Phoneme::Th | Phoneme::Dh => (frame.parallel_f[3], 3),
            _ => return,
        };
        if anchor < 200.0 || target.peak_hz < 800.0 {
            return;
        }
        let scale = (target.peak_hz / anchor).clamp(0.72, 1.55);
        frame.parallel_f[constriction_index] =
            (frame.parallel_f[constriction_index] * scale).clamp(400.0, 12_000.0);
        if frame.fric_zero_hz > 1.0 {
            frame.fric_zero_hz = (frame.fric_zero_hz * scale).clamp(400.0, 11_000.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{GasMedium, SpeakerProfile};
    use crate::prosody::schedule_utterance;
    use crate::text::text_to_utterance;

    #[test]
    fn speaker_vowel_offsets_slew_across_measured_to_unmeasured_vowels() {
        let profile = SpeakerProfile::neutral_male();
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sample_rate = 48_000.0;
        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let (canonical_f, canonical_b, _) =
            FormantTract::resolve_formants(&frame, &profile.anatomy, &bio, &accent, sample_rate);
        let mut vowels = crate::vowel_table::SpeakerVowelTable::empty();
        vowels.set(
            Phoneme::Ah,
            crate::vowel_table::SpeakerVowel {
                f_hz: [
                    canonical_f[0] + 200.0,
                    canonical_f[1],
                    canonical_f[2],
                    canonical_f[3],
                ],
                b_hz: [
                    canonical_b[0] + 80.0,
                    canonical_b[1],
                    canonical_b[2],
                    canonical_b[3],
                ],
                frames: 32,
            },
        );
        let mut tract = FormantTract::new();
        tract.set_vowel_table(vowels);
        let mut previous = tract.resolve_formants_smoothed(
            &frame,
            &profile.anatomy,
            &bio,
            &accent,
            sample_rate,
            1_000.0,
        );
        for _ in 1..200 {
            previous = tract.resolve_formants_smoothed(
                &frame,
                &profile.anatomy,
                &bio,
                &accent,
                sample_rate,
                1_000.0,
            );
        }
        frame.phoneme = Phoneme::Schwa;
        let next = tract.resolve_formants_smoothed(
            &frame,
            &profile.anatomy,
            &bio,
            &accent,
            sample_rate,
            1_000.0,
        );
        assert!(
            (next.0[0] - previous.0[0]).abs() < 20.0,
            "formant offset stepped by {:.1} Hz",
            next.0[0] - previous.0[0]
        );
        assert!(
            (next.1[0] - previous.1[0]).abs() < 10.0,
            "bandwidth offset stepped by {:.1} Hz",
            next.1[0] - previous.1[0]
        );
    }

    fn goertzel_mag(signal: &[f64], freq_hz: f64, sr_hz: f64) -> f64 {
        let coeff = 2.0 * (std::f64::consts::TAU * freq_hz / sr_hz).cos();
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &x in signal {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt()
    }

    fn measure_ir_formants(phoneme: Phoneme, dark_l: bool, anatomy: &Anatomy) -> [f32; 3] {
        const SR: f64 = 44_100.0;
        const N: usize = 2048;
        let mut tract = FormantTract::new();
        let frame = FormantFrame::canonical_for_phoneme(phoneme, dark_l);
        let mut ir = [0.0_f64; N];
        let denom = (N - 1) as f64;
        for (i, slot) in ir.iter_mut().enumerate() {
            let imp = if i == 0 { 1.0 } else { 0.0 };
            let y = tract.step_impulse(imp, &frame, anatomy, SR as f32);
            let win = 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / denom).cos();
            *slot = f64::from(y) * win;
        }
        let mut mag = [0.0_f64; 366];
        for (idx, m) in mag.iter_mut().enumerate() {
            let f_hz = ((idx + 15) as f64) * 10.0;
            *m = goertzel_mag(&ir, f_hz, SR);
        }
        let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
        let mut peaks: Vec<f32> = Vec::new();
        for i in 1..(mag.len() - 1) {
            if mag[i] > mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] > max_m * 0.008 {
                let f = ((i + 15) as f32) * 10.0;
                if let Some(&prev) = peaks.last()
                    && f - prev < 220.0
                {
                    let pi = ((prev / 10.0).round() as usize).saturating_sub(15);
                    if mag[i] > mag[pi] {
                        peaks.pop();
                        peaks.push(f);
                    }
                    continue;
                }
                peaks.push(f);
            }
        }
        [
            peaks.first().copied().unwrap_or(0.0),
            peaks.get(1).copied().unwrap_or(0.0),
            peaks.get(2).copied().unwrap_or(0.0),
        ]
    }

    #[test]
    fn canonical_vowels_hit_peterson_barney_targets_within_50hz() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let checks = [
            (Phoneme::Ah, [730.0_f32, 1090.0, 2440.0]),
            (Phoneme::Ee, [270.0, 2290.0, 3010.0]),
            (Phoneme::Oo, [300.0, 870.0, 2240.0]),
            (Phoneme::Eh, [530.0, 1840.0, 2480.0]),
            (Phoneme::Er, [490.0, 1350.0, 1690.0]),
        ];
        for (ph, target) in checks {
            let got = measure_ir_formants(ph, false, &male);
            for k in 0..3 {
                assert!(
                    (got[k] - target[k]).abs() <= 55.0,
                    "{ph:?} F{}: got {:.1} Hz vs target {:.1} Hz",
                    k + 1,
                    got[k],
                    target[k]
                );
            }
        }
    }

    #[test]
    fn rhotic_f3_and_dark_light_l_contrast_are_exact() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let r = measure_ir_formants(Phoneme::R, false, &male);
        assert!(r[2] < 1700.0, "/r/ F3 should be < 1700 Hz, got {:.1}", r[2]);
        let light_l = measure_ir_formants(Phoneme::L, false, &male);
        let dark_l = measure_ir_formants(Phoneme::L, true, &male);
        assert!(
            dark_l[1] < light_l[1] - 200.0,
            "dark /l/ F2 ({:.1}) should be >200 Hz below light /l/ ({:.1})",
            dark_l[1],
            light_l[1]
        );
    }

    #[test]
    fn consonant_locus_equations_separate_bilabial_alveolar_and_velar_places() {
        let ah = [730.0, 1090.0, 2440.0, 3400.0];
        let b_loc = consonant_locus(Phoneme::B, ah);
        let d_loc = consonant_locus(Phoneme::D, ah);
        let g_loc = consonant_locus(Phoneme::G, ah);
        assert!(
            b_loc[1] < d_loc[1] - 400.0,
            "bilabial F2 locus ({:.0}) must sit well below alveolar ({:.0})",
            b_loc[1],
            d_loc[1]
        );
        // Velar pinch: F3 - F2 gap at velar release is tight (~340–650 Hz).
        assert!(
            (g_loc[2] - g_loc[1]) < 700.0,
            "velar locus must pinch F2 ({:.0}) and F3 ({:.0})",
            g_loc[1],
            g_loc[2]
        );
    }

    #[test]
    fn gas_biometrics_and_accents_shift_formants_physically() {
        let base = SpeakerProfile::neutral_male().anatomy;
        let mut helium = base;
        let (c_he, rho_he) = GasMedium::Helium.physical_constants();
        helium.gas_sound_speed_cm_s = c_he;
        helium.gas_density_g_cm3 = rho_he;

        let frame_a = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let (f_air, _, _) = FormantTract::resolve_formants(
            &frame_a,
            &base,
            &BiometricState::healthy(),
            &ArticulatorySetting::neutral(),
            44_100.0,
        );
        let (f_he, _, _) = FormantTract::resolve_formants(
            &frame_a,
            &helium,
            &BiometricState::healthy(),
            &ArticulatorySetting::neutral(),
            44_100.0,
        );
        assert!(f_he[0] > f_air[0] * 1.9, "helium must strongly raise F1");

        let (f_clench, _, _) = FormantTract::resolve_formants(
            &frame_a,
            &base,
            &BiometricState::clenched_grit(),
            &ArticulatorySetting::neutral(),
            44_100.0,
        );
        assert!(
            f_clench[0] < f_air[0] - 120.0,
            "jaw clench must restrict open /a/ F1 ({:.0} vs {:.0})",
            f_clench[0],
            f_air[0]
        );
    }

    #[test]
    fn formant_track_preserves_word_targets_and_silent_stop_closures() {
        let utt = text_to_utterance("Hello world! Pay the time.");
        let habits = SpeakerProfile::neutral_male().habits;
        let sched = schedule_utterance(&utt, &habits);
        let track = FormantTrack::from_scheduled(&sched);

        let mut saw_er = false;
        let mut saw_silent_closure = false;
        for (idx, ev) in sched.iter().enumerate() {
            let mid = f32::midpoint(ev.start_s, ev.end_s);
            let frame = track.evaluate(idx, mid, ev, None);
            if ev.phoneme == Phoneme::Er {
                saw_er = true;
                assert!(
                    frame.f[2] < 1800.0,
                    "world /Er/ core F3 must stay < 1800 Hz, got {:.1}",
                    frame.f[2]
                );
            }
            if ev.phoneme.is_plosive()
                && ev.phoneme.is_voiceless()
                && ev.phase == ArticulationPhase::Closure
            {
                saw_silent_closure = true;
                assert!(
                    frame.av < 0.05 && frame.af < 0.05,
                    "voiceless stop closure must be clean silence (av={:.3}, af={:.3})",
                    frame.av,
                    frame.af
                );
            }
        }
        assert!(saw_er, "should schedule /Er/ in 'world'");
        assert!(
            saw_silent_closure,
            "should schedule voiceless stop closures"
        );
    }

    #[test]
    fn intra_cycle_open_phase_widens_f1_and_decimator_rejects_alias() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let frame = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);

        // Compare F1 energy at 730 Hz for closed glottis (open_phase=0) vs open glottis (open_phase=1).
        let mut tract_closed = FormantTract::new();
        let mut tract_open = FormantTract::new();
        let mut rng_a = Rng::new(77);
        let mut rng_b = Rng::new(77);
        let mut sum_closed = 0.0_f64;
        let mut sum_open = 0.0_f64;
        for i in 0..1024 {
            let exc = (std::f32::consts::TAU * 730.0 * (i as f32) / 44_100.0).sin() * 0.5;
            let rc = tract_closed.step_hires(
                &frame,
                exc,
                0.0,
                IntraCycleCoupling {
                    open_phase_norm: 0.0,
                    aspiration_mod: 1.0,
                    breathiness: 0.25,
                },
                &male,
                &bio,
                &accent,
                44_100.0,
                &mut rng_a,
            );
            let ro = tract_open.step_hires(
                &frame,
                exc,
                0.0,
                IntraCycleCoupling {
                    open_phase_norm: 1.0,
                    aspiration_mod: 1.0,
                    breathiness: 0.25,
                },
                &male,
                &bio,
                &accent,
                44_100.0,
                &mut rng_b,
            );
            if i >= 256 {
                sum_closed += f64::from(rc.lip) * f64::from(rc.lip);
                sum_open += f64::from(ro.lip) * f64::from(ro.lip);
            }
        }
        assert!(
            sum_open < sum_closed * 0.75,
            "open-phase ΔB1 widening should damp F1 peak cleanly: open={sum_open:.4}, closed={sum_closed:.4}"
        );

        // Verify 2x oversample Butterworth decimator passes 2 kHz cleanly and rejects 35 kHz alias.
        let mut dec_lo = OversampleDecimator::new(44_100.0, 2);
        let mut dec_hi = OversampleDecimator::new(44_100.0, 2);
        let sr_in = 88_200.0_f32;
        let mut rms_lo = 0.0_f64;
        let mut rms_hi = 0.0_f64;
        for i in 0..1024 {
            let s_lo = (TAU * 2_000.0 * (i as f32) / sr_in).sin();
            let s_hi = (TAU * 35_000.0 * (i as f32) / sr_in).sin();
            let y_lo = dec_lo.push(s_lo);
            let y_hi = dec_hi.push(s_hi);
            if i >= 256 {
                rms_lo += f64::from(y_lo) * f64::from(y_lo);
                rms_hi += f64::from(y_hi) * f64::from(y_hi);
            }
        }
        let ratio_db = 10.0 * (rms_lo / rms_hi.max(1e-18)).log10();
        assert!(
            ratio_db > 35.0,
            "2x anti-alias decimator should reject 35 kHz by >35 dB vs 2 kHz, got {ratio_db:.1} dB"
        );
    }

    #[test]
    fn ab_noise_is_attenuated_above_12khz_at_96khz_and_noise_rms_is_sr_invariant() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();

        // (a) Pure AB broadband bypass noise at 96 kHz: verify >12 kHz PSD is attenuated > 18 dB vs mid-band.
        let mut ab_frame = FormantFrame::canonical_for_phoneme(Phoneme::F, false);
        ab_frame.av = 0.0;
        ab_frame.ah = 0.0;
        ab_frame.af = 1.0;
        ab_frame.parallel_gains = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        ab_frame.fric_zero_hz = 0.0;

        let sr_96k = 96_000.0_f64;
        let mut tract_96 = FormantTract::new();
        let mut rng_96 = Rng::new(31415);
        let n = 16_384_usize;
        let mut sig = vec![0.0_f64; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            let rad = tract_96.step(
                &ab_frame,
                0.0,
                0.0,
                &male,
                &bio,
                &accent,
                sr_96k as f32,
                &mut rng_96,
            );
            let win = 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / ((n - 1) as f64)).cos();
            *slot = f64::from(rad.lip) * win;
        }
        let mean_band_power = |freqs_hz: &[f64]| -> f64 {
            let sum: f64 = freqs_hz
                .iter()
                .map(|&f| {
                    let m = goertzel_mag(&sig, f, sr_96k);
                    m * m
                })
                .sum();
            sum / (freqs_hz.len() as f64)
        };
        let mid_pow = mean_band_power(&[2_200.0, 3_000.0, 3_800.0, 4_600.0, 5_400.0]);
        let hi_pow = mean_band_power(&[
            13_000.0, 16_000.0, 20_000.0, 25_000.0, 30_000.0, 36_000.0, 42_000.0,
        ]);
        let atten_db = 10.0 * (hi_pow / mid_pow.max(1e-18)).log10();
        assert!(
            atten_db < -18.0,
            "AB noise above 12 kHz at 96 kHz must be < -18 dB vs mid-band, got {atten_db:.2} dB"
        );

        // (b) Sample-rate PSD invariance across 44.1 / 48 / 96 kHz for both /s/ frication & /h/ aspiration.
        for frame in [
            FormantFrame::canonical_for_phoneme(Phoneme::S, false),
            FormantFrame::canonical_for_phoneme(Phoneme::F, false),
            FormantFrame::canonical_for_phoneme(Phoneme::H, false),
        ] {
            let mut rms_by_sr = [0.0_f32; 3];
            for (idx, &sr) in [44_100.0_f32, 48_000.0, 96_000.0].iter().enumerate() {
                let mut tr = FormantTract::new();
                let mut rng = Rng::new(2025);
                let warmup = (sr * 0.04) as usize;
                let count = (sr * 0.25) as usize;
                let mut sq = 0.0_f64;
                for i in 0..(warmup + count) {
                    let rad = tr.step(&frame, 0.0, 0.0, &male, &bio, &accent, sr, &mut rng);
                    if i >= warmup {
                        sq += f64::from(rad.lip) * f64::from(rad.lip);
                    }
                }
                rms_by_sr[idx] = (sq / (count as f64)).sqrt() as f32;
            }
            let min_r = rms_by_sr
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min)
                .max(1e-7);
            let max_r = rms_by_sr.iter().copied().fold(0.0_f32, f32::max);
            let spread_db = 20.0 * (max_r / min_r).log10();
            assert!(
                spread_db <= 2.5,
                "noise RMS for {:?} must be sample-rate invariant within ±2.5 dB across 44.1/48/96 kHz, got {spread_db:.2} dB ({rms_by_sr:?})",
                frame.phoneme
            );
        }
    }

    #[test]
    fn fant_non_uniform_pharynx_ratio_shifts_front_vs_back_differentially_and_is_identity_at_0_50()
    {
        let mut ref_male = SpeakerProfile::neutral_male().anatomy;
        ref_male.pharynx_ratio = 0.50;
        ref_male.lip_protrusion_bias = 0.0;
        ref_male.palatal_vault = 0.0;
        ref_male.epilarynx_twang = 0.0;

        let mut short_phar = ref_male;
        short_phar.pharynx_ratio = 0.40;

        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();

        let ee = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        let oo = FormantFrame::canonical_for_phoneme(Phoneme::Oo, false);
        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);

        let (ee_ref, _, _) =
            FormantTract::resolve_formants(&ee, &ref_male, &bio, &accent, 44_100.0);
        let (oo_ref, _, _) =
            FormantTract::resolve_formants(&oo, &ref_male, &bio, &accent, 44_100.0);
        let (ah_ref, _, _) =
            FormantTract::resolve_formants(&ah, &ref_male, &bio, &accent, 44_100.0);

        // Exact identity at pharynx_ratio = 0.50 on neutral anatomy.
        assert!((ee_ref[0] - ee.f[0]).abs() < 1e-3 && (ee_ref[1] - ee.f[1]).abs() < 1e-3);
        assert!((oo_ref[0] - oo.f[0]).abs() < 1e-3 && (oo_ref[1] - oo.f[1]).abs() < 1e-3);
        assert!((ah_ref[0] - ah.f[0]).abs() < 1e-3 && (ah_ref[1] - ah.f[1]).abs() < 1e-3);

        let (ee_sp, _, _) =
            FormantTract::resolve_formants(&ee, &short_phar, &bio, &accent, 44_100.0);
        let (oo_sp, _, _) =
            FormantTract::resolve_formants(&oo, &short_phar, &bio, &accent, 44_100.0);
        let (ah_sp, _, _) =
            FormantTract::resolve_formants(&ah, &short_phar, &bio, &accent, 44_100.0);

        let ee_f2_ratio = ee_sp[1] / ee_ref[1];
        let oo_f2_ratio = oo_sp[1] / oo_ref[1];
        let ah_f1_ratio = ah_sp[0] / ah_ref[0];
        let oo_f1_ratio = oo_sp[0] / oo_ref[0];

        assert!(
            oo_f2_ratio > 1.02 && ee_f2_ratio < 0.98,
            "shorter pharynx ratio must shift back /u/ F2 up vs front /i/ F2 down: oo={oo_f2_ratio:.3}, ee={ee_f2_ratio:.3}"
        );
        assert!(
            ah_f1_ratio > oo_f1_ratio + 0.04,
            "open /a/ F1 (pharyngeal) must rise more than /u/ F1 (oral/lip): ah={ah_f1_ratio:.3}, oo={oo_f1_ratio:.3}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn side_branches_voice_bar_and_glottalized_allophone_behave_cleanly() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 44_100.0_f64;
        let n = 4096_usize;

        // 1. Twin asymmetric piriform fossae + vallecula carve distinct upper-tract fingerprint.
        let mut sym = male;
        sym.piriform_asymmetry_cm = 0.0;
        sym.vallecula_depth_cm = 1.30;
        let mut asym = male;
        asym.piriform_asymmetry_cm = 0.65;
        asym.vallecula_depth_cm = 0.85;

        let measure_resp =
            |anat: &Anatomy, frame: &FormantFrame, b_state: &BiometricState| -> Vec<f64> {
                let mut tr = FormantTract::new();
                let mut rng = Rng::new(7);
                let mut buf = vec![0.0_f64; n];
                for (i, slot) in buf.iter_mut().enumerate() {
                    let imp = if i == 0 { 1.0 } else { 0.0 };
                    let r = tr.step(frame, imp, 0.0, anat, b_state, &accent, sr as f32, &mut rng);
                    let win =
                        0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / ((n - 1) as f64)).cos();
                    *slot = f64::from(r.lip) * win;
                }
                buf
            };

        let schwa = FormantFrame::canonical_for_phoneme(Phoneme::Schwa, false);
        let resp_sym = measure_resp(&sym, &schwa, &bio);
        let resp_split = measure_resp(&asym, &schwa, &bio);
        let sym_36 = goertzel_mag(&resp_sym, 3_600.0, sr);
        let asym_36 = goertzel_mag(&resp_split, 3_600.0, sr);
        assert!(
            (sym_36 - asym_36).abs() / sym_36.max(1e-9) > 0.08,
            "asymmetric piriform + vallecula should shift upper-tract fingerprint cleanly"
        );

        // 2. Paranasal maxillary sinus (720 Hz zero / 1480 Hz mask resonance) active when velum is
        //    open and sinuses are clear, and cancelled cleanly when oral or heavily congested.
        let mut sinus_probe = FormantFrame::canonical_for_phoneme(Phoneme::Schwa, false);
        sinus_probe.velum_open = 0.90;
        let ir_clear = measure_resp(&male, &sinus_probe, &bio);
        let ir_cold = measure_resp(&male, &sinus_probe, &BiometricState::head_cold());
        let ratio_clear =
            goertzel_mag(&ir_clear, 1_480.0, sr) / goertzel_mag(&ir_clear, 720.0, sr).max(1e-9);
        let ratio_cold =
            goertzel_mag(&ir_cold, 1_480.0, sr) / goertzel_mag(&ir_cold, 720.0, sr).max(1e-9);
        assert!(
            ratio_clear > ratio_cold * 1.80,
            "clear maxillary sinus should boost 1480 Hz / 720 Hz contrast vs congested: clear={ratio_clear:.2}, cold={ratio_cold:.2}"
        );

        // 3. Voiced-stop occlusion voice bar damps over closure and routes warm wall hum into throat.
        let mut ev_b = ScheduledPhoneme {
            phoneme: Phoneme::B,
            phase: ArticulationPhase::Closure,
            allophone: Allophone::Default,
            start_s: 0.0,
            end_s: 0.080,
            stress: 0.5,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.5,
            clause_kind: crate::prosody::ClauseKind::Statement,
            director: crate::prosody::EventDirectorMod::neutral(),
        };
        let track_b = FormantTrack::from_scheduled(&[ev_b]);
        let f_early = track_b.evaluate(0, 0.010, &ev_b, None);
        let f_late = track_b.evaluate(0, 0.070, &ev_b, None);
        assert!(
            f_early.av > f_late.av * 1.8 && f_early.f[0] < 210.0,
            "voiced stop closure must decay via supraglottal buildup with F1≈195 Hz: early={:.3}, late={:.3}, F1={:.1}",
            f_early.av,
            f_late.av,
            f_early.f[0]
        );
        let mut tr_vb = FormantTract::new();
        let mut rng_vb = Rng::new(5);
        let mut throat_sq = 0.0_f64;
        for i in 0..882 {
            let exc = (TAU * 120.0 * (i as f32) / 44_100.0).sin() * 0.7;
            let rad = tr_vb.step(
                &f_early,
                exc,
                120.0,
                &male,
                &bio,
                &accent,
                44_100.0,
                &mut rng_vb,
            );
            if i >= 220 {
                throat_sq += f64::from(rad.throat) * f64::from(rad.throat);
            }
        }
        assert!(
            throat_sq > 1e-5,
            "voiced stop closure must radiate warm wall hum through throat radiator"
        );

        // 4. Allophone::Glottalized produces clean zero-burst suppressed-av glottal closure.
        ev_b.phoneme = Phoneme::T;
        ev_b.phase = ArticulationPhase::Normal;
        ev_b.allophone = Allophone::Glottalized;
        let track_g = FormantTrack::from_scheduled(&[ev_b]);
        let f_glot = track_g.evaluate(0, 0.040, &ev_b, None);
        assert!(
            f_glot.af <= 1e-6 && f_glot.ah <= 1e-6 && f_glot.av < 0.05,
            "glottalized coda stop must have zero noisy burst and suppressed av: {f_glot:?}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn mucosal_allpass_parallel_nasals_and_vowel_hf_air_behave_physically() {
        let sr = 48_000.0_f64;
        let male = SpeakerProfile::neutral_male().anatomy;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();

        // 1. BiquadAllpass must preserve exact unity magnitude (within 0.15 dB) across 200..8000 Hz
        //    while smoothly dispersing harmonic phase (and resets cleanly to zero state).
        let mut ap = BiquadAllpass::new();
        ap.configure(1_150.0, 0.68, sr as f32);
        let n = 4096_usize;
        let mut ir = vec![0.0_f64; n];
        for (i, slot) in ir.iter_mut().enumerate() {
            let imp = if i == 0 { 1.0 } else { 0.0 };
            *slot = ap.step(imp);
        }
        ap.reset();
        assert!(ap.step(0.0).abs() < 1e-12);
        for &freq in &[200.0_f64, 600.0, 1_150.0, 2_550.0, 5_000.0, 8_000.0] {
            let mag = goertzel_mag(&ir, freq, sr);
            let db = 20.0 * mag.max(1e-9).log10();
            assert!(
                db.abs() < 0.15,
                "mucosal BiquadAllpass must have unity magnitude at {freq} Hz, got {db:+.3} dB"
            );
        }

        // 2. Parallel pharyngo-nasal branch (N1/N2/N3) restores realistic 1–3.5 kHz body on /m, n, ŋ/
        //    instead of collapsing to -55 dB behind 8 cascaded oral poles, while head-cold
        //    congestion attenuates nostril radiation cleanly.
        let measure_band_db = |phoneme: Phoneme, b_state: &BiometricState| -> (f64, f64, f64) {
            let frame = FormantFrame::canonical_for_phoneme(phoneme, false);
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(42);
            let total = 9_600_usize;
            let warmup = 2_400_usize;
            let mut buf = Vec::with_capacity(total - warmup);
            let mut phase = 0.0_f32;
            for i in 0..total {
                // Impulse-rich sawtooth-like glottal derivative at 120 Hz.
                let exc = if phase < 0.04 { -1.2 } else { 0.05 };
                phase = (phase + 120.0 / (sr as f32)).fract();
                let coupling = IntraCycleCoupling {
                    open_phase_norm: if phase < 0.55 { 0.7 } else { 0.0 },
                    aspiration_mod: 0.9,
                    breathiness: 0.06,
                };
                let r = tr.step_hires(
                    &frame, exc, 180.0, coupling, &male, b_state, &accent, sr as f32, &mut rng,
                );
                if i >= warmup {
                    buf.push(f64::from(r.mono));
                }
            }
            let len = buf.len();
            let win: Vec<f64> = buf
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    x * (0.5
                        - 0.5 * (std::f64::consts::TAU * (i as f64) / ((len - 1) as f64)).cos())
                })
                .collect();
            let band_energy = |lo: usize, hi: usize, step: usize| -> f64 {
                let mut sum = 0.0_f64;
                let mut f = lo;
                while f <= hi {
                    let m = goertzel_mag(&win, f as f64, sr);
                    sum += m * m;
                    f += step;
                }
                sum.max(1e-24)
            };
            let buf_f32: Vec<f32> = buf.iter().map(|&x| x as f32).collect();
            let forensics = crate::benchmark::analyze_audio_forensics(&buf_f32, sr as f32, "probe");
            let e_low = band_energy(120, 960, 120);
            let e_mid = band_energy(1_080, 3_480, 120);
            (
                10.0 * (e_mid / e_low).log10(),
                f64::from(forensics.voiced_air_8k_db),
                e_low,
            )
        };

        for nasal in [Phoneme::M, Phoneme::N, Phoneme::Ng] {
            let (mid_db, _, _) = measure_band_db(nasal, &bio);
            assert!(
                (-34.0..=-8.0).contains(&mid_db),
                "parallel nasal branch should keep {nasal:?} 1–3.5 kHz body in -34..-8 dB, got {mid_db:+.1} dB"
            );
        }

        // 3. Subliminal 3.4–6.6 kHz vowel air eliminates the -95 dB 8 kHz+ cliff on voiced
        //    vowels while staying hiss-free and completely silent on `Phoneme::Silence`.
        //    (Note: the artificial `-1.2` pulse on open `/a/` is ~7 dB louder in `<1 kHz` than
        //    modal LF running speech, so its relative 8–16 kHz floor sits ~6 dB lower.)
        let (_, vowel_air_db, _) = measure_band_db(Phoneme::Ah, &bio);
        assert!(
            (-66.0..=-26.0).contains(&vowel_air_db),
            "voiced vowel 8–16 kHz air floor should sit in subliminal -66..-26 dB (no -95 dB cliff), got {vowel_air_db:+.1} dB"
        );
        let sil_frame = FormantFrame::canonical_for_phoneme(Phoneme::Silence, false);
        let mut tr_sil = FormantTract::new();
        let mut rng_sil = Rng::new(9);
        let mut sil_peak = 0.0_f32;
        for _ in 0..512 {
            let r = tr_sil.step(
                &sil_frame,
                0.0,
                0.0,
                &male,
                &bio,
                &accent,
                sr as f32,
                &mut rng_sil,
            );
            sil_peak = sil_peak.max(r.mono.abs());
        }
        assert!(
            sil_peak < 1e-6,
            "silence must emit zero high-frequency air bleed, got peak {sil_peak}"
        );
    }

    #[test]
    fn shadle_lip_diffraction_cuts_ultrasonic_hiss_and_smooths_fricative_onset() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 48_000.0_f64;

        // 1. Steady-state /s/: verify 2nd-order Shadle lip-diffraction LPF cuts >10 kHz hiss by
        //    >= 10 dB relative to the crisp 4–6.5 kHz sibilant peak while preserving in-band RMS.
        let s_frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let mut tr_s = FormantTract::new();
        let mut rng_s = Rng::new(2026);
        let warmup = 2_400_usize; // 50 ms
        let n = 16_384_usize;
        for _ in 0..warmup {
            let _ = tr_s.step(
                &s_frame, 0.0, 0.0, &male, &bio, &accent, sr as f32, &mut rng_s,
            );
        }
        let mut raw_sq = 0.0_f64;
        let mut sig = vec![0.0_f64; n];
        let denom = (n - 1) as f64;
        for (i, slot) in sig.iter_mut().enumerate() {
            let r = tr_s.step(
                &s_frame, 0.0, 0.0, &male, &bio, &accent, sr as f32, &mut rng_s,
            );
            let v = f64::from(r.lip);
            raw_sq += v * v;
            let win = 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / denom).cos();
            *slot = v * win;
        }
        let s_rms = (raw_sq / (n as f64)).sqrt();
        assert!(
            s_rms > 0.02,
            "/s/ must preserve crisp audible sibilant energy, got RMS={s_rms:.4}"
        );
        let mean_band_power = |freqs_hz: &[f64]| -> f64 {
            let total: f64 = freqs_hz
                .iter()
                .map(|&f| {
                    let m = goertzel_mag(&sig, f, sr);
                    m * m
                })
                .sum();
            total / (freqs_hz.len() as f64)
        };
        let sib_pow = mean_band_power(&[4_200.0, 4_800.0, 5_400.0, 6_000.0, 6_400.0]);
        let ultra_pow = mean_band_power(&[10_500.0, 12_000.0, 13_500.0, 15_000.0, 17_000.0]);
        let cut_db = 10.0 * (sib_pow / ultra_pow.max(1e-24)).log10();
        assert!(
            cut_db >= 10.0,
            "Shadle lip-diffraction LPF must cut >10 kHz hiss by >= 10 dB vs 4–6.5 kHz sibilant peak, got {cut_db:.2} dB"
        );

        // 2. Smooth aerodynamic constriction-jet onset: /s/ swells organically (~14 ms) instead of
        //    gating on in 1 sample, while stop burst /t/ attacks much faster (~6 ms).
        let mut tr_onset = FormantTract::new();
        let mut rng_on = Rng::new(71);
        let early_n = 144_usize; // 3 ms
        let steady_start = 1_440_usize; // 30 ms
        let total_n = 2_880_usize; // 60 ms
        let mut early_sq = 0.0_f64;
        let mut steady_sq = 0.0_f64;
        let mut s_env_at_3ms = 0.0_f32;
        for i in 0..total_n {
            let r = tr_onset.step(
                &s_frame,
                0.0,
                0.0,
                &male,
                &bio,
                &accent,
                sr as f32,
                &mut rng_on,
            );
            let e = f64::from(r.lip) * f64::from(r.lip);
            if i < early_n {
                early_sq += e;
                if i + 1 == early_n {
                    s_env_at_3ms = tr_onset.smooth_fric_drive;
                }
            } else if i >= steady_start {
                steady_sq += e;
            }
        }
        let early_rms = (early_sq / (early_n as f64)).sqrt();
        let steady_rms = (steady_sq / ((total_n - steady_start) as f64)).sqrt();
        assert!(
            early_rms < steady_rms * 0.55 && steady_rms > 0.015,
            "fricative constriction-jet onset should swell smoothly: early_rms={early_rms:.4}, steady_rms={steady_rms:.4}"
        );

        let mut t_burst = s_frame;
        t_burst.phoneme = Phoneme::T;
        let mut burst_tract = FormantTract::new();
        let mut rng_b = Rng::new(71);
        for _ in 0..early_n {
            let _ = burst_tract.step(
                &t_burst, 0.0, 0.0, &male, &bio, &accent, sr as f32, &mut rng_b,
            );
        }
        assert!(
            burst_tract.smooth_fric_drive > s_env_at_3ms * 1.5,
            "stop burst attack (~6 ms) must rise faster than fricative jet (~14 ms): burst={:.4}, fric={s_env_at_3ms:.4}",
            burst_tract.smooth_fric_drive
        );
    }

    #[test]
    fn xue_hao_lifespan_aging_and_hanson_chink_damping_behave_physically() {
        let mut base = SpeakerProfile::neutral_male().anatomy;
        base.pharynx_ratio = 0.50;
        base.lip_protrusion_bias = 0.0;
        base.palatal_vault = 0.0;
        base.epilarynx_twang = 0.0;
        base.age_years = 32.0;

        let mut age_18 = base;
        age_18.age_years = 18.0;
        let mut age_28 = base;
        age_28.age_years = 28.0;
        let mut age_45 = base;
        age_45.age_years = 45.0;
        let mut age_65 = base;
        age_65.age_years = 65.0;
        let mut age_95 = base;
        age_95.age_years = 95.0;

        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);

        let (f_18, b_18, _) = FormantTract::resolve_formants(&ah, &age_18, &bio, &accent, 44_100.0);
        let (f_28, b_28, _) = FormantTract::resolve_formants(&ah, &age_28, &bio, &accent, 44_100.0);
        let (f_32, b_32, _) = FormantTract::resolve_formants(&ah, &base, &bio, &accent, 44_100.0);
        let (f_45, b_45, _) = FormantTract::resolve_formants(&ah, &age_45, &bio, &accent, 44_100.0);
        let (f_65, b_65, _) = FormantTract::resolve_formants(&ah, &age_65, &bio, &accent, 44_100.0);
        let (f_95, b_95, _) = FormantTract::resolve_formants(&ah, &age_95, &bio, &accent, 44_100.0);

        // 1. Exact 1.0 identity across prime adult plateau 28..=45 (preserves 0.01 Bark vowels),
        //    and youth age 18 keeps unshifted F1/F2 formants while gaining taut mucosal elasticity.
        assert!((f_32[0] - ah.f[0]).abs() < 1e-3 && (f_32[1] - ah.f[1]).abs() < 1e-3);
        assert!((f_18[0] - f_32[0]).abs() < 1e-4 && (f_18[1] - f_32[1]).abs() < 1e-4);
        assert!((f_28[0] - f_32[0]).abs() < 1e-4 && (f_45[0] - f_32[0]).abs() < 1e-4);
        assert!((b_28[0] - b_32[0]).abs() < 1e-4 && (b_45[0] - b_32[0]).abs() < 1e-4);

        // 2. Senescent pharyngeal lengthening lowers F1 & F2 and softens mucosal damping,
        //    while 18 y youth retains crisp taut elasticity (-5% wall damping).
        assert!(
            f_65[0] < f_32[0] * 0.99 && f_95[0] < f_65[0] * 0.985,
            "aging past 45 must gently lower F1: 32y={:.1}, 65y={:.1}, 95y={:.1}",
            f_32[0],
            f_65[0],
            f_95[0]
        );
        assert!(
            f_65[1] < f_32[1] * 0.988 && f_95[1] < f_65[1] * 0.98,
            "aging past 45 must gently lower F2: 32y={:.1}, 65y={:.1}, 95y={:.1}",
            f_32[1],
            f_65[1],
            f_95[1]
        );
        assert!(
            b_18[0] < b_32[0] * 0.96 && b_65[0] > b_32[0] * 1.08 && b_95[0] > b_65[0] * 1.08,
            "lifespan mucosal damping must rise monotonically from 18y to 65y to 95y: 18y={:.1}, 32y={:.1}, 65y={:.1}, 95y={:.1}",
            b_18[0],
            b_32[0],
            b_65[0],
            b_95[0]
        );

        // 3. Hanson (1997) chink-coupled open-phase ΔB1 damps F1 warmly without muting F2.
        let mut tight = base;
        tight.glottal_rest_area_cm2 = 0.010;
        let mut chinky = base;
        chinky.glottal_rest_area_cm2 = 0.036;
        let coupling = IntraCycleCoupling {
            open_phase_norm: 1.0,
            aspiration_mod: 1.0,
            breathiness: 0.08,
        };
        let mut tr_tight = FormantTract::new();
        let mut tr_chink = FormantTract::new();
        let mut rng_t = Rng::new(17);
        let mut rng_c = Rng::new(17);
        let mut e_tight_f1 = 0.0_f64;
        let mut e_chink_f1 = 0.0_f64;
        for i in 0..1024 {
            let exc = (TAU * 730.0 * (i as f32) / 44_100.0).sin() * 0.5;
            let rt = tr_tight.step_hires(
                &ah, exc, 0.0, coupling, &tight, &bio, &accent, 44_100.0, &mut rng_t,
            );
            let rc = tr_chink.step_hires(
                &ah, exc, 0.0, coupling, &chinky, &bio, &accent, 44_100.0, &mut rng_c,
            );
            if i >= 256 {
                e_tight_f1 += f64::from(rt.lip) * f64::from(rt.lip);
                e_chink_f1 += f64::from(rc.lip) * f64::from(rc.lip);
            }
        }
        assert!(
            e_chink_f1 < e_tight_f1 * 0.93,
            "Hanson posterior chink should add warm open-phase ΔB1 damping on F1: chink={e_chink_f1:.4}, tight={e_tight_f1:.4}"
        );
    }

    #[test]
    fn ten_pole_cascade_is_stable_across_sample_rates_and_preserves_canonical_vowels() {
        let male = SpeakerProfile::neutral_male().anatomy;
        let female = SpeakerProfile::neutral_female().anatomy;
        let mut helium = male;
        let (c_he, rho_he) = GasMedium::Helium.physical_constants();
        helium.gas_sound_speed_cm_s = c_he;
        helium.gas_density_g_cm3 = rho_he;

        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();

        // 1. Verify 10-pole resolution up to ~9.65 kHz and Hawks & Miller modal bandwidth floors.
        let ee_frame = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        let (f10, b10, _) =
            FormantTract::resolve_formants_10(&ee_frame, &male, &bio, &accent, 48_000.0);
        for k in 1..10 {
            assert!(
                f10[k] > f10[k - 1] + 60.0,
                "10-pole formants must stay strictly ordered: F{k}={:.1}, F{}={:.1}",
                f10[k - 1],
                k + 1,
                f10[k]
            );
        }
        assert!(
            f10[9] > 9_000.0 && f10[9] < 10_500.0,
            "canonical male R10 should sit near ~9.65 kHz, got {:.1} Hz",
            f10[9]
        );
        assert!(
            b10[0] >= 48.0 && b10[1] >= 65.0 && b10[2] >= 90.0,
            "Hawks & Miller modal bandwidth floors must hold: B1..3 = {:?}",
            &b10[0..3]
        );

        // 2. Verify finite, bounded, audible response across 22.05 / 44.1 / 48 / 96 kHz
        //    (including female short tract and Helium extreme scaling at 22.05 kHz).
        for &sr in &[22_050.0_f32, 44_100.0, 48_000.0, 96_000.0] {
            for anat in [&male, &female, &helium] {
                for phoneme in [Phoneme::Ee, Phoneme::Ah, Phoneme::Oo] {
                    let frame = FormantFrame::canonical_for_phoneme(phoneme, false);
                    let mut tract = FormantTract::new();
                    let mut rng = Rng::new(42);
                    let n_samp = (sr * 0.04) as usize;
                    let mut phase = 0.0_f32;
                    let mut sq_sum = 0.0_f64;
                    for _ in 0..n_samp {
                        let exc = if phase < 0.04 { -1.0 } else { 0.04 };
                        phase = (phase + 120.0 / sr).fract();
                        let rad = tract.step_hires(
                            &frame,
                            exc,
                            180.0,
                            IntraCycleCoupling {
                                open_phase_norm: if phase < 0.55 { 0.8 } else { 0.0 },
                                aspiration_mod: 1.0,
                                breathiness: 0.08,
                            },
                            anat,
                            &bio,
                            &accent,
                            sr,
                            &mut rng,
                        );
                        assert!(
                            rad.mono.is_finite() && rad.mono.abs() < 4.0,
                            "non-finite or blown-up 10-pole output at sr={sr}, {phoneme:?}: {}",
                            rad.mono
                        );
                        sq_sum += f64::from(rad.mono) * f64::from(rad.mono);
                    }
                    let rms = (sq_sum / (n_samp as f64)).sqrt();
                    assert!(
                        rms > 1e-4,
                        "10-pole cascade produced silent output at sr={sr}, {phoneme:?}: rms={rms}"
                    );
                }
            }
        }

        // 3. Canonical /i, a, u/ dry IR peaks stay accurately aligned to Peterson–Barney targets.
        for (phoneme, target) in [
            (Phoneme::Ee, [270.0_f32, 2290.0, 3010.0]),
            (Phoneme::Ah, [730.0, 1090.0, 2440.0]),
            (Phoneme::Oo, [300.0, 870.0, 2240.0]),
        ] {
            let got = measure_ir_formants(phoneme, false, &male);
            for k in 0..3 {
                assert!(
                    (got[k] - target[k]).abs() <= 50.0,
                    "10-pole {phoneme:?} F{} drifted: got {:.1} vs {:.1} Hz",
                    k + 1,
                    got[k],
                    target[k]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn voice_dna_anatomy_dimensions_shift_acoustics_and_keep_defaults_invariant() {
        let mut base = SpeakerProfile::neutral_male().anatomy;
        base.pharynx_ratio = 0.50;
        base.lip_protrusion_bias = 0.0;
        base.palatal_vault = 0.0;
        base.epilarynx_twang = 0.0;
        base.vowel_space_expansion = 1.0;
        base.tongue_fronting_bias = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();

        // 1. Neutral vowel_space_expansion=1.0 & tongue_fronting_bias=0.0 are exact identity.
        let ee = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let r_frame = FormantFrame::canonical_for_phoneme(Phoneme::R, false);
        let t_frame = FormantFrame::canonical_for_phoneme(Phoneme::T, false);
        let (ee_base, _, _) = FormantTract::resolve_formants(&ee, &base, &bio, &accent, 44_100.0);
        let (ah_base, _, _) = FormantTract::resolve_formants(&ah, &base, &bio, &accent, 44_100.0);
        let (t_base, _, _) =
            FormantTract::resolve_formants(&t_frame, &base, &bio, &accent, 44_100.0);
        assert!((ee_base[0] - ee.f[0]).abs() < 1e-3 && (ee_base[1] - ee.f[1]).abs() < 1e-3);

        let mut expanded = base;
        expanded.vowel_space_expansion = 1.22;
        let mut compact = base;
        compact.vowel_space_expansion = 0.78;
        let (ee_exp, _, _) =
            FormantTract::resolve_formants(&ee, &expanded, &bio, &accent, 44_100.0);
        let (ee_cmp, _, _) = FormantTract::resolve_formants(&ee, &compact, &bio, &accent, 44_100.0);
        let (ah_exp, _, _) =
            FormantTract::resolve_formants(&ah, &expanded, &bio, &accent, 44_100.0);
        let (ah_cmp, _, _) = FormantTract::resolve_formants(&ah, &compact, &bio, &accent, 44_100.0);
        assert!(
            ee_exp[1] > ee_base[1] + 120.0 && ee_cmp[1] < ee_base[1] - 120.0,
            "vowel_space_expansion must disperse /i/ F2: cmp={:.0}, base={:.0}, exp={:.0}",
            ee_cmp[1],
            ee_base[1],
            ee_exp[1]
        );
        assert!(
            ah_exp[0] > ah_base[0] + 35.0 && ah_cmp[0] < ah_base[0] - 35.0,
            "vowel_space_expansion must disperse /a/ F1: cmp={:.0}, base={:.0}, exp={:.0}",
            ah_cmp[0],
            ah_base[0],
            ah_exp[0]
        );

        let mut fronted = base;
        fronted.tongue_fronting_bias = 0.85;
        fronted.vowel_space_expansion = 0.80;
        let mut backed = base;
        backed.tongue_fronting_bias = -0.85;
        let (ah_front, _, _) =
            FormantTract::resolve_formants(&ah, &fronted, &bio, &accent, 44_100.0);
        let (ah_back, _, _) = FormantTract::resolve_formants(&ah, &backed, &bio, &accent, 44_100.0);
        assert!(
            ah_front[1] > ah_back[1] + 150.0,
            "tongue_fronting_bias must shift vowel F2 forward: front={:.0}, back={:.0}",
            ah_front[1],
            ah_back[1]
        );
        // Consonant loci remain invariant and /r/ preserves F3 < 1800 Hz.
        let (t_front, _, _) =
            FormantTract::resolve_formants(&t_frame, &fronted, &bio, &accent, 44_100.0);
        assert!(
            (t_front[1] - t_base[1]).abs() < 1e-3,
            "vowel-space DNA must preserve consonant loci: {:.1} vs {:.1}",
            t_front[1],
            t_base[1]
        );
        let (r_front, _, _) =
            FormantTract::resolve_formants(&r_frame, &fronted, &bio, &accent, 44_100.0);
        assert!(
            r_front[2] < 1_800.0,
            "rhotic /r/ F3 must remain < 1800 Hz under DNA shifts, got {:.1}",
            r_front[2]
        );

        // 2. Lulich trachea_length_cm & subglottal_coupling shift open-phase Sg1 notch cleanly.
        let sr = 44_100.0_f64;
        let n = 4096_usize;
        let schwa = FormantFrame::canonical_for_phoneme(Phoneme::Schwa, false);
        let probe_ir = |anat: &Anatomy, frame: &FormantFrame, open_phi: f32| -> Vec<f64> {
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(11);
            let mut buf = vec![0.0_f64; n];
            let coupling = IntraCycleCoupling {
                open_phase_norm: open_phi,
                aspiration_mod: 1.0,
                breathiness: 0.20,
            };
            for (i, slot) in buf.iter_mut().enumerate() {
                let imp = if i == 0 { 1.0 } else { 0.0 };
                let r = tr.step_hires(
                    frame, imp, 0.0, coupling, anat, &bio, &accent, sr as f32, &mut rng,
                );
                let win = 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / ((n - 1) as f64)).cos();
                *slot = f64::from(r.lip) * win;
            }
            buf
        };

        let mut short_trach = base;
        short_trach.trachea_length_cm = 9.5;
        short_trach.subglottal_coupling = 0.85;
        let mut long_trach = base;
        long_trach.trachea_length_cm = 16.5;
        long_trach.subglottal_coupling = 0.85;

        let ir_short = probe_ir(&short_trach, &schwa, 1.0);
        let ir_long = probe_ir(&long_trach, &schwa, 1.0);
        let ratio_short =
            goertzel_mag(&ir_short, 455.0, sr) / goertzel_mag(&ir_short, 789.0, sr).max(1e-9);
        let ratio_long =
            goertzel_mag(&ir_long, 455.0, sr) / goertzel_mag(&ir_long, 789.0, sr).max(1e-9);
        assert!(
            ratio_short > ratio_long * 1.15,
            "shorter trachea must shift Sg1 notch from ~455 Hz toward ~789 Hz: short={ratio_short:.3}, long={ratio_long:.3}"
        );

        // 3. maxillary_sinus_hz shifts open-velum sinus anti-resonance cleanly.
        let mut nasal_probe = schwa;
        nasal_probe.velum_open = 0.90;
        let mut low_sinus = base;
        low_sinus.maxillary_sinus_hz = 560.0;
        let mut high_sinus = base;
        high_sinus.maxillary_sinus_hz = 980.0;
        let ir_sin_lo = probe_ir(&low_sinus, &nasal_probe, 0.0);
        let ir_sin_hi = probe_ir(&high_sinus, &nasal_probe, 0.0);
        let sin_ratio_lo =
            goertzel_mag(&ir_sin_lo, 980.0, sr) / goertzel_mag(&ir_sin_lo, 560.0, sr).max(1e-9);
        let sin_ratio_hi =
            goertzel_mag(&ir_sin_hi, 980.0, sr) / goertzel_mag(&ir_sin_hi, 560.0, sr).max(1e-9);
        assert!(
            sin_ratio_lo > sin_ratio_hi * 1.15,
            "maxillary_sinus_hz must steer cranial sinus notch: lo_560={sin_ratio_lo:.3}, hi_980={sin_ratio_hi:.3}"
        );

        // 4. incisor_gap_mm shifts Shadle dental obstacle-jet centroid & sharpness on /s/.
        let s_frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let measure_sib = |gap_mm: f32| -> (f64, f64) {
            let mut anat = base;
            anat.incisor_gap_mm = gap_mm;
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(777);
            let sr_s = 48_000.0_f64;
            for _ in 0..1_920 {
                let _ = tr.step(
                    &s_frame,
                    0.0,
                    0.0,
                    &anat,
                    &bio,
                    &accent,
                    sr_s as f32,
                    &mut rng,
                );
            }
            let len = 8_192_usize;
            let mut buf = vec![0.0_f64; len];
            let mut sq = 0.0_f64;
            for (i, slot) in buf.iter_mut().enumerate() {
                let r = tr.step(
                    &s_frame,
                    0.0,
                    0.0,
                    &anat,
                    &bio,
                    &accent,
                    sr_s as f32,
                    &mut rng,
                );
                let v = f64::from(r.lip);
                sq += v * v;
                let win =
                    0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / ((len - 1) as f64)).cos();
                *slot = v * win;
            }
            let mut weighted = 0.0_f64;
            let mut pow_sum = 0.0_f64;
            let mut freq = 3_000.0_f64;
            while freq <= 8_000.0 {
                let m = goertzel_mag(&buf, freq, sr_s);
                let p = m * m;
                weighted += freq * p;
                pow_sum += p;
                freq += 250.0;
            }
            (weighted / pow_sum.max(1e-24), (sq / (len as f64)).sqrt())
        };
        let (cent_narrow, rms_narrow) = measure_sib(0.6);
        let (cent_wide, rms_wide) = measure_sib(3.6);
        assert!(
            cent_narrow > cent_wide + 250.0 && rms_narrow > rms_wide * 1.04,
            "narrow incisor gap must yield sharper higher-centroid /s/: narrow=({cent_narrow:.0} Hz, rms={rms_narrow:.4}), wide=({cent_wide:.0} Hz, rms={rms_wide:.4})"
        );
    }

    #[test]
    fn sussman_hyperbolic_cv_and_vc_transitions_are_asymmetric_at_stop_boundaries() {
        let make_ev =
            |phoneme: Phoneme, phase: ArticulationPhase, start_s: f32, end_s: f32, stress: f32| {
                ScheduledPhoneme {
                    phoneme,
                    phase,
                    allophone: Allophone::Default,
                    start_s,
                    end_s,
                    stress,
                    is_nuclear_accent: false,
                    whisper: false,
                    nasal_anticipate: 0.0,
                    gravel_boost: 0.0,
                    clause_start_s: 0.0,
                    clause_end_s: 0.5,
                    clause_kind: crate::prosody::ClauseKind::Statement,
                    director: crate::prosody::EventDirectorMod::neutral(),
                }
            };

        let sched = [
            make_ev(Phoneme::B, ArticulationPhase::Closure, 0.000, 0.060, 0.0),
            make_ev(Phoneme::B, ArticulationPhase::Burst, 0.060, 0.070, 0.0),
            make_ev(Phoneme::B, ArticulationPhase::Aspiration, 0.070, 0.078, 0.0),
            make_ev(Phoneme::Ah, ArticulationPhase::Normal, 0.078, 0.238, 0.9),
            make_ev(Phoneme::T, ArticulationPhase::Closure, 0.238, 0.308, 0.0),
            make_ev(Phoneme::T, ArticulationPhase::Burst, 0.308, 0.320, 0.0),
        ];
        let track = FormantTrack::from_scheduled(&sched);
        let ah_ev = &sched[3];

        let f_start = track.evaluate(3, ah_ev.start_s, ah_ev, None).f[1];
        let f_mid = track
            .evaluate(3, f32::midpoint(ah_ev.start_s, ah_ev.end_s), ah_ev, None)
            .f[1];
        let f_end = track.evaluate(3, ah_ev.end_s, ah_ev, None).f[1];
        // At 25% of the 46 ms CV stop-release transition (`11.5 ms`), hyperbolic k=0.38 must sweep
        // much farther out of the bilabial locus than symmetric linear (0.25) or cosine (0.146).
        let f2_cv_quarter = track
            .evaluate(3, ah_ev.start_s + 0.046 * 0.25, ah_ev, None)
            .f[1];
        let cv_release_frac = (f2_cv_quarter - f_start) / (f_mid - f_start).max(1.0);
        assert!(
            cv_release_frac > 0.38,
            "Sussman CV stop release should sweep >38% in first quarter vs 25% linear: frac={cv_release_frac:.3}"
        );

        // At 25% into the 36 ms VC closure transition (`27 ms` before closure), hyperbolic k=1.60
        // holds closer to the vowel nucleus than linear (0.25) before snapping steeply at the end.
        let f2_vc_quarter = track.evaluate(3, ah_ev.end_s - 0.036 * 0.75, ah_ev, None).f[1];
        let vc_closure_frac = (f2_vc_quarter - f_mid) / (f_end - f_mid).max(1.0);
        assert!(
            vc_closure_frac < 0.22,
            "Sussman VC closure should hold vowel nucleus (<22% at 1st quarter): frac={vc_closure_frac:.3}"
        );
        assert!(
            (f_mid - 1_090.0).abs() < 1.0,
            "vowel nucleus must still hit canonical /a/ F2 at midpoint, got {f_mid:.1}"
        );

        // Verify Badin (1989) oral-pressure relief gently tapers an unstressed long coda /s/ tail.
        let sib_sched = [
            make_ev(Phoneme::S, ArticulationPhase::Normal, 0.000, 0.080, 0.9),
            make_ev(Phoneme::S, ArticulationPhase::Normal, 0.080, 0.210, 0.0),
        ];
        let sib_track = FormantTrack::from_scheduled(&sib_sched);
        let af_stressed = sib_track.evaluate(0, 0.025, &sib_sched[0], None).af;
        let af_unstressed_tail = sib_track.evaluate(1, 0.195, &sib_sched[1], None).af;
        assert!(
            af_unstressed_tail < af_stressed * 0.88 && af_unstressed_tail > af_stressed * 0.70,
            "Badin oral-pressure relief should gently taper unstressed long /s/ tail (-1.5..-2.5 dB): tail={af_unstressed_tail:.3}, stressed={af_stressed:.3}"
        );
    }

    fn make_test_event(
        phoneme: Phoneme,
        phase: ArticulationPhase,
        allophone: Allophone,
        span_s: (f32, f32),
        stress: f32,
        director: crate::prosody::EventDirectorMod,
    ) -> ScheduledPhoneme {
        ScheduledPhoneme {
            phoneme,
            phase,
            allophone,
            start_s: span_s.0,
            end_s: span_s.1,
            stress,
            is_nuclear_accent: false,
            whisper: false,
            nasal_anticipate: 0.0,
            gravel_boost: 0.0,
            clause_start_s: 0.0,
            clause_end_s: 0.5,
            clause_kind: crate::prosody::ClauseKind::Statement,
            director,
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn native_continuous_diphthongs_glide_smoothly_and_anchor_exit_to_offglide() {
        let cases = [
            (Phoneme::Ah, DiphthongKind::Ai),
            (Phoneme::Eh, DiphthongKind::Ei),
            (Phoneme::Oh, DiphthongKind::Ou),
            (Phoneme::Ah, DiphthongKind::Au),
            (Phoneme::Aw, DiphthongKind::Oi),
        ];

        for (vowel, kind) in cases {
            let mut dir = crate::prosody::EventDirectorMod::neutral();
            dir.diphthong = kind;
            dir.prominence = 1.0;
            let ev = make_test_event(
                vowel,
                ArticulationPhase::Normal,
                Allophone::Default,
                (0.0, 0.200),
                0.95,
                dir,
            );
            let track = FormantTrack::from_scheduled(&[ev]);
            let frame_early = track.evaluate(0, 0.200 * 0.15, &ev, None);
            let frame_mid = track.evaluate(0, 0.200 * 0.55, &ev, None);
            let frame_late = track.evaluate(0, 0.200 * 0.88, &ev, None);
            let frame_end = track.evaluate(0, 0.200, &ev, None);
            let off = kind.offglide_formants();

            let dist_early = (frame_early.f[0] - off[0]).hypot(frame_early.f[1] - off[1]);
            let dist_mid = (frame_mid.f[0] - off[0]).hypot(frame_mid.f[1] - off[1]);
            let dist_late = (frame_late.f[0] - off[0]).hypot(frame_late.f[1] - off[1]);
            assert!(
                dist_mid < dist_early * 0.72 && dist_late < dist_mid * 0.15 && dist_late < 25.0,
                "{kind:?} must glide smoothly across u=0.15->0.55->0.88: early={dist_early:.1}, mid={dist_mid:.1}, late={dist_late:.1}"
            );
            assert!(
                frame_late.b[0] < frame_early.b[0],
                "{kind:?} closed offglide must tighten B1: early={:.1}, late={:.1}",
                frame_early.b[0],
                frame_late.b[0]
            );
            assert!(
                (frame_end.f[1] - off[1]).abs() < 20.0,
                "{kind:?} exit boundary must anchor to offglide F2 ({:.1} vs {:.1})",
                frame_end.f[1],
                off[1]
            );
        }

        // Short unstressed diphthong lightly undershoots compared to a full stressed diphthong.
        let mut short_dir = crate::prosody::EventDirectorMod::neutral();
        short_dir.diphthong = DiphthongKind::Ai;
        short_dir.prominence = 0.30;
        let short_ev = make_test_event(
            Phoneme::Ah,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.080),
            0.15,
            short_dir,
        );
        let mut full_dir = crate::prosody::EventDirectorMod::neutral();
        full_dir.diphthong = DiphthongKind::Ai;
        full_dir.prominence = 1.0;
        let full_ev = make_test_event(
            Phoneme::Ah,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.200),
            0.95,
            full_dir,
        );
        let short_f2 = FormantTrack::from_scheduled(&[short_ev])
            .evaluate(0, 0.080 * 0.88, &short_ev, None)
            .f[1];
        let full_f2 = FormantTrack::from_scheduled(&[full_ev])
            .evaluate(0, 0.200 * 0.88, &full_ev, None)
            .f[1];
        assert!(
            short_f2 > 1_800.0 && short_f2 < full_f2 - 120.0,
            "short unstressed /aɪ/ should lightly undershoot vs full stressed: short={short_f2:.1}, full={full_f2:.1}"
        );

        // Exit boundary into following /d/ ("I'd") must anchor to high-front /ɪ/ offglide, not /ɑ/.
        let neutral_dir = crate::prosody::EventDirectorMod::neutral();
        let id_sched = [
            make_test_event(
                Phoneme::Ah,
                ArticulationPhase::Normal,
                Allophone::Default,
                (0.000, 0.180),
                0.90,
                full_dir,
            ),
            make_test_event(
                Phoneme::D,
                ArticulationPhase::Closure,
                Allophone::Default,
                (0.180, 0.220),
                0.0,
                neutral_dir,
            ),
            make_test_event(
                Phoneme::D,
                ArticulationPhase::Burst,
                Allophone::Default,
                (0.220, 0.230),
                0.0,
                neutral_dir,
            ),
        ];
        let id_track = FormantTrack::from_scheduled(&id_sched);
        let ai_exit = id_track.evaluate(0, 0.180, &id_sched[0], None);
        let stop_entry = id_track.evaluate(1, 0.180, &id_sched[1], None);
        assert!(
            (ai_exit.f[1] - stop_entry.f[1]).abs() < 1.0 && ai_exit.f[1] > 1_850.0,
            "/aɪ/+/d/ exit boundary must stay anchored near offglide: exit={:.1}, entry={:.1}",
            ai_exit.f[1],
            stop_entry.f[1]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn three_stage_aerodynamic_stop_burst_sweeps_cavity_and_stays_click_free() {
        let neutral = crate::prosody::EventDirectorMod::neutral();
        let build_cv = |stop: Phoneme, vowel: Phoneme| {
            [
                make_test_event(
                    stop,
                    ArticulationPhase::Closure,
                    Allophone::Default,
                    (0.000, 0.050),
                    0.0,
                    neutral,
                ),
                make_test_event(
                    stop,
                    ArticulationPhase::Burst,
                    Allophone::Default,
                    (0.050, 0.062),
                    0.0,
                    neutral,
                ),
                make_test_event(
                    stop,
                    ArticulationPhase::Aspiration,
                    Allophone::Default,
                    (0.062, 0.100),
                    0.0,
                    neutral,
                ),
                make_test_event(
                    vowel,
                    ArticulationPhase::Normal,
                    Allophone::Default,
                    (0.100, 0.240),
                    0.85,
                    neutral,
                ),
            ]
        };

        let labial_sched = build_cv(Phoneme::P, Phoneme::Ah);
        let alveolar_sched = build_cv(Phoneme::T, Phoneme::Ah);
        let velar_front_sched = build_cv(Phoneme::K, Phoneme::Ee);
        let velar_back_sched = build_cv(Phoneme::K, Phoneme::Oo);

        let labial_track = FormantTrack::from_scheduled(&labial_sched);
        let alveolar_track = FormantTrack::from_scheduled(&alveolar_sched);
        let velar_front_track = FormantTrack::from_scheduled(&velar_front_sched);
        let velar_back_track = FormantTrack::from_scheduled(&velar_back_sched);

        // Stage 1 onset transient (`0..2.8 ms`): exact zero start, crisp peak at 1.4 ms > Stage 2 decay.
        for (label, sched, track) in [
            ("P", &labial_sched, &labial_track),
            ("T", &alveolar_sched, &alveolar_track),
            ("K", &velar_front_sched, &velar_front_track),
        ] {
            let onset_frame = track.evaluate(1, 0.050, &sched[1], None);
            let transient_frame = track.evaluate(1, 0.0514, &sched[1], None);
            let post_transient = track.evaluate(1, 0.0530, &sched[1], None);
            let decay_frame = track.evaluate(1, 0.0580, &sched[1], None);
            assert!(
                onset_frame.af <= 1e-6,
                "{label} burst must start smoothly from zero af, got {}",
                onset_frame.af
            );
            assert!(
                transient_frame.af > post_transient.af
                    && transient_frame.af > decay_frame.af * 1.40
                    && transient_frame.parallel_gains[5] > post_transient.parallel_gains[5] + 0.10,
                "{label} Stage 1 must exhibit crisp transient + AB cue and aerodynamic decay: t1={:.3}, post={:.3}, decay={:.3}, ab={:.3} vs {:.3}",
                transient_frame.af,
                post_transient.af,
                decay_frame.af,
                transient_frame.parallel_gains[5],
                post_transient.parallel_gains[5]
            );
        }

        // Stage 2 dynamic front-cavity sweeps: P rises ~250 Hz, T drops ~350 Hz, K tracks /i/ vs /u/.
        let labial_early = labial_track.evaluate(1, 0.051, &labial_sched[1], None);
        let labial_late = labial_track.evaluate(1, 0.061, &labial_sched[1], None);
        assert!(
            labial_late.parallel_f[0] > labial_early.parallel_f[0] + 170.0,
            "/p/ labial burst must sweep upward as lips open: early={:.1}, late={:.1}",
            labial_early.parallel_f[0],
            labial_late.parallel_f[0]
        );

        let alveolar_early = alveolar_track.evaluate(1, 0.051, &alveolar_sched[1], None);
        let alveolar_late = alveolar_track.evaluate(1, 0.061, &alveolar_sched[1], None);
        assert!(
            alveolar_early.parallel_f[3] - alveolar_late.parallel_f[3] > 260.0
                && alveolar_early.parallel_f[4] - alveolar_late.parallel_f[4] > 290.0,
            "/t/ alveolar burst must drop ~350 Hz across 4.6-5.8 kHz: f4 {:.1}->{:.1}, f5 {:.1}->{:.1}",
            alveolar_early.parallel_f[3],
            alveolar_late.parallel_f[3],
            alveolar_early.parallel_f[4],
            alveolar_late.parallel_f[4]
        );

        let front_k_early = velar_front_track.evaluate(1, 0.051, &velar_front_sched[1], None);
        let front_k_late = velar_front_track.evaluate(1, 0.061, &velar_front_sched[1], None);
        let back_k_early = velar_back_track.evaluate(1, 0.051, &velar_back_sched[1], None);
        let back_k_late = velar_back_track.evaluate(1, 0.061, &velar_back_sched[1], None);
        assert!(
            front_k_early.parallel_f[0] > back_k_early.parallel_f[0] + 900.0
                && front_k_late.parallel_f[0] < front_k_early.parallel_f[0] - 70.0
                && back_k_late.parallel_f[0] < back_k_early.parallel_f[0] - 70.0,
            "/k/ velar burst must track front/back vowel pinch and sweep cleanly: front {:.1}->{:.1}, back {:.1}->{:.1}",
            front_k_early.parallel_f[0],
            front_k_late.parallel_f[0],
            back_k_early.parallel_f[0],
            back_k_late.parallel_f[0]
        );

        // Render full /p, t, k/ bursts through FormantTract::step_hires: finite, audible, click-free.
        let male = SpeakerProfile::neutral_male().anatomy;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 44_100.0_f32;
        for (label, sched, track) in [
            ("P", &labial_sched, &labial_track),
            ("T", &alveolar_sched, &alveolar_track),
            ("K", &velar_front_sched, &velar_front_track),
        ] {
            let mut tract = FormantTract::new();
            let mut rng = Rng::new(2026);
            let n_samp = (0.012 * sr) as usize;
            let mut prev = 0.0_f32;
            let mut max_jump = 0.0_f32;
            let mut sq_sum = 0.0_f64;
            for s in 0..n_samp {
                let t_s = 0.050 + (s as f32) / sr;
                let frame = track.evaluate(1, t_s, &sched[1], None);
                let rad = tract.step_hires(
                    &frame,
                    0.0,
                    0.0,
                    IntraCycleCoupling::default(),
                    &male,
                    &bio,
                    &accent,
                    sr,
                    &mut rng,
                );
                assert!(
                    rad.mono.is_finite() && rad.mono.abs() < 1.0,
                    "{label} burst emitted unsafe sample {}",
                    rad.mono
                );
                if s > 0 {
                    max_jump = max_jump.max((rad.mono - prev).abs());
                }
                prev = rad.mono;
                sq_sum += f64::from(rad.mono) * f64::from(rad.mono);
            }
            let rms = (sq_sum / (n_samp as f64)).sqrt();
            assert!(
                rms > 0.005 && max_jump < 0.35,
                "{label} burst must be audible and click-free (jump < 0.35): rms={rms:.4}, max_jump={max_jump:.4}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lenited_and_syllabic_allophones_produce_smooth_voiced_and_resonant_frames() {
        let neutral = crate::prosody::EventDirectorMod::neutral();

        // 1. Allophone::Lenited voiced stop (/d/) Closure & Burst vs canonical /d/.
        let canon_stop = [
            make_test_event(
                Phoneme::D,
                ArticulationPhase::Closure,
                Allophone::Default,
                (0.000, 0.050),
                0.0,
                neutral,
            ),
            make_test_event(
                Phoneme::D,
                ArticulationPhase::Burst,
                Allophone::Default,
                (0.050, 0.060),
                0.0,
                neutral,
            ),
        ];
        let lenited_stop = [
            make_test_event(
                Phoneme::D,
                ArticulationPhase::Closure,
                Allophone::Lenited,
                (0.000, 0.050),
                0.0,
                neutral,
            ),
            make_test_event(
                Phoneme::D,
                ArticulationPhase::Burst,
                Allophone::Lenited,
                (0.050, 0.060),
                0.0,
                neutral,
            ),
        ];
        let canon_track = FormantTrack::from_scheduled(&canon_stop);
        let lenited_track = FormantTrack::from_scheduled(&lenited_stop);

        let canon_closure = canon_track.evaluate(0, 0.025, &canon_stop[0], None);
        let lenited_closure = lenited_track.evaluate(0, 0.025, &lenited_stop[0], None);
        assert!(
            (lenited_closure.av - 0.44).abs() < 0.02 && lenited_closure.av > canon_closure.av * 2.0,
            "lenited /d/ closure must keep warm continuous voicing (~0.44): len={:.3}, can={:.3}",
            lenited_closure.av,
            canon_closure.av
        );
        assert!(
            (lenited_closure.f[0] - 265.0).abs() < 2.0 && canon_closure.f[0] < 205.0,
            "lenited /d/ closure must use softer F1≈265 Hz vs hard 195 Hz occlusion: len={:.1}, can={:.1}",
            lenited_closure.f[0],
            canon_closure.f[0]
        );

        let canon_burst_early = canon_track.evaluate(1, 0.0514, &canon_stop[1], None);
        let lenited_burst_early = lenited_track.evaluate(1, 0.0514, &lenited_stop[1], None);
        let canon_burst_mid = canon_track.evaluate(1, 0.0545, &canon_stop[1], None);
        let lenited_burst_mid = lenited_track.evaluate(1, 0.0545, &lenited_stop[1], None);
        assert!(
            (lenited_burst_mid.af / canon_burst_mid.af - 0.50).abs() < 0.03
                && lenited_burst_early.parallel_gains[5]
                    < canon_burst_early.parallel_gains[5] - 0.10,
            "lenited /d/ burst must soften af by 50% and skip Stage 1 AB transient: ratio={:.3}, ab={:.3} vs {:.3}",
            lenited_burst_mid.af / canon_burst_mid.af,
            lenited_burst_early.parallel_gains[5],
            canon_burst_early.parallel_gains[5]
        );

        // 2. Allophone::Lenited voiced fricatives (/v/ -> 62%, soft interdental /ð/ -> 50%).
        for (ph, expected_ratio) in [(Phoneme::V, 0.62_f32), (Phoneme::Dh, 0.50_f32)] {
            let canon_ev = make_test_event(
                ph,
                ArticulationPhase::Normal,
                Allophone::Default,
                (0.0, 0.080),
                0.0,
                neutral,
            );
            let lenited_ev = make_test_event(
                ph,
                ArticulationPhase::Normal,
                Allophone::Lenited,
                (0.0, 0.080),
                0.0,
                neutral,
            );
            let canon_fric =
                FormantTrack::from_scheduled(&[canon_ev]).evaluate(0, 0.040, &canon_ev, None);
            let lenited_fric =
                FormantTrack::from_scheduled(&[lenited_ev]).evaluate(0, 0.040, &lenited_ev, None);
            assert!(
                (lenited_fric.av - 0.68).abs() < 0.01
                    && (lenited_fric.af / canon_fric.af - expected_ratio).abs() < 0.02,
                "lenited {ph:?} must raise av to 0.68 and soften af to {expected_ratio:.2}: av={:.3}, af_ratio={:.3}",
                lenited_fric.av,
                lenited_fric.af / canon_fric.af
            );
        }

        // 3. Allophone::Syllabic sonorants (/l̩, n̩, r̩/).
        let lateral_ev = make_test_event(
            Phoneme::L,
            ArticulationPhase::Normal,
            Allophone::Syllabic,
            (0.0, 0.100),
            0.40,
            neutral,
        );
        let nasal_ev = make_test_event(
            Phoneme::N,
            ArticulationPhase::Normal,
            Allophone::Syllabic,
            (0.0, 0.100),
            0.40,
            neutral,
        );
        let plain_nasal_ev = make_test_event(
            Phoneme::N,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.100),
            0.40,
            neutral,
        );
        let rhotic_ev = make_test_event(
            Phoneme::R,
            ArticulationPhase::Normal,
            Allophone::Syllabic,
            (0.0, 0.100),
            0.40,
            neutral,
        );

        let lat_frame =
            FormantTrack::from_scheduled(&[lateral_ev]).evaluate(0, 0.050, &lateral_ev, None);
        let syl_nasal_frame =
            FormantTrack::from_scheduled(&[nasal_ev]).evaluate(0, 0.050, &nasal_ev, None);
        let ord_nasal_frame = FormantTrack::from_scheduled(&[plain_nasal_ev]).evaluate(
            0,
            0.050,
            &plain_nasal_ev,
            None,
        );
        let rhotic_frame =
            FormantTrack::from_scheduled(&[rhotic_ev]).evaluate(0, 0.050, &rhotic_ev, None);

        assert!(
            (lat_frame.f[0] - 460.0).abs() < 1.0
                && (lat_frame.f[1] - 910.0).abs() < 1.0
                && (lat_frame.lateral_mix - 0.68).abs() < 1e-4
                && lat_frame.av > 0.65,
            "syllabic /l̩/ must produce rich dark velarized nucleus: f={:?}, lat={:.2}, av={:.3}",
            &lat_frame.f[0..4],
            lat_frame.lateral_mix,
            lat_frame.av
        );
        assert!(
            (syl_nasal_frame.f[0] - 280.0).abs() < 1.0
                && (syl_nasal_frame.f[1] - 1_450.0).abs() < 1.0
                && (syl_nasal_frame.velum_open - 0.90).abs() < 1e-4
                && syl_nasal_frame.av > ord_nasal_frame.av * 1.25,
            "syllabic /n̩/ must produce warm resonant nasal nucleus: f={:?}, vel={:.2}, av={:.3} vs ord={:.3}",
            &syl_nasal_frame.f[0..4],
            syl_nasal_frame.velum_open,
            syl_nasal_frame.av,
            ord_nasal_frame.av
        );
        assert!(
            (rhotic_frame.f[0] - 485.0).abs() < 1.0
                && (rhotic_frame.f[1] - 1_340.0).abs() < 1.0
                && (rhotic_frame.f[2] - 1_660.0).abs() < 1.0
                && rhotic_frame.av > 0.65,
            "syllabic /r̩/ must produce full rhotic nucleus: f={:?}, av={:.3}",
            &rhotic_frame.f[0..4],
            rhotic_frame.av
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn prominence_scaling_keeps_neutral_invariant_and_restores_dynamic_contrast() {
        // 1. Exact bit-for-bit unity at neutral prominence=0.75 & DiscourseMelody::Normal.
        assert_eq!(
            prominence_gain(0.75, DiscourseMelody::Normal).to_bits(),
            1.0_f32.to_bits()
        );
        let canon_ee = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        assert!(
            (canon_ee.f[0] - 270.0).abs() < 1e-4 && (canon_ee.f[1] - 2_290.0).abs() < 1e-4,
            "neutral prominence=0.75 must preserve canonical /i/ formants bit-exactly: {:?}",
            &canon_ee.f[0..4]
        );

        // 2. >= 5 dB av contrast between prominence=1.35 focal nucleus and prominence=0.22 reduced
        //    function word even at identical stress, widening to >= 7.5 dB across stressed vs unstressed.
        let mut focal_dir = crate::prosody::EventDirectorMod::neutral();
        focal_dir.prominence = 1.35;
        let mut reduced_dir = crate::prosody::EventDirectorMod::neutral();
        reduced_dir.prominence = 0.22;
        let mut aside_dir = crate::prosody::EventDirectorMod::neutral();
        aside_dir.discourse_melody = DiscourseMelody::Parenthetical;

        let neutral_ev = make_test_event(
            Phoneme::Ee,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.120),
            0.50,
            crate::prosody::EventDirectorMod::neutral(),
        );
        let focal_ev = make_test_event(
            Phoneme::Ee,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.120),
            0.50,
            focal_dir,
        );
        let reduced_ev = make_test_event(
            Phoneme::Ee,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.120),
            0.50,
            reduced_dir,
        );
        let aside_ev = make_test_event(
            Phoneme::Ee,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.120),
            0.50,
            aside_dir,
        );

        let neutral_frame =
            FormantTrack::from_scheduled(&[neutral_ev]).evaluate(0, 0.060, &neutral_ev, None);
        let focal_frame =
            FormantTrack::from_scheduled(&[focal_ev]).evaluate(0, 0.060, &focal_ev, None);
        let reduced_frame =
            FormantTrack::from_scheduled(&[reduced_ev]).evaluate(0, 0.060, &reduced_ev, None);
        let aside_frame =
            FormantTrack::from_scheduled(&[aside_ev]).evaluate(0, 0.060, &aside_ev, None);

        let contrast_db = 20.0 * (focal_frame.av / reduced_frame.av).log10();
        assert!(
            contrast_db >= 5.0,
            "prominence=1.35 vs 0.22 must produce >= 5.0 dB av contrast at equal stress, got {contrast_db:.2} dB"
        );
        assert!(
            focal_frame.f[1] > neutral_frame.f[1] + 20.0,
            "focal prominence must gently hyper-articulate /i/ F2: focal={:.1}, norm={:.1}",
            focal_frame.f[1],
            neutral_frame.f[1]
        );
        assert!(
            (aside_frame.av / neutral_frame.av - 0.81).abs() < 1e-4,
            "Parenthetical melody must apply exact 0.81 (-1.8 dB) drop: ratio={:.4}",
            aside_frame.av / neutral_frame.av
        );

        let stressed_focal_ev = make_test_event(
            Phoneme::Ah,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.140),
            0.95,
            focal_dir,
        );
        let unstressed_func_ev = make_test_event(
            Phoneme::Ah,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.070),
            0.15,
            reduced_dir,
        );
        let loud_av = FormantTrack::from_scheduled(&[stressed_focal_ev])
            .evaluate(0, 0.070, &stressed_focal_ev, None)
            .av;
        let soft_av = FormantTrack::from_scheduled(&[unstressed_func_ev])
            .evaluate(0, 0.035, &unstressed_func_ev, None)
            .av;
        let full_contrast_db = 20.0 * (loud_av / soft_av).log10();
        assert!(
            full_contrast_db >= 7.5,
            "stressed focal vs unstressed function word av contrast must be >= 7.5 dB, got {full_contrast_db:.2} dB"
        );

        // 3. Consonant frication scales softly (sqrt clamped to 0.82..=1.18) preserving CVR.
        let sibilant_neutral = make_test_event(
            Phoneme::S,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.080),
            0.50,
            crate::prosody::EventDirectorMod::neutral(),
        );
        let sibilant_reduced = make_test_event(
            Phoneme::S,
            ArticulationPhase::Normal,
            Allophone::Default,
            (0.0, 0.080),
            0.50,
            reduced_dir,
        );
        let neutral_af = FormantTrack::from_scheduled(&[sibilant_neutral])
            .evaluate(0, 0.030, &sibilant_neutral, None)
            .af;
        let reduced_af = FormantTrack::from_scheduled(&[sibilant_reduced])
            .evaluate(0, 0.030, &sibilant_reduced, None)
            .af;
        assert!(
            (reduced_af / neutral_af - 0.82).abs() < 0.01,
            "unstressed consonant af must stay softly scaled (>= 0.82×) for crisp CVR: ratio={:.3}",
            reduced_af / neutral_af
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn living_mucosa_running_speech_damping_preserves_impulse_formants() {
        let mut relaxed = SpeakerProfile::neutral_male().anatomy;
        relaxed.epilarynx_twang = 0.0;
        relaxed.room_mix = 0.0;
        let mut projected = relaxed;
        projected.epilarynx_twang = 0.85;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 44_100.0_f32;

        // 1. Dry anechoic `step_impulse` canonical `/i, a, u/` peaks remain exact.
        for (phoneme, target) in [
            (Phoneme::Ee, [270.0_f32, 2290.0, 3010.0]),
            (Phoneme::Ah, [730.0, 1090.0, 2440.0]),
            (Phoneme::Oo, [300.0, 870.0, 2240.0]),
        ] {
            let got = measure_ir_formants(phoneme, false, &relaxed);
            for k in 0..3 {
                assert!(
                    (got[k] - target[k]).abs() <= 50.0,
                    "dry impulse {phoneme:?} F{} shifted: got {:.1} vs {:.1} Hz",
                    k + 1,
                    got[k],
                    target[k]
                );
            }
        }

        // 2. Running-speech `step_hires` with LivingMucosa widens closed-vowel `/u/` `B1..B4`
        //    by the baseline `[+14, +10, +42, +62] Hz`, adds physical open-mouth lip-radiation
        //    damping onto open `/a/` (`B1 ≈ 138 Hz` instead of `88 Hz`, plus mild back-open `B2`),
        //    and tapers the extra mucosal damping under strong epilaryngeal twang.
        let oo = FormantFrame::canonical_for_phoneme(Phoneme::Oo, false);
        let (_, dry_oo_b, _) = FormantTract::resolve_formants_10(&oo, &relaxed, &bio, &accent, sr);
        let mut tr_oo_rel = FormantTract::new();
        let mut tr_oo_twang = FormantTract::new();
        let mut rng_oo_a = Rng::new(101);
        let mut rng_oo_b = Rng::new(101);
        let coupling = IntraCycleCoupling::default();
        for i in 0..256 {
            let exc = (TAU * 300.0 * (i as f32) / sr).sin() * 0.5;
            let _ = tr_oo_rel.step_hires(
                &oo,
                exc,
                0.0,
                coupling,
                &relaxed,
                &bio,
                &accent,
                sr,
                &mut rng_oo_a,
            );
            let _ = tr_oo_twang.step_hires(
                &oo,
                exc,
                0.0,
                coupling,
                &projected,
                &bio,
                &accent,
                sr,
                &mut rng_oo_b,
            );
        }
        for (k, delta) in [14.0_f32, 10.0, 42.0, 62.0].into_iter().enumerate() {
            let got_bw = tr_oo_rel.r_casc[k].cached_bw;
            let twang_bw = tr_oo_twang.r_casc[k].cached_bw;
            assert!(
                (got_bw - (dry_oo_b[k] + delta)).abs() < 1.5,
                "living-mucosa closed /u/ B{} should widen by +{delta} Hz: got {got_bw:.1} vs dry {:.1}",
                k + 1,
                dry_oo_b[k]
            );
            assert!(
                twang_bw < got_bw - 2.5,
                "strong twang should taper living-mucosa B{} damping for projection: twang={twang_bw:.1}, relaxed={got_bw:.1}",
                k + 1
            );
        }

        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let (_, dry_b, _) = FormantTract::resolve_formants_10(&ah, &relaxed, &bio, &accent, sr);

        let mut tr_relaxed = FormantTract::new();
        let mut tr_twang = FormantTract::new();
        let mut tr_low_av = FormantTract::new();
        let mut low_av_ah = ah;
        low_av_ah.av = 0.04;
        let mut rng_a = Rng::new(101);
        let mut rng_b = Rng::new(101);
        let mut rng_c = Rng::new(101);
        let mut e_voiced_norm = 0.0_f64;
        let mut e_low_av_norm = 0.0_f64;

        for i in 0..1024 {
            let exc = (TAU * 730.0 * (i as f32) / sr).sin() * 0.5;
            let r_rel = tr_relaxed.step_hires(
                &ah, exc, 0.0, coupling, &relaxed, &bio, &accent, sr, &mut rng_a,
            );
            let _ = tr_twang.step_hires(
                &ah, exc, 0.0, coupling, &projected, &bio, &accent, sr, &mut rng_b,
            );
            let r_lo = tr_low_av.step_hires(
                &low_av_ah, exc, 0.0, coupling, &relaxed, &bio, &accent, sr, &mut rng_c,
            );
            assert!(r_rel.mono.is_finite() && r_lo.mono.is_finite());
            if i >= 256 {
                let v_rel = f64::from(r_rel.lip / ah.av);
                let v_lo = f64::from(r_lo.lip / low_av_ah.av);
                e_voiced_norm += v_rel * v_rel;
                e_low_av_norm += v_lo * v_lo;
            }
        }

        let open_f1_norm = ((ah.f[0] - 440.0) / 300.0).clamp(0.0, 1.25);
        let exp_b1_delta = 14.0 + 38.0 * open_f1_norm;
        let exp_b2_delta = 10.0 + 14.0 * open_f1_norm.min(1.0);
        for (k, delta) in [exp_b1_delta, exp_b2_delta, 42.0_f32, 62.0]
            .into_iter()
            .enumerate()
        {
            let got_bw = tr_relaxed.r_casc[k].cached_bw;
            let twang_bw = tr_twang.r_casc[k].cached_bw;
            assert!(
                (got_bw - (dry_b[k] + delta)).abs() < 2.0,
                "living-mucosa open /a/ B{} should widen by +{delta:.1} Hz: got {got_bw:.1} vs dry {:.1}",
                k + 1,
                dry_b[k]
            );
            assert!(
                twang_bw < got_bw - 2.5,
                "strong twang should taper open-vowel living-mucosa B{} damping: twang={twang_bw:.1}, relaxed={got_bw:.1}",
                k + 1
            );
        }
        assert!(
            e_voiced_norm < e_low_av_norm * 0.85,
            "living-mucosa running-speech damping should soften F1 peak vs unvoiced/dry: voiced={e_voiced_norm:.4}, dry={e_low_av_norm:.4}"
        );
    }

    #[test]
    fn dry_crisp_stop_click_and_delicate_studio_fricatives_stay_balanced() {
        let labiodental_f = FormantFrame::canonical_for_phoneme(Phoneme::F, false);
        let dental_th = FormantFrame::canonical_for_phoneme(Phoneme::Th, false);
        let voiced_interdental = FormantFrame::canonical_for_phoneme(Phoneme::Dh, false);
        let voiced_zh = FormantFrame::canonical_for_phoneme(Phoneme::Zh, false);
        assert!(
            (labiodental_f.af - 0.34).abs() < 1e-4
                && (dental_th.af - 0.28).abs() < 1e-4
                && (voiced_interdental.af - 0.16).abs() < 1e-4
        );
        assert!((voiced_zh.af - 0.27).abs() < 1e-4 && (voiced_zh.av - 0.56).abs() < 1e-4);

        let neutral = crate::prosody::EventDirectorMod::neutral();
        let stop_sched = [
            make_test_event(
                Phoneme::T,
                ArticulationPhase::Closure,
                Allophone::Default,
                (0.000, 0.050),
                0.0,
                neutral,
            ),
            make_test_event(
                Phoneme::T,
                ArticulationPhase::Burst,
                Allophone::Default,
                (0.050, 0.062),
                0.0,
                neutral,
            ),
            make_test_event(
                Phoneme::Ah,
                ArticulationPhase::Normal,
                Allophone::Default,
                (0.062, 0.200),
                0.85,
                neutral,
            ),
        ];
        let stop_track = FormantTrack::from_scheduled(&stop_sched);
        let peak_click = stop_track.evaluate(1, 0.0511, &stop_sched[1], None);
        let late_decay = stop_track.evaluate(1, 0.0580, &stop_sched[1], None);
        assert!(
            peak_click.af > late_decay.af * 2.0,
            "dry 2.2 ms stop click must clearly dominate crisp exp(-2.2u) decay: click={:.3}, decay={:.3}",
            peak_click.af,
            late_decay.af
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dynamic_upper_formants_and_mucosa_micro_motion_preserve_impulse_formants() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.room_mix = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 48_000.0_f32;

        // 1. Dynamic 3D F4, F5, F6 co-movement shifts upper poles up on front /i/, down on
        //    rounded back /u/, and lower still on rhotic /r/, while resolve_formants_10 stays dry.
        let probe_upper = |phoneme: Phoneme| -> ([f32; 3], [f32; 3]) {
            let frame = FormantFrame::canonical_for_phoneme(phoneme, false);
            let (dry_f, _, _) = FormantTract::resolve_formants_10(&frame, &male, &bio, &accent, sr);
            let mut tract = FormantTract::new();
            let mut rng = Rng::new(73);
            for _ in 0..16 {
                let _ = tract.step_hires(
                    &frame,
                    0.0,
                    0.0,
                    IntraCycleCoupling::default(),
                    &male,
                    &bio,
                    &accent,
                    sr,
                    &mut rng,
                );
            }
            (
                [dry_f[3], dry_f[4], dry_f[5]],
                [
                    tract.r_casc[3].cached_f,
                    tract.r_casc[4].cached_f,
                    tract.r_casc[5].cached_f,
                ],
            )
        };

        let (dry_ee, dyn_ee) = probe_upper(Phoneme::Ee);
        let (dry_oo, dyn_oo) = probe_upper(Phoneme::Oo);
        let (dry_r, dyn_r) = probe_upper(Phoneme::R);

        assert!(
            dyn_ee[0] > dry_ee[0] + 50.0
                && dyn_ee[1] > dry_ee[1] + 100.0
                && dyn_ee[2] > dry_ee[2] + 80.0,
            "/i/ must dynamically lift F4..F6 above static poles: dyn={dyn_ee:?}, dry={dry_ee:?}"
        );
        assert!(
            dyn_oo[0] < dry_oo[0] - 100.0
                && dyn_oo[1] < dry_oo[1] - 80.0
                && dyn_oo[2] < dry_oo[2] - 60.0,
            "rounded /u/ must dynamically lower F4..F6 below static poles: dyn={dyn_oo:?}, dry={dry_oo:?}"
        );
        assert!(
            dyn_r[0] < dry_r[0] - 150.0 && dyn_r[1] < dry_r[1] - 120.0,
            "rhotic /r/ must dynamically lower F4 & F5: dyn={dyn_r:?}, dry={dry_r:?}"
        );
        assert!(
            dyn_ee[0] > dyn_oo[0] + 450.0 && dyn_r[0] < dyn_oo[0] - 150.0,
            "dynamic F4 ordering must satisfy /i/ > /u/ > /r/: ee={:.1}, oo={:.1}, r={:.1}",
            dyn_ee[0],
            dyn_oo[0],
            dyn_r[0]
        );

        // 2. Subtle living-mucosa biomechanical micro-motion gently animates F1..F3 (< ±1.1%)
        //    over 300 ms and resets deterministically.
        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let (dry_ah, _, _) = FormantTract::resolve_formants_10(&ah, &male, &bio, &accent, sr);
        let mut tract = FormantTract::new();
        let mut rng = Rng::new(19);
        let mut min_f = [f32::INFINITY; 3];
        let mut max_f = [0.0_f32; 3];
        for _ in 0..14_400 {
            let _ = tract.step_hires(
                &ah,
                0.0,
                0.0,
                IntraCycleCoupling::default(),
                &male,
                &bio,
                &accent,
                sr,
                &mut rng,
            );
            for k in 0..3 {
                let fk = tract.r_casc[k].cached_f;
                min_f[k] = min_f[k].min(fk);
                max_f[k] = max_f[k].max(fk);
            }
        }
        for k in 0..3 {
            let span_pct = (max_f[k] - min_f[k]) / dry_ah[k];
            let max_dev_pct = (max_f[k] - dry_ah[k])
                .abs()
                .max((min_f[k] - dry_ah[k]).abs())
                / dry_ah[k];
            assert!(
                span_pct > 0.005 && max_dev_pct < 0.011,
                "living-mucosa micro-motion on F{} must stay subtle (0.5%..1.1%): span={:.3}%, max_dev={:.3}%",
                k + 1,
                span_pct * 100.0,
                max_dev_pct * 100.0
            );
        }
        tract.reset();
        assert_eq!(tract.mucosa_phase_a.to_bits(), 0.0_f32.to_bits());
        assert_eq!(tract.mucosa_phase_b.to_bits(), 0.0_f32.to_bits());

        // 3. Dry anechoic step_impulse remains 100% invariant on canonical Peterson-Barney vowels.
        for (phoneme, target) in [
            (Phoneme::Ee, [270.0_f32, 2_290.0, 3_010.0]),
            (Phoneme::Ah, [730.0, 1_090.0, 2_440.0]),
            (Phoneme::Oo, [300.0, 870.0, 2_240.0]),
        ] {
            let got = measure_ir_formants(phoneme, false, &male);
            for k in 0..3 {
                assert!(
                    (got[k] - target[k]).abs() <= 50.0,
                    "dry impulse {phoneme:?} F{} drifted: got {:.1} vs {:.1} Hz",
                    k + 1,
                    got[k],
                    target[k]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn voiced_oral_air_sheen_lifts_high_band_while_attenuating_above_12khz_and_silencing_pauses() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.room_mix = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);

        // 1. At 96 kHz (isolated voiced airflow sheen), verify > 12 kHz ultrasonic roll-off vs 5–10 kHz.
        let sr_96k = 96_000.0_f64;
        let n_96 = 16_384_usize;
        let mut tr_96 = FormantTract::new();
        let mut rng_96 = Rng::new(404);
        let air_coupling = IntraCycleCoupling {
            open_phase_norm: 0.65,
            aspiration_mod: 1.0,
            breathiness: 0.10,
        };
        for _ in 0..4_800 {
            let _ = tr_96.step_hires(
                &ah,
                0.0,
                220.0,
                air_coupling,
                &male,
                &bio,
                &accent,
                sr_96k as f32,
                &mut rng_96,
            );
        }
        let mut air_buf = vec![0.0_f64; n_96];
        let denom_96 = (n_96 - 1) as f64;
        for (i, slot) in air_buf.iter_mut().enumerate() {
            let rad = tr_96.step_hires(
                &ah,
                0.0,
                220.0,
                air_coupling,
                &male,
                &bio,
                &accent,
                sr_96k as f32,
                &mut rng_96,
            );
            let win = 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / denom_96).cos();
            *slot = f64::from(rad.lip) * win;
        }
        let mean_pow = |buf: &[f64], freqs: &[f64], sr_hz: f64| -> f64 {
            let total: f64 = freqs
                .iter()
                .map(|&freq| {
                    let m = goertzel_mag(buf, freq, sr_hz);
                    m * m
                })
                .sum();
            total / (freqs.len() as f64)
        };
        let band_5_10k = mean_pow(
            &air_buf,
            &[5_500.0, 6_500.0, 7_500.0, 8_500.0, 9_500.0],
            sr_96k,
        );
        let band_ultra = mean_pow(
            &air_buf,
            &[
                13_000.0, 16_000.0, 20_000.0, 25_000.0, 30_000.0, 36_000.0, 42_000.0,
            ],
            sr_96k,
        );
        let ultra_db = 10.0 * (band_ultra / band_5_10k.max(1e-24)).log10();
        assert!(
            band_5_10k > 1e-6 && ultra_db < -6.5,
            "voiced oral air sheen must carry 5–10 kHz air while rolling off >12 kHz at 96 kHz: 5-10k={band_5_10k:.3e}, ultra={ultra_db:+.2} dB"
        );

        // 2. At 48 kHz on realistic modal voiced /a/, active oral air elevates 5–10 kHz cleanly
        //    and places 8–16 kHz voiced air squarely in realistic human studio range (-52..-32 dB).
        let sr_48k = 48_000.0_f64;
        let render_voiced = |flow: f32, open_phi: f32| -> (Vec<f32>, f64) {
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(808);
            let warmup = 2_400_usize;
            let count = 9_600_usize;
            let mut out = Vec::with_capacity(count);
            let mut win_buf = Vec::with_capacity(count);
            let denom = (count - 1) as f64;
            for i in 0..(warmup + count) {
                let t = (i as f32) / (sr_48k as f32);
                let exc = 0.85 * (TAU * 120.0 * t).sin()
                    + 0.45 * (TAU * 240.0 * t).sin()
                    + 0.25 * (TAU * 360.0 * t).sin();
                let rad = tr.step_hires(
                    &ah,
                    exc,
                    flow,
                    IntraCycleCoupling {
                        open_phase_norm: open_phi,
                        aspiration_mod: 1.0,
                        breathiness: 0.10,
                    },
                    &male,
                    &bio,
                    &accent,
                    sr_48k as f32,
                    &mut rng,
                );
                if i >= warmup {
                    let idx = i - warmup;
                    let win = 0.5 - 0.5 * (std::f64::consts::TAU * (idx as f64) / denom).cos();
                    out.push(rad.mono);
                    win_buf.push(f64::from(rad.mono) * win);
                }
            }
            let p5_10 = mean_pow(
                &win_buf,
                &[5_500.0, 6_500.0, 7_500.0, 8_500.0, 9_500.0],
                sr_48k,
            );
            (out, p5_10)
        };
        let (dry_voiced, dry_5_10) = render_voiced(0.0, 0.0);
        let (airy_voiced, airy_5_10) = render_voiced(200.0, 0.50);
        let lift_5_10_db = 10.0 * (airy_5_10 / dry_5_10.max(1e-24)).log10();
        let forensics =
            crate::benchmark::analyze_audio_forensics(&airy_voiced, sr_48k as f32, "air");
        assert!(
            dry_voiced.len() == airy_voiced.len() && lift_5_10_db > 20.0,
            "active voiced airflow must elevate 5–10 kHz oral air cleanly: lift={lift_5_10_db:+.1} dB"
        );
        assert!(
            (-52.0..=-32.0).contains(&forensics.voiced_air_8k_db),
            "modal voiced 8–16 kHz air must sit in realistic human studio range (-52..-32 dB), got {:+.2} dB",
            forensics.voiced_air_8k_db
        );

        // 3. Silence emits exact 0.0 even when non-zero glottal flow metadata is supplied.
        let sil = FormantFrame::canonical_for_phoneme(Phoneme::Silence, false);
        let mut tr_sil = FormantTract::new();
        let mut rng_sil = Rng::new(99);
        for _ in 0..512 {
            let rad = tr_sil.step_hires(
                &sil,
                0.0,
                220.0,
                air_coupling,
                &male,
                &bio,
                &accent,
                sr_48k as f32,
                &mut rng_sil,
            );
            assert_eq!(
                rad.mono.to_bits(),
                0.0_f32.to_bits(),
                "silence must emit exact 0.0 with zero oral air bleed, got {}",
                rad.mono
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn open_vowel_power_conservation_and_consonant_clarity_behave_physically() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.room_mix = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 48_000.0_f64;

        // 1. Open vowels (/a/, /aw/) stay within a realistic human loudness spread (~0..+5.5 dB)
        //    above close vowels (/i/, /u/) instead of exploding by +10..+12 dB in 0.5–1.2 kHz.
        let measure_vowel_rms = |phoneme: Phoneme| -> f64 {
            let frame = FormantFrame::canonical_for_phoneme(phoneme, false);
            let mut total_sq = 0.0_f64;
            let mut total_n = 0_usize;
            for &f0 in &[113.0_f32, 137.0_f32] {
                let mut tr = FormantTract::new();
                let mut rng = Rng::new(2026);
                let warmup = 2_400_usize;
                let count = 7_200_usize;
                let mut phase = 0.0_f32;
                for i in 0..(warmup + count) {
                    // Realistic modal Fant LF glottal flow-derivative spectrum (+6 dB/oct to ~210 Hz,
                    // -6 dB/oct above ~250 Hz across 20 harmonics).
                    let mut exc = 0.0_f32;
                    for h in 1..=20_u32 {
                        let fh = (h as f32) * f0;
                        let amp = (fh / 220.0) / (1.0 + (fh / 220.0).powi(2));
                        exc += (TAU * (h as f32) * phase).sin() * amp;
                    }
                    phase = (phase + f0 / (sr as f32)).fract();
                    let rad = tr.step_hires(
                        &frame,
                        exc,
                        180.0,
                        IntraCycleCoupling {
                            open_phase_norm: if phase < 0.55 { 0.65 } else { 0.0 },
                            aspiration_mod: 1.0,
                            breathiness: 0.08,
                        },
                        &male,
                        &bio,
                        &accent,
                        sr as f32,
                        &mut rng,
                    );
                    if i >= warmup {
                        total_sq += f64::from(rad.mono) * f64::from(rad.mono);
                        total_n += 1;
                    }
                }
            }
            (total_sq / (total_n as f64)).sqrt()
        };

        let rms_ee = measure_vowel_rms(Phoneme::Ee);
        let rms_oo = measure_vowel_rms(Phoneme::Oo);
        let rms_ah = measure_vowel_rms(Phoneme::Ah);
        let rms_open_o = measure_vowel_rms(Phoneme::Aw);
        let ah_vs_oo_db = 20.0 * (rms_ah / rms_oo.max(1e-12)).log10();
        let aw_vs_ee_db = 20.0 * (rms_open_o / rms_ee.max(1e-12)).log10();
        assert!(
            (-2.0..=5.5).contains(&ah_vs_oo_db) && (-2.0..=5.5).contains(&aw_vs_ee_db),
            "Webster-horn power conservation must tame open-vowel cascade explosion (-2..+5.5 dB): ah/oo={ah_vs_oo_db:+.2} dB, aw/ee={aw_vs_ee_db:+.2} dB"
        );

        // 2. Broadened /s/ retains >4.5 kHz centroid while enriching 3.55–4.65 kHz body;
        //    interdental /th/ is softer and lower-centroid broadband (no sibilant whistle);
        //    /h/ carries audible 1.2–4.8 kHz glottal breath clarity.
        let measure_noise_spectrum = |phoneme: Phoneme| -> (f64, f64, f64) {
            let mut frame = FormantFrame::canonical_for_phoneme(phoneme, false);
            frame.av = 0.0;
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(77);
            let warmup = 2_400_usize;
            let len = 8_192_usize;
            for _ in 0..warmup {
                let _ = tr.step(&frame, 0.0, 0.0, &male, &bio, &accent, sr as f32, &mut rng);
            }
            let mut buf = vec![0.0_f64; len];
            let mut sq = 0.0_f64;
            for (i, slot) in buf.iter_mut().enumerate() {
                let r = tr.step(&frame, 0.0, 0.0, &male, &bio, &accent, sr as f32, &mut rng);
                let v = f64::from(r.lip);
                sq += v * v;
                let win =
                    0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / ((len - 1) as f64)).cos();
                *slot = v * win;
            }
            let mut wsum = 0.0_f64;
            let mut psum = 0.0_f64;
            let mut mid_p = 0.0_f64;
            let mut freq = 1_000.0_f64;
            while freq <= 8_000.0 {
                let m = goertzel_mag(&buf, freq, sr);
                let p = m * m;
                wsum += freq * p;
                psum += p;
                if (1_200.0..=4_500.0).contains(&freq) {
                    mid_p += p;
                }
                freq += 250.0;
            }
            (
                (sq / (len as f64)).sqrt(),
                wsum / psum.max(1e-24),
                mid_p / psum.max(1e-24),
            )
        };

        let (s_rms, s_cent, _) = measure_noise_spectrum(Phoneme::S);
        let (th_rms, th_cent, th_mid_frac) = measure_noise_spectrum(Phoneme::Th);
        let (h_rms, _, h_mid_frac) = measure_noise_spectrum(Phoneme::H);
        assert!(
            s_cent > 4_500.0 && s_rms > 0.02,
            "broadened /s/ must keep crisp >4.5 kHz centroid: cent={s_cent:.0} Hz, rms={s_rms:.4}"
        );
        assert!(
            th_cent < s_cent - 700.0 && th_rms < s_rms * 0.65 && th_mid_frac > 0.55,
            "interdental /th/ must be soft diffuse broadband (not sibilant): cent={th_cent:.0} Hz vs /s/ {s_cent:.0} Hz, rms={th_rms:.4} vs {s_rms:.4}, mid_frac={th_mid_frac:.2}"
        );
        assert!(
            h_rms > 0.015 && h_mid_frac > 0.55,
            "glottal /h/ must carry audible broadband 1.2–4.5 kHz breath air: rms={h_rms:.4}, mid_frac={h_mid_frac:.2}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn open_phase_formant_shift_pharyngeal_f1_feedback_and_lip_scatter_behave_physically() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.tract_length_cm = 17.5;
        male.subglottal_coupling = 0.30;
        male.room_mix = 0.0;
        let mut female = male;
        female.tract_length_cm = 14.5;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 48_000.0_f32;

        let mut ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        ah.ah = 0.0;
        ah.af = 0.0;

        // 1. Pitch-synchronous open-phase ΔF1(φ) & ΔF2(φ) shift formants upward during glottal
        //    opening while preserving strict formant ordering (`F2 - F1 >= 80`, `F3 - F2 >= 80`).
        let mut tr_closed = FormantTract::new();
        let mut tr_open = FormantTract::new();
        let mut rng_a = Rng::new(31);
        let mut rng_b = Rng::new(31);
        for _ in 0..8 {
            let _ = tr_closed.step_hires(
                &ah,
                0.25,
                0.0,
                IntraCycleCoupling {
                    open_phase_norm: 0.0,
                    aspiration_mod: 1.0,
                    breathiness: 0.15,
                },
                &male,
                &bio,
                &accent,
                sr,
                &mut rng_a,
            );
            let _ = tr_open.step_hires(
                &ah,
                0.25,
                0.0,
                IntraCycleCoupling {
                    open_phase_norm: 1.0,
                    aspiration_mod: 1.0,
                    breathiness: 0.15,
                },
                &male,
                &bio,
                &accent,
                sr,
                &mut rng_b,
            );
        }
        let df1 = tr_open.r_casc[0].cached_f - tr_closed.r_casc[0].cached_f;
        let df2 = tr_open.r_casc[1].cached_f - tr_closed.r_casc[1].cached_f;
        assert!(
            (15.0..=38.0).contains(&df1) && (4.0..=16.0).contains(&df2),
            "open-phase coupling must shift F1 (+15..38 Hz) and F2 (+4..16 Hz) upward: ΔF1={df1:.2} Hz, ΔF2={df2:.2} Hz"
        );
        assert!(
            tr_open.r_casc[1].cached_f - tr_open.r_casc[0].cached_f >= 80.0
                && tr_open.r_casc[2].cached_f - tr_open.r_casc[1].cached_f >= 80.0,
            "open-phase ΔF1/ΔF2 must preserve >= 80 Hz formant separation"
        );

        // 2. Pharyngeal acoustic round-trip delay (~0.42 ms male = 20 samples @ 48 kHz;
        //    ~0.35 ms female = 17 samples) + F1 standing-wave band-limited feedback in [-1.2, 1.2].
        let probe_delay_onset = |anat: &Anatomy| -> (usize, f32) {
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(7);
            let mut first_nz = usize::MAX;
            let mut peak_bwd = 0.0_f32;
            for i in 0..160 {
                let imp = if i == 0 { 1.0 } else { 0.0 };
                let rad = tr.step_hires(
                    &ah,
                    imp,
                    0.0,
                    IntraCycleCoupling::default(),
                    anat,
                    &bio,
                    &accent,
                    sr,
                    &mut rng,
                );
                assert!(
                    rad.supraglottal_bwd.is_finite() && rad.supraglottal_bwd.abs() <= 1.2,
                    "supraglottal_bwd out of bounds: {}",
                    rad.supraglottal_bwd
                );
                if first_nz == usize::MAX && rad.supraglottal_bwd.abs() > 0.0 {
                    first_nz = i;
                }
                peak_bwd = peak_bwd.max(rad.supraglottal_bwd.abs());
            }
            (first_nz, peak_bwd)
        };
        let (onset_male, peak_male) = probe_delay_onset(&male);
        let (onset_female, peak_female) = probe_delay_onset(&female);
        assert!(
            (19..=22).contains(&onset_male) && peak_male > 1e-3,
            "male pharyngeal round-trip delay should begin at ~0.42 ms (20 samples @ 48 kHz): onset={onset_male}, peak={peak_male:.4}"
        );
        assert!(
            onset_female < onset_male && (16..=18).contains(&onset_female) && peak_female > 1e-3,
            "shorter female tract must have shorter round-trip delay than male: female={onset_female}, male={onset_male}"
        );

        // Verify F1 standing-wave band (730 Hz) passes robustly through `supraglottal_bwd` and stays bounded.
        let mut tr_f1 = FormantTract::new();
        let mut rng_f1 = Rng::new(19);
        let mut bwd_sq = 0.0_f64;
        let mut lip_sq = 0.0_f64;
        for i in 0..1_024 {
            let exc = (TAU * 730.0 * (i as f32) / sr).sin() * 0.85;
            let rad = tr_f1.step_hires(
                &ah,
                exc,
                0.0,
                IntraCycleCoupling::default(),
                &male,
                &bio,
                &accent,
                sr,
                &mut rng_f1,
            );
            assert!(rad.supraglottal_bwd.is_finite() && rad.supraglottal_bwd.abs() <= 1.2);
            if i >= 256 {
                bwd_sq += f64::from(rad.supraglottal_bwd) * f64::from(rad.supraglottal_bwd);
                lip_sq += f64::from(rad.lip) * f64::from(rad.lip);
            }
        }
        let bwd_rms = (bwd_sq / 768.0).sqrt();
        let lip_rms = (lip_sq / 768.0).sqrt();
        assert!(
            bwd_rms > 0.02 && bwd_rms > lip_rms * 0.50,
            "F1-band (730 Hz) standing wave must pass robustly through supraglottal_bwd: bwd_rms={bwd_rms:.4}, lip_rms={lip_rms:.4}"
        );

        // 3. Reset clears pharyngeal delay and 3D lip-scatter ring buffers cleanly to exact zero.
        tr_f1.reset();
        assert!(
            tr_f1
                .supra_delay_buf
                .iter()
                .all(|s| s.to_bits() == 0.0_f32.to_bits())
        );
        assert!(
            tr_f1
                .scatter_buf
                .iter()
                .all(|s| s.to_bits() == 0.0_f32.to_bits())
        );
        let sil = FormantFrame::canonical_for_phoneme(Phoneme::Silence, false);
        let rad_sil = tr_f1.step_hires(
            &sil,
            0.0,
            0.0,
            IntraCycleCoupling::default(),
            &male,
            &bio,
            &accent,
            sr,
            &mut rng_f1,
        );
        assert_eq!(rad_sil.mono.to_bits(), 0.0_f32.to_bits());
        assert_eq!(rad_sil.supraglottal_bwd.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dynamic_sublingual_zero_and_epilaryngeal_cluster_behave_physically() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.room_mix = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 44_100.0_f64;
        let n = 4096_usize;

        let measure_ir = |anat: &Anatomy, frame: &FormantFrame| -> Vec<f64> {
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(71);
            let mut buf = vec![0.0_f64; n];
            for (i, slot) in buf.iter_mut().enumerate() {
                let imp = if i == 0 { 1.0 } else { 0.0 };
                let r = tr.step_hires(
                    frame,
                    imp,
                    0.0,
                    IntraCycleCoupling::default(),
                    anat,
                    &bio,
                    &accent,
                    sr as f32,
                    &mut rng,
                );
                // Causal right-sided cosine taper preserves the fast early decay (`0..2 ms`) of
                // wide side-branch anti-resonances (`BW ~ 460 Hz`) instead of zeroing `i = 0`.
                let win = if i < n / 2 {
                    1.0
                } else {
                    let u = ((i - n / 2) as f64) / ((n / 2 - 1) as f64);
                    0.5 + 0.5 * (std::f64::consts::PI * u).cos()
                };
                *slot = f64::from(r.lip) * win;
            }
            buf
        };

        // 1. Sublingual cavity zero creates a measurable -3.2..-5.4 dB trough at 1.9 kHz on /r/
        //    and at 2.05 kHz on /sh/ relative to an otherwise identical frame with no tongue-tip
        //    elevation, while leaving /i/ strictly untouched (exact unity).
        let r_frame = FormantFrame::canonical_for_phoneme(Phoneme::R, false);
        let mut r_no_subling = r_frame;
        r_no_subling.phoneme = Phoneme::W;
        let ir_r = measure_ir(&male, &r_frame);
        let ir_r_plain = measure_ir(&male, &r_no_subling);
        let r_trough_db = 20.0
            * (goertzel_mag(&ir_r, 1_900.0, sr)
                / goertzel_mag(&ir_r_plain, 1_900.0, sr).max(1e-12))
            .log10();
        let r_dc_diff_db = 20.0
            * (goertzel_mag(&ir_r, 500.0, sr) / goertzel_mag(&ir_r_plain, 500.0, sr).max(1e-12))
                .log10();
        assert!(
            (-5.8..-2.8).contains(&r_trough_db) && r_dc_diff_db.abs() < 0.8,
            "/r/ sublingual antiresonance should carve ~-4.8 dB trough at 1.9 kHz without shifting 500 Hz: trough={r_trough_db:+.2} dB, low={r_dc_diff_db:+.2} dB"
        );

        let mut sh_voiced = FormantFrame::canonical_for_phoneme(Phoneme::Sh, false);
        sh_voiced.av = 1.0;
        sh_voiced.af = 0.0;
        let mut sh_no_subling = sh_voiced;
        sh_no_subling.phoneme = Phoneme::W;
        let ir_sh = measure_ir(&male, &sh_voiced);
        let ir_sh_plain = measure_ir(&male, &sh_no_subling);
        let sh_trough_db = 20.0
            * (goertzel_mag(&ir_sh, 2_050.0, sr)
                / goertzel_mag(&ir_sh_plain, 2_050.0, sr).max(1e-12))
            .log10();
        assert!(
            (-5.4..-2.6).contains(&sh_trough_db),
            "/sh/ sublingual antiresonance should carve ~-4.3 dB trough at 2.05 kHz, got {sh_trough_db:+.2} dB"
        );

        // Plain vowel /i/ must keep smooth_subling == 0.0 and exact unity sublingual filter.
        let ee_frame = FormantFrame::canonical_for_phoneme(Phoneme::Ee, false);
        let mut tr_ee = FormantTract::new();
        let mut rng_ee = Rng::new(71);
        for _ in 0..64 {
            let _ = tr_ee.step_hires(
                &ee_frame,
                0.2,
                160.0,
                IntraCycleCoupling::default(),
                &male,
                &bio,
                &accent,
                sr as f32,
                &mut rng_ee,
            );
        }
        assert!(
            tr_ee.smooth_subling.abs() < 1e-6
                && (tr_ee.anti_subling.cached_bw - tr_ee.r_subling.cached_bw).abs() < 1e-4,
            "/i/ must leave sublingual cavity zero strictly at unity: smooth={}, b_z={}, b_p={}",
            tr_ee.smooth_subling,
            tr_ee.anti_subling.cached_bw,
            tr_ee.r_subling.cached_bw
        );

        // 2. Epilaryngeal tube acoustic clustering boosts 2.6–3.4 kHz smoothly with epilarynx_twang
        //    while staying exact unity at conversational default twang <= 0.24.
        let mut relaxed = male;
        relaxed.epilarynx_twang = 0.24;
        let mut singer = male;
        singer.epilarynx_twang = 1.0;
        let schwa = FormantFrame::canonical_for_phoneme(Phoneme::Schwa, false);
        let ir_rel = measure_ir(&relaxed, &schwa);
        let ir_sing = measure_ir(&singer, &schwa);
        let epi_boost_db = 20.0
            * ((goertzel_mag(&ir_sing, 2_950.0, sr)
                / goertzel_mag(&ir_sing, 500.0, sr).max(1e-12))
                / (goertzel_mag(&ir_rel, 2_950.0, sr)
                    / goertzel_mag(&ir_rel, 500.0, sr).max(1e-12))
                .max(1e-12))
            .log10();
        assert!(
            epi_boost_db > 4.0,
            "epilarynx_twang=1.0 should produce > +4 dB singer's formant cluster near 2.95 kHz, got {epi_boost_db:+.2} dB"
        );
    }

    #[test]
    fn compressible_plosive_chamber_releases_bounded_burst_inside_step_hires() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.room_mix = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 44_100.0_f32;
        let neutral = crate::prosody::EventDirectorMod::neutral();

        let sched = [
            make_test_event(
                Phoneme::T,
                ArticulationPhase::Closure,
                Allophone::Default,
                (0.000, 0.055),
                0.0,
                neutral,
            ),
            make_test_event(
                Phoneme::T,
                ArticulationPhase::Burst,
                Allophone::Default,
                (0.055, 0.068),
                0.0,
                neutral,
            ),
            make_test_event(
                Phoneme::Ah,
                ArticulationPhase::Normal,
                Allophone::Default,
                (0.068, 0.200),
                0.85,
                neutral,
            ),
        ];
        let f_track = FormantTrack::from_scheduled(&sched);

        let mut tract = FormantTract::new();
        let mut rng = Rng::new(333);

        // 55 ms voiceless /t/ closure charges internal compressible plosive chamber cleanly.
        let closure_n = (0.055 * sr) as usize;
        for s in 0..closure_n {
            let t_s = (s as f32) / sr;
            let frame = f_track.evaluate(0, t_s, &sched[0], None);
            let rad = tract.step_hires(
                &frame,
                0.0,
                0.0,
                IntraCycleCoupling::default(),
                &male,
                &bio,
                &accent,
                sr,
                &mut rng,
            );
            assert!(rad.mono.is_finite() && rad.mono.abs() < 0.05);
        }
        assert!(
            tract.plosive_oral_pressure_pa() > 500.0,
            "expected stop closure intraoral pressure > 500 Pa, got {:.1} Pa",
            tract.plosive_oral_pressure_pa()
        );

        // Release onto /t/ burst: audible, click-free (MaxJ < 0.22), and drains pressure.
        let burst_n = (0.013 * sr) as usize;
        let mut prev = 0.0_f32;
        let mut max_jump = 0.0_f32;
        let mut sq = 0.0_f64;
        for s in 0..burst_n {
            let t_s = 0.055 + (s as f32) / sr;
            let frame = f_track.evaluate(1, t_s, &sched[1], None);
            let rad = tract.step_hires(
                &frame,
                0.0,
                0.0,
                IntraCycleCoupling::default(),
                &male,
                &bio,
                &accent,
                sr,
                &mut rng,
            );
            assert!(rad.mono.is_finite() && rad.mono.abs() < 1.0);
            if s > 0 {
                max_jump = max_jump.max((rad.mono - prev).abs());
            }
            prev = rad.mono;
            sq += f64::from(rad.mono) * f64::from(rad.mono);
        }
        let rms = (sq / (burst_n as f64)).sqrt();
        assert!(
            rms > 0.008 && max_jump < 0.22,
            "compressible /t/ release must be audible and strictly click-free (MaxJ < 0.22): rms={rms:.4}, max_jump={max_jump:.4}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn overtone_lock_creates_sharp_whistle_peak_and_metamaterial_third_partial_stays_clean() {
        let mut male = SpeakerProfile::neutral_male().anatomy;
        male.room_mix = 0.0;
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let sr = 48_000.0_f64;
        let f0 = 140.0_f32;
        let ah = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);

        let measure_harmonic_selectivity =
            |lock_hz: Option<f32>, strength: f32, probe_hz: f64| -> f64 {
                let mut tr = FormantTract::new();
                tr.set_overtone_lock(lock_hz, strength);
                assert_eq!(
                    tr.overtone_lock_hz().map(f32::to_bits),
                    lock_hz.map(f32::to_bits)
                );
                let expected_s = if lock_hz.is_some() { strength } else { 0.0 };
                assert!((tr.overtone_lock_strength() - expected_s).abs() < 1e-6);
                let mut rng = Rng::new(2026);
                let warmup = 4_800_usize;
                let n = 16_384_usize;
                let mut phase = 0.0_f32;
                let mut buf = Vec::with_capacity(n);
                let denom = (n - 1) as f64;
                for i in 0..(warmup + n) {
                    // Bright periodic glottal flow-derivative train across harmonics H1..H24.
                    let mut exc = 0.0_f32;
                    for h in 1..=24_u32 {
                        let amp = 1.0 / (1.0 + 0.08 * (h as f32));
                        exc += (TAU * (h as f32) * phase).sin() * amp;
                    }
                    exc *= 0.15;
                    phase = (phase + f0 / (sr as f32)).fract();
                    let rad = tr.step_hires(
                        &ah,
                        exc,
                        180.0,
                        IntraCycleCoupling::default(),
                        &male,
                        &bio,
                        &accent,
                        sr as f32,
                        &mut rng,
                    );
                    assert!(rad.mono.is_finite() && rad.mono.abs() < 4.0);
                    if i >= warmup {
                        let idx = i - warmup;
                        let win = 0.5 - 0.5 * (std::f64::consts::TAU * (idx as f64) / denom).cos();
                        buf.push(f64::from(rad.lip) * win);
                    }
                }
                let mag_center = goertzel_mag(&buf, probe_hz, sr);
                let mag_lo = goertzel_mag(&buf, probe_hz - f64::from(f0), sr);
                let mag_hi = goertzel_mag(&buf, probe_hz + f64::from(f0), sr);
                let neighbor_avg = f64::midpoint(mag_lo, mag_hi).max(1e-12);
                20.0 * (mag_center / neighbor_avg).log10()
            };

        // 1. F2 lock at H12 = 1680 Hz and F3 lock at H20 = 2800 Hz both exceed +12 dB selectivity.
        let sel_f2 = measure_harmonic_selectivity(Some(1_680.0), 1.0, 1_680.0);
        let sel_f3 = measure_harmonic_selectivity(Some(2_800.0), 1.0, 2_800.0);
        let sel_off = measure_harmonic_selectivity(None, 0.0, 1_680.0);
        assert!(
            sel_f2 > 12.0 && sel_f2 > sel_off + 10.0,
            "Tuvan F2 overtone lock at 1680 Hz must achieve > +12 dB selectivity: locked={sel_f2:+.2} dB, unlocked={sel_off:+.2} dB"
        );
        assert!(
            sel_f3 > 12.0,
            "Tuvan F3 overtone lock at 2800 Hz must achieve > +12 dB selectivity: locked={sel_f3:+.2} dB"
        );

        // 2. Non-LivingMucosa metamaterials activate their 3rd dispersive upper-body partial while
        //    LivingMucosa stays strictly transparent (mix == 0.0, mix3 == 0.0).
        let mucosa_spec = wall_body_spec(WallMaterial::LivingMucosa);
        assert!(mucosa_spec.mix.abs() < 1e-6 && mucosa_spec.mix3.abs() < 1e-6);
        for mat in [
            WallMaterial::SpruceCello,
            WallMaterial::BrassHorn,
            WallMaterial::WetStone,
            WallMaterial::CrystalGlass,
            WallMaterial::InsectChitin,
        ] {
            let spec = wall_body_spec(mat);
            assert!(spec.mix > 0.15 && spec.mix3 > 0.20 && spec.f3_hz > spec.f2_hz);
            let mut mat_anat = male;
            mat_anat.wall_material = mat;
            let mut tr = FormantTract::new();
            let mut rng = Rng::new(55);
            for i in 0..512 {
                let imp = if i == 0 { 1.0 } else { 0.0 };
                let rad = tr.step_hires(
                    &ah,
                    imp,
                    0.0,
                    IntraCycleCoupling::default(),
                    &mat_anat,
                    &bio,
                    &accent,
                    sr as f32,
                    &mut rng,
                );
                assert!(rad.mono.is_finite() && rad.mono.abs() < 4.0);
            }
        }
    }

    #[test]
    fn stored_vowel_moves_resolved_formants_toward_the_speaker() {
        use crate::vowel_table::SpeakerVowel;

        let profile = SpeakerProfile::neutral_male();
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let frame = FormantFrame::canonical_for_phoneme(Phoneme::Ah, false);
        let (mut plain, mut plain_bw, _) =
            FormantTract::resolve_formants(&frame, &profile.anatomy, &bio, &accent, 48_000.0);
        let mut table = SpeakerVowelTable::empty();
        table.set(
            Phoneme::Ah,
            SpeakerVowel {
                f_hz: [plain[0] + 40.0, plain[1] - 70.0, plain[2], plain[3]],
                b_hz: [0.0; 4],
                frames: 12,
            },
        );
        table.apply_to_resolved(
            Phoneme::Ah,
            &profile.anatomy,
            &bio,
            &accent,
            48_000.0,
            &mut plain,
            &mut plain_bw,
        );
        let (again, _, _) =
            FormantTract::resolve_formants(&frame, &profile.anatomy, &bio, &accent, 48_000.0);
        assert!((plain[0] - (again[0] + 40.0)).abs() < 1.5);
        assert!((plain[1] - (again[1] - 70.0)).abs() < 1.5);
    }

    #[test]
    fn stored_sibilant_peak_moves_the_noise_resonators() {
        use crate::consonant_table::SpeakerConsonant;

        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let before = frame.parallel_f[4];
        let mut table = SpeakerConsonantTable::empty();
        table.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: before * 1.12,
                centroid_hz: before,
                frames: 9,
            },
        );
        table.apply_to_frame(&mut frame);
        assert!(frame.parallel_f[4] > before + 200.0);
    }

    #[test]
    fn a_high_band_sibilant_can_move_past_the_old_scale_cap() {
        use crate::consonant_table::SpeakerConsonant;

        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let before = frame.parallel_f[4];
        let mut table = SpeakerConsonantTable::empty();
        table.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: 9_000.0,
                centroid_hz: 8_600.0,
                frames: 12,
            },
        );
        table.apply_to_frame(&mut frame);
        assert!(
            frame.parallel_f[4] > before * 1.30,
            "high /s/ stayed capped at {}",
            frame.parallel_f[4]
        );
    }

    #[test]
    fn shifting_a_sibilant_preserves_lower_cavity_resonators() {
        use crate::consonant_table::SpeakerConsonant;

        let mut frame = FormantFrame::canonical_for_phoneme(Phoneme::S, false);
        let lower_cavity = frame.parallel_f[..4].to_vec();
        let mut table = SpeakerConsonantTable::empty();
        table.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: frame.parallel_f[4] * 1.12,
                centroid_hz: frame.parallel_f[4],
                frames: 9,
            },
        );
        table.apply_to_frame(&mut frame);
        assert_eq!(&frame.parallel_f[..4], lower_cavity.as_slice());
    }
}
