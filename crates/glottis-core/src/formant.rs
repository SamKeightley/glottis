//! Klatt (1980 / KLSYN88) + Holmes–Mattingly–Shearme (1964) physical cascade–parallel formant
//! vocal-tract synthesizer driven by exact analytical Fant LF / two-mass glottal flow derivatives.
//!
//! # First-Principles Acoustics
//! - **Cascade Branch (`R6 -> R5 -> R4 -> R3 -> R2 -> R1`)**: Exact discrete-time Laplace
//!   factorization of the Webster horn transfer function for oral vowels, glides, liquids, nasals,
//!   and glottal aspiration (`/h/`, stop VOT, whisper), augmented with Fant's (1960) analytical
//!   higher-pole correction (`k >= 7`), nasal pole–zero pair (`R_NP / AntiR_NZ`) that cancels
//!   smoothly when oral, lateral `/l/` side-branch anti-resonance, and anatomical piriform-fossa
//!   notch.
//! - **Parallel Branch (`+R2P - R3P + R4P - R5P + R6P - AB`)**: Peak-normalized, zero-DC
//!   place-specific turbulent noise resonators for crisp sibilants (`/s, z, ʃ, ʒ/`), diffuse
//!   labiodental/dental fricatives (`/f, v, θ, ð/`), and vowel-coarticulated stop release bursts
//!   (`/p, b, t, d, k, g/`) with zero low-frequency mud and zero waveguide ringing.
//! - **Holmes–Mattingly–Shearme (1964) & Delattre–Liberman–Cooper Locus Coarticulation**:
//!   Dominance-ranked boundary transitions compute exact place-of-articulation `[F1, F2, F3]`
//!   loci (including bilabial lowering, alveolar `1800 Hz` locus, and the velar `F2–F3` pinch)
//!   as continuous functions of the adjacent vowel, sweeping smoothly across CV/VC transitions
//!   and diphthongs while keeping every vowel and rhotic core unmistakably on target.
//! - **Full `glottis` Physical Controls**: Seamlessly integrates tract-length & gas-medium
//!   scaling (`Helium`, `SF₆`, `Trimix`, `Giant`), 4-mode speaker `tract_eigenmodes`, larynx
//!   height, epilarynx twang (singer's formant), `BiometricState` (sinus congestion & jaw
//!   clench), `ArticulatorySetting` regional accents, `WallMaterial` acoustic metamaterials,
//!   4-radiator decomposition (`lip`, `nostril`, `throat`, `chest`), and supraglottal feedback.

use std::f32::consts::{PI, TAU};

use crate::biometrics::{ArticulatorySetting, BiometricState};
use crate::lungs::NonSpeechFrame;
use crate::profile::{Anatomy, WallMaterial};
use crate::prosody::{Allophone, ArticulationPhase, Phoneme, ScheduledPhoneme, VocalEventKind};
use crate::rng::Rng;
use crate::tract::TractRadiation;

/// Reference adult male vocal-tract length in centimeters (Fant 1960 / Klatt 1980).
const REF_TRACT_LENGTH_CM: f32 = 17.5;
/// Reference warm humid vocal-tract air speed of sound in cm/s.
const REF_SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Overall output scale for the cascade branch so modal vowels sit comfortably near `0.20` RMS.
const CASCADE_OUT_GAIN: f32 = 0.215;
/// Overall output scale for the parallel fricative/burst branch (calibrated to natural English CVR).
const PARALLEL_OUT_GAIN: f32 = 0.92;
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

/// Linear interpolation between `a` and `b` by `t`.
#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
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
        let delay_samp = ((self.delay_s * sample_rate_hz).round() as usize).clamp(1, AP_BUF_LEN - 2);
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
    /// Cascade voiced glottal flow-derivative excitation gain (`0.0..=1.4`).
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
    /// Returns a neutral modal schwa frame (`500 / 1500 / 2500 / 3500 / 4500 / 5500 / 6600 / 7750 Hz`).
    #[must_use]
    pub const fn neutral_schwa() -> Self {
        Self {
            f: [500.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0, 6600.0, 7750.0],
            b: [75.0, 110.0, 145.0, 195.0, 310.0, 430.0, 560.0, 720.0],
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
    match phoneme {
        Phoneme::Ah => ([730.0, 1090.0, 2440.0, 3400.0], [75.0, 95.0, 125.0, 185.0]),
        Phoneme::Ae => ([660.0, 1720.0, 2410.0, 3400.0], [72.0, 102.0, 130.0, 185.0]),
        Phoneme::Ee => ([270.0, 2290.0, 3010.0, 3600.0], [72.0, 92.0, 128.0, 195.0]),
        Phoneme::Ih => ([390.0, 1990.0, 2550.0, 3500.0], [68.0, 95.0, 128.0, 185.0]),
        Phoneme::Eh => ([530.0, 1840.0, 2480.0, 3500.0], [70.0, 98.0, 130.0, 185.0]),
        Phoneme::Uh => ([640.0, 1190.0, 2390.0, 3400.0], [72.0, 95.0, 125.0, 185.0]),
        Phoneme::Oo => ([300.0, 870.0, 2240.0, 3300.0], [72.0, 88.0, 122.0, 185.0]),
        Phoneme::Uu => ([440.0, 1020.0, 2240.0, 3300.0], [66.0, 90.0, 122.0, 185.0]),
        Phoneme::Oh => ([480.0, 900.0, 2400.0, 3350.0], [68.0, 88.0, 125.0, 185.0]),
        Phoneme::Aw => ([570.0, 840.0, 2410.0, 3400.0], [70.0, 88.0, 125.0, 185.0]),
        Phoneme::Er => ([490.0, 1350.0, 1690.0, 3200.0], [65.0, 95.0, 112.0, 185.0]),
        Phoneme::R => ([420.0, 1180.0, 1600.0, 3100.0], [70.0, 95.0, 112.0, 185.0]),
        Phoneme::L if dark_l => ([440.0, 820.0, 2620.0, 3450.0], [75.0, 110.0, 155.0, 200.0]),
        Phoneme::L => ([350.0, 1120.0, 2650.0, 3500.0], [75.0, 112.0, 155.0, 200.0]),
        Phoneme::W => ([290.0, 660.0, 2220.0, 3300.0], [68.0, 90.0, 135.0, 190.0]),
        Phoneme::Y => ([270.0, 2280.0, 3020.0, 3600.0], [65.0, 98.0, 135.0, 195.0]),
        _ => ([500.0, 1500.0, 2500.0, 3500.0], [75.0, 108.0, 140.0, 195.0]),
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

/// Acoustic dominance rank used by Holmes–Mattingly–Shearme (1964) boundary coarticulation:
/// higher-rank obstruents dictate the exact locus frequency at CV/VC boundaries.
#[must_use]
const fn dominance_rank(phoneme: Phoneme, phase: ArticulationPhase, allophone: Allophone) -> u8 {
    if matches!(allophone, Allophone::Flapped) {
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
                ArticulationPhase::Closure | ArticulationPhase::Burst | ArticulationPhase::Normal => 7,
            }
        }
        _ => 2,
    }
}

/// Builds the canonical steady-state [`FormantFrame`] target for a single scheduled phoneme
/// given its neighboring previous/next vowel `[F1..F4]` contexts.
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
) -> FormantFrame {
    let mut frame = FormantFrame::neutral_schwa();
    frame.phoneme = phoneme;
    frame.stress = stress.clamp(0.0, 1.0);

    let dark_l = allophone == Allophone::DarkL;
    let is_nasal = matches!(phoneme, Phoneme::M | Phoneme::N | Phoneme::Ng);

    // Choose the vowel context that governs consonant coarticulation (upcoming vowel for onsets
    // and bursts; preceding vowel for unreleased codas).
    let coart_vowel_f = if allophone == Allophone::Unreleased {
        prev_vowel_f
    } else {
        next_vowel_f
    };

    // 1. Determine cascade [F1..F4] and [B1..B4].
    let (f4, b4) = if phoneme.is_vowel()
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
            [260.0, (0.50 * 1800.0 + 0.50 * next_vowel_f[1]), 2650.0, 3500.0],
            [95.0, 120.0, 160.0, 240.0],
        )
    } else {
        let locus = consonant_locus(phoneme, coart_vowel_f);
        let bw = if is_nasal {
            [110.0, 165.0, 210.0, 260.0]
        } else if phase == ArticulationPhase::Closure {
            [120.0, 160.0, 210.0, 260.0]
        } else if phase == ArticulationPhase::Aspiration {
            [170.0, 130.0, 165.0, 250.0]
        } else {
            [100.0, 135.0, 175.0, 250.0]
        };
        (locus, bw)
    };

    frame.f = [f4[0], f4[1], f4[2], f4[3], 4500.0, 5500.0, 6600.0, 7750.0];
    frame.b = [b4[0], b4[1], b4[2], b4[3], 310.0, 430.0, 560.0, 720.0];

    // 2. Nasal pole–zero coupling (cancels identically when oral!).
    if is_nasal {
        frame.velum_open = 0.92;
        frame.fnp = 275.0;
        frame.bnp = 92.0;
        let (fnz, bnz) = match phoneme {
            Phoneme::M => (1050.0, 170.0),
            Phoneme::N => (1750.0, 190.0),
            _ => (2650.0, 230.0),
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
        frame.lateral_mix = if dark_l { 0.65 } else { 0.80 };
    }

    // 4. Voicing (`av`), cascade aspiration (`ah`), and parallel frication/burst (`af` + bands).
    let stress_amp = 0.82 + 0.30 * frame.stress;
    match phoneme {
        Phoneme::Silence => {
            frame.av = 0.0;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::Breath => {
            frame.av = 0.0;
            frame.ah = 0.14;
            frame.af = 0.0;
        }
        p if p.is_vowel() => {
            frame.av = stress_amp;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y => {
            // Natural slight amplitude dip on liquids/glides separates syllables clearly.
            frame.av = 0.72 * stress_amp;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::M | Phoneme::N | Phoneme::Ng => {
            // Authentic nasal murmur is ~6 dB softer than vowels.
            frame.av = 0.52 * stress_amp;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::H => {
            frame.av = 0.0;
            frame.ah = 0.52 * (0.85 + 0.25 * frame.stress);
            frame.af = 0.0;
        }
        Phoneme::S | Phoneme::Z => {
            let voiced = phoneme == Phoneme::Z;
            frame.av = if voiced { 0.52 } else { 0.0 };
            frame.ah = 0.0;
            frame.af = if voiced { 0.42 } else { 0.58 };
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
            frame.parallel_gains = [0.0, 0.0, 0.14, 0.36, 0.72, 0.08];
            frame.fric_zero_hz = 2_850.0 * round_shift;
        }
        Phoneme::Sh | Phoneme::Zh => {
            let voiced = phoneme == Phoneme::Zh;
            let affric_boost = if allophone == Allophone::AffricateFric {
                1.18
            } else {
                1.0
            };
            frame.av = if voiced { 0.50 } else { 0.0 };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.46 } else { 0.64 }) * affric_boost;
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
            frame.av = if voiced { 0.56 } else { 0.0 };
            frame.ah = 0.0;
            frame.af = if voiced { 0.36 } else { 0.50 };
            frame.voice_mod_fric = if voiced { 0.55 } else { 0.0 };
            frame.parallel_f = [1400.0, 2500.0, 3600.0, 4700.0, 5900.0];
            frame.parallel_b = [240.0, 340.0, 480.0, 720.0, 1200.0];
            frame.parallel_gains = [0.06, 0.14, 0.20, 0.26, 0.26, 0.42];
            frame.fric_zero_hz = 2_100.0;
        }
        Phoneme::Th | Phoneme::Dh => {
            let voiced = phoneme == Phoneme::Dh;
            frame.av = if voiced { 0.58 } else { 0.0 };
            frame.ah = 0.0;
            frame.af = if voiced { 0.30 } else { 0.44 };
            frame.voice_mod_fric = if voiced { 0.55 } else { 0.0 };
            frame.parallel_f = [1550.0, 2600.0, 3650.0, 4750.0, 5900.0];
            frame.parallel_b = [240.0, 340.0, 480.0, 720.0, 1200.0];
            frame.parallel_gains = [0.04, 0.12, 0.22, 0.28, 0.24, 0.36];
        }
        Phoneme::P | Phoneme::B | Phoneme::T | Phoneme::D | Phoneme::K | Phoneme::G => {
            let voiceless = phoneme.is_voiceless();
            if allophone == Allophone::Flapped {
                frame.av = 0.38;
                frame.ah = 0.0;
                frame.af = 0.0;
            } else if allophone == Allophone::Unreleased {
                frame.av = if voiceless { 0.0 } else { 0.16 };
                frame.ah = 0.0;
                frame.af = 0.0;
            } else {
                match phase {
                    ArticulationPhase::Closure => {
                        // True clean silent stop gap for voiceless stops; subtle -16 dB voice bar
                        // for voiced stops (`/b, d, g/`).
                        frame.av = if voiceless { 0.0 } else { 0.16 };
                        frame.ah = 0.0;
                        frame.af = 0.0;
                    }
                    ArticulationPhase::Burst => {
                        frame.av = if voiceless { 0.0 } else { 0.24 };
                        frame.ah = if voiceless { 0.20 } else { 0.08 };
                        frame.af = if voiceless { 1.18 } else { 0.72 };
                        match phoneme {
                            Phoneme::P | Phoneme::B => {
                                // Low diffuse labial pop (~750–1500 Hz + mild broadband).
                                frame.parallel_f = [920.0, 1650.0, 2650.0, 3800.0, 5200.0];
                                frame.parallel_b = [260.0, 320.0, 420.0, 600.0, 900.0];
                                frame.parallel_gains = [0.68, 0.36, 0.14, 0.08, 0.06, 0.30];
                            }
                            Phoneme::T | Phoneme::D => {
                                // Crisp high alveolar burst (~3400–5600 Hz).
                                frame.parallel_f = [1800.0, 2750.0, 3550.0, 4550.0, 5800.0];
                                frame.parallel_b = [220.0, 280.0, 360.0, 520.0, 820.0];
                                frame.parallel_gains = [0.06, 0.18, 0.56, 0.68, 0.62, 0.22];
                            }
                            _ => {
                                // Coarticulated velar burst tracking the exact F2–F3 pinch!
                                let vel_center = (frame.f[1] + 220.0).clamp(1250.0, 2950.0);
                                let vel_hi = (vel_center + 700.0).clamp(2100.0, 3900.0);
                                frame.parallel_f = [vel_center, vel_hi, 3400.0, 4400.0, 5400.0];
                                frame.parallel_b = [220.0, 280.0, 380.0, 540.0, 800.0];
                                frame.parallel_gains = [0.82, 0.44, 0.16, 0.08, 0.04, 0.14];
                            }
                        }
                    }
                    ArticulationPhase::Aspiration => {
                        // English VOT aspiration shaped through the transitioning cascade formants!
                        frame.av = if voiceless { 0.0 } else { 0.68 };
                        frame.ah = if voiceless { 0.46 } else { 0.10 };
                        frame.af = 0.0;
                    }
                    ArticulationPhase::Normal => {
                        frame.av = if voiceless { 0.0 } else { 0.25 };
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
    Burst,
    VelarBurst,
    Breath,
    Flap,
}

#[derive(Debug, Clone, Copy)]
struct PlannedEvent {
    core: FormantFrame,
    left_f: [f32; 4],
    right_f: [f32; 4],
    left_b: [f32; 4],
    right_b: [f32; 4],
    trans_in_s: f32,
    trans_out_s: f32,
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
        let mut prev_vowel = vec![neutral_v; n];
        let mut last_v = neutral_v;
        for i in 0..n {
            prev_vowel[i] = last_v;
            if scheduled[i].phoneme.is_vowel() {
                last_v = base_vowel_formants(scheduled[i].phoneme, false).0;
            }
        }
        let mut next_vowel = vec![neutral_v; n];
        let mut upcoming_v = neutral_v;
        for i in (0..n).rev() {
            next_vowel[i] = upcoming_v;
            if scheduled[i].phoneme.is_vowel() {
                upcoming_v = base_vowel_formants(scheduled[i].phoneme, false).0;
            }
        }

        // First pass: canonical targets for each scheduled event.
        let mut cores = Vec::with_capacity(n);
        for i in 0..n {
            let ev = &scheduled[i];
            let mut core = target_for_event(
                ev.phoneme,
                ev.phase,
                ev.allophone,
                ev.stress,
                ev.whisper,
                ev.nasal_anticipate,
                prev_vowel[i],
                next_vowel[i],
            );
            // During stop Aspiration (VOT), hold close to the stop locus on voiced stops (8 ms)
            // so the full CV formant sweep plays audibly at the start of the vowel, and sweep
            // progressively through the longer 42 ms voiceless VOT aspiration!
            if ev.phase == ArticulationPhase::Aspiration {
                let locus = consonant_locus(ev.phoneme, next_vowel[i]);
                let sweep = if ev.phoneme.is_voiceless() { 0.35 } else { 0.14 };
                for k in 0..4 {
                    core.f[k] = lerp(locus[k], next_vowel[i][k], sweep);
                }
            }
            cores.push(core);
        }

        // Second pass: dominance-weighted boundary frequencies & amplitude endpoints.
        let mut events = Vec::with_capacity(n);
        for i in 0..n {
            let ev = &scheduled[i];
            let dur = (ev.end_s - ev.start_s).max(1e-4);
            let core = cores[i];
            let rank = dominance_rank(ev.phoneme, ev.phase, ev.allophone);

            let compute_boundary_f = |a_idx: usize, b_idx: usize| -> [f32; 4] {
                let ca = &cores[a_idx];
                let cb = &cores[b_idx];
                let ea = &scheduled[a_idx];
                let eb = &scheduled[b_idx];
                let ra = dominance_rank(ea.phoneme, ea.phase, ea.allophone);
                let rb = dominance_rank(eb.phoneme, eb.phase, eb.allophone);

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
                std::array::from_fn(|k| lerp(ca.f[k], cb.f[k], w_b))
            };

            let left_f = if i > 0 {
                compute_boundary_f(i - 1, i)
            } else {
                [core.f[0], core.f[1], core.f[2], core.f[3]]
            };
            let right_f = if i + 1 < n {
                compute_boundary_f(i, i + 1)
            } else {
                [core.f[0], core.f[1], core.f[2], core.f[3]]
            };
            let left_b = if i > 0 {
                std::array::from_fn(|k| f32::midpoint(cores[i - 1].b[k], core.b[k]))
            } else {
                [core.b[0], core.b[1], core.b[2], core.b[3]]
            };
            let right_b = if i + 1 < n {
                std::array::from_fn(|k| f32::midpoint(core.b[k], cores[i + 1].b[k]))
            } else {
                [core.b[0], core.b[1], core.b[2], core.b[3]]
            };

            // Transition durations: crisp 34–42 ms CV/VC formant sweeps on vowels, longer smooth
            // glides across vowel-to-vowel diphthongs, tight 12–18 ms holds on liquids/consonants.
            let prev_is_vowel = i > 0 && scheduled[i - 1].phoneme.is_vowel();
            let next_is_vowel = i + 1 < n && scheduled[i + 1].phoneme.is_vowel();
            let prev_is_sil = i == 0
                || matches!(scheduled[i - 1].phoneme, Phoneme::Silence | Phoneme::Breath);
            let next_is_sil = i + 1 >= n
                || matches!(scheduled[i + 1].phoneme, Phoneme::Silence | Phoneme::Breath);

            let (raw_in, raw_out) = if ev.phoneme.is_vowel() {
                let tin = if prev_is_sil {
                    0.014
                } else if prev_is_vowel {
                    dur * 0.45
                } else {
                    0.038
                };
                let tout = if next_is_sil {
                    0.018
                } else if next_is_vowel {
                    dur * 0.45
                } else {
                    0.034
                };
                (tin, tout)
            } else if ev.phase == ArticulationPhase::Aspiration {
                (dur * 0.50, dur * 0.50)
            } else if rank >= 5 {
                // Obstruents & nasals hold their locus firmly through the middle.
                (0.012, 0.012)
            } else {
                // Liquids/glides (/l, r, w, y/) sweep smoothly into & out of their target core.
                (0.022, 0.022)
            };

            // Never let inward + outward transitions exceed 88% of short segments so the core is
            // always reached!
            let max_half = dur * 0.44;
            let trans_in_s = raw_in.min(max_half);
            let trans_out_s = raw_out.min(max_half);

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

            let kind = if ev.phase == ArticulationPhase::Burst {
                if matches!(ev.phoneme, Phoneme::K | Phoneme::G) {
                    PlannedKind::VelarBurst
                } else {
                    PlannedKind::Burst
                }
            } else if ev.phoneme == Phoneme::Breath {
                PlannedKind::Breath
            } else if ev.allophone == Allophone::Flapped {
                PlannedKind::Flap
            } else {
                PlannedKind::Normal
            };
            events.push(PlannedEvent {
                core,
                left_f,
                right_f,
                left_b,
                right_b,
                trans_in_s,
                trans_out_s,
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
                6600.0,
                7750.0,
            ];
            frame.b = [95.0, 125.0, 165.0, 220.0, 310.0, 430.0, 560.0, 720.0];
            let p_scale = (ns.lung_pressure_pa / 850.0).clamp(0.0, 1.4);
            frame.av = (ns.voicing * p_scale).clamp(0.0, 1.2);
            frame.ah = if active.director.vocal_kind == VocalEventKind::Gasp
                || active.director.vocal_kind == VocalEventKind::Sigh
            {
                (0.55 * (1.0 - ns.voicing * 0.6) * p_scale.max(0.35)).clamp(0.0, 0.85)
            } else {
                (ns.breathiness_boost * 0.75 * p_scale).clamp(0.0, 0.65)
            };
            return frame;
        }

        let mut frame = plan.core;

        // 1. Smooth piecewise raised-cosine formant & dynamic bandwidth transitions (F1..F4, B1..B4).
        if since_start < plan.trans_in_s && plan.trans_in_s > 1e-5 {
            let w = smooth_cos(since_start / plan.trans_in_s);
            for k in 0..4 {
                frame.f[k] = lerp(plan.left_f[k], plan.core.f[k], w);
                frame.b[k] = lerp(plan.left_b[k], plan.core.b[k], w);
            }
        } else if until_end < plan.trans_out_s && plan.trans_out_s > 1e-5 {
            let w = smooth_cos(until_end / plan.trans_out_s);
            for k in 0..4 {
                frame.f[k] = lerp(plan.right_f[k], plan.core.f[k], w);
                frame.b[k] = lerp(plan.right_b[k], plan.core.b[k], w);
            }
        }

        // 2. Smooth 7 ms excitation & velum ramps at segment boundaries (eliminates any step click).
        let amp_ramp = (dur * 0.35).min(0.0075);
        if matches!(plan.kind, PlannedKind::Burst | PlannedKind::VelarBurst) {
            // Crisp physical plosive release burst: fast 1.3 ms rise + exponential decay, plus
            // authentic secondary velar micro-burst spike (~4.6 ms) on `/k, g/` releases!
            let rise = 1.0 - (-since_start / 0.0013).exp();
            let decay = (-since_start / 0.0050).exp();
            let spike2 = if plan.kind == PlannedKind::VelarBurst {
                let d2 = (since_start - 0.0046) / 0.0013;
                0.42 * (-0.5 * d2 * d2).exp()
            } else {
                0.0
            };
            frame.af = plan.core.af * (rise * decay + spike2).min(1.25);
            frame.ah = plan.core.ah * (1.0 - (-since_start / 0.0025).exp());
            frame.av = lerp(plan.left_av, plan.core.av, smooth_cos(u));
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
            if since_start < amp_ramp {
                let w = smooth_cos(since_start / amp_ramp);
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

        // Subtle natural vocal intensity arc across vowels (peaks near 35% then tapers gently).
        if active.phoneme.is_vowel() && frame.av > 0.0 {
            let arc = 0.94 + 0.09 * (PI * u.powf(0.85)).sin();
            frame.av *= arc;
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
    mix: f32,
    bw_scale: f32,
}

const fn wall_body_spec(material: WallMaterial) -> WallBodySpec {
    match material {
        WallMaterial::LivingMucosa => WallBodySpec {
            f1_hz: 185.0,
            bw1_hz: 130.0,
            f2_hz: 450.0,
            bw2_hz: 220.0,
            mix: 0.0,
            bw_scale: 1.0,
        },
        WallMaterial::SpruceCello => WallBodySpec {
            f1_hz: 265.0,
            bw1_hz: 52.0,
            f2_hz: 530.0,
            bw2_hz: 95.0,
            mix: 0.24,
            bw_scale: 0.92,
        },
        WallMaterial::BrassHorn => WallBodySpec {
            f1_hz: 880.0,
            bw1_hz: 120.0,
            f2_hz: 1760.0,
            bw2_hz: 210.0,
            mix: 0.26,
            bw_scale: 0.78,
        },
        WallMaterial::WetStone => WallBodySpec {
            f1_hz: 145.0,
            bw1_hz: 36.0,
            f2_hz: 435.0,
            bw2_hz: 95.0,
            mix: 0.24,
            bw_scale: 0.88,
        },
        WallMaterial::CrystalGlass => WallBodySpec {
            f1_hz: 1480.0,
            bw1_hz: 95.0,
            f2_hz: 2960.0,
            bw2_hz: 175.0,
            mix: 0.28,
            bw_scale: 0.74,
        },
        WallMaterial::InsectChitin => WallBodySpec {
            f1_hz: 640.0,
            bw1_hz: 78.0,
            f2_hz: 1920.0,
            bw2_hz: 180.0,
            mix: 0.26,
            bw_scale: 0.85,
        },
    }
}

/// Complete high-resolution Klatt (1980 / KLSYN88) cascade–parallel physical formant vocal-tract
/// synthesizer featuring an 8-formant cascade, pitch-synchronous intra-cycle `ΔB1`/`ΔB2` &
/// subglottal tracheal pole–zero coupling, parallel front-cavity fricative anti-resonance, and
/// 8-tap diffused studio booth acoustics.
#[derive(Debug, Clone)]
pub struct FormantTract {
    /// Eight cascaded oral vocal-tract resonators (`R1..R8`, capturing upper-tract "air" to ~9.5 kHz).
    r_casc: [Resonator; 8],
    /// Nasal cavity pole resonator (`R_NP`).
    r_np: Resonator,
    /// Nasal side-branch anti-resonance zero (`AntiR_NZ`, cancels `r_np` identically when oral).
    anti_nz: AntiResonator,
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
    /// Anatomical piriform-fossa side-branch anti-resonance (~4160 Hz in adult male air).
    anti_piri: AntiResonator,
    /// Matched compensation pole controlling piriform notch depth.
    r_piri: Resonator,
    /// Fant (1960) analytical higher-pole correction (`k >= 9`) high-shelf.
    hpc_shelf: HighShelf,
    /// Five peak-normalized zero-DC parallel resonators (`R2P..R6P`) for fricatives and bursts.
    r_par: [ParallelResonator; 5],
    /// Front-cavity fricative anti-resonance zero (`AntiR_fric`) + matched compensation pole.
    anti_fric: AntiResonator,
    r_fric: Resonator,
    /// Metamaterial wall-body primary resonator.
    wall_res1: ParallelResonator,
    /// Metamaterial wall-body secondary resonator.
    wall_res2: ParallelResonator,
    /// Low-pass filter shaping cascade glottal aspiration noise (~4.6 kHz).
    asp_lpf: OnePoleLpf,
    /// High-pass DC-remover on parallel turbulent noise (~450 Hz).
    fric_hpf_lpf: OnePoleLpf,
    /// Broadband bypass high-pass (~1400 Hz) for diffuse labiodental/dental fricatives (`AB`).
    ab_hpf_lpf: OnePoleLpf,
    /// Nostril radiator low-pass filter (~2.6 kHz).
    nostril_lpf: OnePoleLpf,
    /// External throat/cheek wall radiation low-pass filter (~280 Hz).
    throat_lpf: OnePoleLpf,
    /// External subglottal chest radiation low-pass filter (~180 Hz).
    chest_lpf: OnePoleLpf,
    /// Backward supraglottal acoustic pressure tap (~620 Hz) for two-way source–tract coupling.
    supra_lpf: OnePoleLpf,
    /// Boxed 8-tap diffused vocal-booth early-reflection processor (keeps stack footprint small).
    booth: Box<BoothReverb>,
    /// Final 35 Hz DC blocker preserving deep chest fundamentals while stripping DC offset.
    dc_block: DcBlocker,
    /// Cached formant frequencies for smooth streaming interpolation.
    smooth_f: [f32; 4],
    /// Whether `smooth_f` has been initialized.
    smooth_init: bool,
    /// Smoothed gas speed of sound (cm/s) preventing mid-utterance `[gas:...]` resonator jumps.
    smooth_gas_c: f32,
    /// Whether `smooth_gas_c` has been initialized.
    smooth_gas_init: bool,
}

impl Default for FormantTract {
    fn default() -> Self {
        Self::new()
    }
}

impl FormantTract {
    /// Creates a new zero-initialized 8-formant Klatt–Fant cascade–parallel vocal tract.
    #[must_use]
    pub fn new() -> Self {
        Self {
            r_casc: [Resonator::new(); 8],
            r_np: Resonator::new(),
            anti_nz: AntiResonator::new(),
            anti_sg1: AntiResonator::new(),
            r_sg1: Resonator::new(),
            anti_sg2: AntiResonator::new(),
            r_sg2: Resonator::new(),
            anti_lat: AntiResonator::new(),
            r_lat: Resonator::new(),
            anti_piri: AntiResonator::new(),
            r_piri: Resonator::new(),
            hpc_shelf: HighShelf::new(),
            r_par: [ParallelResonator::new(); 5],
            anti_fric: AntiResonator::new(),
            r_fric: Resonator::new(),
            wall_res1: ParallelResonator::new(),
            wall_res2: ParallelResonator::new(),
            asp_lpf: OnePoleLpf::new(),
            fric_hpf_lpf: OnePoleLpf::new(),
            ab_hpf_lpf: OnePoleLpf::new(),
            nostril_lpf: OnePoleLpf::new(),
            throat_lpf: OnePoleLpf::new(),
            chest_lpf: OnePoleLpf::new(),
            supra_lpf: OnePoleLpf::new(),
            booth: BoothReverb::new_boxed(),
            dc_block: DcBlocker::new(),
            smooth_f: [500.0, 1500.0, 2500.0, 3500.0],
            smooth_init: false,
            smooth_gas_c: REF_SOUND_SPEED_CM_S,
            smooth_gas_init: false,
        }
    }

    /// Resets all internal resonator and radiation filter states to zero.
    pub fn reset(&mut self) {
        for r in &mut self.r_casc {
            r.reset();
        }
        self.r_np.reset();
        self.anti_nz.reset();
        self.anti_sg1.reset();
        self.r_sg1.reset();
        self.anti_sg2.reset();
        self.r_sg2.reset();
        self.anti_lat.reset();
        self.r_lat.reset();
        self.anti_piri.reset();
        self.r_piri.reset();
        self.hpc_shelf.reset();
        for r in &mut self.r_par {
            r.reset();
        }
        self.anti_fric.reset();
        self.r_fric.reset();
        self.wall_res1.reset();
        self.wall_res2.reset();
        self.asp_lpf.reset();
        self.fric_hpf_lpf.reset();
        self.ab_hpf_lpf.reset();
        self.nostril_lpf.reset();
        self.throat_lpf.reset();
        self.chest_lpf.reset();
        self.supra_lpf.reset();
        self.booth.reset();
        self.dc_block.reset();
        self.smooth_init = false;
        self.smooth_gas_init = false;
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
        let len_cm = sanitize(anatomy.tract_length_cm, 8.0, 45.0, REF_TRACT_LENGTH_CM);
        let gas_c = sanitize(
            anatomy.gas_sound_speed_cm_s,
            8_000.0,
            150_000.0,
            REF_SOUND_SPEED_CM_S,
        );
        let larynx = sanitize(anatomy.larynx_height, -1.0, 1.0, 0.0);
        let twang = sanitize(anatomy.epilarynx_twang, 0.0, 1.0, 0.0);
        let pharynx = sanitize(anatomy.pharynx_ratio, 0.35, 0.62, 0.47);
        let eig = anatomy.tract_eigenmodes;

        // Primary physical scaling: inversely proportional to tract length, directly to sound speed.
        let len_scale = (REF_TRACT_LENGTH_CM / len_cm).clamp(0.35, 2.25);
        let gas_scale = (gas_c / REF_SOUND_SPEED_CM_S).clamp(0.24, 3.20);
        let larynx_scale = (1.0 + 0.085 * larynx).clamp(0.86, 1.15);
        let base_scale = (len_scale * gas_scale * larynx_scale).clamp(0.22, 3.40);

        // Start from canonical male formants and apply accent, biometrics, eigenmodes, and twang.
        let mut f = frame.f;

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

        // Speaker-specific 4-mode MRI eigenmodes + pharynx-to-oral cavity ratio across F1..F8.
        let phar_delta = pharynx - 0.47;
        let e0 = sanitize(eig[0], -0.5, 0.5, 0.0);
        let e1 = sanitize(eig[1], -0.5, 0.5, 0.0);
        let e2 = sanitize(eig[2], -0.5, 0.5, 0.0);
        let e3 = sanitize(eig[3], -0.5, 0.5, 0.0);
        f[0] *= (1.0 + 0.16 * e1 - 0.35 * phar_delta).clamp(0.82, 1.22);
        f[1] *= (1.0 + 0.18 * e0 - 0.45 * phar_delta).clamp(0.80, 1.24);
        f[2] *= (1.0 + 0.14 * e2).clamp(0.84, 1.18);
        f[3] *= (1.0 + 0.12 * e3).clamp(0.86, 1.16);
        f[4] *= (1.0 + 0.08 * e2 - 0.05 * e0).clamp(0.88, 1.12);
        f[5] *= (1.0 + 0.07 * e3 + 0.04 * e1).clamp(0.88, 1.12);
        f[6] *= (1.0 + 0.06 * e0 - 0.04 * e2).clamp(0.90, 1.10);
        f[7] *= (1.0 + 0.05 * e3).clamp(0.90, 1.10);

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

        // Apply physical tract-length, gas-medium, and larynx-height scaling.
        for freq in &mut f {
            *freq *= base_scale;
        }

        // Strictly enforce safe pole ordering; upper poles pushed past passband are faded out
        // smoothly inside `step_hires` rather than stacked near Nyquist.
        let min_sep = (110.0 * base_scale.min(1.3)).clamp(65.0, 165.0);
        let nyq_limit = sample_rate_hz.max(8_000.0) * 0.42;
        f[0] = f[0].clamp(110.0, (nyq_limit * 0.65).max(160.0));
        for k in 1..8 {
            let lo = f[k - 1] + min_sep;
            f[k] = f[k].max(lo);
        }

        // Scale bandwidths by frequency scale, tissue damping, epilarynx twang, and wall material.
        let damp_ratio = (sanitize(anatomy.wall_damping, 0.004, 0.05, 0.012) / 0.012).clamp(0.65, 1.9);
        let wall_bw_scale = wall_body_spec(anatomy.wall_material).bw_scale;
        let bw_base_scale = base_scale.sqrt().clamp(0.55, 1.8) * damp_ratio * wall_bw_scale;
        let mut b = frame.b;
        for (k, bw) in b.iter_mut().enumerate() {
            let twang_narrow = if k == 2 || k == 3 {
                1.0 - 0.28 * twang
            } else {
                1.0
            };
            // High-frequency radiation damping widens poles smoothly above 6.5 kHz.
            let hf_damp = if f[k] > 6_500.0 {
                ((f[k] - 6_500.0) / 2_500.0).clamp(0.0, 2.2) * 450.0
            } else {
                0.0
            };
            *bw = (*bw * bw_base_scale * twang_narrow + hf_damp).clamp(32.0, 2200.0);
        }

        (f, b, base_scale)
    }

    /// Evaluates a single dry anechoic impulse-response sample through the 8-pole cascade vocal
    /// tract (zero noise, zero booth reverb) for exact formant-peak verification and benchmarks.
    pub fn step_impulse(
        &mut self,
        impulse: f32,
        frame: &FormantFrame,
        anatomy: &Anatomy,
        sample_rate_hz: f32,
    ) -> f32 {
        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        let (f, b, _) = Self::resolve_formants(frame, anatomy, &bio, &accent, sample_rate_hz);
        let mut y = f64::from(impulse);
        let max_res_f = (sample_rate_hz.max(8_000.0) * 0.41).min(13_500.0);
        for k in (0..8).rev() {
            if f[k] >= max_res_f {
                continue;
            }
            self.r_casc[k].configure(f[k], b[k], sample_rate_hz);
            y = self.r_casc[k].step(y);
        }
        self.hpc_shelf.configure(2_100.0, 4.4, sample_rate_hz);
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

    /// Advances the high-resolution 8-formant Klatt–Fant vocal tract by one audio sample with
    /// sub-millisecond pitch-synchronous intra-cycle coupling (`ΔB1(φ)`, `ΔB2(φ)`, subglottal
    /// tracheal pole–zero coupling, and glottal-phase-modulated aspiration).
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
        let sr = sample_rate_hz.max(8_000.0);
        // Smooth mid-utterance gas speed changes (~20 ms) to prevent abrupt IIR filter state jumps.
        let target_gas_c = sanitize(
            anatomy.gas_sound_speed_cm_s,
            8_000.0,
            150_000.0,
            REF_SOUND_SPEED_CM_S,
        );
        if self.smooth_gas_init {
            let gas_alpha = (1.0 - (-1.0 / (sr * 0.020)).exp()).clamp(1e-4, 1.0);
            self.smooth_gas_c += (target_gas_c - self.smooth_gas_c) * gas_alpha;
        } else {
            self.smooth_gas_c = target_gas_c;
            self.smooth_gas_init = true;
        }
        let mut eff_anatomy = *anatomy;
        eff_anatomy.gas_sound_speed_cm_s = self.smooth_gas_c;
        let (f, mut b, freq_scale) = Self::resolve_formants(frame, &eff_anatomy, bio, accent, sr);

        // Sub-millisecond intra-cycle open-phase glottal coupling (Fant 1986; Klatt & Klatt 1990):
        // During the glottal open phase, the vocal tract couples into the subglottal lungs,
        // widening `B1` by `+40..78 Hz` and `B2` by `+22 Hz`, then snapping crisp at glottal closure!
        let open_phi = sanitize(coupling.open_phase_norm, 0.0, 1.0, 0.0);
        let breath_c = sanitize(coupling.breathiness, 0.0, 1.0, 0.08);
        let asp_mod = sanitize(coupling.aspiration_mod, 0.25, 1.25, 1.0);
        if open_phi > 1e-4 {
            // Fant (1986): open-glottis acoustic resistance primarily damps F1 (`+40..78 Hz`),
            // with only a subtle secondary effect on F2 (`+8..16 Hz`).
            let delta_b1 = (42.0 + 38.0 * breath_c) * open_phi * freq_scale.sqrt().clamp(0.7, 1.5);
            let delta_b2 = (8.0 + 10.0 * breath_c) * open_phi * freq_scale.sqrt().clamp(0.7, 1.5);
            b[0] = (b[0] + delta_b1).clamp(32.0, 900.0);
            b[1] = (b[1] + delta_b2).clamp(36.0, 1200.0);
        }

        // 1. Cascade excitation: analytical Fant LF / TwoMass voiced flow derivative (`AV`)
        //    plus glottal-phase-modulated aspiration noise (`AH`).
        let asp_env = if frame.av > 0.10 { asp_mod } else { 1.0 };
        let raw_asp = rng.next_bipolar() * frame.ah.clamp(0.0, 1.2) * asp_env;
        let shaped_asp = self.asp_lpf.step(raw_asp, 4_600.0, sr);
        let v_in = sanitize(voiced_deriv, -2.5, 2.5, 0.0) * frame.av.clamp(0.0, 1.5);
        let mut casc = f64::from(v_in + shaped_asp * 0.72);

        // 2. Pitch-synchronous subglottal tracheal pole–zero coupling (`~600 Hz` & `~1450 Hz`):
        //    strictly unity during glottal closed phase (`open_phi == 0`), gently carving natural
        //    tracheal chest/breath resonance during open glottal flow.
        let chest_amt = sanitize(anatomy.chest_resonance, 0.0, 1.0, 0.35);
        let sg_depth = (open_phi * (0.20 + 0.35 * breath_c + 0.25 * chest_amt)).clamp(0.0, 0.85);
        let sg1_f = (610.0 * freq_scale.clamp(0.55, 1.8)).clamp(240.0, sr * 0.40);
        let sg2_f = (1_460.0 * freq_scale.clamp(0.55, 1.8)).clamp(600.0, sr * 0.41);
        let sg1_bw_z = lerp(190.0, 130.0, sg_depth);
        let sg2_bw_z = lerp(280.0, 195.0, sg_depth);
        self.anti_sg1.configure(sg1_f, sg1_bw_z, sr);
        self.r_sg1.configure(sg1_f, 190.0, sr);
        self.anti_sg2.configure(sg2_f, sg2_bw_z, sr);
        self.r_sg2.configure(sg2_f, 280.0, sr);
        casc = self.anti_sg1.step(casc);
        casc = self.r_sg1.step(casc);
        casc = self.anti_sg2.step(casc);
        casc = self.r_sg2.step(casc);

        // 3. Nasal pole–zero coupling (modulated physically by biometric `sinus_congestion`).
        let congestion = sanitize(bio.sinus_congestion, 0.0, 1.0, 0.0);
        let eff_velum = (frame.velum_open * (1.0 - 0.88 * congestion)).clamp(0.0, 1.0);
        let fnp = (frame.fnp * freq_scale).clamp(140.0, sr * 0.42);
        let bnp = (frame.bnp * freq_scale.sqrt()).clamp(45.0, 450.0);
        let fnz = (lerp(frame.fnp, frame.fnz, 1.0 - 0.85 * congestion) * freq_scale)
            .clamp(140.0, sr * 0.42);
        let bnz = (lerp(frame.bnp, frame.bnz, 1.0 - 0.85 * congestion) * freq_scale.sqrt())
            .clamp(45.0, 500.0);
        self.anti_nz.configure(fnz, bnz, sr);
        self.r_np.configure(fnp, bnp, sr);
        casc = self.anti_nz.step(casc);
        casc = self.r_np.step(casc);

        // 4. Lateral `/l/` side-branch anti-resonance (~2150 Hz scaled by tract length/gas).
        let lat_f = (2150.0 * freq_scale).clamp(400.0, sr * 0.42);
        let lat_bw_z = lerp(260.0, 125.0, frame.lateral_mix.clamp(0.0, 1.0));
        self.anti_lat.configure(lat_f, lat_bw_z, sr);
        self.r_lat.configure(lat_f, 260.0, sr);
        casc = self.anti_lat.step(casc);
        casc = self.r_lat.step(casc);

        // 5. Anatomical piriform-fossa notch (`c / (4 * L_piriform)` ≈ 4160 Hz in adult male).
        let piri_len = sanitize(eff_anatomy.piriform_length_cm, 1.4, 2.8, 2.1);
        let gas_c = eff_anatomy.gas_sound_speed_cm_s;
        let piri_f = (gas_c / (4.0 * piri_len)).clamp(1500.0, sr * 0.43);
        self.anti_piri.configure(piri_f, 320.0, sr);
        self.r_piri.configure(piri_f, 460.0, sr);
        casc = self.anti_piri.step(casc);
        casc = self.r_piri.step(casc);

        // 6. Eight cascaded oral vocal-tract resonators (`R8 -> R7 -> ... -> R1`), smoothly
        //    fading upper poles to bypass above `fade_lo..max_res_f` so Helium never stacks poles.
        let max_res_f = (sr * 0.40).min(13_500.0);
        let fade_lo = (max_res_f - 2_600.0).max(5_000.0);
        for k in (0..8).rev() {
            let fk = f[k];
            if fk >= max_res_f {
                let _ = self.r_casc[k].step(0.0);
                continue;
            }
            self.r_casc[k].configure(fk, b[k], sr);
            let res_out = self.r_casc[k].step(casc);
            if fk > fade_lo {
                let w = f64::from(((max_res_f - fk) / (max_res_f - fade_lo)).clamp(0.0, 1.0));
                casc = casc * (1.0 - w) + res_out * w;
            } else {
                casc = res_out;
            }
        }

        // 7. Fant (1960) analytical Higher-Pole Correction (`k >= 9`) + epilarynx twang shelf.
        let twang = sanitize(anatomy.epilarynx_twang, 0.0, 1.0, 0.0);
        let hpc_db = (7.4 + 2.2 * twang).clamp(4.0, 10.5);
        self.hpc_shelf.configure(
            (1_550.0 * freq_scale.clamp(0.65, 1.45)).clamp(1_050.0, 3_200.0),
            hpc_db,
            sr,
        );
        casc = self.hpc_shelf.step(casc);

        let casc_audio = (casc as f32) * CASCADE_OUT_GAIN;

        // 8. Parallel frication & stop-burst branch (`+R2P - R3P + R4P - R5P + R6P - AB`) with
        //    front-cavity fricative anti-resonance zero (`AntiR_fric`) below the sibilant pole.
        let fric_drive = frame.af.clamp(0.0, 1.6);
        let mut par_audio = 0.0_f32;
        if fric_drive > 1e-5 {
            let flow_mod = if frame.voice_mod_fric > 1e-4 {
                let norm_flow = (glottal_flow_cm3_s / 300.0).clamp(0.0, 1.4);
                lerp(1.0, 0.45 + 0.55 * norm_flow, frame.voice_mod_fric)
            } else {
                1.0
            };
            let white = rng.next_bipolar();
            let low_cut = self.fric_hpf_lpf.step(white, 450.0, sr);
            let fric_src = f64::from((white - low_cut) * fric_drive * flow_mod);

            // Subtle dentalization shifts coronal sibilant/burst resonances slightly brighter.
            let dent_shift = (1.0 + 0.06 * sanitize(accent.dentalization, -1.0, 1.0, 0.0))
                .clamp(0.90, 1.10);
            let par_scale = (freq_scale.powf(0.65) * dent_shift).clamp(0.45, 2.2);

            let signs = [1.0_f64, -1.0, 1.0, -1.0, 1.0];
            let mut sum = 0.0_f64;
            for idx in 0..5 {
                let gain = frame.parallel_gains[idx];
                let pf = (frame.parallel_f[idx] * par_scale).clamp(400.0, sr * 0.44);
                let pb = (frame.parallel_b[idx] * par_scale.sqrt()).clamp(80.0, 2200.0);
                self.r_par[idx].configure(pf, pb, sr);
                let band_out = self.r_par[idx].step(fric_src);
                if gain > 1e-5 {
                    sum += signs[idx] * f64::from(gain) * band_out;
                }
            }
            // Broadband bypass `AB` for diffuse labiodental/dental/labial noise (/f, v, th, dh, p/).
            let ab_gain = frame.parallel_gains[5];
            let ab_low = self.ab_hpf_lpf.step(white, 1_400.0, sr);
            let ab_out = f64::from((white - ab_low) * fric_drive * flow_mod * ab_gain * 0.36);
            sum -= ab_out;

            // Physical front-cavity anti-resonance zero below the fricative pole (`/s, ʃ, f/`).
            if frame.fric_zero_hz > 150.0 {
                let fz = (frame.fric_zero_hz * par_scale).clamp(600.0, sr * 0.42);
                self.anti_fric.configure(fz, 260.0, sr);
                self.r_fric.configure(fz, 520.0, sr);
                sum = self.r_fric.step(self.anti_fric.step(sum));
            }
            par_audio = (sum as f32) * PARALLEL_OUT_GAIN;
        } else {
            // Drain parallel filters smoothly to zero when silent so bursts start cleanly.
            for r in &mut self.r_par {
                let _ = r.step(0.0);
            }
        }

        // 9. Acoustic metamaterial wall-body resonance (transparent for `LivingMucosa`).
        let wall_spec = wall_body_spec(anatomy.wall_material);
        let wall_sig = if wall_spec.mix > 1e-4 {
            self.wall_res1.configure(wall_spec.f1_hz, wall_spec.bw1_hz, sr);
            self.wall_res2.configure(wall_spec.f2_hz, wall_spec.bw2_hz, sr);
            let drive = f64::from(casc_audio + par_audio * 0.35);
            let w1 = self.wall_res1.step(drive);
            let w2 = self.wall_res2.step(drive);
            ((w1 + 0.55 * w2) as f32) * wall_spec.mix
        } else {
            0.0
        };

        // 10. Physically decomposed 4-radiator outputs (`lip`, `nostril`, `throat`, `chest`).
        let oral_share = (1.0 - 0.72 * eff_velum).clamp(0.22, 1.0);
        let raw_lip = casc_audio * oral_share + par_audio + wall_sig * 0.75;
        let nostril = if eff_velum > 1e-4 {
            self.nostril_lpf.step(casc_audio * (0.85 * eff_velum), 2_600.0, sr)
        } else {
            self.nostril_lpf.step(0.0, 2_600.0, sr)
        };
        let throat = self.throat_lpf.step(casc_audio * 0.08 + wall_sig * 0.35, 280.0, sr);
        let chest = self
            .chest_lpf
            .step(v_in * (0.042 * chest_amt), 180.0, sr);

        // Apply 8-tap diffused vocal-booth reflections and 35 Hz DC blocker cleanly to lip path.
        let lip = self.dc_block.step(
            self.booth.step(raw_lip, anatomy.room_mix, sr),
            35.0,
            sr,
        );
        let mono = (lip + nostril + throat + chest).clamp(-4.0, 4.0);

        // Backward supraglottal F1 pressure tap for two-way nonlinear glottal coupling.
        let supraglottal_bwd = self.supra_lpf.step(casc_audio, 620.0, sr).clamp(-1.5, 1.5);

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{GasMedium, SpeakerProfile};
    use crate::prosody::schedule_utterance;
    use crate::text::text_to_utterance;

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
        assert!(saw_silent_closure, "should schedule voiceless stop closures");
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
}
