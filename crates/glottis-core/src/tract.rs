//! 1D branched Kelly–Lochbaum vocal-tract waveguide (pharynx + oral + nasal branch)
//! with soft-tissue wall losses, physically balanced flanged-piston lip/nostril radiation,
//! in-tract aeroacoustic dipole turbulence, gas-medium scaling, and 4-radiator decomposition.

use std::f32::consts::TAU;

use crate::rng::Rng;

/// Default number of oral+pharynx waveguide segments (44 segments ≈ 17.5 cm at 44.1 kHz).
pub const DEFAULT_TRACT_SEGMENTS: usize = 44;
/// Default number of branching nasal-cavity segments.
pub const DEFAULT_NASAL_SEGMENTS: usize = 28;
/// Kinematic viscosity of warm air (cm²/s).
const NU_AIR: f32 = 0.16;
/// Critical Reynolds number above which turbulent frication noise is generated.
const RE_CRITICAL: f32 = 1200.0;
/// Reference sample rate used to normalize shaped-noise energy scaling.
const NOMINAL_SAMPLE_RATE_HZ: f32 = 44_100.0;
/// Speed of sound in warm humid vocal-tract air (cm/s).
const SPEED_OF_SOUND_CM_S: f32 = 35_000.0;
/// Minimum allowed gas speed of sound (cm/s).
const MIN_SOUND_SPEED_CM_S: f32 = 8_000.0;
/// Maximum allowed gas speed of sound (cm/s).
const MAX_SOUND_SPEED_CM_S: f32 = 150_000.0;
/// Minimum anatomical piriform fossa depth (cm).
const MIN_PIRIFORM_LENGTH_CM: f32 = 1.4;
/// Maximum anatomical piriform fossa depth (cm).
const MAX_PIRIFORM_LENGTH_CM: f32 = 2.8;
/// Default anatomical piriform fossa depth (cm) yielding a ~4167 Hz quarter-wave notch in air.
const DEFAULT_PIRIFORM_LENGTH_CM: f32 = 2.1;
/// Quality factor of the twin piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_Q: f32 = 3.8;
/// Depth (dB) of the twin piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_DB: f32 = -6.5;
/// Nominal lateral side-branch anti-resonance center frequency (Hz) for `/l/` in warm air.
const LATERAL_NOTCH_HZ: f32 = 2150.0;
/// Quality factor of the `/l/` lateral side-branch anti-resonance notch.
const LATERAL_NOTCH_Q: f32 = 3.0;
/// Maximum depth (dB) of the `/l/` lateral side-branch anti-resonance notch.
const LATERAL_NOTCH_MAX_DB: f32 = -5.0;
/// Default subglottal chest/tracheal resonance amount (`0.0..=1.0`).
const DEFAULT_CHEST_RESONANCE: f32 = 0.35;
/// Center frequency (Hz) of the primary subglottal chest resonance.
const CHEST_EQ_HZ: f32 = 180.0;
/// Quality factor of the primary subglottal chest resonance.
const CHEST_EQ_Q: f32 = 0.85;
/// Maximum boost (dB) of the primary subglottal chest resonance at `chest_resonance = 1.0`.
const CHEST_EQ_MAX_DB: f32 = 2.0;
/// Center frequency (Hz) of the secondary tracheal resonance.
const TRACHEAL_EQ_HZ: f32 = 540.0;
/// Quality factor of the secondary tracheal resonance.
const TRACHEAL_EQ_Q: f32 = 2.0;
/// Maximum boost (dB) of the secondary tracheal resonance at `chest_resonance = 1.0`.
const TRACHEAL_EQ_MAX_DB: f32 = 1.0;
/// Cutoff frequency (Hz) for external throat and cheek wall radiation low-pass filtering.
const WALL_RAD_LPF_HZ: f32 = 280.0;
/// Mix gain applied to low-passed internal pharynx pressure for throat/cheek wall radiation.
const WALL_RAD_MIX: f32 = 0.0018;
/// Pharynx waveguide segment index tapped for external neck/cheek wall radiation.
const WALL_RAD_TAP_INDEX: usize = 8;
/// Normalization gain on the Flanagan baffled-piston radiation filter output so internal levels
/// match downstream wall radiation, consonant turbulence, and RMS leveling cleanly.
const FLANAGAN_RAD_GAIN: f32 = 0.20;
/// Flanagan radiation zero frequency (Hz): pure +6 dB/oct acoustic radiation lift from ~25 Hz
/// (prevents deep F0 sub-bass boom while keeping warm 60–120 Hz chest fundamentals).
const FLANAGAN_ZERO_HZ: f32 = 25.0;
/// Flanagan radiation saturation pole frequency (Hz): shelves the +6 dB/oct lift gently above
/// ~980 Hz as baffled-piston lip radiation resistance approaches saturation (`ka -> 1`).
const FLANAGAN_POLE_HZ: f32 = 980.0;
/// Frequency-dependent Flanagan lip reflection low-pass cutoff (Hz) inside the waveguide loop:
/// models physical soft-tissue + lip radiation resistance damping that keeps F1/F2 crisp while
/// naturally broadening F3/F4/F5 to human Byrne (1994) spectral tilt.
const LIP_REFL_LPF_HZ: f32 = 2300.0;
/// Voiced soft-tissue yielding-wall low-pass cutoff (Hz) (4-pole Butterworth).
const TRACT_VOICED_LPF_HZ: f32 = 4600.0;
/// Mucosal high-frequency damping cutoff (Hz) on the nasal cavity branch.
const NASAL_LPF_HZ: f32 = 3600.0;
/// Direct lip-edge consonant turbulence amplitude scaling.
const DIRECT_NOISE_GAIN: f32 = 0.011;
/// In-tract dipole consonant turbulence amplitude scaling (injected directly inside waveguide).
const IN_TRACT_DIPOLE_GAIN: f32 = 0.068;
/// Default vocal-booth early-reflection wet mix (`0.0..=0.4`).
const DEFAULT_ROOM_MIX: f32 = 0.05;
/// Maximum vocal-booth early-reflection wet mix.
const MAX_ROOM_MIX: f32 = 0.4;
/// Fixed power-of-two ring buffer length for the vocal-booth early-reflection delay line
/// (4096 samples ≈ 92.8 ms at 44.1 kHz).
const BOOTH_BUF_LEN: usize = 4096;
/// Bitmask for wrap-around indexing into [`BOOTH_BUF_LEN`].
const BOOTH_BUF_MASK: usize = BOOTH_BUF_LEN - 1;
/// Early-reflection tap delays in seconds (> 11 ms to avoid metallic comb filtering).
const BOOTH_TAP_DELAYS_S: [f32; 4] = [0.0113, 0.0197, 0.0311, 0.0439];
/// Early-reflection tap gains with decaying alternating signs.
const BOOTH_TAP_GAINS: [f32; 4] = [0.55, -0.38, 0.24, -0.15];
/// Feedback gain for the damped vocal-booth comb tail.
const BOOTH_FEEDBACK: f32 = 0.28;
/// Low-pass damping cutoff (Hz) inside the vocal-booth comb feedback loop.
const BOOTH_DAMP_HZ: f32 = 3200.0;
/// Cutoff frequency (Hz) of the final 1-pole DC-blocking high-pass filter (preserves deep
/// 56–86 Hz chest/giant fundamentals while stripping DC drift).
const DC_BLOCK_HZ: f32 = 35.0;

/// Spectral shaping specification for injected fricative or plosive-burst noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseSpec {
    /// Bandpass center frequency in Hz.
    pub center_hz: f32,
    /// Bandpass quality factor (higher values produce a narrower spectral peak).
    pub q: f32,
    /// Linear amplitude gain applied to the filtered noise.
    pub gain: f32,
}

/// Aeroacoustic turbulence injection specification for [`VocalTract::step_audio_coupled`],
/// supporting both physical in-tract dipole injection (front-cavity pole-zero shaping) and
/// direct lip-edge diffraction for high-frequency sibilants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TractNoiseInjection {
    /// Bandpass center frequency in Hz.
    pub center_hz: f32,
    /// Bandpass quality factor.
    pub q: f32,
    /// Linear amplitude gain applied to the filtered noise.
    pub gain: f32,
    /// Normalized place of articulation along the vocal tract (`0.0` = glottis, `1.0` = lips).
    pub segment_norm: f32,
    /// Fraction of turbulence injected as an internal waveguide dipole (`0.0..=1.0`);
    /// the remaining `1.0 - in_tract_mix` radiates directly at the lip edge.
    pub in_tract_mix: f32,
}

/// Physically decomposed acoustic output from four anatomical radiators plus supraglottal
/// pressure feedback for two-way source–tract coupling.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TractRadiation {
    /// Combined mono radiated audio sample (with optional vocal-booth early reflections).
    pub mono: f32,
    /// Directional oral lip radiation component.
    pub lip: f32,
    /// Nasal nostril radiation component.
    pub nostril: f32,
    /// Omnidirectional throat and cheek wall radiation component.
    pub throat: f32,
    /// Omnidirectional low-frequency subglottal chest/tracheal radiation component.
    pub chest: f32,
    /// Backward-traveling supraglottal pressure wave `bwd[0]` at the glottis.
    pub supraglottal_bwd: f32,
}

/// Lightweight zero-dependency second-order (biquad) bandpass filter using RBJ
/// constant-`0 dB`-peak-gain coefficients and Transposed Direct Form II state.
#[derive(Debug, Clone, Copy)]
pub struct BiquadBandpass {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    cached_center_hz: f32,
    cached_q: f32,
    cached_sample_rate_hz: f32,
}

impl Default for BiquadBandpass {
    fn default() -> Self {
        Self::new()
    }
}

impl BiquadBandpass {
    /// Creates a new zero-initialized bandpass filter configured for `4000 Hz`, `Q = 2.0` at
    /// `44.1 kHz`.
    #[must_use]
    pub fn new() -> Self {
        let mut filter = Self {
            b0: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_center_hz: 0.0,
            cached_q: 0.0,
            cached_sample_rate_hz: 0.0,
        };
        filter.configure(4000.0, 2.0, NOMINAL_SAMPLE_RATE_HZ);
        filter
    }

    /// Updates filter coefficients if `center_hz`, `q`, or `sample_rate_hz` changed.
    pub fn configure(&mut self, center_hz: f32, q: f32, sample_rate_hz: f32) {
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        let fc = if center_hz.is_finite() {
            center_hz.clamp(20.0, sr * 0.45)
        } else {
            4000.0
        };
        let q_safe = if q.is_finite() {
            q.clamp(0.25, 30.0)
        } else {
            2.0
        };

        if (fc - self.cached_center_hz).abs() < 1e-3
            && (q_safe - self.cached_q).abs() < 1e-4
            && (sr - self.cached_sample_rate_hz).abs() < 1e-2
        {
            return;
        }

        let w0 = TAU * fc / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_safe);
        let inv_a0 = 1.0 / (1.0 + alpha);

        self.b0 = alpha * inv_a0;
        self.b2 = -alpha * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
        self.cached_center_hz = fc;
        self.cached_q = q_safe;
        self.cached_sample_rate_hz = sr;
    }

    /// Clears internal filter delay state.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Processes a single input sample and returns the bandpass-filtered output.
    #[inline]
    pub fn process(&mut self, input: f32) -> f32 {
        let out = self.b0 * input + self.z1;
        self.z1 = -self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        out
    }
}

/// Zero-dependency RBJ peaking-EQ biquad (Transposed Direct Form II) with cached coefficients.
#[derive(Debug, Clone, Copy)]
struct BiquadPeaking {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    cached_fc: f32,
    cached_q: f32,
    cached_gain_db: f32,
    cached_sr: f32,
}

impl BiquadPeaking {
    const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_fc: 0.0,
            cached_q: 0.0,
            cached_gain_db: 0.0,
            cached_sr: 0.0,
        }
    }

    fn configure(&mut self, center_hz: f32, q: f32, gain_db: f32, sample_rate_hz: f32) {
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        let fc = if center_hz.is_finite() {
            center_hz.clamp(20.0, sr * 0.45)
        } else {
            1000.0
        };
        let q_safe = if q.is_finite() {
            q.clamp(0.2, 30.0)
        } else {
            1.0
        };
        let db = if gain_db.is_finite() {
            gain_db.clamp(-24.0, 24.0)
        } else {
            0.0
        };

        if (fc - self.cached_fc).abs() < 1e-3
            && (q_safe - self.cached_q).abs() < 1e-4
            && (db - self.cached_gain_db).abs() < 1e-4
            && (sr - self.cached_sr).abs() < 1e-2
        {
            return;
        }

        if db.abs() < 1e-4 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
        } else {
            let w0 = TAU * fc / sr;
            let (sin_w0, cos_w0) = w0.sin_cos();
            let alpha = sin_w0 / (2.0 * q_safe);
            let amp = 10.0_f32.powf(db / 40.0);
            let inv_a0 = 1.0 / (1.0 + alpha / amp);

            self.b0 = (1.0 + alpha * amp) * inv_a0;
            self.b1 = (-2.0 * cos_w0) * inv_a0;
            self.b2 = (1.0 - alpha * amp) * inv_a0;
            self.a1 = self.b1;
            self.a2 = (1.0 - alpha / amp) * inv_a0;
        }
        self.cached_fc = fc;
        self.cached_q = q_safe;
        self.cached_gain_db = db;
        self.cached_sr = sr;
    }

    #[inline]
    fn process(
        &mut self,
        input: f32,
        center_hz: f32,
        q: f32,
        gain_db: f32,
        sample_rate_hz: f32,
    ) -> f32 {
        self.configure(center_hz, q, gain_db, sample_rate_hz);
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        out
    }
}

/// Tunable quarter-wave anti-resonance filter modeling the twin human piriform fossae
/// (`f = sound_speed_cm_s / (4 * length_cm)` Hz, `-6.5 dB`, `Q = 3.8`).
#[derive(Debug, Clone, Copy)]
struct PiriformNotch {
    center_hz: f32,
    eq: BiquadPeaking,
}

impl PiriformNotch {
    fn new() -> Self {
        let mut filter = Self {
            center_hz: 0.0,
            eq: BiquadPeaking::new(),
        };
        filter.set_length_and_speed(DEFAULT_PIRIFORM_LENGTH_CM, SPEED_OF_SOUND_CM_S);
        filter
    }

    fn set_length_and_speed(&mut self, length_cm: f32, sound_speed_cm_s: f32) {
        let clamped_len = length_cm.clamp(MIN_PIRIFORM_LENGTH_CM, MAX_PIRIFORM_LENGTH_CM);
        let clamped_c = sound_speed_cm_s.clamp(MIN_SOUND_SPEED_CM_S, MAX_SOUND_SPEED_CM_S);
        self.center_hz = clamped_c / (4.0 * clamped_len);
        let sr = if self.eq.cached_sr >= 8000.0 {
            self.eq.cached_sr
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        self.eq
            .configure(self.center_hz, PIRIFORM_NOTCH_Q, PIRIFORM_NOTCH_DB, sr);
    }

    #[cfg(test)]
    fn center_hz(&self) -> f32 {
        self.center_hz
    }

    #[inline]
    fn process(&mut self, input: f32, sample_rate_hz: f32) -> f32 {
        self.eq.process(
            input,
            self.center_hz,
            PIRIFORM_NOTCH_Q,
            PIRIFORM_NOTCH_DB,
            sample_rate_hz,
        )
    }
}

/// One-pole RC low-pass filter with cached smoothing coefficient.
#[derive(Debug, Clone, Copy)]
struct OnePoleLowpass {
    alpha: f32,
    state: f32,
    cached_fc: f32,
    cached_sr: f32,
}

impl OnePoleLowpass {
    const fn new() -> Self {
        Self {
            alpha: 1.0,
            state: 0.0,
            cached_fc: 0.0,
            cached_sr: 0.0,
        }
    }

    #[inline]
    fn configure(&mut self, cutoff_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        let fc = cutoff_hz.clamp(10.0, sr * 0.45);
        if (self.cached_fc - fc).abs() < 1e-2 && (self.cached_sr - sr).abs() < 1e-2 {
            return;
        }
        let rc = 1.0 / (TAU * fc);
        let dt = 1.0 / sr;
        self.alpha = (dt / (rc + dt)).clamp(1e-4, 1.0);
        self.cached_fc = fc;
        self.cached_sr = sr;
    }

    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
        self.configure(cutoff_hz, sample_rate_hz);
        self.state += (input - self.state) * self.alpha;
        self.state
    }
}

/// Zero-allocation 4-tap early-reflection delay line with a damped 1-pole feedback comb
/// emulating a warm vocal booth (~46 ms fixed ring buffer at 44.1 kHz).
#[derive(Debug, Clone)]
struct VocalBooth {
    buf: [f32; BOOTH_BUF_LEN],
    write_pos: usize,
    taps: [usize; 4],
    damp_lpf: OnePoleLowpass,
    cached_sr: f32,
}

impl VocalBooth {
    fn new() -> Self {
        let mut booth = Self {
            buf: [0.0; BOOTH_BUF_LEN],
            write_pos: 0,
            taps: [1; 4],
            damp_lpf: OnePoleLowpass::new(),
            cached_sr: 0.0,
        };
        booth.configure(NOMINAL_SAMPLE_RATE_HZ);
        booth
    }

    #[inline]
    fn configure(&mut self, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        if (self.cached_sr - sr).abs() < 1e-2 {
            return;
        }
        for (slot, delay_s) in self.taps.iter_mut().zip(BOOTH_TAP_DELAYS_S) {
            let samples = (delay_s * sr).round() as usize;
            *slot = samples.clamp(1, BOOTH_BUF_LEN - 1);
        }
        self.damp_lpf.configure(BOOTH_DAMP_HZ, sr);
        self.cached_sr = sr;
    }

    #[inline]
    fn process(&mut self, input: f32, sample_rate_hz: f32) -> f32 {
        self.configure(sample_rate_hz);
        let wp = self.write_pos;
        let t0 = self.buf[wp.wrapping_sub(self.taps[0]) & BOOTH_BUF_MASK];
        let t1 = self.buf[wp.wrapping_sub(self.taps[1]) & BOOTH_BUF_MASK];
        let t2 = self.buf[wp.wrapping_sub(self.taps[2]) & BOOTH_BUF_MASK];
        let t3 = self.buf[wp.wrapping_sub(self.taps[3]) & BOOTH_BUF_MASK];

        let wet = t0 * BOOTH_TAP_GAINS[0]
            + t1 * BOOTH_TAP_GAINS[1]
            + t2 * BOOTH_TAP_GAINS[2]
            + t3 * BOOTH_TAP_GAINS[3];

        let damped = self.damp_lpf.process(t3, BOOTH_DAMP_HZ, sample_rate_hz);
        self.buf[wp] = input + damped * BOOTH_FEEDBACK;
        self.write_pos = (wp + 1) & BOOTH_BUF_MASK;
        wet
    }
}

/// One-pole DC-blocking high-pass filter (`35 Hz` cutoff) with cached coefficient.
#[derive(Debug, Clone, Copy)]
struct BiquadDcBlock {
    alpha: f32,
    prev_x: f32,
    prev_y: f32,
    cached_sr: f32,
}

impl BiquadDcBlock {
    const fn new() -> Self {
        Self {
            alpha: 0.0,
            prev_x: 0.0,
            prev_y: 0.0,
            cached_sr: 0.0,
        }
    }

    #[inline]
    fn configure(&mut self, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        if (self.cached_sr - sr).abs() < 1e-2 {
            return;
        }
        let rc = 1.0 / (TAU * DC_BLOCK_HZ);
        let dt = 1.0 / sr;
        self.alpha = (rc / (rc + dt)).clamp(0.0, 0.9999);
        self.cached_sr = sr;
    }

    #[inline]
    fn process(&mut self, input: f32, sample_rate_hz: f32) -> f32 {
        self.configure(sample_rate_hz);
        let y = self.alpha * (self.prev_y + input - self.prev_x);
        self.prev_x = input;
        self.prev_y = if y.abs() < 1e-20 { 0.0 } else { y };
        self.prev_y
    }
}

/// 2-pole Butterworth low-pass biquad (Transposed Direct Form II) with cached coefficients.
#[derive(Debug, Clone, Default)]
struct BiquadLowpass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    cached_fc: f32,
    cached_sr: f32,
}

impl BiquadLowpass {
    const fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_fc: 0.0,
            cached_sr: 0.0,
        }
    }

    #[inline]
    fn configure(&mut self, cutoff_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        let fc = cutoff_hz.clamp(100.0, sr * 0.45);
        if (self.cached_fc - fc).abs() < 1.0 && (self.cached_sr - sr).abs() < 1.0 {
            return;
        }
        let w0 = TAU * fc / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / std::f32::consts::SQRT_2; // Butterworth Q = 1/sqrt(2)
        let inv_a0 = 1.0 / (1.0 + alpha);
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
    fn process(&mut self, input: f32, cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
        self.configure(cutoff_hz, sample_rate_hz);
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        out
    }
}

/// 1st-order allpass filter for gentle harmonic phase dispersion (softens synthetic LF buzz
/// without altering the magnitude spectrum or formant frequencies).
#[derive(Debug, Clone, Default)]
struct AllpassDispersion {
    x1: f32,
    y1: f32,
}

impl AllpassDispersion {
    const fn new() -> Self {
        Self { x1: 0.0, y1: 0.0 }
    }

    #[inline]
    fn process(&mut self, x: f32, coeff: f32) -> f32 {
        let y = coeff * x + self.x1 - coeff * self.y1;
        self.x1 = x;
        self.y1 = if y.abs() < 1e-20 { 0.0 } else { y };
        y
    }
}

/// First-order Flanagan baffled-piston radiation filter `H(z) = (1 - r_z z^-1) / (1 - r_p z^-1)`
/// delivering +6 dB/oct acoustic radiation lift from ~95 Hz up to ~860 Hz that gently shelves
/// flat at high frequencies as piston radiation resistance saturates (`ka -> 1`).
#[derive(Debug, Clone, Copy, Default)]
struct FlanaganRadiator {
    prev_x: f32,
    prev_y: f32,
}

impl FlanaganRadiator {
    const fn new() -> Self {
        Self {
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32, r_zero: f32, r_pole: f32) -> f32 {
        let y = (x - r_zero * self.prev_x) + r_pole * self.prev_y;
        self.prev_x = x;
        self.prev_y = if y.abs() < 1e-20 { 0.0 } else { y };
        self.prev_y * FLANAGAN_RAD_GAIN
    }
}

/// 1D branched Kelly–Lochbaum waveguide solver.
#[derive(Debug, Clone)]
pub struct VocalTract {
    /// Forward-traveling pressure waves along the main tract (glottis -> lips).
    fwd: Vec<f32>,
    /// Backward-traveling pressure waves along the main tract (lips -> glottis).
    bwd: Vec<f32>,
    /// Scratch buffer for forward wave update.
    next_fwd: Vec<f32>,
    /// Scratch buffer for backward wave update.
    next_bwd: Vec<f32>,
    /// Cross-sectional areas along the main tract (cm²).
    areas: Vec<f32>,
    /// Forward-traveling waves in the branching nasal cavity.
    nasal_fwd: Vec<f32>,
    /// Backward-traveling waves in the branching nasal cavity.
    nasal_bwd: Vec<f32>,
    /// Scratch buffer for nasal forward waves.
    next_nasal_fwd: Vec<f32>,
    /// Scratch buffer for nasal backward waves.
    next_nasal_bwd: Vec<f32>,
    /// Fixed anatomical cross-sectional areas of the nasal cavity (cm²).
    nasal_areas: Vec<f32>,
    /// Segment index where the velopharyngeal port connects pharynx, oral, and nasal tracts.
    velum_index: usize,
    /// One-pole high-pass radiation filter state (lips + nostrils) for [`Self::step`].
    prev_rad: f32,
    /// Flanagan baffled-piston radiation filter state for oral lip exit.
    lip_radiator: FlanaganRadiator,
    /// Flanagan baffled-piston radiation filter state for nasal nostril exit.
    nostril_radiator: FlanaganRadiator,
    /// Fractional tract-length delay in `[0.0, 1.0]` segments (applied via Thiran allpass).
    fractional_delay: f32,
    /// Thiran 1st-order allpass fractional delay for forward lip wave (unity gain at all freqs).
    lip_fwd_ap: AllpassDispersion,
    /// Thiran 1st-order allpass fractional delay for backward lip wave (unity gain at all freqs).
    lip_bwd_ap: AllpassDispersion,
    /// Bandpass filter shaping injected fricative and plosive-burst noise.
    noise_filter: BiquadBandpass,
    /// Tunable twin piriform fossa anti-resonance notch (`-6.5 dB`, `Q = 3.8`).
    piriform_notch: PiriformNotch,
    /// Optional lateral side-branch anti-resonance notch (`~2150 Hz`, `-5 dB`) for `/l/`.
    lateral_notch: BiquadPeaking,
    /// Active lateral side-branch coupling amount in `0.0..=1.0`.
    lateral_coupling: f32,
    /// Primary subglottal chest resonance peaking EQ (`180 Hz`, `Q = 0.85`).
    chest_eq: BiquadPeaking,
    /// Secondary tracheal resonance peaking EQ (`540 Hz`, `Q = 2.0`).
    tracheal_eq: BiquadPeaking,
    /// Two-stage allpass phase dispersion scattering sharp LF glottal pulse alignment.
    allpass_1: AllpassDispersion,
    /// Second allpass phase-dispersion stage.
    allpass_2: AllpassDispersion,
    /// One-pole low-pass filter (`280 Hz`) for external throat and cheek wall radiation.
    wall_rad_lpf: OnePoleLowpass,
    /// DC-blocking high-pass filter for the throat wall radiator.
    throat_dc_block: BiquadDcBlock,
    /// Anatomical piriform fossa depth in `1.4..=2.8` cm.
    piriform_length_cm: f32,
    /// Active gas medium speed of sound in cm/s (default `35_000.0` warm humid air).
    gas_sound_speed_cm_s: f32,
    /// Subglottal chest/tracheal resonance amount in `0.0..=1.0`.
    chest_resonance: f32,
    /// Wet mix for subtle vocal-booth early reflections in `0.0..=0.4`.
    room_mix: f32,
    /// One-pole frequency-dependent lip reflection state (soft-tissue high-frequency damping).
    lip_refl_lpf: f32,
    /// First 2-pole Butterworth LPF stage smoothing voiced lip tract output (`4.6 kHz`).
    tract_lpf_1: BiquadLowpass,
    /// Second 2-pole Butterworth LPF stage (24 dB/oct total roll-off above `4.6 kHz`).
    tract_lpf_2: BiquadLowpass,
    /// Soft mucosal LPF for nasal nostril radiation (`3.6 kHz`).
    nasal_lpf: BiquadLowpass,
    /// Final warm output anti-aliasing LPF (`6.8 kHz`, keeps crisp `/s/` without ultrasonic hiss).
    out_lpf: BiquadLowpass,
    /// Subtle zero-allocation 4-tap vocal-booth early-reflection delay line + damped comb.
    vocal_booth: VocalBooth,
    /// Final 1-pole DC-blocking high-pass filter (`35 Hz`).
    dc_block: BiquadDcBlock,
    /// Smoothed consonant noise envelope gain (~4 ms time constant) to prevent clicks.
    smooth_noise_gain: f32,
}

impl VocalTract {
    /// Creates a new branched waveguide with `tract_len` main segments and `nasal_len` nasal segments.
    #[must_use]
    pub fn new(tract_len: usize, nasal_len: usize) -> Self {
        let tract_len = tract_len.max(8);
        let nasal_len = nasal_len.max(6);
        let velum_index = (tract_len * 45) / 100;

        // Anatomically inspired nasal cavity area profile (cm²).
        let mut nasal_areas = vec![1.6; nasal_len];
        for (i, area) in nasal_areas.iter_mut().enumerate() {
            let x = (i as f32) / ((nasal_len - 1) as f32);
            *area = if x < 0.25 {
                1.2 + x * 3.2
            } else if x < 0.75 {
                2.0
            } else {
                2.0 - (x - 0.75) * 4.4
            }
            .max(0.45);
        }

        Self {
            fwd: vec![0.0; tract_len],
            bwd: vec![0.0; tract_len],
            next_fwd: vec![0.0; tract_len],
            next_bwd: vec![0.0; tract_len],
            areas: vec![2.0; tract_len],
            nasal_fwd: vec![0.0; nasal_len],
            nasal_bwd: vec![0.0; nasal_len],
            next_nasal_fwd: vec![0.0; nasal_len],
            next_nasal_bwd: vec![0.0; nasal_len],
            nasal_areas,
            velum_index,
            prev_rad: 0.0,
            lip_radiator: FlanaganRadiator::new(),
            nostril_radiator: FlanaganRadiator::new(),
            fractional_delay: 0.0,
            lip_fwd_ap: AllpassDispersion::new(),
            lip_bwd_ap: AllpassDispersion::new(),
            noise_filter: BiquadBandpass::new(),
            piriform_notch: PiriformNotch::new(),
            lateral_notch: BiquadPeaking::new(),
            lateral_coupling: 0.0,
            chest_eq: BiquadPeaking::new(),
            tracheal_eq: BiquadPeaking::new(),
            allpass_1: AllpassDispersion::new(),
            allpass_2: AllpassDispersion::new(),
            wall_rad_lpf: OnePoleLowpass::new(),
            throat_dc_block: BiquadDcBlock::new(),
            piriform_length_cm: DEFAULT_PIRIFORM_LENGTH_CM,
            gas_sound_speed_cm_s: SPEED_OF_SOUND_CM_S,
            chest_resonance: DEFAULT_CHEST_RESONANCE,
            room_mix: DEFAULT_ROOM_MIX,
            lip_refl_lpf: 0.0,
            tract_lpf_1: BiquadLowpass::new(),
            tract_lpf_2: BiquadLowpass::new(),
            nasal_lpf: BiquadLowpass::new(),
            out_lpf: BiquadLowpass::new(),
            vocal_booth: VocalBooth::new(),
            dc_block: BiquadDcBlock::new(),
            smooth_noise_gain: 0.0,
        }
    }

    /// Returns the number of main tract segments.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.areas.len()
    }

    /// Returns a mutable slice of the main tract cross-sectional areas (cm²).
    pub fn areas_mut(&mut self) -> &mut [f32] {
        &mut self.areas
    }

    /// Returns the instantaneous backward-traveling supraglottal acoustic pressure wave (`bwd[0]`)
    /// arriving at the glottis, for two-way nonlinear source–tract coupling.
    #[must_use]
    pub fn supraglottal_pressure(&self) -> f32 {
        self.bwd.first().copied().unwrap_or(0.0)
    }

    /// Sets the vocal-tract gas medium speed of sound in cm/s (clamped to `8_000..=150_000`),
    /// scaling the quarter-wave piriform fossa anti-resonance (`c / (4 * L_piriform)`) and lateral
    /// side-branch notch proportionally.
    pub fn set_gas_sound_speed(&mut self, sound_speed_cm_s: f32) {
        self.gas_sound_speed_cm_s = if sound_speed_cm_s.is_finite() {
            sound_speed_cm_s.clamp(MIN_SOUND_SPEED_CM_S, MAX_SOUND_SPEED_CM_S)
        } else {
            SPEED_OF_SOUND_CM_S
        };
        self.piriform_notch
            .set_length_and_speed(self.piriform_length_cm, self.gas_sound_speed_cm_s);
    }

    /// Returns the currently configured gas medium speed of sound in cm/s.
    #[must_use]
    pub const fn gas_sound_speed(&self) -> f32 {
        self.gas_sound_speed_cm_s
    }

    /// Sets the lateral side-branch coupling amount in `0.0..=1.0`, engaging a gentle
    /// anti-resonance notch near `2150 Hz` (`-5 dB` at `1.0`) for unmistakable `/l/` vs. `/w/`
    /// separation.
    pub fn set_lateral_coupling(&mut self, amount: f32) {
        self.lateral_coupling = if amount.is_finite() {
            amount.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Sets the fractional tract-length extension in `[0.0, 1.0]` segments used by
    /// [`Self::step_audio_shaped`] and [`Self::step_audio_coupled`] for smooth continuous formant
    /// tuning between discrete segment counts.
    pub fn set_fractional_delay(&mut self, frac: f32) {
        self.fractional_delay = if frac.is_finite() {
            frac.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Configures the acoustic environment parameters used by [`Self::step_audio_shaped`] and
    /// [`Self::step_audio_coupled`].
    ///
    /// - `piriform_length_cm`: depth of the twin piriform fossae in `1.4..=2.8` cm (default `2.1`),
    ///   tuning the quarter-wave anti-resonance notch to `c / (4 * piriform_length_cm)` Hz.
    /// - `chest_resonance`: subglottal chest and tracheal resonance amount in `0.0..=1.0`
    ///   (default `0.35`).
    /// - `room_mix`: wet blend for the vocal-booth early reflections in `0.0..=0.4`
    ///   (default `0.05`; `0.0` yields pure dry anechoic output).
    pub fn set_acoustic_env(
        &mut self,
        piriform_length_cm: f32,
        chest_resonance: f32,
        room_mix: f32,
    ) {
        self.piriform_length_cm = if piriform_length_cm.is_finite() {
            piriform_length_cm.clamp(MIN_PIRIFORM_LENGTH_CM, MAX_PIRIFORM_LENGTH_CM)
        } else {
            DEFAULT_PIRIFORM_LENGTH_CM
        };
        self.chest_resonance = if chest_resonance.is_finite() {
            chest_resonance.clamp(0.0, 1.0)
        } else {
            DEFAULT_CHEST_RESONANCE
        };
        self.room_mix = if room_mix.is_finite() {
            room_mix.clamp(0.0, MAX_ROOM_MIX)
        } else {
            DEFAULT_ROOM_MIX
        };
        self.piriform_notch
            .set_length_and_speed(self.piriform_length_cm, self.gas_sound_speed_cm_s);
    }

    /// Advances the waveguide by one sample, injecting `glottal_excitation` at the glottis
    /// and returning the radiated acoustic pressure at the lips and nostrils.
    ///
    /// Preserves exact numerical parity with the `glottis-gpu` 1D branched WGSL shader.
    pub fn step(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        rng: &mut Rng,
    ) -> f32 {
        let damp = (1.0 - wall_damping.clamp(0.001, 0.15)).clamp(0.85, 0.999);
        self.step_internal(
            glottal_excitation,
            volume_velocity_cm3_s,
            velum_open,
            damp,
            0.75,
            -0.82,
            None,
            rng,
        )
    }

    /// Core 1D branched Kelly–Lochbaum scattering step with configurable wall damping,
    /// glottal/lip boundary reflection coefficients, and optional internal dipole turbulence
    /// injection `(segment_index, dipole_amplitude)`.
    #[allow(clippy::too_many_arguments)]
    fn step_internal(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        damp: f32,
        glottal_reflection: f32,
        lip_reflection: f32,
        dipole_injection: Option<(usize, f32)>,
        rng: &mut Rng,
    ) -> f32 {
        let tract_len = self.areas.len();
        let nasal_len = self.nasal_areas.len();

        // Glottal boundary reflection (partially reflective impedance).
        self.next_fwd[0] = glottal_excitation + self.bwd[0] * glottal_reflection;

        // 2-port Kelly–Lochbaum scattering along the main vocal tract.
        for seg in 0..(tract_len - 1) {
            if seg == self.velum_index {
                continue; // Handled by 3-port velopharyngeal junction below.
            }
            let area_left = self.areas[seg].max(1e-4);
            let area_right = self.areas[seg + 1].max(1e-4);
            let refl = (area_left - area_right) / (area_left + area_right);

            let fwd_wave = self.fwd[seg];
            let bwd_wave = self.bwd[seg + 1];
            let scatter = refl * (fwd_wave - bwd_wave);

            // Reynolds-number aeroacoustic turbulence at narrow constrictions.
            let min_area = area_left.min(area_right);
            let turb = if min_area < 0.35 && volume_velocity_cm3_s > 15.0 {
                let reynolds =
                    volume_velocity_cm3_s / (NU_AIR * (std::f32::consts::PI * min_area).sqrt());
                if reynolds > RE_CRITICAL {
                    let excess =
                        ((reynolds * reynolds - RE_CRITICAL * RE_CRITICAL) / 2.5e7).clamp(0.0, 0.45);
                    rng.next_bipolar() * excess
                } else {
                    0.0
                }
            } else {
                0.0
            };

            self.next_fwd[seg + 1] = ((fwd_wave + scatter) + turb) * damp;
            self.next_bwd[seg] = ((bwd_wave + scatter) - turb) * damp;
        }

        // 3-port velopharyngeal junction connecting pharynx (velum), oral (velum+1), and nasal (0).
        let velum = self.velum_index;
        let a_pharynx = self.areas[velum].max(1e-4);
        let a_oral = self.areas[velum + 1].max(1e-4);
        let a_nasal_port = (velum_open.clamp(0.0, 1.0) * self.nasal_areas[0]).max(1e-4);
        let a_sum = a_pharynx + a_oral + a_nasal_port;

        let alpha_p = (2.0 * a_pharynx) / a_sum;
        let alpha_o = (2.0 * a_oral) / a_sum;
        let alpha_n = (2.0 * a_nasal_port) / a_sum;

        let fwd_pharynx = self.fwd[velum];
        let bwd_oral = self.bwd[velum + 1];
        let bwd_nasal = self.nasal_bwd[0];
        let junction_p = alpha_p * fwd_pharynx + alpha_o * bwd_oral + alpha_n * bwd_nasal;

        self.next_bwd[velum] = (junction_p - fwd_pharynx) * damp;
        self.next_fwd[velum + 1] = (junction_p - bwd_oral) * damp;
        self.next_nasal_fwd[0] = (junction_p - bwd_nasal) * damp;

        // Optional in-tract aeroacoustic dipole injection at place of articulation.
        // Untouched (None) during `Self::step` for bit-exact CPU/GPU parity.
        if let Some((dip_seg, dipole)) = dipole_injection {
            let idx = dip_seg.min(tract_len - 2);
            self.next_fwd[idx + 1] += dipole;
            self.next_bwd[idx] -= dipole;
        }

        // 2-port scattering along the branching nasal cavity.
        for nasal_seg in 0..(nasal_len - 1) {
            let area_left = self.nasal_areas[nasal_seg].max(1e-4);
            let area_right = self.nasal_areas[nasal_seg + 1].max(1e-4);
            let refl = (area_left - area_right) / (area_left + area_right);
            let fwd_wave = self.nasal_fwd[nasal_seg];
            let bwd_wave = self.nasal_bwd[nasal_seg + 1];
            let scatter = refl * (fwd_wave - bwd_wave);
            self.next_nasal_fwd[nasal_seg + 1] = (fwd_wave + scatter) * damp;
            self.next_nasal_bwd[nasal_seg] = (bwd_wave + scatter) * damp;
        }

        // Lip & nostril open-end reflection (pressure inverts at open air interface).
        let nostril_reflection = -0.85_f32;
        let lip_out = self.fwd[tract_len - 1];
        let nostril_out = self.nasal_fwd[nasal_len - 1];

        self.next_bwd[tract_len - 1] = lip_out * lip_reflection;
        self.next_nasal_bwd[nasal_len - 1] = nostril_out * nostril_reflection;

        // Swap ping-pong buffers.
        std::mem::swap(&mut self.fwd, &mut self.next_fwd);
        std::mem::swap(&mut self.bwd, &mut self.next_bwd);
        std::mem::swap(&mut self.nasal_fwd, &mut self.next_nasal_fwd);
        std::mem::swap(&mut self.nasal_bwd, &mut self.next_nasal_bwd);

        // Simple lip/nostril radiation differentiator (+6 dB/octave acoustic radiation).
        let combined = lip_out * 0.85 + nostril_out * 0.35;
        let radiated = combined - 0.92 * self.prev_rad;
        self.prev_rad = combined;
        radiated
    }

    /// Advances the waveguide by one audio sample using 2× internal oversampling.
    ///
    /// Delegates to [`Self::step_audio_shaped`] with `noise = None` at `44.1 kHz`.
    pub fn step_audio(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        rng: &mut Rng,
    ) -> f32 {
        self.step_audio_shaped(
            glottal_excitation,
            volume_velocity_cm3_s,
            velum_open,
            wall_damping,
            None,
            NOMINAL_SAMPLE_RATE_HZ,
            rng,
        )
    }

    /// Advances the waveguide by one audio sample using 2× internal oversampling, returning
    /// the combined mono radiated sample.
    ///
    /// Delegates to [`Self::step_audio_coupled`] with zero breaking changes for callers using
    /// [`NoiseSpec`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_audio_shaped(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        noise: Option<NoiseSpec>,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> f32 {
        let coupled_noise = noise.map(|spec| TractNoiseInjection {
            center_hz: spec.center_hz,
            q: spec.q,
            gain: spec.gain,
            segment_norm: 0.86,
            in_tract_mix: 0.0,
        });
        self.step_audio_coupled(
            glottal_excitation,
            volume_velocity_cm3_s,
            velum_open,
            wall_damping,
            coupled_noise,
            sample_rate_hz,
            rng,
        )
        .mono
    }

    /// Advances the waveguide by one audio sample using 2× internal oversampling, physically
    /// balanced flanged-piston radiation (`sqrt(A)` scaling + saturating Flanagan radiation
    /// filter), optional in-tract dipole aeroacoustic turbulence, tunable piriform & lateral
    /// anti-resonances, soft-tissue wall losses, and 4-radiator decomposition (`lip`, `nostril`,
    /// `throat`, `chest`) plus supraglottal feedback (`supraglottal_bwd`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_audio_coupled(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        noise: Option<TractNoiseInjection>,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        // Calibrated per-segment soft-tissue wall damping for 44-segment 2× oversampled
        // round-trip propagation (~86 hops/ms), yielding realistic human formant bandwidths
        // (B1 ≈ 75–95 Hz, B2 ≈ 95–125 Hz, B3 ≈ 135–180 Hz) with zero hollow-pipe ringing.
        let hop_loss = (wall_damping.clamp(0.002, 0.08) * 0.115).clamp(0.0003, 0.015);
        let audio_damp = 1.0 - hop_loss;
        let glottal_reflection = 0.87_f32;
        let dc_lip_reflection = -0.95_f32;

        let velum_gain = velum_open.clamp(0.0, 1.0);
        let tract_len = self.areas.len();
        let last = tract_len - 1;
        let nasal_last = self.nasal_areas.len() - 1;
        let lip_area = self.areas[last];
        let nostril_area = self.nasal_areas[nasal_last];
        let frac = self.fractional_delay;
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        let sub_sr = sr * 2.0;

        let _ = volume_velocity_cm3_s; // Shaped consonant turbulence is handled via `noise` below.

        // Smooth consonant noise envelope (~4 ms) to avoid hard clicks on fricative/burst edges.
        let noise_alpha = {
            let dt = 1.0 / sr;
            (dt / (0.004 + dt)).clamp(0.01, 1.0)
        };
        let (target_noise_gain, noise_seg_norm, noise_in_mix) = match noise {
            Some(inj) if inj.gain.is_finite() && inj.gain > 0.0 => {
                self.noise_filter.configure(inj.center_hz, inj.q, sr);
                (
                    inj.gain,
                    if inj.segment_norm.is_finite() {
                        inj.segment_norm.clamp(0.0, 1.0)
                    } else {
                        0.86
                    },
                    if inj.in_tract_mix.is_finite() {
                        inj.in_tract_mix.clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                )
            }
            _ => (0.0, 0.86, 0.0),
        };
        self.smooth_noise_gain += (target_noise_gain - self.smooth_noise_gain) * noise_alpha;

        let (dipole_injection, direct_noise) = if self.smooth_noise_gain > 1e-4 {
            let sr_scale = (sr / NOMINAL_SAMPLE_RATE_HZ).sqrt();
            let shaped = self.noise_filter.process(rng.next_bipolar());
            let direct_mix = 1.0 - noise_in_mix;
            let direct = shaped * self.smooth_noise_gain * sr_scale * direct_mix * DIRECT_NOISE_GAIN;
            let dipole = if noise_in_mix > 1e-4 {
                let seg_idx = ((noise_seg_norm * ((tract_len - 2) as f32)).round() as usize)
                    .min(tract_len - 2);
                let amp =
                    shaped * self.smooth_noise_gain * sr_scale * noise_in_mix * IN_TRACT_DIPOLE_GAIN;
                Some((seg_idx, amp))
            } else {
                None
            };
            (dipole, direct)
        } else {
            self.noise_filter.reset();
            (None, 0.0)
        };

        // Frequency-dependent Flanagan lip reflection scaled with gas sound speed `c`
        // (`ka = ωa/c` shifts radiation impedance upward in light gases like Helium/Trimix).
        let gas_ratio = self.gas_sound_speed_cm_s / SPEED_OF_SOUND_CM_S;
        let gas_freq_scale = gas_ratio.clamp(0.65, 2.6);
        let lip_refl_hz = (LIP_REFL_LPF_HZ * gas_freq_scale).min(sub_sr * 0.42);
        let lip_lpf_alpha = {
            let rc = 1.0 / (TAU * lip_refl_hz);
            let sub_dt = 1.0 / sub_sr;
            (sub_dt / (rc + sub_dt)).clamp(0.05, 1.0)
        };

        // Sample-rate-invariant Flanagan baffled-piston radiation filter:
        // +6 dB/oct lift from ~25 Hz to `~980 Hz * (c/c_air)`, shelving flat as `ka -> 1`.
        let rad_zero = (-TAU * FLANAGAN_ZERO_HZ / sub_sr).exp();
        let rad_pole = (-TAU * (FLANAGAN_POLE_HZ * gas_freq_scale).min(sub_sr * 0.35) / sub_sr).exp();

        // Physically balanced flanged-piston radiation scaling: blends high-frequency power
        // scaling `sqrt(A)` with low-frequency baffled-piston radiation efficiency so open `/a/`
        // and narrow/rounded `/u, o, m, n, l, r/` sit within natural human loudness balance
        // (eliminating 18 dB dropouts while cleanly sealing bilabial closures < 0.08 cm²).
        let lip_scale = if lip_area < 0.08 {
            (lip_area / 0.08).clamp(0.0, 1.0) * 0.08_f32.sqrt() * (0.08_f32 / 2.0).powf(0.25)
        } else {
            lip_area.sqrt() * (lip_area / 2.0).powf(0.25)
        };
        let nostril_scale = nostril_area.max(0.08).sqrt() * velum_gain;

        let mut lip_sub = [0.0_f32; 2];
        let mut nostril_sub = [0.0_f32; 2];
        for k in 0..2 {
            let lip_p = self.fwd[last];
            let nostril_p = self.nasal_fwd[nasal_last];
            let _ = self.step_internal(
                glottal_excitation,
                0.0,
                velum_open,
                audio_damp,
                glottal_reflection,
                dc_lip_reflection,
                dipole_injection,
                rng,
            );

            // Frequency-dependent lip reflection removes harsh metallic pipe ringing above ~4 kHz.
            let raw_bwd = self.bwd[last];
            self.lip_refl_lpf += (raw_bwd - self.lip_refl_lpf) * lip_lpf_alpha;
            self.bwd[last] = self.lip_refl_lpf;

            // 1st-order Thiran allpass fractional delay on forward & reflected lip waves extends
            // tract length continuously by up to 1.0 segment with exact 0 dB gain at all freqs.
            if frac > 0.005 {
                let ap_coeff = ((1.0 - frac) / (1.0 + frac)).clamp(0.0, 0.99);
                self.fwd[last] = self.lip_fwd_ap.process(self.fwd[last], ap_coeff);
                self.bwd[last] = self.lip_bwd_ap.process(self.bwd[last], ap_coeff);
            }

            // Gate closed-velum nasal injection so oral vowels are not colored by the nasal branch.
            self.nasal_fwd[0] *= velum_gain;

            let lip_raw = lip_p * lip_scale * 0.85;
            let nostril_raw = nostril_p * nostril_scale * 0.62;
            lip_sub[k] = self.lip_radiator.process(lip_raw, rad_zero, rad_pole);
            nostril_sub[k] = self
                .nostril_radiator
                .process(nostril_raw, rad_zero, rad_pole);
        }

        let lip_base = f32::midpoint(lip_sub[0], lip_sub[1]);
        let nostril_base = f32::midpoint(nostril_sub[0], nostril_sub[1]);

        // 1. Oral lip path: piriform fossa notch -> optional `/l/` lateral side-branch notch ->
        // 4-pole soft-tissue yielding-wall LPF (4.6 kHz) -> harmonic phase dispersion ->
        // direct lip-edge diffraction noise -> final 6.8 kHz anti-aliasing LPF.
        let piriformed = self.piriform_notch.process(lip_base, sr);
        let lateraled = if self.lateral_coupling > 1e-4 {
            self.lateral_notch.process(
                piriformed,
                LATERAL_NOTCH_HZ * gas_ratio,
                LATERAL_NOTCH_Q,
                self.lateral_coupling * LATERAL_NOTCH_MAX_DB,
                sr,
            )
        } else {
            piriformed
        };
        let tract_lpf_hz = (TRACT_VOICED_LPF_HZ * gas_freq_scale).min(sr * 0.44);
        let out_lpf_hz = (6800.0 * gas_freq_scale).min(sr * 0.45);
        let warm_1 = self.tract_lpf_1.process(lateraled, tract_lpf_hz, sr);
        let warm_2 = self.tract_lpf_2.process(warm_1, tract_lpf_hz, sr);
        let disp_1 = self.allpass_1.process(warm_2, 0.45);
        let lip_voiced = self.allpass_2.process(disp_1, -0.22);
        let lip_signal = self.out_lpf.process(lip_voiced + direct_noise, out_lpf_hz, sr);

        // 2. Nasal nostril path: soft mucosal damping above ~3.6 kHz.
        let nostril_signal = self.nasal_lpf.process(nostril_base, NASAL_LPF_HZ, sr);

        // 3. Omnidirectional external throat & cheek soft-tissue wall radiation (280 Hz LPF on
        // internal pharynx pressure), preserving voiced stop murmur (`/b, d, g/`) and warmth.
        let pharynx_idx = WALL_RAD_TAP_INDEX.min(last);
        let wall_raw = self.wall_rad_lpf.process(
            self.fwd[pharynx_idx] + self.bwd[pharynx_idx],
            WALL_RAD_LPF_HZ,
            sr,
        );
        let throat_signal = self.throat_dc_block.process(wall_raw * WALL_RAD_MIX, sr);

        // 4. Omnidirectional low-frequency subglottal chest & tracheal radiation component
        // extracted as the physical resonant delta above the dry oral+nasal baseline.
        let vocal_body = lip_voiced + nostril_signal;
        let chest_eq_out = self.chest_eq.process(
            vocal_body,
            CHEST_EQ_HZ,
            CHEST_EQ_Q,
            self.chest_resonance * CHEST_EQ_MAX_DB,
            sr,
        );
        let tracheal_out = self.tracheal_eq.process(
            chest_eq_out,
            TRACHEAL_EQ_HZ,
            TRACHEAL_EQ_Q,
            self.chest_resonance * TRACHEAL_EQ_MAX_DB,
            sr,
        );
        let chest_signal = tracheal_out - vocal_body;

        let combined_mono = lip_signal + nostril_signal + throat_signal + chest_signal;

        // Blend subtle vocal-booth early reflections & warm damped comb tail.
        let room_out = if self.room_mix > 0.0 {
            let booth_wet = self.vocal_booth.process(combined_mono, sr);
            combined_mono * (1.0 - self.room_mix) + booth_wet * self.room_mix
        } else {
            combined_mono
        };

        // Remove any residual DC drift.
        let mono = self.dc_block.process(room_out, sr);

        TractRadiation {
            mono,
            lip: lip_signal,
            nostril: nostril_signal,
            throat: throat_signal,
            chest: chest_signal,
            supraglottal_bwd: self.supraglottal_pressure(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveguide_stays_stable_for_impulse_and_turbulence() {
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        let mut rng = Rng::new(99);
        // Simulate a narrow fricative constriction near the alveolar ridge.
        tract.areas_mut()[36] = 0.08;

        let mut energy = 0.0_f32;
        for i in 0..4096 {
            let exc = if i == 0 { 1.0 } else { 0.0 };
            let out = tract.step(exc, 250.0, 0.2, 0.015, &mut rng);
            assert!(out.is_finite());
            assert!(out.abs() < 20.0, "waveguide blew up: {out}");
            energy += out * out;
        }
        assert!(energy > 1e-4, "expected non-trivial acoustic output");
    }

    #[test]
    fn bandpass_and_piriform_notch_have_expected_responses() {
        let sr = 44_100.0_f32;
        let mut bp = BiquadBandpass::new();
        bp.configure(5000.0, 4.0, sr);

        let measure_bp = |freq: f32| -> f32 {
            let mut f = BiquadBandpass::new();
            f.configure(5000.0, 4.0, sr);
            let mut rms = 0.0_f32;
            for n in 0..2048 {
                let x = (TAU * freq * (n as f32) / sr).sin();
                let y = f.process(x);
                if n >= 512 {
                    rms += y * y;
                }
            }
            (rms / 1536.0).sqrt()
        };
        let pass = measure_bp(5000.0);
        let stop = measure_bp(800.0);
        assert!(pass > stop * 5.0, "bandpass pass={pass} stop={stop}");

        let measure_notch = |freq: f32| -> f32 {
            let mut f = PiriformNotch::new();
            let mut rms = 0.0_f32;
            for n in 0..2048 {
                let x = (TAU * freq * (n as f32) / sr).sin();
                let y = f.process(x, sr);
                if n >= 512 {
                    rms += y * y;
                }
            }
            (rms / 1536.0).sqrt()
        };
        let at_1k = measure_notch(1000.0);
        let default_fc = SPEED_OF_SOUND_CM_S / (4.0 * DEFAULT_PIRIFORM_LENGTH_CM);
        let at_notch = measure_notch(default_fc);
        let ratio_db = 20.0 * (at_notch / at_1k).log10();
        assert!(
            (-7.3..-5.7).contains(&ratio_db),
            "expected ~-6.5 dB piriform notch at {default_fc:.1} Hz, got {ratio_db:.2} dB"
        );
    }

    #[test]
    fn set_acoustic_env_tunes_piriform_notch_inversely_with_length() {
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        let f_default = tract.piriform_notch.center_hz();
        let expected_default = SPEED_OF_SOUND_CM_S / (4.0 * DEFAULT_PIRIFORM_LENGTH_CM);
        assert!((f_default - expected_default).abs() < 1e-2);

        tract.set_acoustic_env(2.35, 0.5, 0.1);
        let f_long = tract.piriform_notch.center_hz();
        tract.set_acoustic_env(1.7, 0.5, 0.1);
        let f_short = tract.piriform_notch.center_hz();

        assert!(
            f_short > f_default && f_default > f_long,
            "expected shorter fossa to give higher notch: short={f_short} default={f_default} long={f_long}"
        );
        let ratio = f_short / f_long;
        let expected_ratio = 2.35 / 1.7;
        assert!(
            (ratio - expected_ratio).abs() < 1e-4,
            "expected 1/L ratio {expected_ratio}, got {ratio}"
        );
    }

    #[test]
    fn gas_sound_speed_scales_piriform_notch_proportionally() {
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        let f_air = tract.piriform_notch.center_hz();
        tract.set_gas_sound_speed(97_000.0); // Helium
        let f_helium = tract.piriform_notch.center_hz();
        tract.set_gas_sound_speed(13_400.0); // SF6
        let f_sf6 = tract.piriform_notch.center_hz();

        assert!((f_helium / f_air - 97_000.0 / 35_000.0).abs() < 1e-3);
        assert!((f_sf6 / f_air - 13_400.0 / 35_000.0).abs() < 1e-3);
        assert!((tract.gas_sound_speed() - 13_400.0).abs() < 1e-2);
    }

    #[test]
    fn vocal_booth_room_mix_produces_decaying_stable_tail() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut booth = VocalBooth::new();
        let mut energies = [0.0_f32; 4];
        for n in 0..8192 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let y = booth.process(x, sr);
            assert!(y.is_finite(), "booth produced non-finite sample at {n}");
            assert!(y.abs() < 2.0, "booth blew up at {n}: {y}");
            energies[n / 2048] += y * y;
        }
        assert!(energies[0] > 0.1, "expected early reflections, got {}", energies[0]);
        assert!(energies[1] > 1e-4, "expected comb tail, got {}", energies[1]);
        assert!(
            energies[0] > energies[1] && energies[1] > energies[2] && energies[2] > energies[3],
            "expected monotonically decaying tail: {energies:?}"
        );

        let mut dry_tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        let mut wet_tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        dry_tract.set_acoustic_env(2.1, 0.35, 0.0);
        wet_tract.set_acoustic_env(2.1, 0.35, 0.3);
        let mut rng_dry = Rng::new(42);
        let mut rng_wet = Rng::new(42);

        let mut tail_diff = 0.0_f32;
        for n in 0..4096 {
            let exc = if n == 0 { 1.0 } else { 0.0 };
            let d = dry_tract.step_audio_shaped(exc, 0.0, 0.0, 0.02, None, sr, &mut rng_dry);
            let w = wet_tract.step_audio_shaped(exc, 0.0, 0.0, 0.02, None, sr, &mut rng_wet);
            assert!(d.is_finite() && w.is_finite());
            if n >= 1024 {
                tail_diff += (w - d) * (w - d);
            }
        }
        assert!(
            tail_diff > 1e-6,
            "expected room_mix > 0 to alter/extend impulse tail, diff={tail_diff}"
        );
    }

    #[test]
    fn step_audio_shaped_handles_fractional_delay_and_noise() {
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        tract.set_fractional_delay(0.5);
        let mut rng = Rng::new(7);
        let spec = NoiseSpec {
            center_hz: 6200.0,
            q: 3.5,
            gain: 0.25,
        };
        let mut energy = 0.0_f32;
        for _ in 0..1024 {
            let out = tract.step_audio_shaped(0.0, 0.0, 0.0, 0.015, Some(spec), 48_000.0, &mut rng);
            assert!(out.is_finite());
            energy += out * out;
        }
        assert!(energy > 1e-4, "expected audible shaped noise energy, got {energy}");
    }

    #[test]
    fn step_audio_coupled_produces_four_radiators_dipole_turbulence_and_feedback() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        tract.set_acoustic_env(2.1, 0.55, 0.0);
        let mut rng = Rng::new(101);

        let mut lip_e = 0.0_f32;
        let mut nostril_e = 0.0_f32;
        let mut throat_e = 0.0_f32;
        let mut chest_e = 0.0_f32;
        let mut max_supra = 0.0_f32;

        // Drive with a low-frequency periodic pulse and open velum so all 4 radiators activate.
        for n in 0..2048 {
            let exc = if n % 360 < 20 { 0.8 } else { 0.0 };
            let rad = tract.step_audio_coupled(exc, 150.0, 0.55, 0.015, None, sr, &mut rng);
            assert!(
                rad.mono.is_finite()
                    && rad.lip.is_finite()
                    && rad.nostril.is_finite()
                    && rad.throat.is_finite()
                    && rad.chest.is_finite()
                    && rad.supraglottal_bwd.is_finite()
            );
            lip_e += rad.lip * rad.lip;
            nostril_e += rad.nostril * rad.nostril;
            throat_e += rad.throat * rad.throat;
            chest_e += rad.chest * rad.chest;
            max_supra = max_supra.max(rad.supraglottal_bwd.abs());
        }

        assert!(lip_e > 1e-4, "expected lip energy, got {lip_e}");
        assert!(nostril_e > 1e-5, "expected nostril energy, got {nostril_e}");
        assert!(throat_e > 1e-7, "expected throat wall energy, got {throat_e}");
        assert!(chest_e > 1e-6, "expected chest resonance energy, got {chest_e}");
        assert!(max_supra > 1e-3, "expected supraglottal reflection feedback, got {max_supra}");

        // Verify in-tract dipole turbulence excites the front cavity and radiates cleanly.
        let mut dipole_tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        dipole_tract.set_acoustic_env(2.1, 0.0, 0.0);
        let inj = TractNoiseInjection {
            center_hz: 2800.0,
            q: 2.2,
            gain: 0.45,
            segment_norm: 0.78,
            in_tract_mix: 0.65,
        };
        let mut dip_e = 0.0_f32;
        for _ in 0..1024 {
            let rad = dipole_tract.step_audio_coupled(0.0, 0.0, 0.0, 0.015, Some(inj), sr, &mut rng);
            assert!(rad.mono.is_finite());
            dip_e += rad.lip * rad.lip;
        }
        assert!(dip_e > 1e-4, "expected audible in-tract dipole noise, got {dip_e}");
    }

    #[test]
    fn lateral_coupling_creates_anti_resonance_notch_around_2150_hz() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_2150_ratio = |coupling: f32| -> f32 {
            let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
            tract.set_acoustic_env(2.1, 0.0, 0.0);
            tract.set_lateral_coupling(coupling);
            let mut rng = Rng::new(77);
            let n = 2048usize;
            let mut ir = vec![0.0_f32; n];
            for (i, slot) in ir.iter_mut().enumerate() {
                let exc = if i == 0 { 1.0 } else { 0.0 };
                *slot = tract.step_audio_shaped(exc, 0.0, 0.0, 0.013, None, sr, &mut rng);
            }
            let mag = |freq: f32| -> f32 {
                let omega = TAU * freq / sr;
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for (k, &x) in ir.iter().enumerate() {
                    let ang = f64::from(omega) * (k as f64);
                    re += f64::from(x) * ang.cos();
                    im -= f64::from(x) * ang.sin();
                }
                re.hypot(im) as f32
            };
            mag(2150.0) / mag(1000.0).max(1e-9)
        };

        let off = measure_2150_ratio(0.0);
        let on = measure_2150_ratio(1.0);
        let diff_db = 20.0 * (on / off.max(1e-9)).log10();
        assert!(
            (-6.5..-3.5).contains(&diff_db),
            "expected ~-5 dB lateral notch at 2150 Hz, got {diff_db:.2} dB"
        );
    }

    #[test]
    fn calibrated_waveguide_produces_realistic_human_formant_bandwidths() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        tract.set_acoustic_env(2.1, 0.0, 0.0);
        let mut rng = Rng::new(7);

        // Impulse response of uniform 17.5 cm neutral tube (resonances near 500, 1500, 2500 Hz).
        let n = 4096usize;
        let mut ir = vec![0.0_f32; n];
        for (i, slot) in ir.iter_mut().enumerate() {
            let exc = if i == 0 { 1.0 } else { 0.0 };
            *slot = tract.step_audio_shaped(exc, 0.0, 0.0, 0.013, None, sr, &mut rng);
        }

        let mag_at = |freq_hz: f32| -> f32 {
            let omega = TAU * freq_hz / sr;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (k, &x) in ir.iter().enumerate() {
                let ang = f64::from(omega) * (k as f64);
                re += f64::from(x) * ang.cos();
                im -= f64::from(x) * ang.sin();
            }
            re.hypot(im) as f32
        };

        // Locate F1 peak in 350..650 Hz and measure its -3 dB bandwidth.
        let mut peak_freq_hz = 500.0_f32;
        let mut peak_mag = 0.0_f32;
        for f in (350..=650).step_by(5) {
            let m = mag_at(f as f32);
            if m > peak_mag {
                peak_mag = m;
                peak_freq_hz = f as f32;
            }
        }
        let half_power = peak_mag * std::f32::consts::FRAC_1_SQRT_2;
        let mut lo = peak_freq_hz;
        while lo > 200.0 && mag_at(lo) >= half_power {
            lo -= 5.0;
        }
        let mut hi = peak_freq_hz;
        while hi < 900.0 && mag_at(hi) >= half_power {
            hi += 5.0;
        }
        let bw1 = hi - lo;
        assert!(
            (30.0..=145.0).contains(&bw1),
            "expected realistic human F1 bandwidth (30..=145 Hz) around {peak_freq_hz} Hz, got {bw1:.1} Hz"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn phoneme_loudness_balance_spectral_tilt_and_epilarynx_twang_work() {
        use crate::area_tables::{
            MRI_SEGMENTS, NOMINAL_PHARYNX_RATIO, resample_mri_area,
            resample_mri_area_with_anatomy,
        };
        use crate::glottis::GlottalControl;
        use crate::lf_glottis::LfGlottis;
        use crate::profile::SpeakerProfile;
        use crate::prosody::Phoneme;

        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let dt = 1.0 / sr;
        let profile = SpeakerProfile::neutral_male();

        // 1. Phoneme-by-phoneme RMS loudness balance: /i, u, o, m, n, l, r/ must stay within
        // natural human loudness balance relative to /a/ (eliminating 18+ dB dropouts).
        let measure_phoneme_rms = |ph: Phoneme| -> f32 {
            let mut tract = VocalTract::new(MRI_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
            tract.set_acoustic_env(2.1, profile.anatomy.chest_resonance, 0.0);
            resample_mri_area(ph, NOMINAL_PHARYNX_RATIO, tract.areas_mut());
            let mut glottis = LfGlottis::new();
            let mut rng = Rng::new(777);
            let velum = ph.target().velum_open;
            let mut sq = 0.0_f64;
            let mut count = 0usize;
            for n in 0..4410 {
                let g = glottis.step(
                    GlottalControl {
                        target_f0_hz: 118.0,
                        lung_pressure_pa: 820.0,
                        voicing: 1.0,
                        phrase_end_factor: 0.0,
                        supraglottal_pressure_pa: 0.0,
                    },
                    &profile.anatomy,
                    &profile.habits,
                    &mut rng,
                    dt,
                );
                let y = tract.step_audio_shaped(
                    g.excitation,
                    g.volume_velocity_cm3_s,
                    velum,
                    profile.anatomy.wall_damping,
                    None,
                    sr,
                    &mut rng,
                );
                if n >= 1100 {
                    sq += f64::from(y) * f64::from(y);
                    count += 1;
                }
            }
            (sq / (count as f64)).sqrt() as f32
        };

        let rms_a = measure_phoneme_rms(Phoneme::Ah);
        for ph in [
            Phoneme::Ee,
            Phoneme::Oo,
            Phoneme::Oh,
            Phoneme::M,
            Phoneme::N,
            Phoneme::L,
            Phoneme::R,
        ] {
            let r = measure_phoneme_rms(ph);
            let rel_db = 20.0 * (r / rms_a.max(1e-9)).log10();
            assert!(
                (-8.0..=8.5).contains(&rel_db),
                "phoneme {ph:?} loudness out of balance vs /a/: {rel_db:+.1} dB"
            );
        }

        // 2. Conversational voiced vowel has warm F1 stronger than F3/Hi (no 30 dB spectral
        // inversion), and increasing `epilarynx_twang` to 1.0 physically boosts 2.5-3.2 kHz.
        let measure_bands = |twang: f32| -> (f32, f32, f32) {
            let mut anat = profile.anatomy;
            anat.epilarynx_twang = twang;
            let mut tract = VocalTract::new(MRI_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
            tract.set_acoustic_env(2.1, anat.chest_resonance, 0.0);
            resample_mri_area_with_anatomy(Phoneme::Schwa, &anat, false, tract.areas_mut());
            let mut glottis = LfGlottis::new();
            let mut rng = Rng::new(42);
            let mut buf = Vec::with_capacity(2048);
            for n in 0..4096 {
                let g = glottis.step(
                    GlottalControl {
                        target_f0_hz: 118.0,
                        lung_pressure_pa: 820.0,
                        voicing: 1.0,
                        phrase_end_factor: 0.0,
                        supraglottal_pressure_pa: 0.0,
                    },
                    &anat,
                    &profile.habits,
                    &mut rng,
                    dt,
                );
                let y = tract.step_audio_shaped(
                    g.excitation,
                    g.volume_velocity_cm3_s,
                    0.0,
                    anat.wall_damping,
                    None,
                    sr,
                    &mut rng,
                );
                if n >= 2048 {
                    buf.push(y);
                }
            }
            let band_energy = |freqs: &[f32]| -> f32 {
                let mut sum = 0.0_f64;
                for &fc in freqs {
                    let omega = f64::from(TAU * fc / sr);
                    let coeff = 2.0 * omega.cos();
                    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
                    for (idx, &x) in buf.iter().enumerate() {
                        let w = 0.5 - 0.5 * (TAU * (idx as f32) / ((buf.len() - 1) as f32)).cos();
                        let s0 = f64::from(x * w) + coeff * s1 - s2;
                        s2 = s1;
                        s1 = s0;
                    }
                    sum += (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
                }
                (sum / (freqs.len() as f64)).sqrt() as f32
            };
            let f1 = band_energy(&[472.0, 590.0]);
            let f3 = band_energy(&[2478.0, 2714.0, 2950.0, 3186.0]);
            let hi = band_energy(&[5074.0, 5664.0, 6254.0]);
            (f1, f3, hi)
        };

        let (conv_f1, conv_f3, conv_hi) = measure_bands(0.18);
        let (twang_f1, twang_f3, _) = measure_bands(1.0);
        let f3_vs_f1_db = 20.0 * (conv_f3 / conv_f1.max(1e-9)).log10();
        let hi_vs_f1_db = 20.0 * (conv_hi / conv_f1.max(1e-9)).log10();
        assert!(
            f3_vs_f1_db < -8.0,
            "conversational F3 too bright vs F1: {f3_vs_f1_db:+.1} dB"
        );
        assert!(
            hi_vs_f1_db < -20.0,
            "conversational Hi too bright vs F1: {hi_vs_f1_db:+.1} dB"
        );
        let twang_boost_db =
            20.0 * ((twang_f3 / twang_f1.max(1e-9)) / (conv_f3 / conv_f1.max(1e-9))).log10();
        assert!(
            twang_boost_db > 4.0,
            "expected epilarynx_twang=1.0 to create a physical 2.5-3.2 kHz singer's formant boost (>4 dB), got {twang_boost_db:+.1} dB"
        );
    }
}
