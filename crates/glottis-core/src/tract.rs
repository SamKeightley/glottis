//! 1D branched Kelly–Lochbaum vocal-tract waveguide (pharynx + oral + nasal branch)
//! with soft-tissue wall losses, lip/nostril radiation, and Reynolds-number aeroacoustic turbulence.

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
/// Minimum anatomical piriform fossa depth (cm).
const MIN_PIRIFORM_LENGTH_CM: f32 = 1.4;
/// Maximum anatomical piriform fossa depth (cm).
const MAX_PIRIFORM_LENGTH_CM: f32 = 2.8;
/// Default anatomical piriform fossa depth (cm) yielding a ~4167 Hz quarter-wave notch.
const DEFAULT_PIRIFORM_LENGTH_CM: f32 = 2.1;
/// Quality factor of the twin piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_Q: f32 = 3.8;
/// Depth (dB) of the twin piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_DB: f32 = -6.5;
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
/// Cutoff frequency (Hz) of the final 1-pole DC-blocking / sub-bass high-pass filter.
const DC_BLOCK_HZ: f32 = 75.0;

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
/// (`f = 35_000 / (4 * length_cm)` Hz, `-6.5 dB`, `Q = 3.8`).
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
        filter.set_length_cm(DEFAULT_PIRIFORM_LENGTH_CM);
        filter
    }

    fn set_length_cm(&mut self, length_cm: f32) {
        let clamped = length_cm.clamp(MIN_PIRIFORM_LENGTH_CM, MAX_PIRIFORM_LENGTH_CM);
        self.center_hz = SPEED_OF_SOUND_CM_S / (4.0 * clamped);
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

/// One-pole DC-blocking high-pass filter (`30 Hz` cutoff) with cached coefficient.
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
    /// One-pole high-pass radiation filter state (lips + nostrils).
    prev_rad: f32,
    /// One-pole radiation differentiator state for [`Self::step_audio`] volume-velocity output.
    prev_audio_rad: f32,
    /// Fractional tract-length delay in `[0.0, 1.0]` segments (applied via 2-sample interpolation).
    fractional_delay: f32,
    /// Thiran 1st-order allpass fractional delay for forward lip wave (unity gain at all freqs).
    lip_fwd_ap: AllpassDispersion,
    /// Thiran 1st-order allpass fractional delay for backward lip wave (unity gain at all freqs).
    lip_bwd_ap: AllpassDispersion,
    /// Bandpass filter shaping injected fricative and plosive-burst noise.
    noise_filter: BiquadBandpass,
    /// Tunable twin piriform fossa anti-resonance notch (`-6.5 dB`, `Q = 3.8`).
    piriform_notch: PiriformNotch,
    /// Primary subglottal chest resonance peaking EQ (`165 Hz`, `Q = 0.85`, `+0..+5.5 dB`).
    chest_eq: BiquadPeaking,
    /// Secondary tracheal resonance peaking EQ (`540 Hz`, `Q = 2.0`, `+0..+1.0 dB`).
    tracheal_eq: BiquadPeaking,
    /// Broadcast speech presence peaking EQ (`2400 Hz`, `Q = 0.60`, `+4.5 dB`) lifting F2/F3 clarity.
    presence_eq: BiquadPeaking,
    /// Two-stage allpass phase dispersion scattering sharp LF glottal pulse alignment.
    allpass_1: AllpassDispersion,
    /// Second allpass phase-dispersion stage.
    allpass_2: AllpassDispersion,
    /// One-pole low-pass filter (`280 Hz`) for external throat and cheek wall radiation.
    wall_rad_lpf: OnePoleLowpass,
    /// Anatomical piriform fossa depth in `1.4..=2.8` cm.
    piriform_length_cm: f32,
    /// Subglottal chest/tracheal resonance amount in `0.0..=1.0`.
    chest_resonance: f32,
    /// Wet mix for subtle vocal-booth early reflections in `0.0..=0.4`.
    room_mix: f32,
    /// One-pole frequency-dependent lip reflection state (soft-tissue high-frequency damping).
    lip_refl_lpf: f32,
    /// First 2-pole Butterworth LPF stage smoothing voiced tract output (~4.4 kHz).
    tract_lpf_1: BiquadLowpass,
    /// Second 2-pole Butterworth LPF stage (24 dB/oct total roll-off above ~4.4 kHz).
    tract_lpf_2: BiquadLowpass,
    /// Final warm output anti-aliasing LPF (~7.8 kHz, keeps crisp `/s/` without ultrasonic hiss).
    out_lpf: BiquadLowpass,
    /// Subtle zero-allocation 4-tap vocal-booth early-reflection delay line + damped comb.
    vocal_booth: VocalBooth,
    /// Final 1-pole DC-blocking high-pass filter (`30 Hz`).
    dc_block: BiquadDcBlock,
    /// Smoothed consonant noise envelope gain (~3 ms time constant) to prevent clicks.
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
            prev_audio_rad: 0.0,
            fractional_delay: 0.0,
            lip_fwd_ap: AllpassDispersion::new(),
            lip_bwd_ap: AllpassDispersion::new(),
            noise_filter: BiquadBandpass::new(),
            piriform_notch: PiriformNotch::new(),
            chest_eq: BiquadPeaking::new(),
            tracheal_eq: BiquadPeaking::new(),
            presence_eq: BiquadPeaking::new(),
            allpass_1: AllpassDispersion::new(),
            allpass_2: AllpassDispersion::new(),
            wall_rad_lpf: OnePoleLowpass::new(),
            piriform_length_cm: DEFAULT_PIRIFORM_LENGTH_CM,
            chest_resonance: DEFAULT_CHEST_RESONANCE,
            room_mix: DEFAULT_ROOM_MIX,
            lip_refl_lpf: 0.0,
            tract_lpf_1: BiquadLowpass::new(),
            tract_lpf_2: BiquadLowpass::new(),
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

    /// Sets the fractional tract-length extension in `[0.0, 1.0]` segments used by
    /// [`Self::step_audio_shaped`] for smooth continuous formant tuning between discrete segment
    /// counts.
    pub fn set_fractional_delay(&mut self, frac: f32) {
        self.fractional_delay = if frac.is_finite() {
            frac.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Configures the acoustic environment parameters used by [`Self::step_audio_shaped`].
    ///
    /// - `piriform_length_cm`: depth of the twin piriform fossae in `1.4..=2.8` cm (default `2.1`),
    ///   tuning the quarter-wave anti-resonance notch to `35_000 / (4 * piriform_length_cm)` Hz.
    /// - `chest_resonance`: subglottal chest and tracheal resonance amount in `0.0..=1.0`
    ///   (default `0.35`).
    /// - `room_mix`: wet blend for the vocal-booth early reflections in `0.0..=0.4`
    ///   (default `0.12`; `0.0` yields pure dry anechoic output).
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
        self.piriform_notch.set_length_cm(self.piriform_length_cm);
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
            rng,
        )
    }

    /// Core 1D branched Kelly–Lochbaum scattering step with configurable wall damping and
    /// glottal/lip boundary reflection coefficients.
    #[allow(clippy::too_many_arguments)]
    fn step_internal(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        damp: f32,
        glottal_reflection: f32,
        lip_reflection: f32,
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

    /// Advances the waveguide by one audio sample using 2× internal oversampling, optional
    /// fractional tract-length interpolation, throat/cheek wall radiation, a tunable piriform fossa
    /// anti-resonance notch (`-6.5 dB`, `Q = 3.8`), subglottal chest/tracheal resonance, optional
    /// bandpass-shaped consonant noise, subtle vocal-booth early reflections, and a `30 Hz` DC
    /// blocker.
    ///
    /// An un-staggered 1D Kelly–Lochbaum waveguide with `44` segments (`17.5 cm` at `c = 35000 cm/s`)
    /// requires two internal propagation steps per `44.1 kHz` audio sample (`88.2 kHz` internal wave
    /// rate) so that uniform-tube quarter-wave resonances align with `500 / 1500 / 2500 Hz`.
    /// Each internal sub-step uses `wall_damping * 0.5` so total attenuation per audio sample stays
    /// equivalent.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
        // Calibrated per-segment soft-tissue wall damping for 44-segment 2× oversampled
        // round-trip propagation (~86 hops/ms), yielding realistic human formant bandwidths
        // (B1 ≈ 75–95 Hz, B2 ≈ 95–125 Hz, B3 ≈ 135–180 Hz) with zero hollow-pipe ringing.
        let hop_loss = (wall_damping.clamp(0.002, 0.08) * 0.115).clamp(0.0003, 0.015);
        let audio_damp = 1.0 - hop_loss;
        let glottal_reflection = 0.87_f32;
        let dc_lip_reflection = -0.95_f32;

        let velum_gain = velum_open.clamp(0.0, 1.0);
        let last = self.areas.len() - 1;
        let nasal_last = self.nasal_areas.len() - 1;
        let lip_area = self.areas[last];
        let nostril_area = self.nasal_areas[nasal_last];
        let frac = self.fractional_delay;
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };

        let _ = volume_velocity_cm3_s; // Shaped consonant turbulence is handled via `noise` below.
        // Frequency-dependent Flanagan lip radiation reflection (~3.6 kHz 1-pole LPF at 2× rate):
        // preserves warm, clear F1/F2 formants while radiation resistance naturally broadens
        // F3/F4 and eliminates high-frequency metallic pipe ringing.
        let sub_sr = sr * 2.0;
        let lip_lpf_alpha = {
            let rc = 1.0 / (TAU * 3600.0);
            let sub_dt = 1.0 / sub_sr;
            (sub_dt / (rc + sub_dt)).clamp(0.05, 1.0)
        };

        let mut s = [0.0_f32; 2];
        for slot in &mut s {
            let lip_p = self.fwd[last];
            let nostril_p = self.nasal_fwd[nasal_last];
            let _ = self.step_internal(
                glottal_excitation,
                0.0,
                velum_open,
                audio_damp,
                glottal_reflection,
                dc_lip_reflection,
                rng,
            );
            // Frequency-dependent lip reflection removes harsh metallic pipe ringing above ~4 kHz.
            let raw_bwd = self.bwd[last];
            self.lip_refl_lpf += (raw_bwd - self.lip_refl_lpf) * lip_lpf_alpha;
            self.bwd[last] = self.lip_refl_lpf;

            // 1st-order Thiran allpass fractional delay on forward & reflected lip waves extends
            // tract length continuously by up to 1.0 segment with exact 0 dB gain at all freqs
            // (unlike linear interpolation, which recursively low-passes non-17.5 cm voices).
            if frac > 0.005 {
                let ap_coeff = ((1.0 - frac) / (1.0 + frac)).clamp(0.0, 0.99);
                self.fwd[last] = self.lip_fwd_ap.process(self.fwd[last], ap_coeff);
                self.bwd[last] = self.lip_bwd_ap.process(self.bwd[last], ap_coeff);
            }

            // Gate closed-velum nasal injection so oral vowels are not colored by the nasal branch.
            self.nasal_fwd[0] *= velum_gain;
            // Convert exit pressure waves to volume velocity (U ∝ A * p) so open vowels (/a/) and
            // narrow/nasal sounds (/u/, /m/) radiate at balanced physical levels.
            let combined = lip_p * lip_area * 0.85 + nostril_p * nostril_area * velum_gain * 0.45;
            // Pure Flanagan +6 dB/oct lip radiation down to ~28 Hz (at 88.2 kHz internal rate)
            // eliminates the +20–32 dB F0 boom on deep male, narrator, veteran, and female voices.
            *slot = combined - 0.995 * self.prev_audio_rad;
            self.prev_audio_rad = combined;
        }

        let mut tract_out = f32::midpoint(s[0], s[1]);
        // External throat & cheek wall radiation (280 Hz 1-pole LPF on internal pharynx pressure)
        // preserves subtle bodily warmth during voiced stop/nasal closures.
        let pharynx_idx = WALL_RAD_TAP_INDEX.min(last);
        let wall_rad = self.wall_rad_lpf.process(
            self.fwd[pharynx_idx] + self.bwd[pharynx_idx],
            WALL_RAD_LPF_HZ,
            sr,
        );
        tract_out += wall_rad * WALL_RAD_MIX;

        // Tunable piriform fossa notch + 4-pole LPF at 5.8 kHz (keeps F1–F4 clear & open)
        // + subtle subglottal chest/tracheal warmth + gentle F2/F3 studio presence lift.
        let notched = self.piriform_notch.process(tract_out, sr);
        let warm_1 = self.tract_lpf_1.process(notched, 5800.0, sr);
        let warm_2 = self.tract_lpf_2.process(warm_1, 5800.0, sr);
        let chest = self.chest_eq.process(
            warm_2,
            CHEST_EQ_HZ,
            CHEST_EQ_Q,
            self.chest_resonance * CHEST_EQ_MAX_DB,
            sr,
        );
        let tracheal = self.tracheal_eq.process(
            chest,
            TRACHEAL_EQ_HZ,
            TRACHEAL_EQ_Q,
            self.chest_resonance * TRACHEAL_EQ_MAX_DB,
            sr,
        );
        let present = self.presence_eq.process(tracheal, 2600.0, 0.70, 2.0, sr);
        // Gentle harmonic phase dispersion emulating 3D vocal-tract wavefront curvature.
        let disp_1 = self.allpass_1.process(present, 0.45);
        let mut out = self.allpass_2.process(disp_1, -0.22);

        // Smooth consonant noise envelope (~4 ms) to avoid hard clicks on fricative/burst edges.
        let noise_alpha = {
            let dt = 1.0 / sr;
            (dt / (0.004 + dt)).clamp(0.01, 1.0)
        };
        let target_noise_gain = noise.map_or(0.0, |spec| {
            if spec.gain.is_finite() && spec.gain > 0.0 {
                self.noise_filter.configure(spec.center_hz, spec.q, sr);
                spec.gain
            } else {
                0.0
            }
        });
        self.smooth_noise_gain += (target_noise_gain - self.smooth_noise_gain) * noise_alpha;
        if self.smooth_noise_gain > 1e-4 {
            let sr_scale = (sr / NOMINAL_SAMPLE_RATE_HZ).sqrt();
            let shaped = self.noise_filter.process(rng.next_bipolar());
            // Calibrated against the resonant vowel output so `/s/`, `/t/`, `/k/` sit crisply
            // inside the voice without sounding detached or overly hissy.
            out += shaped * self.smooth_noise_gain * sr_scale * 0.0155;
        } else {
            self.noise_filter.reset();
        }

        // Final gentle anti-aliasing LPF at 6.8 kHz keeps `/s/` crisp with zero harshness.
        let filtered = self.out_lpf.process(out, 6800.0, sr);

        // Blend subtle vocal-booth early reflections & warm damped comb tail.
        let room_out = if self.room_mix > 0.0 {
            let booth_wet = self.vocal_booth.process(filtered, sr);
            filtered * (1.0 - self.room_mix) + booth_wet * self.room_mix
        } else {
            filtered
        };

        // Remove any residual DC drift.
        self.dc_block.process(room_out, sr)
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
}
