//! 4-radiator physical spatial acoustics (head-angle directional beaming, cardioid near-field
//! proximity effect, Lombard vocal-projection offsets), cranial bone-conduction "self-voice"
//! filtering, full 3D binaural stereo spatialization (Woodworth spherical-head ITD, near-field
//! head-shadow ILD, pinna elevation cues), tactile close-mic oral micro-acoustics
//! (bilabial lip-parting clicks, alveolar moisture ticks, and warm nostril pause airflow), and
//! studio microphone capsule voicing ([`MicProfileFilter`]).

use std::f32::consts::{FRAC_PI_2, PI, SQRT_2, TAU};

use crate::profile::MicProfile;
use crate::rng::Rng;
use crate::tract::TractRadiation;

/// Reference sample rate for initializing spatial filters.
const NOMINAL_SAMPLE_RATE_HZ: f32 = 44_100.0;
/// Reference distance (meters) below which cardioid near-field proximity warmth engages.
const PROXIMITY_REF_DISTANCE_M: f32 = 0.30;
/// Center frequency (Hz) of the cardioid near-field proximity low-shelf filter.
const PROXIMITY_SHELF_HZ: f32 = 140.0;
/// Distance threshold (meters) above which Lombard vocal-projection effort offsets begin.
const LOMBARD_START_DISTANCE_M: f32 = 1.5;
/// Distance threshold (meters) below which close-mic warm nostril pause airflow is audible.
const PAUSE_AIRFLOW_MAX_DISTANCE_M: f32 = 0.35;
/// Duration (seconds) of the damped wet bilabial lip-parting micro-click.
const LIP_PART_DURATION_S: f32 = 0.006;
/// Duration (seconds) of the damped alveolar tongue-release moisture tick.
const TONGUE_RELEASE_DURATION_S: f32 = 0.004;
/// Default physiological oral-mucosa hydration level (`0.0` = parched, `1.0` = well hydrated).
const DEFAULT_ORAL_HYDRATION: f32 = 0.80;
/// Subtle moving desk / pop-filter micro-reflection mix at full head-motion depth.
const HEAD_MOTION_DESK_REFL_MIX: f32 = 0.015;
/// Fixed power-of-two ring buffer length for fractional propagation delay lines
/// (256 samples ≈ 5.8 ms at 44.1 kHz, 1.33 ms at 192 kHz).
const DELAY_BUF_LEN: usize = 256;
/// Bitmask for wrap-around indexing into [`DELAY_BUF_LEN`].
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;
/// Physiological larynx -> mandible -> temporal bone -> cochlea propagation delay (seconds).
const BONE_CONDUCTION_DELAY_S: f32 = 0.000_40;
/// Mandibular cranial resonance center frequency (Hz).
const BONE_MANDIBLE_HZ: f32 = 185.0;
/// Mandibular cranial resonance quality factor.
const BONE_MANDIBLE_Q: f32 = 1.3;
/// Mandibular cranial resonance peak boost (dB).
const BONE_MANDIBLE_DB: f32 = 5.5;
/// Cranial body resonance center frequency (Hz).
const BONE_CRANIAL_HZ: f32 = 520.0;
/// Cranial body resonance quality factor.
const BONE_CRANIAL_Q: f32 = 1.6;
/// Cranial body resonance peak boost (dB).
const BONE_CRANIAL_DB: f32 = 3.5;
/// Skull tissue low-pass attenuation cutoff frequency (Hz, 2-pole Butterworth).
const BONE_SKULL_LPF_HZ: f32 = 1150.0;
/// Spherical head radius (meters) for the Woodworth ITD model.
const WOODWORTH_HEAD_RADIUS_M: f32 = 0.0875;
/// Speed of sound in room air (m/s) for Woodworth ITD propagation.
const ROOM_AIR_SPEED_M_S: f32 = 343.0;
/// Fixed power-of-two ring buffer length for studio microphone early reflections
/// (8192 samples ≈ 185 ms at 44.1 kHz, 42.6 ms at 192 kHz, covering all 3–37 ms taps).
const MIC_ER_BUF_LEN: usize = 8_192;
/// Bitmask for wrap-around indexing into [`MIC_ER_BUF_LEN`].
const MIC_ER_BUF_MASK: usize = MIC_ER_BUF_LEN - 1;
/// Fixed power-of-two ring buffer length for studio early-reflection Schroeder allpass diffusers
/// (1024 samples ≈ 23.2 ms at 44.1 kHz, 5.3 ms at 192 kHz, covering `1.3 ms` & `2.9 ms` delays).
const MIC_AP_BUF_LEN: usize = 1_024;
/// Bitmask for wrap-around indexing into [`MIC_AP_BUF_LEN`].
const MIC_AP_BUF_MASK: usize = MIC_AP_BUF_LEN - 1;
/// Maximum number of early-reflection taps supported by [`MicProfileFilter`].
const MIC_ER_MAX_TAPS: usize = 6;
/// First Schroeder allpass diffuser feedback/feedforward gain (`~1.3 ms` stage).
const MIC_AP1_GAIN: f64 = 0.42;
/// Second Schroeder allpass diffuser feedback/feedforward gain (`~2.9 ms` stage).
const MIC_AP2_GAIN: f64 = 0.36;

/// Physical microphone geometry and close-range oral micro-acoustic settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialConfig {
    /// Horizontal head orientation relative to the microphone axis in degrees
    /// (`0.0` = facing microphone directly, `90.0` = side profile, `180.0` = facing away).
    pub head_angle_deg: f32,
    /// Distance from the speaker's mouth to the microphone in meters (typically `0.05..=5.0`).
    pub mic_distance_m: f32,
    /// Enables physical cardioid near-field proximity bass warmth when `mic_distance_m < 0.30`.
    pub proximity_enable: bool,
    /// Enables close-mic tactile oral micro-transients (lip parting, tongue release, nostril
    /// pause airflow).
    pub oral_micro_transients: bool,
}

impl Default for SpatialConfig {
    fn default() -> Self {
        Self {
            head_angle_deg: 0.0,
            mic_distance_m: 0.35,
            proximity_enable: true,
            oral_micro_transients: true,
        }
    }
}

/// Computes physical Lombard vocal-projection offsets `(effort_boost, f0_semitones_boost,
/// twang_boost)` when speaking across far microphone distances (`> 1.5 m`).
///
/// - `effort_boost` in `[0.0, 0.45]`: additive vocal-effort increase for distant projection.
/// - `f0_semitones_boost` in `[0.0, 4.0]`: natural pitch elevation when projecting across distance.
/// - `twang_boost` in `[0.0, 0.55]`: epilarynx narrowing boost for ~2.8 kHz carrying power.
#[must_use]
pub fn lombard_effort_offsets(mic_distance_m: f32) -> (f32, f32, f32) {
    if !mic_distance_m.is_finite() || mic_distance_m <= LOMBARD_START_DISTANCE_M {
        return (0.0, 0.0, 0.0);
    }
    let ratio = mic_distance_m / LOMBARD_START_DISTANCE_M;
    // Logarithmic projection curve saturating around ~10 m.
    let norm = (ratio.ln() / (10.0_f32 / LOMBARD_START_DISTANCE_M).ln()).clamp(0.0, 1.0);
    (0.45 * norm, 4.0 * norm, 0.55 * norm)
}

/// One-pole low-pass filter with cached smoothing coefficient.
#[derive(Debug, Clone, Copy)]
struct OnePoleLpf {
    alpha: f32,
    state: f32,
    cached_fc: f32,
    cached_sr: f32,
}

impl OnePoleLpf {
    const fn new() -> Self {
        Self {
            alpha: 1.0,
            state: 0.0,
            cached_fc: 0.0,
            cached_sr: 0.0,
        }
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
        let sr = sample_rate_hz.max(8000.0);
        let fc = cutoff_hz.clamp(20.0, sr * 0.48);
        if (self.cached_fc - fc).abs() > 0.5 || (self.cached_sr - sr).abs() > 0.5 {
            let rc = 1.0 / (TAU * fc);
            let dt = 1.0 / sr;
            self.alpha = (dt / (rc + dt)).clamp(1e-4, 1.0);
            self.cached_fc = fc;
            self.cached_sr = sr;
        }
        self.state += (input - self.state) * self.alpha;
        if self.state.abs() < 1e-20 {
            self.state = 0.0;
        }
        self.state
    }
}

/// RBJ Butterworth low-shelf biquad (Transposed Direct Form II) for physical cardioid
/// near-field proximity warmth (`~140 Hz`).
#[derive(Debug, Clone, Copy)]
struct ProximityShelf {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    cached_fc: f32,
    cached_gain_db: f32,
    cached_sr: f32,
}

impl ProximityShelf {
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
            cached_gain_db: 0.0,
            cached_sr: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn configure(&mut self, cutoff_hz: f32, gain_db: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        let fc = cutoff_hz.clamp(30.0, sr * 0.4);
        let db = gain_db.clamp(-12.0, 12.0);
        if (self.cached_fc - fc).abs() < 0.1
            && (self.cached_gain_db - db).abs() < 1e-3
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        if db.abs() < 1e-3 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
        } else {
            let amp = 10.0_f32.powf(db / 40.0);
            let w0 = TAU * fc / sr;
            let (sin_w0, cos_w0) = w0.sin_cos();
            let alpha = sin_w0 / SQRT_2;
            let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
            let a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha;
            let inv_a0 = 1.0 / a0;

            self.b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha) * inv_a0;
            self.b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0) * inv_a0;
            self.b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
            self.a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0) * inv_a0;
            self.a2 = ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
        }
        self.cached_fc = fc;
        self.cached_gain_db = db;
        self.cached_sr = sr;
    }

    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, gain_db: f32, sample_rate_hz: f32) -> f32 {
        self.configure(cutoff_hz, gain_db, sample_rate_hz);
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        out
    }
}

/// Fixed-size linearly interpolated fractional delay line (zero heap allocation).
#[derive(Debug, Clone)]
struct FracDelayLine {
    buf: [f32; DELAY_BUF_LEN],
    write_idx: usize,
}

impl FracDelayLine {
    const fn new() -> Self {
        Self {
            buf: [0.0; DELAY_BUF_LEN],
            write_idx: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn process(&mut self, input: f32, delay_samples: f32) -> f32 {
        let x = if input.is_finite() { input } else { 0.0 };
        self.buf[self.write_idx] = x;

        let max_delay = (DELAY_BUF_LEN - 2) as f32;
        let d = if delay_samples.is_finite() {
            delay_samples.clamp(0.0, max_delay)
        } else {
            0.0
        };
        let int_delay = d.floor() as usize;
        let frac = d - (int_delay as f32);
        let idx0 = self.write_idx.wrapping_sub(int_delay) & DELAY_BUF_MASK;
        let idx1 = self.write_idx.wrapping_sub(int_delay + 1) & DELAY_BUF_MASK;
        let out = self.buf[idx0] * (1.0 - frac) + self.buf[idx1] * frac;

        self.write_idx = (self.write_idx + 1) & DELAY_BUF_MASK;
        out
    }
}

/// RBJ peaking EQ biquad (Transposed Direct Form II) supporting both positive resonances and
/// negative spectral notches.
#[derive(Debug, Clone, Copy)]
struct PeakingBiquad {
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

impl PeakingBiquad {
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

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn configure(&mut self, center_hz: f32, q: f32, gain_db: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        let fc = center_hz.clamp(25.0, sr * 0.45);
        let q_safe = q.clamp(0.25, 20.0);
        let db = gain_db.clamp(-18.0, 18.0);
        if (self.cached_fc - fc).abs() < 0.2
            && (self.cached_q - q_safe).abs() < 1e-3
            && (self.cached_gain_db - db).abs() < 1e-3
            && (self.cached_sr - sr).abs() < 0.5
        {
            return;
        }
        if db.abs() < 1e-3 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
        } else {
            let amp = 10.0_f32.powf(db / 40.0);
            let w0 = TAU * fc / sr;
            let (sin_w0, cos_w0) = w0.sin_cos();
            let alpha = sin_w0 / (2.0 * q_safe);
            let inv_a0 = 1.0 / (1.0 + alpha / amp);

            self.b0 = (1.0 + alpha * amp) * inv_a0;
            self.b1 = (-2.0 * cos_w0) * inv_a0;
            self.b2 = (1.0 - alpha * amp) * inv_a0;
            self.a1 = (-2.0 * cos_w0) * inv_a0;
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
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
        out
    }
}

/// 2-pole Butterworth low-pass biquad (Transposed Direct Form II).
#[derive(Debug, Clone, Copy)]
struct ButterworthLpf2 {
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

impl ButterworthLpf2 {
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

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn configure(&mut self, cutoff_hz: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8000.0);
        let fc = cutoff_hz.clamp(25.0, sr * 0.45);
        if (self.cached_fc - fc).abs() < 0.2 && (self.cached_sr - sr).abs() < 0.5 {
            return;
        }
        let w0 = TAU * fc / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);

        let one_minus_cos = 1.0 - cos_w0;
        self.b0 = 0.5 * one_minus_cos * inv_a0;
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
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
        out
    }
}

/// Constant-0-dB-peak-gain RBJ bandpass biquad (Transposed Direct Form II) used to shape
/// pharyngeal and nasal-turbinate inhalation bands.
#[derive(Debug, Clone, Copy)]
struct BandpassBiquad {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    cached_fc: f32,
    cached_q: f32,
    cached_sr: f32,
}

impl BandpassBiquad {
    const fn new() -> Self {
        Self {
            b0: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_fc: 0.0,
            cached_q: 0.0,
            cached_sr: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn configure(&mut self, center_hz: f32, q: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let fc = center_hz.clamp(40.0, sr * 0.45);
        let q_safe = q.clamp(0.3, 16.0);
        if (self.cached_fc - fc).abs() < 0.25
            && (self.cached_q - q_safe).abs() < 1e-3
            && (self.cached_sr - sr).abs() < 0.5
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
        self.cached_fc = fc;
        self.cached_q = q_safe;
        self.cached_sr = sr;
    }

    #[inline]
    fn process(&mut self, input: f32, center_hz: f32, q: f32, sample_rate_hz: f32) -> f32 {
        self.configure(center_hz, q, sample_rate_hz);
        let out = self.b0 * input + self.z1;
        self.z1 = -self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
        out
    }
}

/// Sanitizes an `f32` audio/parameter value, substituting `fallback` when non-finite.
#[inline]
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

/// Cranial bone-conduction "self-voice" filter modeling the internal physiological
/// larynx -> mandible -> temporal bone -> cochlea acoustic path.
///
/// Captures the three physical cues that make every human perceive their own voice warmer and
/// deeper than an external microphone recording:
/// - `~0.40 ms` bone propagation delay (linearly interpolated at arbitrary sample rates),
/// - mandibular (`~185 Hz`, `Q = 1.3`, `+5.5 dB`) and cranial body (`~520 Hz`, `Q = 1.6`,
///   `+3.5 dB`) peaking resonances,
/// - skull soft-tissue and bone low-pass attenuation above `~1150 Hz` (2-pole Butterworth).
#[derive(Debug, Clone)]
pub struct BoneConductionFilter {
    delay: FracDelayLine,
    mandible_eq: PeakingBiquad,
    cranial_eq: PeakingBiquad,
    skull_lpf: ButterworthLpf2,
}

impl Default for BoneConductionFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl BoneConductionFilter {
    /// Creates a new zero-initialized cranial bone-conduction filter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            delay: FracDelayLine::new(),
            mandible_eq: PeakingBiquad::new(),
            cranial_eq: PeakingBiquad::new(),
            skull_lpf: ButterworthLpf2::new(),
        }
    }

    /// Clears the bone-conduction delay line and all internal filter states.
    pub fn reset(&mut self) {
        self.delay.reset();
        self.mandible_eq.reset();
        self.cranial_eq.reset();
        self.skull_lpf.reset();
    }

    /// Processes one sample of [`TractRadiation`] through the internal bone-conduction path at
    /// `sample_rate_hz`, driven primarily by pharynx/throat, chest, and oral lip pressure.
    pub fn process(&mut self, rad: TractRadiation, sample_rate_hz: f32) -> f32 {
        let sr = finite_or(sample_rate_hz, NOMINAL_SAMPLE_RATE_HZ).max(8000.0);
        let throat = finite_or(rad.throat, 0.0);
        let chest = finite_or(rad.chest, 0.0);
        let lip = finite_or(rad.lip, 0.0);
        let nostril = finite_or(rad.nostril, 0.0);

        // Internal pharynx/throat, chest, and oral-cavity pressures couple into the mandible
        // and temporal bone; nasal/sinus vibration contributes gently during nasals.
        let drive = 1.65 * throat + 1.35 * chest + 0.65 * lip + 0.35 * nostril;

        let delayed = self.delay.process(drive, BONE_CONDUCTION_DELAY_S * sr);
        let with_mandible = self.mandible_eq.process(
            delayed,
            BONE_MANDIBLE_HZ,
            BONE_MANDIBLE_Q,
            BONE_MANDIBLE_DB,
            sr,
        );
        let with_cranium = self.cranial_eq.process(
            with_mandible,
            BONE_CRANIAL_HZ,
            BONE_CRANIAL_Q,
            BONE_CRANIAL_DB,
            sr,
        );
        self.skull_lpf.process(with_cranium, BONE_SKULL_LPF_HZ, sr)
    }
}

/// Instantaneous 6-DOF involuntary speaker head-motion offsets produced by
/// [`HeadMotionModel::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadPoseOffset {
    /// Axial mouth-to-microphone distance sway in meters (`±0.014 m` at full depth; negative
    /// leans closer to the microphone on stressed syllables).
    pub distance_delta_m: f32,
    /// Horizontal head yaw sway in degrees (`±3.8°` at full depth).
    pub yaw_deg: f32,
    /// Vertical head pitch nod in degrees (`±2.5°` at full depth; negative nods downward on
    /// phrase emphasis).
    pub pitch_deg: f32,
    /// Subtle lateral head roll sway in degrees (`±1.4°` at full depth).
    pub roll_deg: f32,
    /// Moving desk / pop-filter micro-reflection delay in seconds (`0.000_80..=0.001_40 s`).
    pub reflection_delay_s: f32,
}

impl Default for HeadPoseOffset {
    fn default() -> Self {
        Self::neutral()
    }
}

impl HeadPoseOffset {
    /// Returns a zero-offset stationary head pose with nominal `1.1 ms` reflection path.
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            distance_delta_m: 0.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            reflection_delay_s: 0.001_10,
        }
    }
}

/// 6-DOF physical involuntary speaker head-motion model coupled to slow respiratory rhythm and
/// instantaneous speech-energy emphasis.
///
/// Combines incommensurate postural oscillators (`0.42 Hz` respiratory sway + `1.15 Hz` subtle
/// micro-drift + `0.29 Hz` yaw + `0.37 Hz` roll) with critically damped biomechanical spring-mass
/// nod and forward-lean dynamics driven by syllable emphasis, producing subtle near-field
/// proximity breathing (`±0.014 m`), off-axis yaw (`±3.8°`) and pitch nods (`±2.5°`), and a
/// smoothly drifting `0.8–1.4 ms` desk/pop-filter reflection phase.
#[derive(Debug, Clone)]
pub struct HeadMotionModel {
    phase_slow: f32,
    phase_mid: f32,
    phase_yaw: f32,
    phase_roll: f32,
    energy_env: f32,
    emphasis_env: f32,
    nod_pos: f32,
    nod_vel: f32,
    lean_pos: f32,
    lean_vel: f32,
    last_pose: HeadPoseOffset,
}

impl Default for HeadMotionModel {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadMotionModel {
    /// Creates a new zero-initialized 6-DOF dynamic head-motion model.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase_slow: 0.0,
            phase_mid: 0.17,
            phase_yaw: 0.31,
            phase_roll: 0.53,
            energy_env: 0.0,
            emphasis_env: 0.0,
            nod_pos: 0.0,
            nod_vel: 0.0,
            lean_pos: 0.0,
            lean_vel: 0.0,
            last_pose: HeadPoseOffset::neutral(),
        }
    }

    /// Resets oscillator phases, energy trackers, and spring-mass head kinematics to rest.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the most recently computed [`HeadPoseOffset`].
    #[must_use]
    pub const fn last_pose(&self) -> HeadPoseOffset {
        self.last_pose
    }

    /// Advances the 6-DOF head-motion oscillators and emphasis-coupled spring-mass kinematics by
    /// one audio sample at `sample_rate_hz`, scaled by `depth` in `[0.0, 1.0]`.
    pub fn step(
        &mut self,
        speech_amplitude: f32,
        depth: f32,
        sample_rate_hz: f32,
    ) -> HeadPoseOffset {
        let sr = finite_or(sample_rate_hz, NOMINAL_SAMPLE_RATE_HZ).max(8_000.0);
        let dt = 1.0 / sr;
        let scale = finite_or(depth, 0.0).clamp(0.0, 1.0);
        let amp = finite_or(speech_amplitude, 0.0).abs().min(8.0);

        // Incommensurate postural & respiratory sway phases (zero periodic loop lock).
        self.phase_slow = (self.phase_slow + 0.42 * dt).fract();
        self.phase_mid = (self.phase_mid + 1.15 * dt).fract();
        self.phase_yaw = (self.phase_yaw + 0.29 * dt).fract();
        self.phase_roll = (self.phase_roll + 0.37 * dt).fract();

        // Fast/slow speech-energy followers isolate stressed syllables and phrase emphasis.
        let fast_tau = if amp > self.energy_env { 0.025 } else { 0.140 };
        let fast_alpha = (dt / (fast_tau + dt)).clamp(1e-5, 1.0);
        self.energy_env += (amp - self.energy_env) * fast_alpha;
        let slow_alpha = (dt / (0.450 + dt)).clamp(1e-5, 1.0);
        self.emphasis_env += (self.energy_env - self.emphasis_env) * slow_alpha;

        let stress_drive = ((self.energy_env - self.emphasis_env * 0.85) * 2.4).clamp(0.0, 1.0);

        // Critically damped inertial head-nod (wn = 11.0 rad/s, zeta = 0.85) and forward-lean
        // (wn = 7.5 rad/s, zeta = 0.90) springs nudged by syllable/phrase emphasis.
        let nod_acc = 121.0 * (stress_drive - self.nod_pos) - 18.7 * self.nod_vel;
        self.nod_vel = (self.nod_vel + nod_acc * dt).clamp(-10.0, 10.0);
        self.nod_pos = (self.nod_pos + self.nod_vel * dt).clamp(-1.0, 1.0);

        let lean_acc = 56.25 * (stress_drive - self.lean_pos) - 13.5 * self.lean_vel;
        self.lean_vel = (self.lean_vel + lean_acc * dt).clamp(-10.0, 10.0);
        self.lean_pos = (self.lean_pos + self.lean_vel * dt).clamp(-1.0, 1.0);

        for state in [
            &mut self.energy_env,
            &mut self.emphasis_env,
            &mut self.nod_pos,
            &mut self.nod_vel,
            &mut self.lean_pos,
            &mut self.lean_vel,
        ] {
            if state.abs() < 1e-20 {
                *state = 0.0;
            }
        }

        let osc_dist =
            0.68 * (self.phase_slow * TAU).sin() + 0.32 * (self.phase_mid * TAU).sin();
        let osc_yaw =
            0.72 * (self.phase_yaw * TAU).sin() + 0.28 * (self.phase_mid * TAU + 1.1).sin();
        let osc_pitch = 0.50 * (self.phase_slow * TAU + 0.7).sin() - 0.65 * self.nod_pos;
        let osc_roll = (self.phase_roll * TAU + 0.4).sin();

        let distance_delta_m =
            (0.0105 * osc_dist - 0.0035 * self.lean_pos.max(0.0)).clamp(-0.014, 0.014) * scale;
        let yaw_deg = (3.8 * osc_yaw).clamp(-3.8, 3.8) * scale;
        let pitch_deg = (2.5 * osc_pitch).clamp(-2.5, 2.5) * scale;
        let roll_deg = (1.4 * osc_roll).clamp(-1.4, 1.4) * scale;
        let refl_norm = (osc_dist * 0.6 + osc_pitch * 0.4).clamp(-1.0, 1.0);
        let reflection_delay_s =
            (0.001_10 + 0.000_30 * refl_norm * scale).clamp(0.000_80, 0.001_40);

        let pose = HeadPoseOffset {
            distance_delta_m,
            yaw_deg,
            pitch_deg,
            roll_deg,
            reflection_delay_s,
        };
        self.last_pose = pose;
        pose
    }
}

/// 4-radiator physical spatial processor combining directional lip beaming, subtle nostril
/// directivity, omnidirectional throat/chest warmth, cardioid near-field proximity boost,
/// gentle far-field air damping, opt-in 6-DOF dynamic head-sway near-field studio physics, and
/// optional cranial bone-conduction self-voice blending.
#[derive(Debug, Clone)]
pub struct SpatialRadiator {
    lip_dir_lpf: OnePoleLpf,
    nostril_dir_lpf: OnePoleLpf,
    proximity_shelf: ProximityShelf,
    air_abs_lpf: OnePoleLpf,
    bone_conduction: BoneConductionFilter,
    head_motion: HeadMotionModel,
    head_motion_depth: f32,
    motion_hf_lpf: OnePoleLpf,
    desk_refl_delay: FracDelayLine,
    desk_refl_lpf: OnePoleLpf,
}

impl Default for SpatialRadiator {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialRadiator {
    /// Creates a new zero-initialized 4-radiator spatial processor with static microphone
    /// geometry (`head_motion_depth = 0.0` by default for exact static invariance).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lip_dir_lpf: OnePoleLpf::new(),
            nostril_dir_lpf: OnePoleLpf::new(),
            proximity_shelf: ProximityShelf::new(),
            air_abs_lpf: OnePoleLpf::new(),
            bone_conduction: BoneConductionFilter::new(),
            head_motion: HeadMotionModel::new(),
            head_motion_depth: 0.0,
            motion_hf_lpf: OnePoleLpf::new(),
            desk_refl_delay: FracDelayLine::new(),
            desk_refl_lpf: OnePoleLpf::new(),
        }
    }

    /// Sets the opt-in 6-DOF dynamic head-motion depth in `[0.0, 1.0]`.
    ///
    /// - `0.0` (default): strictly static angle/distance geometry (zero modulation).
    /// - `0.45..=0.70`: natural living studio speaker micro-sway, emphasis nods, and moving
    ///   near-field proximity/reflection physics.
    pub fn set_head_motion_depth(&mut self, depth: f32) {
        self.head_motion_depth = finite_or(depth, 0.0).clamp(0.0, 1.0);
    }

    /// Returns the active 6-DOF dynamic head-motion depth in `[0.0, 1.0]`.
    #[must_use]
    pub const fn head_motion_depth(&self) -> f32 {
        self.head_motion_depth
    }

    /// Returns the most recent instantaneous 6-DOF [`HeadPoseOffset`].
    #[must_use]
    pub const fn head_motion_pose(&self) -> HeadPoseOffset {
        self.head_motion.last_pose()
    }

    /// Clears all internal spatial, dynamic head-motion, micro-reflection, and bone-conduction
    /// filter states (preserving configured `head_motion_depth`).
    pub fn reset(&mut self) {
        self.lip_dir_lpf.reset();
        self.nostril_dir_lpf.reset();
        self.proximity_shelf.reset();
        self.air_abs_lpf.reset();
        self.bone_conduction.reset();
        self.head_motion.reset();
        self.motion_hf_lpf.reset();
        self.desk_refl_delay.reset();
        self.desk_refl_lpf.reset();
    }

    /// Convenience wrapper around [`lombard_effort_offsets`].
    #[must_use]
    pub fn lombard_effort_offsets(mic_distance_m: f32) -> (f32, f32, f32) {
        lombard_effort_offsets(mic_distance_m)
    }

    /// Static 4-radiator acoustic projection without dynamic head-motion modulation.
    fn process_air_static(
        &mut self,
        rad: TractRadiation,
        config: SpatialConfig,
        sr: f32,
    ) -> f32 {
        let angle_deg = if config.head_angle_deg.is_finite() {
            config.head_angle_deg
        } else {
            0.0
        };
        let dist_m = if config.mic_distance_m.is_finite() {
            config.mic_distance_m.clamp(0.03, 25.0)
        } else {
            0.25
        };

        // Cardioid-like head shadow / mouth-baffle directivity factor: 1.0 at 0°, 0.5 at 90°, 0.0 at 180°.
        let cos_theta = angle_deg.to_radians().cos();
        let front = f32::midpoint(1.0, cos_theta).clamp(0.0, 1.0);

        // 1. Directional oral lip radiator (transparent on-axis, progressively dulls HF off-axis).
        let lip_gain = 0.58 + 0.42 * front;
        let lip_shaped = if front > 0.995 {
            let _ = self.lip_dir_lpf.process(rad.lip, sr * 0.48, sr);
            rad.lip
        } else {
            // 950 Hz at 180° -> ~2.9 kHz at 90° -> 18 kHz on-axis.
            let lip_fc = 950.0 * (18_000.0_f32 / 950.0).powf(front.powf(1.4));
            self.lip_dir_lpf.process(rad.lip, lip_fc, sr)
        };
        let lip_out = lip_shaped * lip_gain;

        // 2. Mildly directional nasal radiator.
        let nostril_gain = 0.72 + 0.28 * front;
        let nostril_shaped = if front > 0.995 {
            let _ = self.nostril_dir_lpf.process(rad.nostril, sr * 0.48, sr);
            rad.nostril
        } else {
            let nostril_fc = 1500.0 * (14_000.0_f32 / 1500.0).powf(front);
            self.nostril_dir_lpf.process(rad.nostril, nostril_fc, sr)
        };
        let nostril_out = nostril_shaped * nostril_gain;

        // 3 & 4. Throat wall and chest radiators diffract omnidirectionally around the head/torso.
        let combined = lip_out + nostril_out + rad.throat + rad.chest;

        // Physical cardioid near-field proximity bass warmth (`1/r` pressure-gradient effect).
        let prox_db = if config.proximity_enable && dist_m < PROXIMITY_REF_DISTANCE_M {
            let prox_ratio = (PROXIMITY_REF_DISTANCE_M / dist_m).max(1.0);
            (5.0 * prox_ratio.ln()).clamp(0.0, 10.5)
        } else {
            0.0
        };
        let with_prox =
            self.proximity_shelf
                .process(combined, PROXIMITY_SHELF_HZ, prox_db, sr);

        // Gentle far-field air absorption softening highs beyond 1.0 m.
        if dist_m > 1.0 {
            let far_norm = ((dist_m - 1.0) / 9.0).clamp(0.0, 1.0);
            let air_fc = 16_000.0 * (5200.0_f32 / 16_000.0).powf(far_norm);
            self.air_abs_lpf.process(with_prox, air_fc, sr)
        } else {
            with_prox
        }
    }

    /// Renders a spatially positioned audio sample from the 4 physical radiators in `rad`
    /// according to `config` at `sample_rate_hz`.
    ///
    /// - **Directional beaming**: oral `lip` radiation beams high frequencies forward via a
    ///   cardioid-like `cos(theta)` directivity filter (`~950 Hz` cutoff at 180° behind the head,
    ///   `~2.9 kHz` at 90°, transparent on-axis at 0°), while `throat` and `chest` remain
    ///   omnidirectional and warm.
    /// - **Cardioid near-field proximity**: when `config.proximity_enable` is `true` and
    ///   `mic_distance_m < 0.30`, applies a physical $1/r$ low-shelf warmth boost at `140 Hz`.
    /// - **6-DOF dynamic head-sway**: when `head_motion_depth > 1e-4`, modulates effective
    ///   `mic_distance_m`, 3D off-axis `head_angle_deg`, subtle HF directivity shimmer, and a
    ///   moving `0.8–1.4 ms` desk/pop-filter micro-reflection (`0.015` subtle mix).
    pub fn process(
        &mut self,
        rad: TractRadiation,
        config: SpatialConfig,
        sample_rate_hz: f32,
    ) -> f32 {
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        if self.head_motion_depth <= 1e-4 {
            return self.process_air_static(rad, config, sr);
        }

        let speech_amp = finite_or(rad.lip, 0.0).abs()
            + 0.5 * finite_or(rad.nostril, 0.0).abs()
            + 0.35 * (finite_or(rad.throat, 0.0).abs() + finite_or(rad.chest, 0.0).abs());
        let pose = self
            .head_motion
            .step(speech_amp, self.head_motion_depth, sr);

        let base_dist = if config.mic_distance_m.is_finite() {
            config.mic_distance_m.clamp(0.03, 25.0)
        } else {
            0.25
        };
        let base_angle = if config.head_angle_deg.is_finite() {
            config.head_angle_deg
        } else {
            0.0
        };

        // Combine horizontal yaw and vertical pitch nod into 3D spherical off-axis angle.
        let yaw_rad = (base_angle + pose.yaw_deg).to_radians();
        let pitch_rad = pose.pitch_deg.to_radians();
        let eff_angle_deg = (yaw_rad.cos() * pitch_rad.cos())
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        let mod_cfg = SpatialConfig {
            head_angle_deg: eff_angle_deg,
            mic_distance_m: (base_dist + pose.distance_delta_m).clamp(0.03, 25.0),
            proximity_enable: config.proximity_enable,
            oral_micro_transients: config.oral_micro_transients,
        };

        let air_core = self.process_air_static(rad, mod_cfg, sr);

        // Smooth continuous off-axis HF directivity shift even around 0° studio on-axis placement.
        let micro_off_axis = (pose.yaw_deg.hypot(pose.pitch_deg) / 4.6).clamp(0.0, 1.0);
        let hf_fc = 18_000.0 * (11_200.0_f32 / 18_000.0).powf(micro_off_axis);
        let air_swayed = self.motion_hf_lpf.process(air_core, hf_fc, sr);

        // Subtle moving 0.8–1.4 ms desk / pop-filter micro-reflection (0.015 mix, zero comb glare).
        let refl_samples = pose.reflection_delay_s * sr;
        let delayed_refl = self.desk_refl_delay.process(air_swayed, refl_samples);
        let warm_refl = self.desk_refl_lpf.process(delayed_refl, 4_500.0, sr);
        air_swayed + warm_refl * (HEAD_MOTION_DESK_REFL_MIX * self.head_motion_depth)
    }

    /// Renders a spatially positioned audio sample blended with internal cranial bone-conduction
    /// "self-voice" coloration.
    ///
    /// - `self_voice_mix = 0.0`: pure external air-conducted spatial voice (matches [`Self::process`]).
    /// - `self_voice_mix = 1.0`: pure internal cranial bone-conducted voice.
    /// - When `head_motion_depth > 1e-4`, dynamically modulates effective `mic_distance_m`,
    ///   `head_angle_deg`, subtle off-axis HF directivity, and the moving `0.8–1.4 ms` desk/pop-filter
    ///   micro-reflection on the air-conducted path.
    pub fn process_with_self_voice(
        &mut self,
        rad: TractRadiation,
        cfg: SpatialConfig,
        self_voice_mix: f32,
        sample_rate_hz: f32,
    ) -> f32 {
        let mix = finite_or(self_voice_mix, 0.0).clamp(0.0, 1.0);
        let air = self.process(rad, cfg, sample_rate_hz);
        let bone = self.bone_conduction.process(rad, sample_rate_hz);
        air * (1.0 - mix) + bone * mix
    }
}

/// 3D listener-relative spatial configuration for [`BinauralSpatializer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinauralConfig {
    /// Horizontal azimuth angle in degrees (`-180.0..=180.0`; `0.0` = straight ahead,
    /// `-90.0` = listener's left, `+90.0` = listener's right).
    pub azimuth_deg: f32,
    /// Vertical elevation angle in degrees (`-90.0..=90.0`; `0.0` = ear level,
    /// `+90.0` = directly overhead).
    pub elevation_deg: f32,
    /// Distance from the speaker to the listener's head center in meters (`0.08..=10.0`,
    /// default `0.45`).
    pub distance_m: f32,
    /// Speaker's own head orientation relative to the vector toward the listener in degrees
    /// (`0.0..=180.0`; `0.0` = facing listener directly, `180.0` = facing away).
    pub head_turn_deg: f32,
    /// Diotic internal cranial bone-conduction self-voice blend (`0.0..=1.0`, default `0.0`).
    pub self_voice_mix: f32,
    /// Enables physical near-field proximity bass warmth when the speaker is close to the listener.
    pub proximity_enable: bool,
}

impl Default for BinauralConfig {
    fn default() -> Self {
        Self {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            distance_m: 0.45,
            head_turn_deg: 0.0,
            self_voice_mix: 0.0,
            proximity_enable: true,
        }
    }
}

/// Full 3D binaural stereo multi-radiator spatializer rendering `[left, right]` audio from
/// [`TractRadiation`].
///
/// Combines five physical spatial cues:
/// 1. **Woodworth spherical-head ITD** (`a = 0.0875 m`, `c = 343 m/s`, up to `~0.66 ms`) via
///    fractional-delay ring buffers for Left and Right ears, with subtle vertical source-offset
///    separation between beamed mouth/lip radiation and omnidirectional lower throat/chest warmth.
/// 2. **Frequency-dependent head-shadow ILD**: contralateral ear receives a smooth 1-pole
///    head-shadow low-pass (`18 kHz` ipsilateral down to `~1.6 kHz` at `90°` contralateral) plus
///    `~6–11 dB` broadband ILD attenuation strengthened in the acoustic near field (`< 0.5 m`).
/// 3. **Pinna elevation & torso-bounce cues**: elevation-dependent pinna notch (`6.5–10.5 kHz`
///    rising with `elevation_deg`), gentle rear-hemisphere pinna darkening, and subtle low-mid
///    chest-bounce warmth for negative elevation.
/// 4. **Speaker head directivity**: high-frequency lip beaming attenuates off-axis sibilants as
///    `head_turn_deg` increases while preserving omnidirectional throat/chest warmth.
/// 5. **Diotic bone-conduction self-voice blend**: adds [`BoneConductionFilter`] equally to both
///    ears with zero ITD, scaled by `cfg.self_voice_mix`.
#[derive(Debug, Clone)]
pub struct BinauralSpatializer {
    lip_dir_lpf: OnePoleLpf,
    nostril_dir_lpf: OnePoleLpf,
    proximity_shelf: ProximityShelf,
    air_abs_lpf: OnePoleLpf,
    pinna_notch: PeakingBiquad,
    chest_bounce_eq: PeakingBiquad,
    rear_pinna_lpf: OnePoleLpf,
    left_delay: FracDelayLine,
    right_delay: FracDelayLine,
    left_shadow_lpf: OnePoleLpf,
    right_shadow_lpf: OnePoleLpf,
    bone_conduction: BoneConductionFilter,
}

impl Default for BinauralSpatializer {
    fn default() -> Self {
        Self::new()
    }
}

impl BinauralSpatializer {
    /// Creates a new zero-initialized 3D binaural stereo multi-radiator spatializer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lip_dir_lpf: OnePoleLpf::new(),
            nostril_dir_lpf: OnePoleLpf::new(),
            proximity_shelf: ProximityShelf::new(),
            air_abs_lpf: OnePoleLpf::new(),
            pinna_notch: PeakingBiquad::new(),
            chest_bounce_eq: PeakingBiquad::new(),
            rear_pinna_lpf: OnePoleLpf::new(),
            left_delay: FracDelayLine::new(),
            right_delay: FracDelayLine::new(),
            left_shadow_lpf: OnePoleLpf::new(),
            right_shadow_lpf: OnePoleLpf::new(),
            bone_conduction: BoneConductionFilter::new(),
        }
    }

    /// Clears all internal delay lines, head-shadow, elevation, and bone-conduction filter states.
    pub fn reset(&mut self) {
        self.lip_dir_lpf.reset();
        self.nostril_dir_lpf.reset();
        self.proximity_shelf.reset();
        self.air_abs_lpf.reset();
        self.pinna_notch.reset();
        self.chest_bounce_eq.reset();
        self.rear_pinna_lpf.reset();
        self.left_delay.reset();
        self.right_delay.reset();
        self.left_shadow_lpf.reset();
        self.right_shadow_lpf.reset();
        self.bone_conduction.reset();
    }

    /// Computes speaker directivity (`head_turn_deg`), near-field proximity warmth, elevation
    /// pinna notch, and torso-bounce coloration prior to inter-aural rendering.
    fn shape_monaural_source(
        &mut self,
        rad: TractRadiation,
        cfg: BinauralConfig,
        rear_factor: f32,
        sr: f32,
    ) -> f32 {
        let lip = finite_or(rad.lip, 0.0);
        let nostril = finite_or(rad.nostril, 0.0);
        let throat = finite_or(rad.throat, 0.0);
        let chest = finite_or(rad.chest, 0.0);
        let head_turn_deg = cfg.head_turn_deg;
        let el_deg = cfg.elevation_deg;
        let dist_m = cfg.distance_m;

        // 1. Speaker head directivity: oral lip beams highs forward while throat/chest stay omni.
        let front = f32::midpoint(1.0, head_turn_deg.to_radians().cos()).clamp(0.0, 1.0);
        let lip_gain = 0.58 + 0.42 * front;
        let lip_shaped = if front > 0.995 {
            let _ = self.lip_dir_lpf.process(lip, sr * 0.48, sr);
            lip
        } else {
            let lip_fc = 950.0 * (18_000.0_f32 / 950.0).powf(front.powf(1.4));
            self.lip_dir_lpf.process(lip, lip_fc, sr)
        };
        let nostril_gain = 0.72 + 0.28 * front;
        let nostril_shaped = if front > 0.995 {
            let _ = self.nostril_dir_lpf.process(nostril, sr * 0.48, sr);
            nostril
        } else {
            let nostril_fc = 1500.0 * (14_000.0_f32 / 1500.0).powf(front);
            self.nostril_dir_lpf.process(nostril, nostril_fc, sr)
        };
        let face = lip_shaped * lip_gain + nostril_shaped * nostril_gain;

        // 2. Pinna elevation spectral notch (6.5..10.5 kHz rising with elevation) on beamed face
        //    energy, plus subtle negative-elevation chest/torso-bounce warmth on the lower body.
        let el_norm = ((el_deg + 90.0) / 180.0).clamp(0.0, 1.0);
        let pinna_hz = 6500.0 + 4000.0 * el_norm;
        let face_pinna = self.pinna_notch.process(face, pinna_hz, 3.2, -6.5, sr);

        // Lower throat/chest radiators sit ~18 cm below the lips, giving slightly lower effective
        // elevation and warm torso diffraction below ear level.
        let body_el_deg = (el_deg - (0.18_f32 / dist_m).atan().to_degrees()).clamp(-90.0, 90.0);
        let below_norm = ((-body_el_deg) / 90.0).clamp(0.0, 1.0);
        let body_warm =
            self.chest_bounce_eq
                .process(throat + chest, 380.0, 1.1, 2.5 * below_norm, sr);

        let combined = face_pinna + body_warm;

        // 3. Rear-hemisphere pinna darkening when speaker is behind the listener.
        let rear_shaped = if rear_factor > 1e-3 {
            let rear_fc = 18_000.0 * (6500.0_f32 / 18_000.0).powf(rear_factor);
            self.rear_pinna_lpf.process(combined, rear_fc, sr)
        } else {
            let _ = self.rear_pinna_lpf.process(combined, sr * 0.48, sr);
            combined
        };

        // 4. Near-field proximity bass warmth & far-field air absorption.
        let prox_db = if cfg.proximity_enable && dist_m < PROXIMITY_REF_DISTANCE_M {
            let prox_ratio = (PROXIMITY_REF_DISTANCE_M / dist_m).max(1.0);
            (5.0 * prox_ratio.ln()).clamp(0.0, 10.5)
        } else {
            0.0
        };
        let with_prox =
            self.proximity_shelf
                .process(rear_shaped, PROXIMITY_SHELF_HZ, prox_db, sr);

        if dist_m > 1.0 {
            let far_norm = ((dist_m - 1.0) / 9.0).clamp(0.0, 1.0);
            let air_fc = 16_000.0 * (5200.0_f32 / 16_000.0).powf(far_norm);
            self.air_abs_lpf.process(with_prox, air_fc, sr)
        } else {
            with_prox
        }
    }

    /// Renders a 3D binaural stereo `[left, right]` sample from [`TractRadiation`] according to
    /// `cfg` at `sample_rate_hz`.
    pub fn process(
        &mut self,
        rad: TractRadiation,
        cfg: BinauralConfig,
        sample_rate_hz: f32,
    ) -> [f32; 2] {
        let sr = finite_or(sample_rate_hz, NOMINAL_SAMPLE_RATE_HZ).max(8000.0);
        let safe_cfg = BinauralConfig {
            azimuth_deg: finite_or(cfg.azimuth_deg, 0.0).clamp(-180.0, 180.0),
            elevation_deg: finite_or(cfg.elevation_deg, 0.0).clamp(-90.0, 90.0),
            distance_m: finite_or(cfg.distance_m, 0.45).clamp(0.08, 10.0),
            head_turn_deg: finite_or(cfg.head_turn_deg, 0.0).clamp(0.0, 180.0),
            self_voice_mix: finite_or(cfg.self_voice_mix, 0.0).clamp(0.0, 1.0),
            proximity_enable: cfg.proximity_enable,
        };

        let az_rad = safe_cfg.azimuth_deg.to_radians();
        let el_rad = safe_cfg.elevation_deg.to_radians();
        let rear_factor = (-az_rad.cos()).clamp(0.0, 1.0) * el_rad.cos();

        let mono_src = self.shape_monaural_source(rad, safe_cfg, rear_factor, sr);
        let dist_m = safe_cfg.distance_m;
        let self_mix = safe_cfg.self_voice_mix;

        // Exact 3D spherical inter-aural lateral angle: negative = listener's Left, positive = Right.
        let lateral_sin = (el_rad.cos() * az_rad.sin()).clamp(-1.0, 1.0);
        let theta = lateral_sin.asin();
        let abs_theta = theta.abs();

        // 1. Woodworth spherical-head ITD: (a / c) * (sin|theta| + |theta|), max ~0.656 ms.
        let itd_s = (WOODWORTH_HEAD_RADIUS_M / ROOM_AIR_SPEED_M_S) * (abs_theta.sin() + abs_theta);
        let itd_samples = itd_s * sr;
        let (left_delay_smp, right_delay_smp) = if theta > 0.0 {
            // Source on listener's right: right ear ipsilateral (0 delay), left ear delayed.
            (itd_samples, 0.0)
        } else {
            // Source on listener's left (or centered): left ear ipsilateral, right ear delayed.
            (0.0, itd_samples)
        };

        let left_delayed = self.left_delay.process(mono_src, left_delay_smp);
        let right_delayed = self.right_delay.process(mono_src, right_delay_smp);

        // 2. Frequency-dependent head-shadow ILD with near-field (< 0.5 m) acoustic parallax boost.
        let shadow_amt = (abs_theta / FRAC_PI_2).clamp(0.0, 1.0);
        let (left_shadow, right_shadow) = if theta > 0.0 {
            (shadow_amt, 0.0)
        } else {
            (0.0, shadow_amt)
        };
        let near_ild_norm = ((0.50 - dist_m) / 0.42).clamp(0.0, 1.0);
        let max_ild_db = 6.5 + 4.5 * near_ild_norm;

        let left_air = Self::apply_ear_shadow(
            left_delayed,
            left_shadow,
            max_ild_db,
            &mut self.left_shadow_lpf,
            sr,
        );
        let right_air = Self::apply_ear_shadow(
            right_delayed,
            right_shadow,
            max_ild_db,
            &mut self.right_shadow_lpf,
            sr,
        );

        // 3. Diotic cranial bone-conduction self-voice blend (zero ITD/ILD — inside the skull).
        let bone = self.bone_conduction.process(rad, sr);
        let air_gain = 1.0 - self_mix;
        [
            left_air * air_gain + bone * self_mix,
            right_air * air_gain + bone * self_mix,
        ]
    }

    /// Applies smooth frequency-dependent contralateral head-shadow filtering (`18 kHz` ->
    /// `1.6 kHz`) and broadband ILD attenuation (`0..max_ild_db`) to a single ear channel.
    #[inline]
    fn apply_ear_shadow(
        sample: f32,
        shadow: f32,
        max_ild_db: f32,
        lpf: &mut OnePoleLpf,
        sr: f32,
    ) -> f32 {
        if shadow <= 1e-4 {
            let _ = lpf.process(sample, sr * 0.48, sr);
            sample
        } else {
            let shadow_fc = 18_000.0 * (1600.0_f32 / 18_000.0).powf(shadow.powf(0.85));
            let filtered = lpf.process(sample, shadow_fc, sr);
            let atten_db = max_ild_db * shadow;
            let gain = 10.0_f32.powf(-atten_db / 20.0);
            filtered * gain
        }
    }
}

/// Generates tactile close-mic oral micro-acoustics modulated by physiological saliva hydration:
/// - **Hydration-modulated bilabial saliva meniscus snap**: ultra-subtle silky capillary damped
///   impulse (`~1.2 ms`, `~2.4 kHz`, around `-46 dB` close-up) at healthy hydration (`0.75..=1.0`),
///   shifting into a crisper, stickier 2-stage meniscus double-snap (`~1.8 ms`, `~3.6 kHz`) at
///   dry/parched hydration (`< 0.45`),
/// - **Alveolar tongue release** (`4 ms` subtle moisture tick at `~3.2 kHz`, brightening slightly
///   when parched),
/// - **2-stage nasal-turbinate + soft-pharyngeal inhalation** (`680 Hz` warm pharyngeal swell
///   with subtle velar flutter + `1.9 kHz` nasal-turbinate whisper) and warm close-mic nostril
///   pause airflow (`< 0.35 m`).
#[derive(Debug, Clone)]
pub struct OralMicroAcoustics {
    /// Active lip-parting transient envelope (`0.0` = inactive).
    lip_env: f32,
    /// Elapsed time (s) since lip-part trigger.
    lip_t: f32,
    /// Active tongue-release transient envelope (`0.0` = inactive).
    tongue_env: f32,
    /// Elapsed time (s) since tongue-release trigger.
    tongue_t: f32,
    /// Physiological oral-mucosa hydration (`0.0` = parched/sticky, `0.80` = healthy default,
    /// `1.0` = well hydrated).
    hydration: f32,
    /// Total duration (s) of an active 2-stage inhalation gesture (`0.0` = inactive).
    inhale_duration_s: f32,
    /// Elapsed time (s) since inhalation trigger.
    inhale_t: f32,
    /// Smooth gate (`0.0..=1.0`) for warm close-mic nostril pause airflow.
    pause_gate: f32,
    /// Low-pass filter shaping warm nostril airflow (~1150 Hz).
    air_lpf: OnePoleLpf,
    /// High-pass baseline removing sub-300 Hz rumble from nostril airflow.
    air_hpf_lpf: OnePoleLpf,
    /// Warm soft-pharyngeal cavity bandpass resonator (`680 Hz`, `Q = 2.2`).
    pharynx_bp: BandpassBiquad,
    /// Delicate nasal-turbinate airflow bandpass resonator (`1.9 kHz`, `Q = 2.8`).
    turbinate_bp: BandpassBiquad,
}

impl Default for OralMicroAcoustics {
    fn default() -> Self {
        Self::new()
    }
}

impl OralMicroAcoustics {
    /// Creates a new idle oral micro-acoustics generator initialized at healthy hydration (`0.80`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lip_env: 0.0,
            lip_t: 0.0,
            tongue_env: 0.0,
            tongue_t: 0.0,
            hydration: DEFAULT_ORAL_HYDRATION,
            inhale_duration_s: 0.0,
            inhale_t: 0.0,
            pause_gate: 0.0,
            air_lpf: OnePoleLpf::new(),
            air_hpf_lpf: OnePoleLpf::new(),
            pharynx_bp: BandpassBiquad::new(),
            turbinate_bp: BandpassBiquad::new(),
        }
    }

    /// Clears active transients, inhalation timers, and filter memory (preserving `hydration`).
    pub fn reset(&mut self) {
        self.lip_env = 0.0;
        self.lip_t = 0.0;
        self.tongue_env = 0.0;
        self.tongue_t = 0.0;
        self.inhale_duration_s = 0.0;
        self.inhale_t = 0.0;
        self.pause_gate = 0.0;
        self.air_lpf.reset();
        self.air_hpf_lpf.reset();
        self.pharynx_bp.reset();
        self.turbinate_bp.reset();
    }

    /// Sets physiological oral hydration in `[0.0, 1.0]` (`0.80` default).
    ///
    /// Lower hydration (`< 0.45`) raises saliva viscosity, shifting bilabial lip-parting clicks
    /// upward toward `3.6 kHz` and adding a realistic sticky 2-stage meniscus double-snap (`~1.8 ms`).
    pub fn set_hydration(&mut self, hydration: f32) {
        self.hydration = finite_or(hydration, DEFAULT_ORAL_HYDRATION).clamp(0.0, 1.0);
    }

    /// Returns the active oral-mucosa hydration level in `[0.0, 1.0]`.
    #[must_use]
    pub const fn hydration(&self) -> f32 {
        self.hydration
    }

    /// Triggers a `6 ms` hydration-modulated bilabial lip-parting saliva meniscus snap, typically
    /// fired right before phrase or bilabial onset.
    pub fn trigger_lip_part(&mut self) {
        self.lip_env = 1.0;
        self.lip_t = 0.0;
    }

    /// Triggers a `4 ms` subtle alveolar tongue-release moisture tick (`~3.2 kHz`).
    pub fn trigger_tongue_release(&mut self) {
        self.tongue_env = 1.0;
        self.tongue_t = 0.0;
    }

    /// Triggers a **2-stage nasal-turbinate + soft-pharyngeal inhalation** lasting `duration_s`
    /// seconds (`0.04..=2.5 s`).
    ///
    /// Stage 1 draws a subtle `1.9 kHz` nasal-turbinate whisper; Stage 2 blooms into a warm
    /// `680 Hz` soft-pharyngeal swell with delicate `28 Hz` velar-flutter modulation.
    pub fn trigger_inhalation(&mut self, duration_s: f32) {
        if duration_s.is_finite() && duration_s > 0.0 {
            self.inhale_duration_s = duration_s.clamp(0.04, 2.5);
            self.inhale_t = 0.0;
        } else {
            self.inhale_duration_s = 0.0;
            self.inhale_t = 0.0;
        }
    }

    /// Evaluates one sample of the 2-stage nasal-turbinate (`1.9 kHz`) + warm soft-pharyngeal
    /// (`680 Hz`) inhalation and close-mic pause airflow stage at sample rate `sr` (Hz).
    pub fn process_breath_stage(
        &mut self,
        is_pause: bool,
        mic_distance_m: f32,
        rng: &mut Rng,
        sr: f32,
    ) -> f32 {
        let sr_safe = if sr.is_finite() {
            sr.max(8_000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        let dt = 1.0 / sr_safe;
        let dist = if mic_distance_m.is_finite() {
            mic_distance_m.clamp(0.03, 25.0)
        } else {
            0.25
        };

        let mut breath_out = 0.0_f32;

        // 1. Triggered 2-stage nasal-turbinate (1.9 kHz) + soft-pharyngeal (680 Hz) inhalation.
        if self.inhale_duration_s > 0.0 {
            if self.inhale_t < self.inhale_duration_s {
                let u = (self.inhale_t / self.inhale_duration_s).clamp(0.0, 1.0);
                // Stage 1: early nasal-turbinate air whisper peaking near u = 0.34.
                let nasal_u = (u / 0.68).clamp(0.0, 1.0);
                let nasal_s = (nasal_u * PI).sin();
                let nasal_env = nasal_s * nasal_s;

                // Stage 2: warm soft-pharyngeal swell peaking near u = 0.58 + gentle velar flutter.
                let phar_u = ((u - 0.16) / 0.84).clamp(0.0, 1.0);
                let phar_s = (phar_u * PI).sin();
                let velar_flutter = 1.0 + 0.07 * (TAU * 28.0 * self.inhale_t).sin();
                let phar_env = phar_s * phar_s * velar_flutter;

                let white_p = rng.next_bipolar();
                let white_n = rng.next_bipolar();
                let pharynx_band = self.pharynx_bp.process(white_p, 680.0, 2.2, sr_safe);
                let turbinate_band = self.turbinate_bp.process(white_n, 1_900.0, 2.8, sr_safe);

                let inhale_dist_scale = (0.30 / dist.max(0.10)).clamp(0.0, 1.5)
                    * ((1.8 - dist) / 1.5).clamp(0.0, 1.0);
                breath_out += (pharynx_band * phar_env * 0.0085
                    + turbinate_band * nasal_env * 0.0042)
                    * inhale_dist_scale;
                self.inhale_t += dt;
            } else {
                self.inhale_duration_s = 0.0;
                self.inhale_t = 0.0;
            }
        }

        // 2. Ultra-subtle warm close-mic nostril pause airflow (< 0.35 m).
        let target_pause = if is_pause && dist < PAUSE_AIRFLOW_MAX_DISTANCE_M {
            let prox = (1.0 - dist / PAUSE_AIRFLOW_MAX_DISTANCE_M).clamp(0.0, 1.0);
            prox * prox
        } else {
            0.0
        };
        let gate_alpha = (dt / (0.022 + dt)).clamp(1e-4, 1.0);
        self.pause_gate += (target_pause - self.pause_gate) * gate_alpha;

        if self.pause_gate > 1e-4 {
            let white = rng.next_bipolar();
            let lp = self.air_lpf.process(white, 1_150.0, sr_safe);
            let sub = self.air_hpf_lpf.process(lp, 300.0, sr_safe);
            let band_air = lp - sub;
            let pause_color = if self.inhale_duration_s <= 0.0 {
                let warm_pharynx = self.pharynx_bp.process(white, 680.0, 2.2, sr_safe);
                let nasal_whisper = self.turbinate_bp.process(white, 1_900.0, 2.8, sr_safe);
                band_air * 0.0026 + warm_pharynx * 0.0014 + nasal_whisper * 0.0005
            } else {
                band_air * 0.0026
            };
            breath_out += pause_color * self.pause_gate;
        }

        breath_out
    }

    /// Advances active hydration-modulated oral micro-transients and 2-stage breath/pause airflow
    /// by one audio sample at sample rate `sr` (Hz).
    pub fn step(&mut self, is_pause: bool, mic_distance_m: f32, rng: &mut Rng, sr: f32) -> f32 {
        let sr_safe = if sr.is_finite() {
            sr.max(8_000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        let dt = 1.0 / sr_safe;
        let dist = if mic_distance_m.is_finite() {
            mic_distance_m.clamp(0.03, 25.0)
        } else {
            0.25
        };

        // Close-mic falloff: tactile oral moisture transients are only audible at true intimate
        // close-mic distances (`< 0.24 m`), strictly silent at normal studio distance (`>= 0.25 m`)
        // so normal speech never exhibits synthetic clicks or pops.
        let near_fade = ((0.24 - dist) / 0.19).clamp(0.0, 1.0);
        let near_scale = (0.12 / dist.max(0.05)).clamp(0.0, 1.8) * near_fade * near_fade;

        let dryness = ((0.75 - self.hydration) / 0.75).clamp(0.0, 1.0);
        let parched = ((0.45 - self.hydration) / 0.45).clamp(0.0, 1.0);

        let mut out = 0.0_f32;

        // 1. Hydration-modulated bilabial saliva meniscus snap (silky ~1.2 ms / 2.4 kHz when
        //    hydrated; crisper sticky 2-stage ~1.8 ms / 3.6 kHz double-snap when parched < 0.45).
        if self.lip_env > 1e-5 {
            if self.lip_t < LIP_PART_DURATION_S {
                let attack = (self.lip_t / 0.000_25).clamp(0.0, 1.0);
                let tau_primary = 0.001_20 + 0.000_30 * dryness;
                let decay = (-self.lip_t / tau_primary).exp();
                let f_primary = 2_400.0 + 1_200.0 * dryness;
                let f_overtone = 3_150.0 + 1_450.0 * dryness;
                let osc = 0.80 * (TAU * f_primary * self.lip_t).sin()
                    + 0.20 * (TAU * f_overtone * self.lip_t).sin();
                let micro_fizz = rng.next_bipolar() * (0.10 + 0.08 * dryness);
                let gain_primary = 0.0022 * (1.0 + 0.65 * dryness);
                out += (osc + micro_fizz) * attack * decay * gain_primary * near_scale;

                // Secondary sticky meniscus filament rupture (~1.8 ms, ~3.6 kHz) at dry hydration.
                if parched > 1e-4 && self.lip_t >= 0.001_80 {
                    let t2 = self.lip_t - 0.001_80;
                    let attack2 = (t2 / 0.000_18).clamp(0.0, 1.0);
                    let decay2 = (-t2 / 0.000_95).exp();
                    let osc2 = 0.72 * (TAU * (3_500.0 + 350.0 * parched) * t2).sin()
                        + 0.28 * (TAU * 4_650.0 * t2).sin();
                    let fizz2 = rng.next_bipolar() * 0.14;
                    out += (osc2 + fizz2) * attack2 * decay2 * (0.0032 * parched) * near_scale;
                }

                self.lip_env = decay;
                self.lip_t += dt;
            } else {
                self.lip_env = 0.0;
            }
        }

        // 2. 4 ms subtle alveolar tongue-release moisture tick (~3.2 kHz, slightly brighter dry).
        if self.tongue_env > 1e-5 {
            if self.tongue_t < TONGUE_RELEASE_DURATION_S {
                let attack = (self.tongue_t / 0.000_40).clamp(0.0, 1.0);
                let decay = (-self.tongue_t / 0.000_85).exp();
                let env = attack * decay;
                let f_tongue = 3_200.0 + 600.0 * dryness;
                let osc = (TAU * f_tongue * self.tongue_t).sin();
                out += osc * env * (0.0028 * (1.0 + 0.45 * dryness)) * near_scale;
                self.tongue_env = decay;
                self.tongue_t += dt;
            } else {
                self.tongue_env = 0.0;
            }
        }

        // 3. 2-stage nasal-turbinate + soft-pharyngeal inhalation & close-mic pause airflow.
        out + self.process_breath_stage(is_pause, dist, rng, sr_safe)
    }

    /// Updates oral hydration and advances active tactile transients and breath airflow by one
    /// sample at sample rate `sr` (Hz).
    #[inline]
    pub fn step_with_hydration(
        &mut self,
        is_pause: bool,
        mic_distance_m: f32,
        hydration: f32,
        rng: &mut Rng,
        sr: f32,
    ) -> f32 {
        self.set_hydration(hydration);
        self.step(is_pause, mic_distance_m, rng, sr)
    }

    /// Backwards-compatible alias for [`Self::step`].
    #[inline]
    pub fn process(&mut self, is_pause: bool, mic_distance_m: f32, rng: &mut Rng, sr: f32) -> f32 {
        self.step(is_pause, mic_distance_m, rng, sr)
    }

    /// Updates oral hydration and processes one sample of oral micro-acoustics and breath airflow
    /// (alias for [`Self::step_with_hydration`]).
    #[inline]
    pub fn process_with_hydration(
        &mut self,
        is_pause: bool,
        mic_distance_m: f32,
        hydration: f32,
        rng: &mut Rng,
        sr: f32,
    ) -> f32 {
        self.step_with_hydration(is_pause, mic_distance_m, hydration, rng, sr)
    }
}

/// `f64`-precision RBJ Transposed Direct Form II biquad filter (low-shelf, high-shelf, peaking,
/// and 2-pole Butterworth low-pass) used by [`MicProfileFilter`].
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn set_identity(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn set_low_shelf(&mut self, cutoff_hz: f64, q: f64, gain_db: f64, sr_hz: f64) {
        let db = gain_db.clamp(-18.0, 18.0);
        if db.abs() < 1e-4 {
            self.set_identity();
            return;
        }
        let fc = cutoff_hz.clamp(20.0, sr_hz * 0.45);
        let q_safe = q.clamp(0.25, 12.0);
        let amp = 10.0_f64.powf(db / 40.0);
        let w0 = std::f64::consts::TAU * fc / sr_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_safe);
        let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
        let a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;

        self.b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha) * inv_a0;
        self.b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0) * inv_a0;
        self.b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
        self.a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0) * inv_a0;
        self.a2 = ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
    }

    fn set_high_shelf(&mut self, cutoff_hz: f64, q: f64, gain_db: f64, sr_hz: f64) {
        let db = gain_db.clamp(-18.0, 18.0);
        if db.abs() < 1e-4 {
            self.set_identity();
            return;
        }
        let fc = cutoff_hz.clamp(20.0, sr_hz * 0.45);
        let q_safe = q.clamp(0.25, 12.0);
        let amp = 10.0_f64.powf(db / 40.0);
        let w0 = std::f64::consts::TAU * fc / sr_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_safe);
        let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
        let a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;

        self.b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha) * inv_a0;
        self.b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0) * inv_a0;
        self.b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
        self.a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0) * inv_a0;
        self.a2 = ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
    }

    fn set_peaking(&mut self, center_hz: f64, q: f64, gain_db: f64, sr_hz: f64) {
        let db = gain_db.clamp(-18.0, 18.0);
        if db.abs() < 1e-4 {
            self.set_identity();
            return;
        }
        let fc = center_hz.clamp(20.0, sr_hz * 0.45);
        let q_safe = q.clamp(0.25, 20.0);
        let amp = 10.0_f64.powf(db / 40.0);
        let w0 = std::f64::consts::TAU * fc / sr_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q_safe);
        let inv_a0 = 1.0 / (1.0 + alpha / amp);

        self.b0 = (1.0 + alpha * amp) * inv_a0;
        self.b1 = (-2.0 * cos_w0) * inv_a0;
        self.b2 = (1.0 - alpha * amp) * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha / amp) * inv_a0;
    }

    fn set_lpf(&mut self, cutoff_hz: f64, sr_hz: f64) {
        if cutoff_hz >= sr_hz * 0.46 {
            self.set_identity();
            return;
        }
        let fc = cutoff_hz.clamp(25.0, sr_hz * 0.45);
        let w0 = std::f64::consts::TAU * fc / sr_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / std::f64::consts::SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        let one_minus_cos = 1.0 - cos_w0;

        self.b0 = 0.5 * one_minus_cos * inv_a0;
        self.b1 = one_minus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    fn set_hpf(&mut self, cutoff_hz: f64, sr_hz: f64) {
        if cutoff_hz <= 10.0 {
            self.set_identity();
            return;
        }
        let fc = cutoff_hz.clamp(20.0, sr_hz * 0.45);
        let w0 = std::f64::consts::TAU * fc / sr_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / std::f64::consts::SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        let one_plus_cos = 1.0 + cos_w0;

        self.b0 = 0.5 * one_plus_cos * inv_a0;
        self.b1 = -one_plus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        if self.z1.abs() < 1e-24 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-24 {
            self.z2 = 0.0;
        }
        out
    }
}

/// Stateful, sample-rate-invariant physical studio microphone capsule and acoustic space voicing
/// filter for [`MicProfile`].
///
/// - [`MicProfile::FlatReference`]: strictly bit-exact unity passthrough (`return input;`) with
///   zero filtering, zero phase shift, and zero gain change.
/// - [`MicProfile::StudioCondenser`]: open large-diaphragm (`U87`/`C414`) treated-booth voicing
///   (2-pole `88 Hz` rumble HPF, controlled `+1.65 dB` `175 Hz` chest proximity shelf, clean
///   `-1.15 dB` `740 Hz` anti-honk cut, `+2.05 dB` `1.6 kHz` vocal-body fill, `-1.95 dB`
///   `2.55 kHz` anti-ring polish, open `+2.35 dB` `3.75 kHz` studio air high-shelf, silky
///   `13.8 kHz` top LPF, and a `4.8%` 2-stage Schroeder-diffused 6-tap `4.3–12.7 ms` band-limited
///   `260 Hz–3.4 kHz` treated vocal-booth micro-field).
/// - [`MicProfile::BroadcastDynamic`]: dynamic broadcast (`SM7B`/`RE20`) voicing (2-pole `56 Hz`
///   sub-rumble HPF, warm controlled `+2.1 dB` `155 Hz` proximity shelf, `-1.35 dB` `680 Hz`
///   anti-box/honk cut, `+1.85 dB` `1.6 kHz` articulation body, `-1.75 dB` `2.55 kHz` polish,
///   open `+2.35 dB` `3.85 kHz` broadcast presence shelf, smooth `12.8 kHz` top LPF, and a tight
///   `2.9%` 2-stage Schroeder-diffused 4-tap `4.1–11.7 ms` treated vocal-booth micro-field).
/// - [`MicProfile::CloseIntimate`]: close-mic narrative/audiobook voicing (zero HPF, `+2.95 dB`
///   near-field chest shelf below `145 Hz`, clean `-0.95 dB` `720 Hz` anti-honk polish, velvety
///   `-1.9 dB` `5.8 kHz` de-ess dip, soft `10.2 kHz` top polish, and zero room tail).
/// - [`MicProfile::StageRoom`]: warm auditorium / PA voicing (2-pole `95 Hz` HPF, `-1.0 dB`
///   `85 Hz` rumble shelf, `-0.8 dB` `650 Hz` anti-mud cut, `+1.8 dB` `2.6 kHz` projection
///   presence, smooth `12.5 kHz` top polish, and a `9%` wet 2-stage Schroeder-diffused 4-tap
///   prime-spaced `11–37 ms` damped room early-reflection network).
#[derive(Debug, Clone)]
pub struct MicProfileFilter {
    hpf: Biquad,
    low_shelf: Biquad,
    anti_box_eq: Biquad,
    mid_eq: Biquad,
    anti_reed_eq: Biquad,
    presence_eq: Biquad,
    polish_lpf: Biquad,
    er_buf: Vec<f32>,
    er_write: usize,
    er_ap1_buf: Vec<f32>,
    er_ap1_write: usize,
    er_ap1_delay: usize,
    er_ap2_buf: Vec<f32>,
    er_ap2_write: usize,
    er_ap2_delay: usize,
    er_lpf_state: f64,
    er_hpf_state: f64,
    er_damp_alpha: f64,
    er_hpf_alpha: f64,
    er_wet: f64,
    er_tap_count: usize,
    er_tap_delays: [usize; MIC_ER_MAX_TAPS],
    er_tap_gains: [f64; MIC_ER_MAX_TAPS],
    cached_profile: Option<MicProfile>,
    cached_sr: f32,
}

impl Default for MicProfileFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl MicProfileFilter {
    /// Creates a new zero-initialized studio microphone voicing filter.
    #[must_use]
    pub fn new() -> Self {
        Self {
            hpf: Biquad::identity(),
            low_shelf: Biquad::identity(),
            anti_box_eq: Biquad::identity(),
            mid_eq: Biquad::identity(),
            anti_reed_eq: Biquad::identity(),
            presence_eq: Biquad::identity(),
            polish_lpf: Biquad::identity(),
            er_buf: vec![0.0_f32; MIC_ER_BUF_LEN],
            er_write: 0,
            er_ap1_buf: vec![0.0_f32; MIC_AP_BUF_LEN],
            er_ap1_write: 0,
            er_ap1_delay: 1,
            er_ap2_buf: vec![0.0_f32; MIC_AP_BUF_LEN],
            er_ap2_write: 0,
            er_ap2_delay: 1,
            er_lpf_state: 0.0,
            er_hpf_state: 0.0,
            er_damp_alpha: 1.0,
            er_hpf_alpha: 0.0,
            er_wet: 0.0,
            er_tap_count: 0,
            er_tap_delays: [0; MIC_ER_MAX_TAPS],
            er_tap_gains: [0.0; MIC_ER_MAX_TAPS],
            cached_profile: None,
            cached_sr: 0.0,
        }
    }

    /// Resets all biquad filter states, early-reflection and Schroeder diffuser delay memory, and
    /// cached coefficients.
    pub fn reset(&mut self) {
        self.hpf.reset();
        self.low_shelf.reset();
        self.anti_box_eq.reset();
        self.mid_eq.reset();
        self.anti_reed_eq.reset();
        self.presence_eq.reset();
        self.polish_lpf.reset();
        self.er_buf.fill(0.0);
        self.er_write = 0;
        self.er_ap1_buf.fill(0.0);
        self.er_ap1_write = 0;
        self.er_ap2_buf.fill(0.0);
        self.er_ap2_write = 0;
        self.er_lpf_state = 0.0;
        self.er_hpf_state = 0.0;
        self.cached_profile = None;
        self.cached_sr = 0.0;
    }

    /// Recomputes cached `f64` biquad coefficients and early-reflection tap geometry only when
    /// `profile` or `sample_rate_hz` changes.
    fn configure(&mut self, profile: MicProfile, sr_hz: f32) {
        if self.cached_profile == Some(profile) && (self.cached_sr - sr_hz).abs() < 0.5 {
            return;
        }
        let sr = f64::from(sr_hz);
        let q_butterworth = std::f64::consts::FRAC_1_SQRT_2;
        let max_delay = MIC_ER_BUF_LEN - 2;
        let delay_samples = |sec: f64| -> usize {
            ((sec * sr).round() as usize).clamp(1, max_delay)
        };
        let max_ap_delay = MIC_AP_BUF_LEN - 2;
        let ap_delay_samples = |sec: f64| -> usize {
            ((sec * sr).round() as usize).clamp(1, max_ap_delay)
        };
        let one_pole_alpha = |fc_hz: f64| -> f64 {
            let rc = 1.0 / (std::f64::consts::TAU * fc_hz.clamp(80.0, sr * 0.45));
            let dt = 1.0 / sr;
            (dt / (rc + dt)).clamp(1e-4, 1.0)
        };

        self.hpf.set_identity();
        self.low_shelf.set_identity();
        self.anti_box_eq.set_identity();
        self.mid_eq.set_identity();
        self.anti_reed_eq.set_identity();
        self.presence_eq.set_identity();
        self.polish_lpf.set_identity();
        self.er_wet = 0.0;
        self.er_tap_count = 0;
        self.er_tap_delays = [0; MIC_ER_MAX_TAPS];
        self.er_tap_gains = [0.0; MIC_ER_MAX_TAPS];
        self.er_ap1_delay = ap_delay_samples(0.0013);
        self.er_ap2_delay = ap_delay_samples(0.0029);
        self.er_damp_alpha = 1.0;
        self.er_hpf_alpha = 0.0;

        match profile {
            MicProfile::FlatReference => {}
            MicProfile::StudioCondenser => {
                self.hpf.set_hpf(88.0, sr);
                self.low_shelf.set_low_shelf(175.0, q_butterworth, 1.65, sr);
                self.anti_box_eq.set_peaking(740.0, 1.25, -1.15, sr);
                self.mid_eq.set_peaking(1_600.0, 1.05, 2.05, sr);
                self.anti_reed_eq.set_peaking(2_550.0, 1.45, -1.95, sr);
                self.presence_eq.set_high_shelf(3_750.0, 0.72, 2.35, sr);
                self.polish_lpf.set_lpf(13_800.0, sr);
                self.er_wet = 0.048;
                self.er_tap_count = 6;
                let taps = [0.0043, 0.0059, 0.0077, 0.0095, 0.0113, 0.0127];
                self.er_tap_delays = taps.map(delay_samples);
                self.er_tap_gains = [0.33, -0.28, 0.22, -0.17, 0.12, -0.07];
                self.er_damp_alpha = one_pole_alpha(3_400.0);
                self.er_hpf_alpha = one_pole_alpha(260.0);
            }
            MicProfile::BroadcastDynamic => {
                self.hpf.set_hpf(56.0, sr);
                self.low_shelf.set_low_shelf(155.0, q_butterworth, 2.10, sr);
                self.anti_box_eq.set_peaking(680.0, 1.10, -1.35, sr);
                self.mid_eq.set_peaking(1_600.0, 1.05, 1.85, sr);
                self.anti_reed_eq.set_peaking(2_550.0, 1.45, -1.75, sr);
                self.presence_eq.set_high_shelf(3_850.0, 0.72, 2.35, sr);
                self.polish_lpf.set_lpf(12_800.0, sr);
                self.er_wet = 0.029;
                self.er_tap_count = 4;
                let taps = [0.0041, 0.0061, 0.0087, 0.0117];
                for (dst, sec) in self.er_tap_delays.iter_mut().zip(taps) {
                    *dst = delay_samples(sec);
                }
                self.er_tap_gains = [-0.38, 0.30, -0.22, 0.14, 0.0, 0.0];
                self.er_damp_alpha = one_pole_alpha(3_200.0);
                self.er_hpf_alpha = one_pole_alpha(260.0);
            }
            MicProfile::CloseIntimate => {
                self.low_shelf.set_low_shelf(145.0, q_butterworth, 2.95, sr);
                self.anti_box_eq.set_peaking(720.0, 1.15, -0.95, sr);
                self.presence_eq.set_peaking(5_800.0, 1.5, -1.90, sr);
                self.polish_lpf.set_lpf(10_200.0, sr);
            }
            MicProfile::StageRoom => {
                self.hpf.set_hpf(95.0, sr);
                self.low_shelf.set_low_shelf(85.0, q_butterworth, -1.0, sr);
                self.anti_box_eq.set_peaking(650.0, 1.10, -0.80, sr);
                self.presence_eq.set_peaking(2_600.0, 1.0, 1.8, sr);
                self.polish_lpf.set_lpf(12_500.0, sr);
                self.er_wet = 0.09;
                self.er_tap_count = 4;
                let taps = [0.0113, 0.0179, 0.0263, 0.0367];
                for (dst, sec) in self.er_tap_delays.iter_mut().zip(taps) {
                    *dst = delay_samples(sec);
                }
                self.er_tap_gains = [0.42, -0.31, 0.22, -0.15, 0.0, 0.0];
                self.er_damp_alpha = one_pole_alpha(3_800.0);
                self.er_hpf_alpha = one_pole_alpha(240.0);
            }
        }

        self.cached_profile = Some(profile);
        self.cached_sr = sr_hz;
    }

    /// Processes a single audio sample through the selected studio [`MicProfile`] at
    /// `sample_rate_hz`.
    ///
    /// When `profile == MicProfile::FlatReference`, returns `input` with bit-exact unity
    /// passthrough and zero computation.
    #[inline]
    pub fn process(&mut self, input: f32, profile: MicProfile, sample_rate_hz: f32) -> f32 {
        if profile == MicProfile::FlatReference {
            return input;
        }
        let sr = finite_or(sample_rate_hz, NOMINAL_SAMPLE_RATE_HZ).max(8_000.0);
        self.configure(profile, sr);

        let x = if input.is_finite() {
            f64::from(input)
        } else {
            0.0
        };
        let y0 = self.hpf.process(x);
        let y1 = self.low_shelf.process(y0);
        let y_box = self.anti_box_eq.process(y1);
        let y2 = self.mid_eq.process(y_box);
        let y3 = self.anti_reed_eq.process(y2);
        let y4 = self.presence_eq.process(y3);
        let dry = self.polish_lpf.process(y4);

        let out = if self.er_tap_count > 0 && self.er_wet > 0.0 {
            let mut sum = 0.0_f64;
            for (&delay, &gain) in self.er_tap_delays[..self.er_tap_count]
                .iter()
                .zip(&self.er_tap_gains[..self.er_tap_count])
            {
                let idx = self.er_write.wrapping_sub(delay) & MIC_ER_BUF_MASK;
                sum += f64::from(self.er_buf[idx]) * gain;
            }

            // Two-stage unity-magnitude Schroeder allpass diffuser (~1.3 ms g=0.42,
            // ~2.9 ms g=0.36) transforming discrete taps into a smooth diffused vocal-booth field.
            let ap1_idx = self.er_ap1_write.wrapping_sub(self.er_ap1_delay) & MIC_AP_BUF_MASK;
            let ap1_del = f64::from(self.er_ap1_buf[ap1_idx]);
            let ap1_v = (sum + MIC_AP1_GAIN * ap1_del).clamp(-4.0, 4.0);
            self.er_ap1_buf[self.er_ap1_write] = if ap1_v.abs() < 1e-24 {
                0.0
            } else {
                ap1_v as f32
            };
            self.er_ap1_write = (self.er_ap1_write + 1) & MIC_AP_BUF_MASK;
            let ap1_out = ap1_del - MIC_AP1_GAIN * ap1_v;

            let ap2_idx = self.er_ap2_write.wrapping_sub(self.er_ap2_delay) & MIC_AP_BUF_MASK;
            let ap2_del = f64::from(self.er_ap2_buf[ap2_idx]);
            let ap2_v = (ap1_out + MIC_AP2_GAIN * ap2_del).clamp(-4.0, 4.0);
            self.er_ap2_buf[self.er_ap2_write] = if ap2_v.abs() < 1e-24 {
                0.0
            } else {
                ap2_v as f32
            };
            self.er_ap2_write = (self.er_ap2_write + 1) & MIC_AP_BUF_MASK;
            let diffused = ap2_del - MIC_AP2_GAIN * ap2_v;

            self.er_lpf_state += (diffused - self.er_lpf_state) * self.er_damp_alpha;
            if self.er_lpf_state.abs() < 1e-24 {
                self.er_lpf_state = 0.0;
            }
            // Treated-booth bass-trap HPF (~260 Hz) strips low-frequency box mud from ER glue.
            self.er_hpf_state += (self.er_lpf_state - self.er_hpf_state) * self.er_hpf_alpha;
            if self.er_hpf_state.abs() < 1e-24 {
                self.er_hpf_state = 0.0;
            }
            let er_clean = self.er_lpf_state - self.er_hpf_state;
            self.er_buf[self.er_write] = dry as f32;
            self.er_write = (self.er_write + 1) & MIC_ER_BUF_MASK;
            dry + self.er_wet * er_clean
        } else {
            dry
        };

        out as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_angle_dulls_lip_highs_while_keeping_throat_and_chest_omnidirectional() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_lip_hf = |angle_deg: f32| -> f32 {
            let mut spatial = SpatialRadiator::new();
            let cfg = SpatialConfig {
                head_angle_deg: angle_deg,
                mic_distance_m: 0.50,
                proximity_enable: false,
                oral_micro_transients: false,
            };
            let mut rms = 0.0_f32;
            for n in 0..2048 {
                let s = (TAU * 4800.0 * (n as f32) / sr).sin();
                let y = spatial.process(
                    TractRadiation {
                        lip: s,
                        ..TractRadiation::default()
                    },
                    cfg,
                    sr,
                );
                if n >= 512 {
                    rms += y * y;
                }
            }
            (rms / 1536.0).sqrt()
        };

        let on_axis = measure_lip_hf(0.0);
        let side = measure_lip_hf(90.0);
        let rear = measure_lip_hf(180.0);
        assert!(
            on_axis > side * 1.4 && side > rear * 1.6,
            "expected monotonic lip HF beaming: 0°={on_axis}, 90°={side}, 180°={rear}"
        );

        // Throat + chest stay omnidirectional regardless of head angle.
        let measure_body = |angle_deg: f32| -> f32 {
            let mut spatial = SpatialRadiator::new();
            let cfg = SpatialConfig {
                head_angle_deg: angle_deg,
                mic_distance_m: 0.50,
                proximity_enable: false,
                oral_micro_transients: false,
            };
            let mut rms = 0.0_f32;
            for n in 0..2048 {
                let s = (TAU * 160.0 * (n as f32) / sr).sin();
                let y = spatial.process(
                    TractRadiation {
                        throat: 0.5 * s,
                        chest: 0.5 * s,
                        ..TractRadiation::default()
                    },
                    cfg,
                    sr,
                );
                if n >= 512 {
                    rms += y * y;
                }
            }
            (rms / 1536.0).sqrt()
        };

        let body_front = measure_body(0.0);
        let body_rear = measure_body(180.0);
        assert!(
            (body_front - body_rear).abs() < 1e-4,
            "expected omnidirectional throat+chest: front={body_front} rear={body_rear}"
        );
    }

    #[test]
    fn cardioid_proximity_effect_boosts_120_hz_when_close_micd() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_120_hz = |dist_m: f32| -> f32 {
            let mut spatial = SpatialRadiator::new();
            let cfg = SpatialConfig {
                head_angle_deg: 0.0,
                mic_distance_m: dist_m,
                proximity_enable: true,
                oral_micro_transients: false,
            };
            let mut rms = 0.0_f32;
            for n in 0..4096 {
                let s = (TAU * 120.0 * (n as f32) / sr).sin();
                let y = spatial.process(
                    TractRadiation {
                        lip: s,
                        ..TractRadiation::default()
                    },
                    cfg,
                    sr,
                );
                if n >= 1024 {
                    rms += y * y;
                }
            }
            (rms / 3072.0).sqrt()
        };

        let neutral = measure_120_hz(0.40);
        let close = measure_120_hz(0.05);
        let boost_db = 20.0 * (close / neutral.max(1e-9)).log10();
        assert!(
            (4.0..11.0).contains(&boost_db),
            "expected +4..+11 dB close-mic proximity boost at 5 cm, got {boost_db:.2} dB"
        );
    }

    #[test]
    fn lombard_offsets_engage_above_1_5_meters() {
        assert_eq!(lombard_effort_offsets(0.25), (0.0, 0.0, 0.0));
        assert_eq!(lombard_effort_offsets(1.5), (0.0, 0.0, 0.0));

        let (eff_mid, f0_mid, tw_mid) = lombard_effort_offsets(3.0);
        let (eff_far, f0_far, tw_far) = lombard_effort_offsets(8.0);
        assert!(eff_mid > 0.05 && eff_far > eff_mid);
        assert!(f0_mid > 0.5 && f0_far > f0_mid);
        assert!(tw_mid > 0.05 && tw_far > tw_mid);
    }

    #[test]
    fn oral_micro_acoustics_generates_damped_transients_and_close_pause_airflow() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut micro = OralMicroAcoustics::new();
        let mut rng = Rng::new(314);

        micro.trigger_lip_part();
        let mut lip_early = 0.0_f32;
        let mut lip_late = 0.0_f32;
        for n in 0..600 {
            let s = micro.step(false, 0.12, &mut rng, sr);
            assert!(s.is_finite());
            if n < 265 {
                lip_early += s * s;
            } else {
                lip_late += s * s;
            }
        }
        assert!(lip_early > 1e-6, "expected audible lip-parting transient, got {lip_early}");
        assert!(lip_late < 1e-12, "expected lip-parting transient to finish after 6 ms, got {lip_late}");

        micro.trigger_tongue_release();
        let mut tongue_energy = 0.0_f32;
        for _ in 0..300 {
            let s = micro.step(false, 0.12, &mut rng, sr);
            assert!(s.is_finite());
            tongue_energy += s * s;
        }
        assert!(tongue_energy > 1e-7, "expected tongue-release tick energy, got {tongue_energy}");

        // Close-mic pause airflow is subtle & non-zero at 10 cm, silent at 1.0 m.
        let mut close_air = 0.0_f32;
        for _ in 0..4096 {
            let s = micro.step(true, 0.10, &mut rng, sr);
            close_air += s * s;
        }
        let mut micro_far = OralMicroAcoustics::new();
        let mut far_air = 0.0_f32;
        for _ in 0..4096 {
            let s = micro_far.step(true, 1.0, &mut rng, sr);
            far_air += s * s;
        }
        assert!(close_air > 1e-7, "expected subtle close-mic nostril pause airflow, got {close_air}");
        assert!(far_air < close_air * 0.05, "expected far-field pause airflow to vanish: far={far_air}");
    }

    #[test]
    fn bone_conduction_boosts_low_mid_warmth_relative_to_4khz_highs() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_freq = |freq_hz: f32| -> f32 {
            let mut bc = BoneConductionFilter::new();
            let mut sum_sq = 0.0_f32;
            for n in 0..4096 {
                let s = (TAU * freq_hz * (n as f32) / sr).sin();
                let y = bc.process(
                    TractRadiation {
                        lip: s,
                        throat: 0.4 * s,
                        chest: 0.3 * s,
                        ..TractRadiation::default()
                    },
                    sr,
                );
                assert!(y.is_finite());
                if n >= 1024 {
                    sum_sq += y * y;
                }
            }
            (sum_sq / 3072.0).sqrt()
        };

        let rms_185 = measure_freq(185.0);
        let rms_520 = measure_freq(520.0);
        let rms_4000 = measure_freq(4000.0);

        let boost_185_vs_4k_db = 20.0 * (rms_185 / rms_4000.max(1e-9)).log10();
        let boost_520_vs_4k_db = 20.0 * (rms_520 / rms_4000.max(1e-9)).log10();
        assert!(
            boost_185_vs_4k_db > 18.0,
            "expected strong 185 Hz mandibular warmth over 4 kHz skull roll-off, got {boost_185_vs_4k_db:.2} dB"
        );
        assert!(
            boost_520_vs_4k_db > 16.0,
            "expected strong 520 Hz cranial warmth over 4 kHz skull roll-off, got {boost_520_vs_4k_db:.2} dB"
        );

        // Verify SpatialRadiator::process_with_self_voice preserves exact air output at mix=0.
        let mut rad_plain = SpatialRadiator::new();
        let mut rad_mix = SpatialRadiator::new();
        let cfg = SpatialConfig::default();
        for n in 0..512 {
            let s = (TAU * 220.0 * (n as f32) / sr).sin();
            let input = TractRadiation {
                lip: s,
                throat: 0.1 * s,
                chest: 0.15 * s,
                ..TractRadiation::default()
            };
            let a = rad_plain.process(input, cfg, sr);
            let b = rad_mix.process_with_self_voice(input, cfg, 0.0, sr);
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn binaural_spatializer_produces_woodworth_itd_ild_symmetry_and_balance() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let render_stereo = |azimuth_deg: f32, distance_m: f32| -> (Vec<f32>, Vec<f32>) {
            let mut spat = BinauralSpatializer::new();
            let cfg = BinauralConfig {
                azimuth_deg,
                elevation_deg: 0.0,
                distance_m,
                head_turn_deg: 0.0,
                self_voice_mix: 0.0,
                proximity_enable: false,
            };
            let mut rng = Rng::new(4242);
            let mut left = Vec::with_capacity(4096);
            let mut right = Vec::with_capacity(4096);
            for n in 0..4096 {
                // Broadband voice-like impulse + noise signal for unambiguous ITD cross-correlation.
                let pulse = if n % 320 == 120 { 1.0 } else { 0.0 };
                let s = 0.65 * pulse + 0.35 * rng.next_bipolar();
                let [l, r] = spat.process(
                    TractRadiation {
                        lip: s,
                        throat: 0.08 * s,
                        chest: 0.08 * s,
                        ..TractRadiation::default()
                    },
                    cfg,
                    sr,
                );
                assert!(l.is_finite() && r.is_finite());
                left.push(l);
                right.push(r);
            }
            (left, right)
        };

        let rms = |buf: &[f32]| -> f32 {
            let slice = &buf[512..];
            (slice.iter().map(|&v| v * v).sum::<f32>() / (slice.len() as f32)).sqrt()
        };

        // Positive lag means `b` arrives `lag` samples AFTER `a` (so `a` is strictly earlier).
        let xcorr_lag = |a: &[f32], b: &[f32]| -> isize {
            let mut best_lag = 0_isize;
            let mut best_val = f32::NEG_INFINITY;
            for lag in -64_isize..=64_isize {
                let mut acc = 0.0_f32;
                for (idx, &av) in a.iter().enumerate().take(a.len() - 64).skip(512) {
                    let j = idx.wrapping_add_signed(lag);
                    acc += av * b[j];
                }
                if acc > best_val {
                    best_val = acc;
                    best_lag = lag;
                }
            }
            best_lag
        };

        // -90° (listener's left): Left ear strictly louder AND earlier (positive lag of R after L).
        let (l_neg, r_neg) = render_stereo(-90.0, 0.45);
        let left_rms_neg = rms(&l_neg);
        let right_rms_neg = rms(&r_neg);
        let lag_neg = xcorr_lag(&l_neg, &r_neg);
        assert!(
            left_rms_neg > right_rms_neg * 2.0,
            "expected Left ear strictly louder at -90°: L={left_rms_neg}, R={right_rms_neg}"
        );
        assert!(
            (22..=36).contains(&lag_neg),
            "expected Woodworth ITD ~29 samples (Right lagging Left) at -90°, got lag={lag_neg}"
        );

        // +90° (listener's right): mirror symmetric to -90°.
        let (l_pos, r_pos) = render_stereo(90.0, 0.45);
        let left_rms_pos = rms(&l_pos);
        let right_rms_pos = rms(&r_pos);
        let lag_pos = xcorr_lag(&l_pos, &r_pos);
        assert!(
            right_rms_pos > left_rms_pos * 2.0,
            "expected Right ear strictly louder at +90°: L={left_rms_pos}, R={right_rms_pos}"
        );
        assert_eq!(
            lag_pos, -lag_neg,
            "expected exact ITD symmetry between -90° ({lag_neg}) and +90° ({lag_pos})"
        );
        assert!(
            (left_rms_neg - right_rms_pos).abs() < 1e-4
                && (right_rms_neg - left_rms_pos).abs() < 1e-4,
            "expected symmetric ILD between -90° and +90°"
        );

        // 0° (straight ahead): balanced L ≈ R and zero ITD.
        let (l_zero, r_zero) = render_stereo(0.0, 0.45);
        assert!(
            (rms(&l_zero) - rms(&r_zero)).abs() < 1e-5,
            "expected balanced L ≈ R at 0°: L={}, R={}",
            rms(&l_zero),
            rms(&r_zero)
        );
        assert_eq!(xcorr_lag(&l_zero, &r_zero), 0);

        // Near-field (< 0.5 m) exhibits stronger ILD than far field (> 1.0 m).
        let (l_near, r_near) = render_stereo(-90.0, 0.14);
        let (l_far, r_far) = render_stereo(-90.0, 1.50);
        let ild_near_db = 20.0 * (rms(&l_near) / rms(&r_near).max(1e-9)).log10();
        let ild_far_db = 20.0 * (rms(&l_far) / rms(&r_far).max(1e-9)).log10();
        assert!(
            ild_near_db > ild_far_db + 1.5,
            "expected stronger near-field ILD: near={ild_near_db:.2} dB vs far={ild_far_db:.2} dB"
        );
    }

    #[test]
    fn binaural_self_voice_mix_produces_finite_diotic_warm_low_mid_output() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_diotic = |freq_hz: f32| -> (f32, f32, f32) {
            let mut spat = BinauralSpatializer::new();
            let cfg = BinauralConfig {
                azimuth_deg: -75.0,
                elevation_deg: 15.0,
                distance_m: 0.45,
                head_turn_deg: 0.0,
                self_voice_mix: 1.0,
                proximity_enable: true,
            };
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let mut max_lr_diff = 0.0_f32;
            for n in 0..4096 {
                let s = (TAU * freq_hz * (n as f32) / sr).sin();
                let [l, r] = spat.process(
                    TractRadiation {
                        lip: s,
                        throat: 0.35 * s,
                        chest: 0.25 * s,
                        ..TractRadiation::default()
                    },
                    cfg,
                    sr,
                );
                assert!(l.is_finite() && r.is_finite());
                max_lr_diff = max_lr_diff.max((l - r).abs());
                if n >= 1024 {
                    sum_l += l * l;
                    sum_r += r * r;
                }
            }
            (
                (sum_l / 3072.0).sqrt(),
                (sum_r / 3072.0).sqrt(),
                max_lr_diff,
            )
        };

        let (low_l, low_r, diff_low) = measure_diotic(220.0);
        let (high_l, high_r, diff_high) = measure_diotic(4200.0);

        assert!(
            diff_low < 1e-6 && diff_high < 1e-6,
            "expected strictly diotic (zero ITD/ILD) output at self_voice_mix=1.0: diff_low={diff_low}, diff_high={diff_high}"
        );
        assert!(
            low_l > high_l * 6.0 && low_r > high_r * 6.0,
            "expected warm low-mid self-voice output over 4.2 kHz highs: low={low_l}, high={high_l}"
        );
    }

    #[test]
    fn mic_profile_flat_reference_is_bit_exact_identity() {
        let mut filter = MicProfileFilter::new();
        let probes: [f32; 9] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.123_456_79,
            -0.987_654_3,
            1.0e-30,
            -4.2e-12,
            0.5,
        ];
        for sr in [44_100.0_f32, 48_000.0, 96_000.0] {
            for &sample in &probes {
                let out = filter.process(sample, MicProfile::FlatReference, sr);
                assert_eq!(
                    out.to_bits(),
                    sample.to_bits(),
                    "FlatReference must be bit-exact identity for {sample} at {sr} Hz"
                );
            }
        }
    }

    #[test]
    fn mic_profile_studio_voicings_have_distinct_finite_responses_and_room_tail() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_sine_rms = |profile: MicProfile, freq_hz: f32| -> f32 {
            let mut filter = MicProfileFilter::new();
            let mut sq_sum = 0.0_f64;
            for n in 0..4_096 {
                let x = (TAU * freq_hz * (n as f32) / sr).sin();
                let y = filter.process(x, profile, sr);
                assert!(
                    y.is_finite() && y.abs() < 3.0,
                    "{profile:?} produced non-finite or unbounded output {y} at {freq_hz} Hz"
                );
                if n >= 1_024 {
                    sq_sum += f64::from(y) * f64::from(y);
                }
            }
            (sq_sum / 3_072.0).sqrt() as f32
        };

        // Verify all 4 studio mic profiles stay bounded across low, mid, and high probes.
        for &profile in MicProfile::all() {
            let r110 = measure_sine_rms(profile, 110.0);
            let r1k = measure_sine_rms(profile, 1_000.0);
            let r6k = measure_sine_rms(profile, 6_200.0);
            assert!(
                r110 > 0.2 && r1k > 0.2 && r6k > 0.2,
                "{profile:?} had unexpected silence: 110Hz={r110}, 1kHz={r1k}, 6.2kHz={r6k}"
            );
        }

        // BroadcastDynamic boosts 110 Hz proximity warmth relative to FlatReference.
        let flat_110 = measure_sine_rms(MicProfile::FlatReference, 110.0);
        let broadcast_110 = measure_sine_rms(MicProfile::BroadcastDynamic, 110.0);
        let broadcast_boost_db = 20.0 * (broadcast_110 / flat_110.max(1e-9)).log10();
        assert!(
            broadcast_boost_db > 1.2,
            "expected BroadcastDynamic 110 Hz proximity boost > 1.2 dB vs FlatReference, got {broadcast_boost_db:+.2} dB"
        );

        // CloseIntimate gently attenuates 6.2 kHz sibilant region relative to StudioCondenser.
        let condenser_6k2 = measure_sine_rms(MicProfile::StudioCondenser, 6_200.0);
        let intimate_6k2 = measure_sine_rms(MicProfile::CloseIntimate, 6_200.0);
        let deess_delta_db = 20.0 * (intimate_6k2 / condenser_6k2.max(1e-9)).log10();
        assert!(
            deess_delta_db < -1.5,
            "expected CloseIntimate to attenuate 6.2 kHz vs StudioCondenser by > 1.5 dB, got {deess_delta_db:+.2} dB"
        );

        // StageRoom adds measurable 11–37 ms early-reflection impulse tail, while CloseIntimate has none.
        let mut stage = MicProfileFilter::new();
        let mut intimate = MicProfileFilter::new();
        let mut stage_tail = 0.0_f64;
        let mut intimate_tail = 0.0_f64;
        let tail_start = (sr * 0.010).round() as usize;
        let tail_end = (sr * 0.045).round() as usize;
        for n in 0..tail_end {
            let imp = if n == 0 { 1.0_f32 } else { 0.0_f32 };
            let ys = stage.process(imp, MicProfile::StageRoom, sr);
            let yi = intimate.process(imp, MicProfile::CloseIntimate, sr);
            assert!(ys.is_finite() && yi.is_finite());
            if n >= tail_start {
                stage_tail += f64::from(ys) * f64::from(ys);
                intimate_tail += f64::from(yi) * f64::from(yi);
            }
        }
        assert!(
            stage_tail > 1e-4,
            "expected measurable StageRoom early-reflection tail energy > 1e-4, got {stage_tail:.6e}"
        );
        assert!(
            intimate_tail < 1e-6,
            "expected CloseIntimate to have near-zero room tail, got {intimate_tail:.6e}"
        );

        // Reset clears filter state cleanly.
        stage.reset();
        let silent = stage.process(0.0, MicProfile::StageRoom, sr);
        assert!(silent.abs() < 1e-9, "expected zero output after reset, got {silent}");
    }

    #[test]
    fn mic_profile_studio_proximity_and_anti_reed_calibration() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let gain_db_vs_flat = |profile: MicProfile, freq_hz: f32| -> f32 {
            let mut filter = MicProfileFilter::new();
            let mut flat_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            for n in 0..4_096 {
                let x = (TAU * freq_hz * (n as f32) / sr).sin();
                let y = filter.process(x, profile, sr);
                if n >= 1_024 {
                    flat_sq += f64::from(x) * f64::from(x);
                    out_sq += f64::from(y) * f64::from(y);
                }
            }
            (10.0 * (out_sq.max(1e-24) / flat_sq.max(1e-24)).log10()) as f32
        };

        // StudioCondenser: 92 Hz studio HPF cuts 55 Hz rumble, 1.55 kHz vocal body fill,
        // gentle 2.55 kHz anti-ring polish, and +2.0 dB 4.0 kHz studio air shelf.
        let cond_sub = gain_db_vs_flat(MicProfile::StudioCondenser, 55.0);
        let cond_mid = gain_db_vs_flat(MicProfile::StudioCondenser, 1_550.0);
        let cond_ring = gain_db_vs_flat(MicProfile::StudioCondenser, 2_550.0);
        let cond_air = gain_db_vs_flat(MicProfile::StudioCondenser, 5_000.0);
        assert!(
            cond_sub < -6.0 && cond_mid > 1.2 && cond_ring < cond_mid - 1.5 && cond_air > 1.2,
            "StudioCondenser contour mismatch: 55Hz={cond_sub:+.2}, 1.55kHz={cond_mid:+.2}, 2.55kHz={cond_ring:+.2}, 5kHz={cond_air:+.2}"
        );

        // BroadcastDynamic: 70 Hz HPF + 165 Hz proximity warmth (warm at 135 Hz), 1.55 kHz body
        // fill, 2.55 kHz anti-ring polish, and +2.4 dB 4.1 kHz broadcast air.
        let bcast_low = gain_db_vs_flat(MicProfile::BroadcastDynamic, 135.0);
        let bcast_mid = gain_db_vs_flat(MicProfile::BroadcastDynamic, 1_550.0);
        let bcast_ring = gain_db_vs_flat(MicProfile::BroadcastDynamic, 2_550.0);
        let bcast_pres = gain_db_vs_flat(MicProfile::BroadcastDynamic, 5_000.0);
        assert!(
            bcast_low > 0.4
                && bcast_mid > 1.0
                && bcast_ring < bcast_mid - 1.2
                && bcast_pres > 1.4,
            "BroadcastDynamic contour mismatch: 135Hz={bcast_low:+.2}, 1.55kHz={bcast_mid:+.2}, 2.55kHz={bcast_ring:+.2}, 5kHz={bcast_pres:+.2}"
        );

        // CloseIntimate: lush close-mic low warmth (110 Hz) and silky 5.8 kHz de-ess attenuation.
        let close_low = gain_db_vs_flat(MicProfile::CloseIntimate, 110.0);
        let bcast_110 = gain_db_vs_flat(MicProfile::BroadcastDynamic, 110.0);
        let close_sibilance = gain_db_vs_flat(MicProfile::CloseIntimate, 5_800.0);
        assert!(
            close_low > bcast_110 + 0.5 && close_sibilance < -1.8,
            "CloseIntimate must warm 110 Hz above BroadcastDynamic and dip 5.8 kHz: 110Hz={close_low:+.2}, bcast110={bcast_110:+.2}, 5.8kHz={close_sibilance:+.2}"
        );
    }

    #[test]
    fn mic_profile_studio_and_broadcast_emit_warm_short_booth_reflections() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_tail = |profile: MicProfile, start_s: f32, end_s: f32| -> f64 {
            let mut filter = MicProfileFilter::new();
            let start = (sr * start_s).round() as usize;
            let end = (sr * end_s).round() as usize;
            let mut energy = 0.0_f64;
            for n in 0..end {
                let imp = if n == 0 { 1.0_f32 } else { 0.0_f32 };
                let y = filter.process(imp, profile, sr);
                assert!(
                    y.is_finite() && y.abs() < 2.0,
                    "{profile:?} emitted unsafe impulse sample {y} at n={n}"
                );
                if n >= start {
                    energy += f64::from(y) * f64::from(y);
                }
            }
            energy
        };

        // Warm vocal-booth early reflections (6–20 ms) glue StudioCondenser & BroadcastDynamic
        // into a physical acoustic space while staying tighter than StageRoom and silent on CloseIntimate.
        let cond_er = measure_tail(MicProfile::StudioCondenser, 0.006, 0.020);
        let bcast_er = measure_tail(MicProfile::BroadcastDynamic, 0.006, 0.020);
        let close_er = measure_tail(MicProfile::CloseIntimate, 0.006, 0.020);
        let stage_er = measure_tail(MicProfile::StageRoom, 0.010, 0.045);
        assert!(
            cond_er > 6.0e-5 && bcast_er > 2.5e-5 && cond_er > bcast_er && cond_er < stage_er,
            "expected ordered vocal-booth ER energy (broadcast < studio < stage): bcast={bcast_er:.3e}, studio={cond_er:.3e}, stage={stage_er:.3e}"
        );
        assert!(
            bcast_er > close_er * 5.0,
            "BroadcastDynamic booth reflections must clearly exceed dry CloseIntimate: bcast={bcast_er:.3e}, close={close_er:.3e}"
        );

        // Tight vocal booth decays cleanly before 22 ms (no long room tail).
        let cond_late = measure_tail(MicProfile::StudioCondenser, 0.022, 0.045);
        let bcast_late = measure_tail(MicProfile::BroadcastDynamic, 0.022, 0.045);
        assert!(
            cond_late < 1e-6 && bcast_late < 1e-6,
            "studio & broadcast vocal booths must settle before 22 ms: studio={cond_late:.3e}, bcast={bcast_late:.3e}"
        );

        // Sample-rate stability across 44.1 / 48 / 96 kHz.
        for rate in [44_100.0_f32, 48_000.0, 96_000.0] {
            for profile in [MicProfile::StudioCondenser, MicProfile::BroadcastDynamic] {
                let mut filter = MicProfileFilter::new();
                let n_samp = (rate * 0.025).round() as usize;
                for n in 0..n_samp {
                    let imp = if n == 0 { 1.0_f32 } else { 0.0_f32 };
                    let y = filter.process(imp, profile, rate);
                    assert!(
                        y.is_finite() && y.abs() < 2.0,
                        "{profile:?} unstable at {rate} Hz: {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn mic_profile_schroeder_diffused_booth_field_is_smooth_and_strictly_ordered() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let run_ir = |profile: MicProfile, len: usize| -> (MicProfileFilter, Vec<f32>) {
            let mut filter = MicProfileFilter::new();
            let mut ir = Vec::with_capacity(len);
            // Zero-DC dipole excitation `[+1, -1]` suppresses sub-100 Hz HPF ringing so the
            // 6..45 ms energy window isolates true diffused early-reflection tail energy.
            for n in 0..len {
                let imp = match n {
                    0 => 1.0_f32,
                    1 => -1.0_f32,
                    _ => 0.0_f32,
                };
                let y = filter.process(imp, profile, sr);
                assert!(y.is_finite() && y.abs() < 2.5);
                ir.push(y);
            }
            (filter, ir)
        };

        let n_total = (sr * 0.050).round() as usize;
        let (close_f, close_ir) = run_ir(MicProfile::CloseIntimate, n_total);
        let (bcast_f, bcast_ir) = run_ir(MicProfile::BroadcastDynamic, n_total);
        let (mut studio_f, studio_ir) = run_ir(MicProfile::StudioCondenser, n_total);
        let (stage_f, stage_ir) = run_ir(MicProfile::StageRoom, n_total);

        // 1. Strict wet ER configuration ordering: CloseIntimate (0) < BroadcastDynamic < StudioCondenser < StageRoom.
        assert_eq!(close_f.er_wet.to_bits(), 0.0_f64.to_bits());
        assert_eq!(close_f.er_tap_count, 0);
        assert!(
            bcast_f.er_wet > 0.0
                && bcast_f.er_wet < studio_f.er_wet
                && studio_f.er_wet < stage_f.er_wet,
            "expected strict ER wet ordering: bcast={}, studio={}, stage={}",
            bcast_f.er_wet,
            studio_f.er_wet,
            stage_f.er_wet
        );

        let energy_window = |ir: &[f32], start_s: f32, end_s: f32| -> f64 {
            let a = (sr * start_s).round() as usize;
            let b = ((sr * end_s).round() as usize).min(ir.len());
            ir[a..b]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum()
        };
        let e_close = energy_window(&close_ir, 0.008, 0.045);
        let e_bcast = energy_window(&bcast_ir, 0.008, 0.045);
        let e_studio = energy_window(&studio_ir, 0.008, 0.045);
        let e_stage = energy_window(&stage_ir, 0.008, 0.045);
        assert!(
            e_close < 1e-6 && e_close * 100.0 < e_bcast && e_bcast < e_studio && e_studio < e_stage,
            "expected strict ER tail energy ordering (CloseIntimate < BroadcastDynamic < StudioCondenser < StageRoom): close={e_close:.3e}, bcast={e_bcast:.3e}, studio={e_studio:.3e}, stage={e_stage:.3e}"
        );

        // 2. Two-stage Schroeder diffusion fills 1 ms bins continuously across 5..19 ms with no dry comb gaps.
        let mut bin_energies = [0.0_f64; 14];
        for (idx, slot) in bin_energies.iter_mut().enumerate() {
            let t0 = 0.005 + (idx as f32) * 0.001;
            *slot = energy_window(&studio_ir, t0, t0 + 0.001);
        }
        let max_bin = bin_energies.iter().copied().fold(0.0_f64, f64::max);
        let active_bins = bin_energies
            .iter()
            .filter(|&&e| e > max_bin * 1e-4)
            .count();
        assert!(
            max_bin > 1e-6 && active_bins >= 12,
            "Schroeder-diffused StudioCondenser ER tail must smoothly fill >= 12/14 1 ms bins across 5..19 ms: active={active_bins}, max_bin={max_bin:.3e}"
        );

        // 3. Reset clears both Schroeder allpass delay lines cleanly.
        studio_f.reset();
        assert!(studio_f.er_ap1_buf.iter().all(|s| s.to_bits() == 0.0_f32.to_bits()));
        assert!(studio_f.er_ap2_buf.iter().all(|s| s.to_bits() == 0.0_f32.to_bits()));
        let zero_out = studio_f.process(0.0, MicProfile::StudioCondenser, sr);
        assert_eq!(zero_out.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn oral_micro_hydration_modulates_meniscus_spectrum_and_dry_double_snap() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let run_lip_click = |hydration: f32| -> Vec<f32> {
            let mut micro = OralMicroAcoustics::new();
            let mut rng = Rng::new(777);
            micro.trigger_lip_part();
            (0..320)
                .map(|_| micro.process_with_hydration(false, 0.10, hydration, &mut rng, sr))
                .collect()
        };

        let wet = run_lip_click(0.85);
        let dry = run_lip_click(0.20);

        let split_1_8ms = (sr * 0.001_80).round() as usize;
        let end_6ms = (sr * 0.006_00).ceil() as usize;

        let energy = |slice: &[f32]| -> f32 { slice.iter().map(|&v| v * v).sum() };
        let spectral_centroid_hz = |slice: &[f32]| -> f32 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for step in 0..25 {
                let freq = 1_500.0 + f64::from(step) * 160.0;
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (n, &sample) in slice.iter().enumerate() {
                    let ang = std::f64::consts::TAU * freq * (n as f64) / f64::from(sr);
                    let (s, c) = ang.sin_cos();
                    re += f64::from(sample) * c;
                    im -= f64::from(sample) * s;
                }
                let pwr = re * re + im * im;
                num += freq * pwr;
                den += pwr;
            }
            (num / den.max(1e-24)) as f32
        };

        let wet_early = energy(&wet[..split_1_8ms]);
        let wet_stage2 = energy(&wet[split_1_8ms..end_6ms]);
        let dry_early = energy(&dry[..split_1_8ms]);
        let dry_stage2 = energy(&dry[split_1_8ms..end_6ms]);
        let wet_peak = wet.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));

        // Healthy hydration stays subtle (< -40 dB) and finishes strictly after 6 ms.
        assert!(
            wet_early > 1e-6 && wet_peak < 0.01,
            "wet meniscus out of range: e={wet_early:.3e}, peak={wet_peak:.4}"
        );
        assert!(energy(&wet[end_6ms + 2..]) < 1e-12);
        assert!(energy(&dry[end_6ms + 2..]) < 1e-12);

        // Parched hydration (< 0.45) produces a brighter meniscus and prominent 2nd sticky snap.
        let wet_stage2_ratio = wet_stage2 / wet_early.max(1e-12);
        let dry_stage2_ratio = dry_stage2 / dry_early.max(1e-12);
        assert!(
            dry_stage2_ratio > wet_stage2_ratio * 2.5,
            "expected dry 2-stage sticky meniscus snap after 1.8 ms: dry_ratio={dry_stage2_ratio:.3}, wet_ratio={wet_stage2_ratio:.3}"
        );
        let wet_centroid = spectral_centroid_hz(&wet[..end_6ms]);
        let dry_centroid = spectral_centroid_hz(&dry[..end_6ms]);
        assert!(
            dry_centroid > wet_centroid + 600.0,
            "expected dry mouth click to shift brighter (~3.6 kHz vs ~2.4 kHz): dry={dry_centroid:.0} Hz, wet={wet_centroid:.0} Hz"
        );
    }

    #[test]
    fn oral_micro_two_stage_inhalation_shapes_pharyngeal_and_turbinate_airflow() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut micro = OralMicroAcoustics::new();
        let mut rng = Rng::new(9_001);
        micro.trigger_inhalation(0.28);

        let total = (sr * 0.36).round() as usize;
        let active_end = (sr * 0.28).round() as usize;
        let mut buf = Vec::with_capacity(total);
        for _ in 0..total {
            let s = micro.process_breath_stage(false, 0.22, &mut rng, sr);
            assert!(s.is_finite() && s.abs() < 0.05);
            buf.push(s);
        }

        let active_energy: f32 = buf[..active_end].iter().map(|&v| v * v).sum();
        let after_energy: f32 = buf[active_end + 16..].iter().map(|&v| v * v).sum();
        assert!(
            active_energy > 1e-4,
            "expected audible 2-stage inhalation energy, got {active_energy:.3e}"
        );
        assert!(
            after_energy < 1e-12,
            "expected inhalation to end cleanly after duration, got {after_energy:.3e}"
        );

        // Average DFT power across 5-point neighborhoods around 680 Hz, 1900 Hz, and 7000 Hz.
        let band_avg_power = |freqs: &[f32]| -> f64 {
            let mut sum = 0.0_f64;
            for &freq_hz in freqs {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (n, &sample) in buf[..active_end].iter().enumerate() {
                    let ang =
                        std::f64::consts::TAU * f64::from(freq_hz) * (n as f64) / f64::from(sr);
                    let (s, c) = ang.sin_cos();
                    re += f64::from(sample) * c;
                    im -= f64::from(sample) * s;
                }
                sum += re * re + im * im;
            }
            sum / (freqs.len() as f64)
        };

        let p_680 = band_avg_power(&[620.0, 650.0, 680.0, 710.0, 740.0]);
        let p_1900 = band_avg_power(&[1_750.0, 1_825.0, 1_900.0, 1_975.0, 2_050.0]);
        let p_7000 = band_avg_power(&[6_600.0, 6_800.0, 7_000.0, 7_200.0, 7_400.0]);
        assert!(
            p_680 > p_7000 * 10.0 && p_1900 > p_7000 * 3.0,
            "expected warm 680 Hz pharyngeal & 1.9 kHz turbinate bands above 7 kHz: 680Hz={p_680:.3e}, 1900Hz={p_1900:.3e}, 7kHz={p_7000:.3e}"
        );
    }

    #[test]
    fn head_motion_model_bounds_and_emphasis_coupled_lean_nod() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut idle_motion = HeadMotionModel::new();
        let mut active_motion = HeadMotionModel::new();
        let mut max_dist = 0.0_f32;
        let mut max_yaw = 0.0_f32;
        let mut max_pitch = 0.0_f32;
        let mut max_roll = 0.0_f32;
        let mut min_lean_delta = 0.0_f32;
        let mut min_pitch_delta = 0.0_f32;

        let total_samples = (sr * 3.0).round() as usize;
        let burst_start = (sr * 0.20).round() as usize;
        let burst_end = (sr * 0.55).round() as usize;
        for n in 0..total_samples {
            let p_idle = idle_motion.step(0.0, 1.0, sr);
            let speech = if (burst_start..burst_end).contains(&n) {
                0.80
            } else {
                0.0
            };
            let p_act = active_motion.step(speech, 1.0, sr);

            for pose in [p_idle, p_act] {
                assert!(
                    pose.distance_delta_m.is_finite() && pose.distance_delta_m.abs() <= 0.014 + 1e-6
                );
                assert!(pose.yaw_deg.is_finite() && pose.yaw_deg.abs() <= 3.8 + 1e-5);
                assert!(pose.pitch_deg.is_finite() && pose.pitch_deg.abs() <= 2.5 + 1e-5);
                assert!(pose.roll_deg.is_finite() && pose.roll_deg.abs() <= 1.4 + 1e-5);
                assert!((0.000_80..=0.001_40).contains(&pose.reflection_delay_s));
            }
            max_dist = max_dist.max(p_act.distance_delta_m.abs());
            max_yaw = max_yaw.max(p_act.yaw_deg.abs());
            max_pitch = max_pitch.max(p_act.pitch_deg.abs());
            max_roll = max_roll.max(p_act.roll_deg.abs());

            if (burst_start..burst_end).contains(&n) {
                min_lean_delta = min_lean_delta.min(p_act.distance_delta_m - p_idle.distance_delta_m);
                min_pitch_delta = min_pitch_delta.min(p_act.pitch_deg - p_idle.pitch_deg);
            }
        }
        assert!(max_dist > 0.008 && max_yaw > 2.0 && max_pitch > 1.0 && max_roll > 0.8);
        assert!(
            min_lean_delta < -0.001 && min_pitch_delta < -0.5,
            "expected stressed syllable to nudge forward & nod down: lean={min_lean_delta:.5} m, pitch={min_pitch_delta:.3} deg"
        );
    }

    #[test]
    fn spatial_radiator_head_motion_modulates_near_field_and_is_bit_exact_at_zero_depth() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;

        // Default SpatialRadiator has head_motion_depth = 0.0 and stays bit-exact invariant.
        let mut rad_default = SpatialRadiator::new();
        let mut rad_explicit_zero = SpatialRadiator::new();
        rad_explicit_zero.set_head_motion_depth(0.0);
        assert_eq!(rad_default.head_motion_depth().to_bits(), 0.0_f32.to_bits());
        let cfg = SpatialConfig {
            head_angle_deg: 25.0,
            mic_distance_m: 0.14,
            proximity_enable: true,
            oral_micro_transients: false,
        };
        for n in 0..1_024 {
            let s = (TAU * 180.0 * (n as f32) / sr).sin();
            let input = TractRadiation {
                lip: s,
                throat: 0.15 * s,
                chest: 0.10 * s,
                ..TractRadiation::default()
            };
            let a = rad_default.process_with_self_voice(input, cfg, 0.2, sr);
            let b = rad_explicit_zero.process_with_self_voice(input, cfg, 0.2, sr);
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Dynamic head motion modulates near-field proximity & HF directivity without gain blowup.
        let mut rad_static = SpatialRadiator::new();
        let mut rad_live = SpatialRadiator::new();
        rad_live.set_head_motion_depth(0.75);
        let close_cfg = SpatialConfig {
            head_angle_deg: 0.0,
            mic_distance_m: 0.12,
            proximity_enable: true,
            oral_micro_transients: false,
        };
        let win = (sr * 0.10).round() as usize;
        let mut static_min = f32::INFINITY;
        let mut static_max = 0.0_f32;
        let mut live_min = f32::INFINITY;
        let mut live_max = 0.0_f32;
        let mut static_total = 0.0_f64;
        let mut live_total = 0.0_f64;

        for w in 0..24usize {
            let mut sq_s = 0.0_f64;
            let mut sq_l = 0.0_f64;
            for k in 0..win {
                let t = ((w * win + k) as f32) / sr;
                let sig = 0.65 * (TAU * 130.0 * t).sin() + 0.35 * (TAU * 5_200.0 * t).sin();
                let rad = TractRadiation {
                    lip: sig,
                    throat: 0.1 * sig,
                    ..TractRadiation::default()
                };
                let ys = rad_static.process_with_self_voice(rad, close_cfg, 0.0, sr);
                let yl = rad_live.process_with_self_voice(rad, close_cfg, 0.0, sr);
                assert!(ys.is_finite() && yl.is_finite());
                sq_s += f64::from(ys) * f64::from(ys);
                sq_l += f64::from(yl) * f64::from(yl);
            }
            if w >= 2 {
                let rms_s = (sq_s / (win as f64)).sqrt() as f32;
                let rms_l = (sq_l / (win as f64)).sqrt() as f32;
                static_min = static_min.min(rms_s);
                static_max = static_max.max(rms_s);
                live_min = live_min.min(rms_l);
                live_max = live_max.max(rms_l);
                static_total += sq_s;
                live_total += sq_l;
            }
        }
        let static_span = static_max - static_min;
        let live_span = live_max - live_min;
        assert!(
            live_span > static_span + 0.006,
            "expected dynamic head sway to modulate near-field envelope smoothly: live_span={live_span:.4}, static_span={static_span:.4}"
        );
        let ratio = (live_total / static_total.max(1e-12)).sqrt();
        assert!(
            (0.90..=1.10).contains(&ratio),
            "dynamic head motion must stay gain-neutral without comb blowup: ratio={ratio:.4}"
        );
    }

    #[test]
    fn mic_profile_open_studio_presence_avoids_boxy_mid_honk_and_uses_4_to_14ms_booth_taps() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let gain_db_vs_flat = |profile: MicProfile, freq_hz: f32| -> f32 {
            let mut filter = MicProfileFilter::new();
            let mut flat_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            for n in 0..4_096 {
                let x = (TAU * freq_hz * (n as f32) / sr).sin();
                let y = filter.process(x, profile, sr);
                if n >= 1_024 {
                    flat_sq += f64::from(x) * f64::from(x);
                    out_sq += f64::from(y) * f64::from(y);
                }
            }
            (10.0 * (out_sq.max(1e-24) / flat_sq.max(1e-24)).log10()) as f32
        };

        for profile in [MicProfile::StudioCondenser, MicProfile::BroadcastDynamic] {
            let g_150 = gain_db_vs_flat(profile, 150.0);
            let g_720 = gain_db_vs_flat(profile, 720.0);
            let g_4500 = gain_db_vs_flat(profile, 4_500.0);

            assert!(
                g_720 < -0.3,
                "{profile:?} must avoid 600–1000 Hz nasal/boxy honk (720 Hz={g_720:+.2} dB)"
            );
            assert!(
                (0.3..=2.4).contains(&g_150),
                "{profile:?} 150 Hz chest proximity must be warm yet controlled without boominess: {g_150:+.2} dB"
            );
            assert!(
                g_4500 > 1.2 && g_4500 < 3.5,
                "{profile:?} 4.5 kHz studio presence must be open and silky: {g_4500:+.2} dB"
            );

            let mut f = MicProfileFilter::new();
            let _ = f.process(0.0, profile, sr);
            assert!(f.er_tap_count >= 4);
            for &delay_smp in &f.er_tap_delays[..f.er_tap_count] {
                let delay_ms = (delay_smp as f32) * 1_000.0 / sr;
                assert!(
                    (4.0..=14.0).contains(&delay_ms),
                    "{profile:?} early reflection tap {delay_ms:.2} ms must lie within 4–14 ms treated-booth window"
                );
            }
        }
    }
}
