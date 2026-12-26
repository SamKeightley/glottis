//! 1D branched Kelly–Lochbaum vocal-tract waveguide (pharynx + oral + nasal branch)
//! with soft-tissue wall losses, physically balanced flanged-piston lip/nostril radiation,
//! in-tract aeroacoustic dipole turbulence, gas-medium scaling, and 4-radiator decomposition.

use std::f32::consts::TAU;

use crate::profile::WallMaterial;
use crate::rng::Rng;

/// Default number of oral+pharynx waveguide segments (44 segments ≈ 17.5 cm at 44.1 kHz).
pub const DEFAULT_TRACT_SEGMENTS: usize = crate::area_tables::MRI_SEGMENTS;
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
const PIRIFORM_NOTCH_DB: f32 = -6.0;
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
const WALL_RAD_MIX: f32 = 0.000_45;
/// Pharynx waveguide segment index tapped for external neck/cheek wall radiation.
const WALL_RAD_TAP_INDEX: usize = 8;
/// Normalization gain on the Flanagan baffled-piston radiation filter output so internal levels
/// match downstream wall radiation, consonant turbulence, and RMS leveling cleanly.
const FLANAGAN_RAD_GAIN: f32 = 0.48;
/// Flanagan radiation zero frequency (Hz): pure +6 dB/oct acoustic radiation lift from ~20 Hz
/// (eliminates unnatural F0 sub-bass boom while preserving warm chest fundamentals).
const FLANAGAN_ZERO_HZ: f32 = 20.0;
/// Flanagan radiation saturation pole frequency (Hz): physical baffled-piston lip radiation
/// (`ka ≈ 1` for a ~1.1–1.4 cm mouth aperture), lifting F1/F2/F3 at +6 dB/oct up to ~3.8 kHz.
const FLANAGAN_POLE_HZ: f32 = 3800.0;
/// Frequency-dependent Flanagan lip reflection low-pass cutoff (Hz) inside the waveguide loop:
/// models physical lip radiation resistance (`R_r ∝ (ka)^2`) so F1/F2/F3 stay crisp and sharp
/// (`B1≈75 Hz, B2≈95 Hz, B3≈135 Hz`) while damping harsh >5 kHz digital pipe ringing.
const LIP_REFL_LPF_HZ: f32 = 5200.0;
/// Voiced soft-tissue yielding-wall low-pass cutoff (Hz) (4-pole Butterworth).
const TRACT_VOICED_LPF_HZ: f32 = 6800.0;
/// Mucosal high-frequency damping cutoff (Hz) on the nasal cavity branch.
const NASAL_LPF_HZ: f32 = 4200.0;
/// Direct lip-edge consonant turbulence amplitude scaling.
const DIRECT_NOISE_GAIN: f32 = 0.042;
/// In-tract dipole consonant turbulence amplitude scaling (injected directly inside waveguide).
const IN_TRACT_DIPOLE_GAIN: f32 = 0.185;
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
/// Number of segments in the branching subglottal trachea and bronchi waveguide
/// (42 segments ≈ 16.7 cm at 2× 44.1 kHz oversampling).
const SUBGLOTTAL_SEGMENTS: usize = 42;
/// Per-hop acoustic damping factor along the subglottal trachea and bronchi.
const SUBGLOTTAL_DAMP: f32 = 0.985;
/// Spongy bronchial termination reflection coefficient at the lower end of the subglottal tube.
const SUBGLOTTAL_BRONCHI_REFLECTION: f32 = -0.45;
/// Low-pass cutoff frequency (Hz) for external subglottal tracheal chest radiation.
const SUBGLOTTAL_CHEST_LPF_HZ: f32 = 450.0;
/// Default instantaneous glottal open area (cm²) used for dynamic subglottal coupling.
const DEFAULT_GLOTTAL_AREA_CM2: f32 = 0.08;
/// Normalization scale mapping [`WallMaterial`] coupling into per-segment discrete shunt
/// admittance at nominal 2× 44.1 kHz oversampling (`88.2 kHz`).
const WALL_COUPLE_NORM: f32 = 0.08;
/// Nominal 2× oversampled waveguide rate (Hz) used to keep yielding-wall inductance invariant
/// across sample rates.
const NOMINAL_SUB_SR_HZ: f32 = NOMINAL_SAMPLE_RATE_HZ * 2.0;

/// Physical 2nd-order yielding-wall and acoustic metamaterial parameters derived from
/// [`WallMaterial`].
#[derive(Debug, Clone, Copy)]
struct WallMaterialParams {
    wall_freq_hz: f32,
    wall_q: f32,
    wall_coupling: f32,
    hf_reflect_scale: f32,
    resonance_mix: f32,
    throat_wall_mix: f32,
    secondary_ratio: f32,
    secondary_mix: f32,
    tertiary_ratio: f32,
    tertiary_mix: f32,
    damping_scale: f32,
}

const fn wall_material_params(material: WallMaterial) -> WallMaterialParams {
    match material {
        WallMaterial::LivingMucosa => WallMaterialParams {
            wall_freq_hz: 185.0,
            wall_q: 1.4,
            wall_coupling: 0.042,
            hf_reflect_scale: 1.0,
            resonance_mix: 0.0,
            throat_wall_mix: 0.0035,
            secondary_ratio: 0.0,
            secondary_mix: 0.0,
            tertiary_ratio: 0.0,
            tertiary_mix: 0.0,
            damping_scale: 1.0,
        },
        WallMaterial::SpruceCello => WallMaterialParams {
            wall_freq_hz: 265.0,
            wall_q: 9.5,
            wall_coupling: 0.085,
            hf_reflect_scale: 1.05,
            resonance_mix: 0.24,
            throat_wall_mix: 0.30,
            secondary_ratio: 2.0,
            secondary_mix: 0.035,
            tertiary_ratio: 5.20,
            tertiary_mix: 0.022,
            damping_scale: 0.82,
        },
        WallMaterial::BrassHorn => WallMaterialParams {
            wall_freq_hz: 820.0,
            wall_q: 7.5,
            wall_coupling: 0.095,
            hf_reflect_scale: 1.25,
            resonance_mix: 0.28,
            throat_wall_mix: 0.22,
            secondary_ratio: 2.15,
            secondary_mix: 0.045,
            tertiary_ratio: 3.68,
            tertiary_mix: 0.028,
            damping_scale: 0.65,
        },
        WallMaterial::WetStone => WallMaterialParams {
            wall_freq_hz: 145.0,
            wall_q: 11.0,
            wall_coupling: 0.070,
            hf_reflect_scale: 1.15,
            resonance_mix: 0.26,
            throat_wall_mix: 0.34,
            secondary_ratio: 2.55,
            secondary_mix: 0.040,
            tertiary_ratio: 5.10,
            tertiary_mix: 0.024,
            damping_scale: 0.68,
        },
        WallMaterial::CrystalGlass => WallMaterialParams {
            wall_freq_hz: 1480.0,
            wall_q: 14.0,
            wall_coupling: 0.085,
            hf_reflect_scale: 1.30,
            resonance_mix: 0.30,
            throat_wall_mix: 0.26,
            secondary_ratio: 2.32,
            secondary_mix: 0.050,
            tertiary_ratio: 3.18,
            tertiary_mix: 0.032,
            damping_scale: 0.60,
        },
        WallMaterial::InsectChitin => WallMaterialParams {
            wall_freq_hz: 640.0,
            wall_q: 6.5,
            wall_coupling: 0.080,
            hf_reflect_scale: 1.20,
            resonance_mix: 0.26,
            throat_wall_mix: 0.24,
            secondary_ratio: 2.25,
            secondary_mix: 0.042,
            tertiary_ratio: 4.45,
            tertiary_mix: 0.026,
            damping_scale: 0.78,
        },
    }
}

/// Builds the anatomical 42-segment subglottal trachea and carina/bronchi area profile (cm²):
/// starts at `2.4 cm²` immediately below the vocal folds, gently tapers along the trachea,
/// and widens across the mainstem carina bifurcation into the damped bronchi.
const fn subglottal_trachea_areas() -> [f32; SUBGLOTTAL_SEGMENTS] {
    let mut areas = [2.4_f32; SUBGLOTTAL_SEGMENTS];
    let mut i = 0;
    while i < SUBGLOTTAL_SEGMENTS {
        areas[i] = if i < 28 {
            2.40 + 0.15 * ((i as f32) / 27.0)
        } else if i < 35 {
            2.55 + 0.90 * (((i - 28) as f32) / 6.0)
        } else {
            3.45 + 1.15 * (((i - 35) as f32) / 6.0)
        };
        i += 1;
    }
    areas
}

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
    /// Per-segment 2nd-order yielding-wall oscillator velocity states (pressure-normalized).
    wall_vel: Vec<f32>,
    /// Per-segment 2nd-order yielding-wall oscillator displacement states (pressure-normalized).
    wall_disp: Vec<f32>,
    /// Secondary harmonic body modal filter for resonant acoustic metamaterial walls.
    wall_secondary_modal: BiquadBandpass,
    /// Tertiary dispersive upper-body modal filter for non-`LivingMucosa` metamaterial walls.
    wall_tertiary_modal: BiquadBandpass,
    /// Active acoustic wall material lining the vocal tract.
    wall_material: WallMaterial,
    /// Cached formant targets `[F1, F2, F3]` (Hz) for [`Self::step_sensitivity_locked`].
    locked_target_f: [f32; 3],
    /// Whether [`Self::locked_target_f`] has been initialized.
    locked_has_target: bool,
    /// Control-hop sample countdown before refreshing sensitivity locking.
    locked_countdown: u16,
    /// Target sensitivity-locked area profile (`cm²`) smoothly slewed into `areas` to avoid pops.
    locked_target_areas: Vec<f32>,
    /// Nasal mucosal congestion amount in `0.0..=1.0` (`0.0` = clear, `1.0` = severe head cold).
    nasal_congestion: f32,
    /// Instantaneous glottal open area in cm² (`0.0..=1.2`) for dynamic subglottal coupling.
    glottal_area_cm2: f32,
    /// Forward-traveling pressure waves along the 42-segment subglottal trachea & bronchi.
    sub_fwd: [f32; SUBGLOTTAL_SEGMENTS],
    /// Backward-traveling pressure waves along the 42-segment subglottal trachea & bronchi.
    sub_bwd: [f32; SUBGLOTTAL_SEGMENTS],
    /// Scratch buffer for subglottal forward wave update.
    next_sub_fwd: [f32; SUBGLOTTAL_SEGMENTS],
    /// Scratch buffer for subglottal backward wave update.
    next_sub_bwd: [f32; SUBGLOTTAL_SEGMENTS],
    /// Anatomical subglottal trachea and carina/bronchi cross-sectional areas (cm²).
    sub_areas: [f32; SUBGLOTTAL_SEGMENTS],
    /// Low-pass filter (`450 Hz`) shaping external subglottal tracheal chest radiation.
    sub_chest_lpf: OnePoleLowpass,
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
            wall_vel: vec![0.0; tract_len],
            wall_disp: vec![0.0; tract_len],
            wall_secondary_modal: BiquadBandpass::new(),
            wall_tertiary_modal: BiquadBandpass::new(),
            wall_material: WallMaterial::LivingMucosa,
            locked_target_f: [500.0, 1_500.0, 2_500.0],
            locked_has_target: false,
            locked_countdown: 0,
            locked_target_areas: vec![2.0; tract_len],
            nasal_congestion: 0.0,
            glottal_area_cm2: DEFAULT_GLOTTAL_AREA_CM2,
            sub_fwd: [0.0; SUBGLOTTAL_SEGMENTS],
            sub_bwd: [0.0; SUBGLOTTAL_SEGMENTS],
            next_sub_fwd: [0.0; SUBGLOTTAL_SEGMENTS],
            next_sub_bwd: [0.0; SUBGLOTTAL_SEGMENTS],
            sub_areas: subglottal_trachea_areas(),
            sub_chest_lpf: OnePoleLowpass::new(),
        }
    }

    /// Returns the number of main tract segments.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.areas.len()
    }

    /// Returns a read-only slice of the main tract cross-sectional areas (cm²).
    #[must_use]
    pub fn areas(&self) -> &[f32] {
        &self.areas
    }

    /// Returns a mutable slice of the main tract cross-sectional areas (cm²).
    pub fn areas_mut(&mut self) -> &mut [f32] {
        &mut self.areas
    }

    /// Returns the sorted `(ptr, capacity)` multiset of all 13 internal heap-allocated waveguide
    /// buffers so tests can verify zero heap reallocations across real-time audio callbacks
    /// (sorting accounts for pointer-pair `std::mem::swap` ping-pong updates).
    #[cfg(test)]
    pub(crate) fn heap_fingerprints(&self) -> [(usize, usize); 13] {
        let fp = |v: &Vec<f32>| (v.as_ptr() as usize, v.capacity());
        let mut out = [
            fp(&self.fwd),
            fp(&self.bwd),
            fp(&self.next_fwd),
            fp(&self.next_bwd),
            fp(&self.areas),
            fp(&self.nasal_fwd),
            fp(&self.nasal_bwd),
            fp(&self.next_nasal_fwd),
            fp(&self.next_nasal_bwd),
            fp(&self.nasal_areas),
            fp(&self.wall_vel),
            fp(&self.wall_disp),
            fp(&self.locked_target_areas),
        ];
        out.sort_unstable();
        out
    }

    /// Tunes the current vocal-tract cross-sectional areas toward Peterson–Barney target
    /// formants `target_f` (`[F1, F2, F3]` in Hz) using Story & Titze (1998/2006) acoustic
    /// sensitivity perturbation ([`crate::area_tables::lock_area_to_formants`]), returning the
    /// converged lossless Webster horn `[F1, F2, F3]` frequencies (Hz).
    pub fn lock_areas_to_formants(
        &mut self,
        target_f: [f32; 3],
        tract_len_cm: f32,
        max_iters: usize,
    ) -> [f32; 3] {
        crate::area_tables::lock_area_to_formants(
            &mut self.areas,
            target_f,
            tract_len_cm,
            self.gas_sound_speed_cm_s,
            max_iters,
        )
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

    /// Sets the acoustic [`WallMaterial`] lining the vocal tract for per-segment 2nd-order
    /// yielding-wall impedance and resonant metamaterial body coloration.
    pub fn set_wall_material(&mut self, material: WallMaterial) {
        self.wall_material = material;
    }

    /// Returns the currently configured vocal-tract [`WallMaterial`].
    #[must_use]
    pub const fn wall_material(&self) -> WallMaterial {
        self.wall_material
    }

    /// Sets nasal mucosal congestion in `0.0..=1.0` (`0.0` = clear nasal passages, `1.0` = severe
    /// head-cold swelling), dynamically narrowing effective nasal cavity areas during synthesis
    /// so hyponasality emerges physically.
    pub fn set_nasal_congestion(&mut self, congestion: f32) {
        self.nasal_congestion = if congestion.is_finite() {
            congestion.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Returns the currently configured nasal mucosal congestion in `0.0..=1.0`.
    #[must_use]
    pub const fn nasal_congestion(&self) -> f32 {
        self.nasal_congestion
    }

    /// Sets the instantaneous glottal open area in cm² (clamped to `0.0..=1.2`) governing
    /// dynamic acoustic coupling with the branching subglottal trachea and bronchi waveguide.
    pub fn set_glottal_area_cm2(&mut self, area_cm2: f32) {
        self.glottal_area_cm2 = if area_cm2.is_finite() {
            area_cm2.clamp(0.0, 1.2)
        } else {
            DEFAULT_GLOTTAL_AREA_CM2
        };
    }

    /// Returns the currently configured instantaneous glottal open area in cm².
    #[must_use]
    pub const fn glottal_area_cm2(&self) -> f32 {
        self.glottal_area_cm2
    }

    /// Returns the most recent backward-traveling subglottal pressure wave (`sub_bwd[0]`)
    /// returning from the trachea and bronchi to the underside of the vocal folds.
    #[must_use]
    pub const fn last_subglottal_bwd(&self) -> f32 {
        self.sub_bwd[0]
    }

    /// Clears all wave and filter states in the branching subglottal trachea/bronchi waveguide.
    pub fn reset_subglottal(&mut self) {
        self.sub_fwd = [0.0; SUBGLOTTAL_SEGMENTS];
        self.sub_bwd = [0.0; SUBGLOTTAL_SEGMENTS];
        self.next_sub_fwd = [0.0; SUBGLOTTAL_SEGMENTS];
        self.next_sub_bwd = [0.0; SUBGLOTTAL_SEGMENTS];
        self.sub_chest_lpf = OnePoleLowpass::new();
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
                    let excess = ((reynolds * reynolds - RE_CRITICAL * RE_CRITICAL) / 2.5e7)
                        .clamp(0.0, 0.45);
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

    /// Oversampled physical waveguide step used by [`Self::step_audio_coupled`], combining
    /// Sondhi–Schroeter viscous boundary-layer & Bernoulli kinetic constriction losses,
    /// dynamic nasal mucosal congestion, branching 42-segment subglottal trachea/bronchi
    /// coupling, and unconditionally passive 2nd-order yielding/metamaterial vocal-tract walls.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_audio_waveguide(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_gain: f32,
        base_hop_loss: f32,
        glottal_reflection: f32,
        lip_reflection: f32,
        dipole_injection: Option<(usize, f32)>,
        wall_params: WallMaterialParams,
        sub_sr: f32,
        lip_lpf_alpha: f32,
        frac: f32,
    ) -> (f32, f32, f32) {
        let tract_len = self.areas.len();
        let nasal_len = self.nasal_areas.len();
        let last = tract_len - 1;
        let exc = if glottal_excitation.is_finite() {
            glottal_excitation
        } else {
            0.0
        };
        let bulk_u = if volume_velocity_cm3_s.is_finite() {
            volume_velocity_cm3_s.abs() * 0.0015
        } else {
            0.0
        };

        // Dynamic glottal-to-subglottal acoustic coupling across instantaneous glottal area.
        let k_g = if self.glottal_area_cm2 > 0.005 {
            (self.glottal_area_cm2 / (self.areas[0].max(0.1) + 2.4)).clamp(0.0, 0.35)
        } else {
            0.0
        };
        let sub_bwd_at_glottis = self.sub_bwd[0];
        let sub_return = sub_bwd_at_glottis * k_g * 0.35;

        // Glottal boundary reflection (high rigid-wall reflection during closed phase, dynamically
        // damped during open phase via subglottal acoustic coupling `k_g`).
        let eff_glottal_refl = (glottal_reflection - k_g * 0.45).clamp(0.75, 0.965);
        self.next_fwd[0] = exc + self.bwd[0] * eff_glottal_refl + sub_return;

        // Branching 42-segment subglottal trachea & bronchi Kelly–Lochbaum waveguide.
        let sub_glottal_refl = (0.85 * (1.0 - k_g)).clamp(0.45, 0.85);
        self.next_sub_fwd[0] =
            -exc * 0.45 + sub_bwd_at_glottis * sub_glottal_refl + self.bwd[0] * k_g * 0.25;
        for seg in 0..(SUBGLOTTAL_SEGMENTS - 1) {
            let area_left = self.sub_areas[seg];
            let area_right = self.sub_areas[seg + 1];
            let refl = (area_left - area_right) / (area_left + area_right);
            let fw = self.sub_fwd[seg];
            let bw = self.sub_bwd[seg + 1];
            let scatter = refl * (fw - bw);
            self.next_sub_fwd[seg + 1] = (fw + scatter) * SUBGLOTTAL_DAMP;
            self.next_sub_bwd[seg] = (bw + scatter) * SUBGLOTTAL_DAMP;
        }
        self.next_sub_bwd[SUBGLOTTAL_SEGMENTS - 1] =
            self.sub_fwd[SUBGLOTTAL_SEGMENTS - 1] * SUBGLOTTAL_BRONCHI_REFLECTION;

        // 2-port Kelly–Lochbaum scattering along main tract with viscous boundary-layer loss
        // (∝ 1/sqrt(area)) and bounded kinetic Bernoulli constriction loss (area < 0.25 cm²).
        let damp_scale = wall_params.damping_scale;
        for seg in 0..(tract_len - 1) {
            if seg == self.velum_index {
                continue;
            }
            let area_left = self.areas[seg].max(1e-4);
            let area_right = self.areas[seg + 1].max(1e-4);
            let refl = (area_left - area_right) / (area_left + area_right);

            let fwd_wave = self.fwd[seg];
            let bwd_wave = self.bwd[seg + 1];
            let scatter = refl * (fwd_wave - bwd_wave);

            let min_area = area_left.min(area_right);
            let mean_area = f32::midpoint(area_left, area_right);
            let visc_loss = 0.000_22 / mean_area.max(0.05).sqrt();
            let base_seg_loss = (base_hop_loss * 0.72 + visc_loss) * damp_scale;
            let kin_loss = if min_area < 0.14 {
                let u_over_a = ((fwd_wave - bwd_wave).abs() + bulk_u) / min_area.max(0.05);
                (0.0018 * u_over_a * u_over_a).clamp(0.0, 0.12)
            } else {
                0.0
            };
            let seg_damp = (1.0 - base_seg_loss).clamp(0.85, 0.9995) * (1.0 - kin_loss);

            self.next_fwd[seg + 1] = (fwd_wave + scatter) * seg_damp;
            self.next_bwd[seg] = (bwd_wave + scatter) * seg_damp;
        }

        // Dynamic nasal mucosal congestion scales effective nasal cavity cross-sectional areas.
        let congestion = self.nasal_congestion;
        let inv_nasal_span = 1.0 / ((nasal_len - 1).max(1) as f32);
        let eff_nasal_area = |idx: usize| -> f32 {
            let base = self.nasal_areas[idx].max(1e-4);
            if congestion <= 1e-4 {
                base
            } else {
                let x = (idx as f32) * inv_nasal_span;
                let swelling = (1.0 - congestion * (0.65 + 0.30 * x)).clamp(0.04, 1.0);
                (base * swelling).max(0.015)
            }
        };

        // 3-port velopharyngeal junction connecting pharynx (velum), oral (velum+1), and nasal (0).
        let velum = self.velum_index;
        let a_pharynx = self.areas[velum].max(1e-4);
        let a_oral = self.areas[velum + 1].max(1e-4);
        let a_nasal_port = (velum_gain * eff_nasal_area(0)).max(1e-4);
        let a_sum = a_pharynx + a_oral + a_nasal_port;

        let alpha_p = (2.0 * a_pharynx) / a_sum;
        let alpha_o = (2.0 * a_oral) / a_sum;
        let alpha_n = (2.0 * a_nasal_port) / a_sum;

        let fwd_pharynx = self.fwd[velum];
        let bwd_oral = self.bwd[velum + 1];
        let bwd_nasal = self.nasal_bwd[0];
        let junction_p = alpha_p * fwd_pharynx + alpha_o * bwd_oral + alpha_n * bwd_nasal;
        let velum_damp = (1.0 - base_hop_loss * damp_scale).clamp(0.85, 0.9995);

        self.next_bwd[velum] = (junction_p - fwd_pharynx) * velum_damp;
        self.next_fwd[velum + 1] = (junction_p - bwd_oral) * velum_damp;
        self.next_nasal_fwd[0] = (junction_p - bwd_nasal) * velum_damp;

        // Optional in-tract aeroacoustic dipole injection at place of articulation.
        if let Some((dip_seg, dipole)) = dipole_injection {
            let idx = dip_seg.min(tract_len - 2);
            self.next_fwd[idx + 1] += dipole;
            self.next_bwd[idx] -= dipole;
        }

        // 2-port scattering along the branching nasal cavity with viscous & congestion losses.
        for nasal_seg in 0..(nasal_len - 1) {
            let area_left = eff_nasal_area(nasal_seg);
            let area_right = eff_nasal_area(nasal_seg + 1);
            let refl = (area_left - area_right) / (area_left + area_right);
            let fwd_wave = self.nasal_fwd[nasal_seg];
            let bwd_wave = self.nasal_bwd[nasal_seg + 1];
            let scatter = refl * (fwd_wave - bwd_wave);
            let nasal_visc = 0.000_52 / f32::midpoint(area_left, area_right).max(0.05).sqrt();
            let nasal_damp = (1.0 - (base_hop_loss * 0.75 + nasal_visc) - 0.018 * congestion)
                .clamp(0.82, 0.9995);
            self.next_nasal_fwd[nasal_seg + 1] = (fwd_wave + scatter) * nasal_damp;
            self.next_nasal_bwd[nasal_seg] = (bwd_wave + scatter) * nasal_damp;
        }

        // Lip & nostril open-end reflections.
        let nostril_reflection = -0.85_f32;
        self.next_bwd[last] = self.fwd[last] * lip_reflection;
        self.next_nasal_bwd[nasal_len - 1] = self.nasal_fwd[nasal_len - 1] * nostril_reflection;

        // Swap ping-pong buffers.
        std::mem::swap(&mut self.fwd, &mut self.next_fwd);
        std::mem::swap(&mut self.bwd, &mut self.next_bwd);
        std::mem::swap(&mut self.nasal_fwd, &mut self.next_nasal_fwd);
        std::mem::swap(&mut self.nasal_bwd, &mut self.next_nasal_bwd);
        std::mem::swap(&mut self.sub_fwd, &mut self.next_sub_fwd);
        std::mem::swap(&mut self.sub_bwd, &mut self.next_sub_bwd);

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

        // Per-segment unconditionally passive 2nd-order yielding-wall shunt impedance
        // (trapezoidal / wave-digital discretization of Sondhi & Schroeter 1987 + metamaterial walls).
        let w_wall = (TAU * wall_params.wall_freq_hz).min(0.45 * sub_sr);
        let tau = 0.5 * w_wall / sub_sr;
        let d_wall = 1.0 / wall_params.wall_q.max(0.25);
        let sr_scale = NOMINAL_SUB_SR_HZ / sub_sr;
        let freq_scale = (185.0 / wall_params.wall_freq_hz.max(40.0)).sqrt();
        let c_base = wall_params.wall_coupling * WALL_COUPLE_NORM * freq_scale * sr_scale;

        let mut wall_rad_sum = 0.0_f32;
        let mut pressure_sum = 0.0_f32;
        for seg in 0..tract_len {
            let p_in = self.fwd[seg] + self.bwd[seg];
            pressure_sum += p_in;
            let seg_area = self.areas[seg].max(0.05);
            let area_factor = (2.0 / seg_area).sqrt().clamp(0.45, 2.2);
            let c_seg = c_base * area_factor;
            let denom = 1.0 + tau * (c_seg + d_wall + tau);
            let v_prev = self.wall_vel[seg];
            let q_prev = self.wall_disp[seg];
            let v_mid = (v_prev + tau * (c_seg * p_in - q_prev)) / denom;
            let v_next = (2.0 * v_mid - v_prev).clamp(-8.0, 8.0);
            let q_next = (q_prev + 2.0 * tau * v_mid).clamp(-8.0, 8.0);
            self.wall_vel[seg] = if v_next.is_finite() && v_next.abs() >= 1e-20 {
                v_next
            } else {
                0.0
            };
            self.wall_disp[seg] = if q_next.is_finite() && q_next.abs() >= 1e-20 {
                q_next
            } else {
                0.0
            };
            self.fwd[seg] -= v_mid;
            self.bwd[seg] -= v_mid;
            wall_rad_sum += v_mid * seg_area.sqrt();
        }
        let inv_n = 1.0 / (tract_len as f32);
        (wall_rad_sum * inv_n, pressure_sum * inv_n, self.sub_bwd[0])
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
        // round-trip propagation (~86 hops/ms), yielding crisp human formant bandwidths
        // (B1 ≈ 65–85 Hz, B2 ≈ 85–115 Hz, B3 ≈ 115–155 Hz) with strong F1–F3 prominence.
        let hop_loss = (wall_damping.clamp(0.002, 0.08) * 0.072).clamp(0.0002, 0.012);
        let wall_params = wall_material_params(self.wall_material);
        let glottal_reflection = 0.955_f32;
        let dc_lip_reflection = -0.955_f32;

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
            let direct =
                shaped * self.smooth_noise_gain * sr_scale * direct_mix * DIRECT_NOISE_GAIN;
            let dipole = if noise_in_mix > 1e-4 {
                let seg_idx = ((noise_seg_norm * ((tract_len - 2) as f32)).round() as usize)
                    .min(tract_len - 2);
                let amp = shaped
                    * self.smooth_noise_gain
                    * sr_scale
                    * noise_in_mix
                    * IN_TRACT_DIPOLE_GAIN;
                Some((seg_idx, amp))
            } else {
                None
            };
            (dipole, direct)
        } else {
            self.noise_filter.reset();
            (None, 0.0)
        };

        // Frequency-dependent Flanagan lip reflection scaled with gas sound speed `c` and
        // wall material sheen (`ka = ωa/c` shifts radiation impedance upward in light gases
        // and rigid metallic/crystalline horns).
        let gas_ratio = self.gas_sound_speed_cm_s / SPEED_OF_SOUND_CM_S;
        let gas_freq_scale = gas_ratio.clamp(0.65, 2.6);
        let lip_refl_hz =
            (LIP_REFL_LPF_HZ * gas_freq_scale * wall_params.hf_reflect_scale).min(sub_sr * 0.42);
        let lip_lpf_alpha = {
            let rc = 1.0 / (TAU * lip_refl_hz);
            let sub_dt = 1.0 / sub_sr;
            (sub_dt / (rc + sub_dt)).clamp(0.05, 1.0)
        };

        // Sample-rate-invariant Flanagan baffled-piston radiation filter:
        // +6 dB/oct lift from ~25 Hz to `~980 Hz * (c/c_air)`, shelving flat as `ka -> 1`.
        let rad_zero = (-TAU * FLANAGAN_ZERO_HZ / sub_sr).exp();
        let rad_pole =
            (-TAU * (FLANAGAN_POLE_HZ * gas_freq_scale).min(sub_sr * 0.35) / sub_sr).exp();

        // Physically balanced flanged-piston radiation scaling: blends high-frequency power
        // scaling `sqrt(A)` with low-frequency baffled-piston radiation efficiency so open `/a/`
        // and narrow/rounded `/u, o, m, n, l, r/` sit within natural human loudness balance
        // (eliminating 18 dB dropouts while cleanly sealing bilabial closures < 0.08 cm²).
        let lip_scale = if lip_area < 0.08 {
            (lip_area / 0.08).clamp(0.0, 1.0) * 0.08_f32.sqrt() * (0.08_f32 / 2.0).powf(0.25)
        } else {
            lip_area.sqrt() * (lip_area / 2.0).powf(0.25)
        };
        let nostril_area_eff = if self.nasal_congestion <= 1e-4 {
            nostril_area
        } else {
            (nostril_area * (1.0 - 0.95 * self.nasal_congestion).clamp(0.04, 1.0)).max(0.015)
        };
        let nostril_scale = nostril_area_eff.max(0.015).sqrt()
            * velum_gain
            * (1.0 - 0.65 * self.nasal_congestion).clamp(0.08, 1.0);

        let mut lip_sub = [0.0_f32; 2];
        let mut nostril_sub = [0.0_f32; 2];
        let mut wall_vel_sub = [0.0_f32; 2];
        let mut pressure_avg_sub = [0.0_f32; 2];
        let mut sub_bwd_sub = [0.0_f32; 2];
        for k in 0..2 {
            let lip_p = self.fwd[last];
            let nostril_p = self.nasal_fwd[nasal_last];
            let (wall_v, p_avg, sub_bwd_0) = self.step_audio_waveguide(
                glottal_excitation,
                volume_velocity_cm3_s,
                velum_gain,
                hop_loss,
                glottal_reflection,
                dc_lip_reflection,
                dipole_injection,
                wall_params,
                sub_sr,
                lip_lpf_alpha,
                frac,
            );
            wall_vel_sub[k] = wall_v;
            pressure_avg_sub[k] = p_avg;
            sub_bwd_sub[k] = sub_bwd_0;

            let lip_raw = lip_p * lip_scale * 0.85;
            let nostril_raw = nostril_p * nostril_scale * 0.62;
            lip_sub[k] = self.lip_radiator.process(lip_raw, rad_zero, rad_pole);
            nostril_sub[k] = self
                .nostril_radiator
                .process(nostril_raw, rad_zero, rad_pole);
        }

        let lip_base = f32::midpoint(lip_sub[0], lip_sub[1]);
        let nostril_base = f32::midpoint(nostril_sub[0], nostril_sub[1]);
        let wall_body_vel = f32::midpoint(wall_vel_sub[0], wall_vel_sub[1]);
        let tract_p_avg = f32::midpoint(pressure_avg_sub[0], pressure_avg_sub[1]);
        let sub_bwd_avg = f32::midpoint(sub_bwd_sub[0], sub_bwd_sub[1]);

        let wall_secondary = if wall_params.secondary_mix > 0.0 {
            let sec_hz =
                (wall_params.wall_freq_hz * wall_params.secondary_ratio).clamp(60.0, sr * 0.44);
            self.wall_secondary_modal.configure(
                sec_hz,
                (wall_params.wall_q * 0.85).clamp(1.0, 18.0),
                sr,
            );
            self.wall_secondary_modal.process(tract_p_avg) * wall_params.secondary_mix
        } else {
            self.wall_secondary_modal.reset();
            0.0
        };
        let wall_tertiary = if wall_params.tertiary_mix > 0.0 {
            let tert_hz =
                (wall_params.wall_freq_hz * wall_params.tertiary_ratio).clamp(80.0, sr * 0.44);
            self.wall_tertiary_modal.configure(
                tert_hz,
                (wall_params.wall_q * 0.95).clamp(1.2, 20.0),
                sr,
            );
            self.wall_tertiary_modal.process(tract_p_avg) * wall_params.tertiary_mix
        } else {
            self.wall_tertiary_modal.reset();
            0.0
        };

        // 1. Oral lip path: piriform fossa notch -> optional `/l/` lateral side-branch notch ->
        // 4-pole soft-tissue yielding-wall LPF (4.6 kHz) -> harmonic phase dispersion ->
        // acoustic metamaterial wall coloration + direct lip-edge diffraction noise ->
        // final anti-aliasing LPF.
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
        let tract_lpf_hz =
            (TRACT_VOICED_LPF_HZ * gas_freq_scale * wall_params.hf_reflect_scale).min(sr * 0.44);
        let out_lpf_hz = (9200.0 * gas_freq_scale * wall_params.hf_reflect_scale).min(sr * 0.46);
        let warm_1 = self.tract_lpf_1.process(lateraled, tract_lpf_hz, sr);
        let warm_2 = self.tract_lpf_2.process(warm_1, tract_lpf_hz, sr);
        let disp_1 = self.allpass_1.process(warm_2, 0.45);
        let lip_voiced = self.allpass_2.process(disp_1, -0.22);
        let wall_lip_color =
            wall_body_vel * wall_params.resonance_mix + wall_secondary + wall_tertiary;
        let lip_signal =
            self.out_lpf
                .process(lip_voiced + wall_lip_color + direct_noise, out_lpf_hz, sr);

        // 2. Nasal nostril path: soft mucosal damping above ~3.6 kHz.
        let nostril_signal = self.nasal_lpf.process(nostril_base, NASAL_LPF_HZ, sr);

        // 3. Omnidirectional external throat & cheek soft-tissue wall radiation (280 Hz LPF on
        // internal pharynx pressure + per-segment yielding-wall body radiation), preserving
        // voiced stop murmur (`/b, d, g/`) and resonant wall-material coloration.
        let pharynx_idx = WALL_RAD_TAP_INDEX.min(last);
        let wall_raw = self.wall_rad_lpf.process(
            self.fwd[pharynx_idx] + self.bwd[pharynx_idx],
            WALL_RAD_LPF_HZ,
            sr,
        );
        let throat_raw = wall_raw * WALL_RAD_MIX
            + wall_body_vel * wall_params.throat_wall_mix
            + wall_secondary * 0.35
            + wall_tertiary * 0.25;
        let throat_signal = self.throat_dc_block.process(throat_raw, sr);

        // 4. Omnidirectional low-frequency subglottal chest & tracheal radiation component:
        // combines resonant body EQ delta with low-passed (~450 Hz) physical subglottal
        // trachea/bronchi backward wave radiation.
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
        let sub_chest_lp = self
            .sub_chest_lpf
            .process(sub_bwd_avg, SUBGLOTTAL_CHEST_LPF_HZ, sr);
        let sub_chest_rad = sub_chest_lp * 0.0022 * self.chest_resonance;
        let chest_signal = (tracheal_out - vocal_body) + sub_chest_rad;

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

    /// Advances the waveguide by one audio sample in Story–Titze sensitivity-locked hybrid mode.
    ///
    /// When `target_formants_hz` is `Some([F1, F2, F3])`, smoothly tunes `self.areas` via
    /// [`Self::lock_areas_to_formants`] whenever targets shift or every `~2 ms` control hop, then
    /// delegates wave propagation to [`Self::step_audio_coupled`]. Passing `None` preserves the
    /// current area profile verbatim (e.g., during consonant stop closures).
    #[allow(clippy::too_many_arguments)]
    pub fn step_sensitivity_locked(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        noise: Option<TractNoiseInjection>,
        target_formants_hz: Option<[f32; 3]>,
        tract_len_cm: f32,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> TractRadiation {
        if let Some(target_f) = target_formants_hz {
            if !self.locked_has_target {
                self.locked_target_areas.copy_from_slice(&self.areas);
            }
            let moved = !self.locked_has_target
                || (target_f[0] - self.locked_target_f[0]).abs() > 6.0
                || (target_f[1] - self.locked_target_f[1]).abs() > 12.0
                || (target_f[2] - self.locked_target_f[2]).abs() > 18.0;
            if moved || self.locked_countdown == 0 {
                // Gently anchor the sensitivity solver toward the live physiological MRI profile
                // so multi-second utterances never drift into non-physiological pinch modes.
                if self.locked_has_target {
                    for (targ, &cur) in self.locked_target_areas.iter_mut().zip(&self.areas) {
                        let t_log = targ.max(0.08).ln();
                        let c_log = cur.max(0.08).ln();
                        *targ = (t_log * 0.80 + c_log * 0.20).exp().clamp(0.18, 12.0);
                    }
                }
                let iters = if self.locked_has_target { 4 } else { 12 };
                let _ = crate::area_tables::lock_area_to_formants(
                    &mut self.locked_target_areas,
                    target_f,
                    tract_len_cm,
                    self.gas_sound_speed_cm_s,
                    iters,
                );
                for targ in &mut self.locked_target_areas {
                    *targ = targ.clamp(0.18, 12.0);
                }
                self.locked_target_f = target_f;
                self.locked_has_target = true;
                let hop = ((sample_rate_hz.max(8_000.0) * 0.002).round() as u16).clamp(16, 400);
                self.locked_countdown = hop;
            } else {
                self.locked_countdown = self.locked_countdown.saturating_sub(1);
            }

            // Smoothly slew live waveguide areas toward the sensitivity-locked target in log-area
            // space (~4 ms time constant) so reflection coefficients evolve click-free.
            let dt = 1.0 / sample_rate_hz.max(8_000.0);
            let slew_alpha = (dt / (0.0040 + dt)).clamp(0.0, 1.0);
            for (cur, &targ) in self.areas.iter_mut().zip(&self.locked_target_areas) {
                let cur_log = cur.max(0.01).ln();
                let targ_log = targ.max(0.18).ln();
                *cur = (cur_log + (targ_log - cur_log) * slew_alpha)
                    .exp()
                    .clamp(0.18, 12.0);
            }
        } else {
            self.locked_has_target = false;
        }
        self.step_audio_coupled(
            glottal_excitation,
            volume_velocity_cm3_s,
            velum_open,
            wall_damping,
            noise,
            sample_rate_hz,
            rng,
        )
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
        assert!(
            energies[0] > 0.1,
            "expected early reflections, got {}",
            energies[0]
        );
        assert!(
            energies[1] > 1e-4,
            "expected comb tail, got {}",
            energies[1]
        );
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
        assert!(
            energy > 1e-4,
            "expected audible shaped noise energy, got {energy}"
        );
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
        assert!(
            throat_e > 1e-7,
            "expected throat wall energy, got {throat_e}"
        );
        assert!(
            chest_e > 1e-6,
            "expected chest resonance energy, got {chest_e}"
        );
        assert!(
            max_supra > 1e-3,
            "expected supraglottal reflection feedback, got {max_supra}"
        );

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
            let rad =
                dipole_tract.step_audio_coupled(0.0, 0.0, 0.0, 0.015, Some(inj), sr, &mut rng);
            assert!(rad.mono.is_finite());
            dip_e += rad.lip * rad.lip;
        }
        assert!(
            dip_e > 1e-4,
            "expected audible in-tract dipole noise, got {dip_e}"
        );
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
            MRI_SEGMENTS, NOMINAL_PHARYNX_RATIO, resample_mri_area, resample_mri_area_with_anatomy,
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

    #[test]
    fn wall_materials_stay_finite_for_one_second_and_produce_distinct_spectra() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let materials = [
            WallMaterial::LivingMucosa,
            WallMaterial::SpruceCello,
            WallMaterial::BrassHorn,
            WallMaterial::WetStone,
            WallMaterial::CrystalGlass,
            WallMaterial::InsectChitin,
        ];
        // Probe frequencies covering every material's primary and upper modal bands.
        let probe_freqs = [145.0_f32, 265.0, 530.0, 640.0, 820.0, 1480.0, 3200.0];

        let mut normalized_spectra: Vec<[f32; 7]> = Vec::with_capacity(materials.len());

        for material in materials {
            let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
            tract.set_wall_material(material);
            assert_eq!(tract.wall_material(), material);
            tract.set_acoustic_env(2.1, 0.35, 0.0);
            let mut rng = Rng::new(2026);

            let mut ir_tail = Vec::with_capacity(4096);
            let mut max_abs = 0.0_f32;
            // Drive continuously for a full 1.0 s (44,100 samples) at ~120 Hz pulse excitation
            // to guarantee long-horizon passivity even for high-Q CrystalGlass (Q = 14).
            for n in 0..44_100 {
                let exc = if n % 368 == 0 {
                    0.9
                } else if n % 368 < 12 {
                    0.35
                } else {
                    0.0
                };
                let rad = tract.step_audio_coupled(exc, 160.0, 0.0, 0.013, None, sr, &mut rng);
                assert!(
                    rad.mono.is_finite()
                        && rad.lip.is_finite()
                        && rad.throat.is_finite()
                        && rad.chest.is_finite(),
                    "non-finite output for {material:?} at sample {n}"
                );
                max_abs = max_abs.max(rad.mono.abs());
                assert!(
                    rad.mono.abs() < 10.0,
                    "wall material {material:?} grew unbounded at sample {n}: {}",
                    rad.mono
                );
                if (4096..8192).contains(&n) {
                    ir_tail.push(rad.mono);
                }
            }
            assert!(
                max_abs > 1e-4,
                "expected audible output for {material:?}, peak={max_abs}"
            );

            let mut spec = [0.0_f32; 7];
            let mut norm_sq = 0.0_f32;
            for (slot, &fc) in spec.iter_mut().zip(&probe_freqs) {
                let omega = f64::from(TAU * fc / sr);
                let coeff = 2.0 * omega.cos();
                let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
                for (i, &x) in ir_tail.iter().enumerate() {
                    let w = 0.5 - 0.5 * (TAU * (i as f32) / ((ir_tail.len() - 1) as f32)).cos();
                    let s0 = f64::from(x * w) + coeff * s1 - s2;
                    s2 = s1;
                    s1 = s0;
                }
                let mag = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() as f32;
                *slot = mag;
                norm_sq += mag * mag;
            }
            let inv_norm = 1.0 / norm_sq.sqrt().max(1e-9);
            for slot in &mut spec {
                *slot *= inv_norm;
            }
            normalized_spectra.push(spec);
        }

        // Every metamaterial must produce a measurably distinct normalized spectrum vs LivingMucosa
        // and vs every other material.
        for i in 0..materials.len() {
            for j in (i + 1)..materials.len() {
                let l2_diff = normalized_spectra[i]
                    .iter()
                    .zip(&normalized_spectra[j])
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    l2_diff > 0.02,
                    "expected distinct spectral responses between {:?} and {:?}, got L2 diff={l2_diff:.4}",
                    materials[i],
                    materials[j]
                );
            }
        }
    }

    #[test]
    fn nasal_congestion_reduces_nostril_radiation_energy() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let measure_nostril_energy = |congestion: f32| -> f32 {
            let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
            tract.set_nasal_congestion(congestion);
            assert!((tract.nasal_congestion() - congestion.clamp(0.0, 1.0)).abs() < 1e-6);
            tract.set_acoustic_env(2.1, 0.35, 0.0);
            // Bilabial closure `/m/` so airflow routes primarily through the nasal branch.
            tract.areas_mut()[DEFAULT_TRACT_SEGMENTS - 1] = 0.02;
            tract.areas_mut()[DEFAULT_TRACT_SEGMENTS - 2] = 0.04;
            let mut rng = Rng::new(303);
            let mut energy = 0.0_f32;
            for n in 0..4096 {
                let exc = if n % 360 < 20 { 0.85 } else { 0.0 };
                let rad = tract.step_audio_coupled(exc, 140.0, 0.75, 0.014, None, sr, &mut rng);
                assert!(rad.mono.is_finite() && rad.nostril.is_finite());
                energy += rad.nostril * rad.nostril;
            }
            energy
        };

        let clear_e = measure_nostril_energy(0.0);
        let congested_e = measure_nostril_energy(0.95);
        assert!(
            clear_e > 1e-5,
            "expected audible clear nasal output, got {clear_e}"
        );
        assert!(
            congested_e < clear_e * 0.15,
            "expected severe congestion (0.95) to strongly reduce nostril energy: clear={clear_e}, congested={congested_e}"
        );
    }

    #[test]
    fn subglottal_waveguide_couples_with_glottal_area_and_stays_passive() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let run_with_area = |glottal_area: f32| -> (f32, f32, f32, Vec<f32>) {
            let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
            tract.set_glottal_area_cm2(glottal_area);
            assert!((tract.glottal_area_cm2() - glottal_area.clamp(0.0, 1.2)).abs() < 1e-6);
            tract.set_acoustic_env(2.1, 0.50, 0.0);
            let mut rng = Rng::new(404);
            let mut max_sub_bwd = 0.0_f32;
            let mut chest_e = 0.0_f32;
            let mut out = Vec::with_capacity(4096);
            for n in 0..4096 {
                let exc = if n % 340 < 18 { 0.9 } else { 0.0 };
                let rad = tract.step_audio_coupled(exc, 180.0, 0.0, 0.014, None, sr, &mut rng);
                let sub_bwd = tract.last_subglottal_bwd();
                assert!(
                    rad.mono.is_finite() && rad.chest.is_finite() && sub_bwd.is_finite(),
                    "non-finite subglottal state at {n}"
                );
                assert!(
                    sub_bwd.abs() < 5.0 && rad.mono.abs() < 10.0,
                    "subglottal waveguide blew up at {n}: sub_bwd={sub_bwd}, mono={}",
                    rad.mono
                );
                max_sub_bwd = max_sub_bwd.max(sub_bwd.abs());
                chest_e += rad.chest * rad.chest;
                out.push(rad.mono);
            }
            tract.reset_subglottal();
            assert!((tract.last_subglottal_bwd() - 0.0).abs() < 1e-12);
            (max_sub_bwd, chest_e, out[out.len() - 1], out)
        };

        let (sub_closed, _, _, mono_closed) = run_with_area(0.0);
        let (sub_open, chest_open, _, mono_open) = run_with_area(0.45);

        assert!(
            sub_closed > 1e-3,
            "trachea should still resonate below closed folds: {sub_closed}"
        );
        assert!(
            sub_open > 1e-3,
            "trachea should resonate with open glottis: {sub_open}"
        );
        assert!(
            chest_open > 1e-6,
            "expected audible chest radiation: {chest_open}"
        );

        let coupling_diff = mono_open
            .iter()
            .zip(&mono_closed)
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            coupling_diff > 1e-4,
            "expected open glottal_area_cm2 to couple subglottal waves into tract output, diff={coupling_diff}"
        );
    }

    #[test]
    fn narrow_constriction_viscous_and_kinetic_losses_stay_passive() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut narrow = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        narrow.areas_mut()[34] = 0.06;
        narrow.areas_mut()[35] = 0.05;
        let mut open = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);

        let mut rng_narrow = Rng::new(505);
        let mut rng_open = Rng::new(505);
        let mut narrow_energy = 0.0_f64;
        let mut open_energy = 0.0_f64;
        let mut active_peak = 0.0_f32;
        for n in 0..8192 {
            let exc = if n % 300 < 16 { 1.0 } else { 0.0 };
            let r_n = narrow.step_audio_coupled(exc, 350.0, 0.0, 0.012, None, sr, &mut rng_narrow);
            let r_o = open.step_audio_coupled(exc, 350.0, 0.0, 0.012, None, sr, &mut rng_open);
            assert!(r_n.mono.is_finite() && r_n.mono.abs() < 10.0);
            assert!(r_o.mono.is_finite() && r_o.mono.abs() < 10.0);
            narrow_energy += f64::from(r_n.mono) * f64::from(r_n.mono);
            open_energy += f64::from(r_o.mono) * f64::from(r_o.mono);
            active_peak = active_peak.max(r_n.mono.abs());
        }
        assert!(
            narrow_energy > 1e-6 && open_energy > 1e-5,
            "expected non-zero energy: narrow={narrow_energy:.6}, open={open_energy:.6}"
        );
        assert!(
            narrow_energy < open_energy * 0.65,
            "narrow constriction must attenuate transmitted energy vs open tube: narrow={narrow_energy:.4}, open={open_energy:.4}"
        );

        // Passivity check: after removing excitation & flow, stored wave energy must decay.
        let mut tail_peak = 0.0_f32;
        for i in 0..1024 {
            let r_n = narrow.step_audio_coupled(0.0, 0.0, 0.0, 0.012, None, sr, &mut rng_narrow);
            assert!(r_n.mono.is_finite());
            if i >= 768 {
                tail_peak = tail_peak.max(r_n.mono.abs());
            }
        }
        assert!(
            tail_peak < active_peak * 0.25,
            "constricted tract must remain passive after excitation stops: tail={tail_peak:.4}, active={active_peak:.4}"
        );
    }

    #[test]
    fn step_sensitivity_locked_converges_areas_and_preserves_subglottal_feedback() {
        let sr = NOMINAL_SAMPLE_RATE_HZ;
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        tract.set_acoustic_env(2.1, 0.40, 0.0);
        tract.set_glottal_area_cm2(0.25);
        let mut rng = Rng::new(808);

        let target_ah = [730.0_f32, 1_090.0, 2_440.0];
        let mut max_sub_bwd = 0.0_f32;
        let mut energy = 0.0_f32;
        for n in 0..1_024 {
            let exc = if n % 368 < 18 { 0.85 } else { 0.0 };
            let rad = tract.step_sensitivity_locked(
                exc,
                160.0,
                0.0,
                0.013,
                None,
                Some(target_ah),
                17.5,
                sr,
                &mut rng,
            );
            assert!(rad.mono.is_finite() && rad.mono.abs() < 10.0);
            max_sub_bwd = max_sub_bwd.max(tract.last_subglottal_bwd().abs());
            energy += rad.mono * rad.mono;
        }
        assert!(
            energy > 1e-4,
            "expected audible sensitivity-locked waveguide output"
        );
        assert!(
            max_sub_bwd > 1e-3,
            "expected non-zero subglottal feedback tap: {max_sub_bwd}"
        );
        let (achieved, _) =
            crate::area_tables::compute_formant_sensitivities(tract.areas(), 17.5, 35_000.0);
        let total_err: f32 = (0..3).map(|k| (achieved[k] - target_ah[k]).abs()).sum();
        assert!(
            total_err < 70.0,
            "sensitivity-locked waveguide areas should converge onto /a/: achieved={achieved:?}, target={target_ah:?}, err={total_err:.1}"
        );
        assert!(
            tract.areas().iter().all(|&a| a.is_finite() && a >= 0.08),
            "sensitivity-locked areas must stay physically positive (>= 0.08 cm²)"
        );
    }
}
