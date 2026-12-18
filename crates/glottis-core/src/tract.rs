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
/// Center frequency (Hz) of the human piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_HZ: f32 = 4700.0;
/// Quality factor of the piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_Q: f32 = 4.0;
/// Depth (dB) of the piriform fossa anti-resonance notch.
const PIRIFORM_NOTCH_DB: f32 = -5.0;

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

/// Subtle peaking-EQ anti-resonance filter modeling the human piriform fossa (`-5 dB` around
/// `4700 Hz`, `Q = 4.0`).
#[derive(Debug, Clone, Copy)]
struct PiriformNotch {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    cached_sample_rate_hz: f32,
}

impl PiriformNotch {
    fn new() -> Self {
        let mut filter = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            cached_sample_rate_hz: 0.0,
        };
        filter.configure(NOMINAL_SAMPLE_RATE_HZ);
        filter
    }

    fn configure(&mut self, sample_rate_hz: f32) {
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        if (sr - self.cached_sample_rate_hz).abs() < 1e-2 {
            return;
        }
        let fc = PIRIFORM_NOTCH_HZ.clamp(100.0, sr * 0.45);
        let w0 = TAU * fc / sr;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * PIRIFORM_NOTCH_Q);
        let amp = 10.0_f32.powf(PIRIFORM_NOTCH_DB / 40.0);
        let inv_a0 = 1.0 / (1.0 + alpha / amp);

        self.b0 = (1.0 + alpha * amp) * inv_a0;
        self.b1 = (-2.0 * cos_w0) * inv_a0;
        self.b2 = (1.0 - alpha * amp) * inv_a0;
        self.a1 = self.b1;
        self.a2 = (1.0 - alpha / amp) * inv_a0;
        self.cached_sample_rate_hz = sr;
    }

    #[inline]
    fn process(&mut self, input: f32, sample_rate_hz: f32) -> f32 {
        self.configure(sample_rate_hz);
        let out = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * out + self.z2;
        self.z2 = self.b2 * input - self.a2 * out;
        out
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
    /// Previous internal-step forward wave at the lip for fractional tract-length interpolation.
    prev_lip_fwd: f32,
    /// Previous internal-step backward wave at the lip for fractional tract-length interpolation.
    prev_lip_bwd: f32,
    /// Bandpass filter shaping injected fricative and plosive-burst noise.
    noise_filter: BiquadBandpass,
    /// Subtle piriform fossa anti-resonance notch (`-5 dB` at `4700 Hz`, `Q = 4.0`).
    piriform_notch: PiriformNotch,
    /// One-pole frequency-dependent lip reflection state (soft-tissue high-frequency damping).
    lip_refl_lpf: f32,
    /// First 2-pole Butterworth LPF stage smoothing voiced tract output (~4.4 kHz).
    tract_lpf_1: BiquadLowpass,
    /// Second 2-pole Butterworth LPF stage (24 dB/oct total roll-off above ~4.4 kHz).
    tract_lpf_2: BiquadLowpass,
    /// Final warm output anti-aliasing LPF (~7.8 kHz, keeps crisp `/s/` without ultrasonic hiss).
    out_lpf: BiquadLowpass,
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
            prev_lip_fwd: 0.0,
            prev_lip_bwd: 0.0,
            noise_filter: BiquadBandpass::new(),
            piriform_notch: PiriformNotch::new(),
            lip_refl_lpf: 0.0,
            tract_lpf_1: BiquadLowpass::new(),
            tract_lpf_2: BiquadLowpass::new(),
            out_lpf: BiquadLowpass::new(),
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

    /// Advances the waveguide by one sample, injecting `glottal_excitation` at the glottis
    /// and returning the radiated acoustic pressure at the lips and nostrils.
    pub fn step(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        rng: &mut Rng,
    ) -> f32 {
        let tract_len = self.areas.len();
        let nasal_len = self.nasal_areas.len();
        let damp = (1.0 - wall_damping.clamp(0.001, 0.15)).clamp(0.85, 0.999);

        // Glottal boundary reflection (partially reflective impedance).
        let glottal_reflection = 0.75_f32;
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
        let lip_reflection = -0.82_f32;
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
    /// fractional tract-length interpolation, a piriform fossa anti-resonance notch (`-5 dB` at
    /// `4700 Hz`, `Q = 4.0`), and optional bandpass-shaped consonant noise.
    ///
    /// An un-staggered 1D Kelly–Lochbaum waveguide with `44` segments (`17.5 cm` at `c = 35000 cm/s`)
    /// requires two internal propagation steps per `44.1 kHz` audio sample (`88.2 kHz` internal wave
    /// rate) so that uniform-tube quarter-wave resonances align with `500 / 1500 / 2500 Hz`.
    /// Each internal sub-step uses `wall_damping * 0.5` so total attenuation per audio sample stays
    /// equivalent.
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
        let sub_damping = wall_damping * 0.5;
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
        // Frequency-dependent soft-tissue lip reflection low-pass (~5.2 kHz at 2x internal rate).
        let sub_sr = sr * 2.0;
        let lip_lpf_alpha = {
            let rc = 1.0 / (TAU * 5200.0);
            let sub_dt = 1.0 / sub_sr;
            (sub_dt / (rc + sub_dt)).clamp(0.05, 1.0)
        };

        let mut s = [0.0_f32; 2];
        for slot in &mut s {
            let lip_p = self.fwd[last];
            let nostril_p = self.nasal_fwd[nasal_last];
            let _ = self.step(
                glottal_excitation,
                0.0,
                velum_open,
                sub_damping,
                rng,
            );
            // Frequency-dependent lip reflection removes harsh metallic pipe ringing above ~5 kHz.
            let raw_bwd = self.bwd[last];
            self.lip_refl_lpf += (raw_bwd - self.lip_refl_lpf) * lip_lpf_alpha;
            self.bwd[last] = self.lip_refl_lpf;

            // Passive 2-sample linear fractional delay on forward & reflected lip waves extends
            // the round-trip tract length smoothly by up to 1.0 full segment (2 sub-steps).
            let forward_lip = self.fwd[last];
            let backward_lip = self.bwd[last];
            if frac > 0.0 {
                self.fwd[last] = forward_lip + frac * (self.prev_lip_fwd - forward_lip);
                self.bwd[last] = backward_lip + frac * (self.prev_lip_bwd - backward_lip);
            }
            self.prev_lip_fwd = forward_lip;
            self.prev_lip_bwd = backward_lip;

            // Gate closed-velum nasal injection so oral vowels are not colored by the nasal branch.
            self.nasal_fwd[0] *= velum_gain;
            // Convert exit pressure waves to volume velocity (U ∝ A * p) so open vowels (/a/) and
            // narrow/nasal sounds (/u/, /m/) radiate at balanced physical levels.
            let combined = lip_p * lip_area * 0.85 + nostril_p * nostril_area * velum_gain * 0.45;
            *slot = combined - 0.92 * self.prev_audio_rad;
            self.prev_audio_rad = combined;
        }

        let tract_out = f32::midpoint(s[0], s[1]);
        // Warm 4-pole (24 dB/oct) low-pass at 4.4 kHz + piriform fossa notch eliminates metallic
        // high-frequency waveguide ringing while keeping F1/F2/F3 rich and clear.
        let notched = self.piriform_notch.process(tract_out, sr);
        let warm_1 = self.tract_lpf_1.process(notched, 4400.0, sr);
        let mut out = self.tract_lpf_2.process(warm_1, 4400.0, sr);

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
            // Scale bandpass fricative/burst noise to sit naturally (~-10 dB) relative to the
            // radiated vowel level (~0.015 RMS) so `/s/` is crisp without hissing over vowels.
            out += shaped * self.smooth_noise_gain * sr_scale * 0.065;
        } else {
            self.noise_filter.reset();
        }

        // Final gentle anti-aliasing LPF at 6.8 kHz removes harsh hiss while keeping `/s/` crisp.
        self.out_lpf.process(out, 6800.0, sr)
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
        let at_notch = measure_notch(4700.0);
        let ratio_db = 20.0 * (at_notch / at_1k).log10();
        assert!(
            (-5.8..-4.2).contains(&ratio_db),
            "expected ~-5 dB piriform notch, got {ratio_db:.2} dB"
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
        assert!(energy > 1e-3, "expected audible shaped noise energy");
    }
}
