//! 4-radiator physical spatial acoustics (head-angle directional beaming, cardioid near-field
//! proximity effect, Lombard vocal-projection offsets) and tactile close-mic oral micro-acoustics
//! (bilabial lip-parting clicks, alveolar moisture ticks, and warm nostril pause airflow).

use std::f32::consts::{SQRT_2, TAU};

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
            mic_distance_m: 0.25,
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

/// 4-radiator physical spatial processor combining directional lip beaming, subtle nostril
/// directivity, omnidirectional throat/chest warmth, cardioid near-field proximity boost, and
/// gentle far-field air damping.
#[derive(Debug, Clone)]
pub struct SpatialRadiator {
    lip_dir_lpf: OnePoleLpf,
    nostril_dir_lpf: OnePoleLpf,
    proximity_shelf: ProximityShelf,
    air_abs_lpf: OnePoleLpf,
}

impl Default for SpatialRadiator {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialRadiator {
    /// Creates a new zero-initialized 4-radiator spatial processor.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lip_dir_lpf: OnePoleLpf::new(),
            nostril_dir_lpf: OnePoleLpf::new(),
            proximity_shelf: ProximityShelf::new(),
            air_abs_lpf: OnePoleLpf::new(),
        }
    }

    /// Clears all internal spatial filter states.
    pub fn reset(&mut self) {
        self.lip_dir_lpf.reset();
        self.nostril_dir_lpf.reset();
        self.proximity_shelf.reset();
        self.air_abs_lpf.reset();
    }

    /// Convenience wrapper around [`lombard_effort_offsets`].
    #[must_use]
    pub fn lombard_effort_offsets(mic_distance_m: f32) -> (f32, f32, f32) {
        lombard_effort_offsets(mic_distance_m)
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
}

/// Generates tactile close-mic oral micro-acoustics:
/// - **Bilabial lip parting** (`6 ms` damped wet micro-click at `~1.8–3.5 kHz`),
/// - **Alveolar tongue release** (`4 ms` subtle moisture tick at `~3.2 kHz`),
/// - **Warm nostril pause airflow** when close-mic'd (`< 0.35 m`).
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
    /// Smooth gate (`0.0..=1.0`) for warm close-mic nostril pause airflow.
    pause_gate: f32,
    /// Low-pass filter shaping warm nostril airflow (~1100 Hz).
    air_lpf: OnePoleLpf,
    /// High-pass baseline removing sub-320 Hz rumble from nostril airflow.
    air_hpf_lpf: OnePoleLpf,
}

impl Default for OralMicroAcoustics {
    fn default() -> Self {
        Self::new()
    }
}

impl OralMicroAcoustics {
    /// Creates a new idle oral micro-acoustics generator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lip_env: 0.0,
            lip_t: 0.0,
            tongue_env: 0.0,
            tongue_t: 0.0,
            pause_gate: 0.0,
            air_lpf: OnePoleLpf::new(),
            air_hpf_lpf: OnePoleLpf::new(),
        }
    }

    /// Triggers a `6 ms` damped wet bilabial lip-parting micro-click (`~1.8–3.5 kHz`), typically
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

    /// Advances active tactile transients and close-mic nostril pause airflow by one audio sample
    /// at sample rate `sr` (Hz).
    pub fn step(&mut self, is_pause: bool, mic_distance_m: f32, rng: &mut Rng, sr: f32) -> f32 {
        let sr_safe = if sr.is_finite() {
            sr.max(8000.0)
        } else {
            NOMINAL_SAMPLE_RATE_HZ
        };
        let dt = 1.0 / sr_safe;
        let dist = if mic_distance_m.is_finite() {
            mic_distance_m.clamp(0.03, 25.0)
        } else {
            0.25
        };

        // Close-mic falloff: audible within ~0.55 m, fading smoothly to zero in the far field.
        let near_fade = ((0.60 - dist) / 0.50).clamp(0.0, 1.0);
        let near_scale = (0.18 / dist.max(0.05)).clamp(0.0, 2.0) * near_fade * near_fade;

        let mut out = 0.0_f32;

        // 1. 6 ms damped wet bilabial lip-parting micro-click (~1.8–3.5 kHz dual-mode burst).
        if self.lip_env > 1e-5 {
            if self.lip_t < LIP_PART_DURATION_S {
                let attack = (self.lip_t / 0.000_35).clamp(0.0, 1.0);
                let decay = (-self.lip_t / 0.001_35).exp();
                let env = attack * decay;
                let osc = 0.62 * (TAU * 2150.0 * self.lip_t).sin()
                    + 0.38 * (TAU * 3350.0 * self.lip_t).sin();
                let micro_fizz = rng.next_bipolar() * 0.18;
                out += (osc + micro_fizz) * env * 0.0045 * near_scale;
                self.lip_env = decay;
                self.lip_t += dt;
            } else {
                self.lip_env = 0.0;
            }
        }

        // 2. 4 ms subtle alveolar tongue-release moisture tick (~3.2 kHz damped impulse).
        if self.tongue_env > 1e-5 {
            if self.tongue_t < TONGUE_RELEASE_DURATION_S {
                let attack = (self.tongue_t / 0.000_25).clamp(0.0, 1.0);
                let decay = (-self.tongue_t / 0.000_85).exp();
                let env = attack * decay;
                let osc = (TAU * 3200.0 * self.tongue_t).sin();
                out += osc * env * 0.0085 * near_scale;
                self.tongue_env = decay;
                self.tongue_t += dt;
            } else {
                self.tongue_env = 0.0;
            }
        }

        // 3. Ultra-subtle warm nostril pause airflow when close-mic'd (< 0.35 m).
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
            let lp = self.air_lpf.process(white, 1150.0, sr_safe);
            let sub = self.air_hpf_lpf.process(lp, 300.0, sr_safe);
            let band_air = lp - sub;
            out += band_air * self.pause_gate * 0.0032;
        }

        out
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
}
