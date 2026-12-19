//! Physical lungs, ribcage elastic recoil, diaphragm stress dynamics, exertion panting,
//! and non-speech human vocalization / respiratory gesture primitives.

use std::f32::consts::{PI, TAU};

/// Minimum usable functional speech lung volume in liters (residual floor).
const MIN_LUNG_VOLUME_L: f32 = 0.5;
/// Maximum inspiratory vital speech lung capacity in liters.
const MAX_LUNG_VOLUME_L: f32 = 4.5;
/// Comfortable resting conversational breath-start lung volume in liters (~57.5% vital capacity).
const REST_LUNG_VOLUME_L: f32 = 2.8;
/// Volume fraction threshold below which expiratory depletion induces vocal fry and breathiness.
const LOW_VOLUME_THRESHOLD: f32 = 0.25;

/// Instantaneous physiological output of [`LungModel::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LungOutput {
    /// Resulting physical subglottal pressure in Pascals driving the vocal folds.
    pub subglottal_pressure_pa: f32,
    /// Additive glottal breathiness boost (`0.0..=0.45`) from low lung volume or panting exertion.
    pub breathiness_boost: f32,
    /// Additive vocal-fry tendency (`0.0..=0.60`) as lungs approach depletion.
    pub fry_boost: f32,
    /// Normalized usable lung volume fraction (`0.0` = depleted, `1.0` = full vital capacity).
    pub volume_fraction: f32,
}

/// Physical lung–ribcage–diaphragm respiratory model tracking vital volume, passive elastic
/// recoil declination across breath groups, stressed-syllable diaphragm pushes, and exertion
/// panting pulses.
#[derive(Debug, Clone)]
pub struct LungModel {
    /// Instantaneous lung air volume in liters (`0.5..=4.5` L, resting ~`2.8` L).
    lung_volume_l: f32,
    /// Most recent prosodic target subglottal pressure in Pascals.
    target_pressure_pa: f32,
    /// Passive elastic recoil pressure of lungs and ribcage in Pascals.
    recoil_pressure_pa: f32,
    /// Physical exertion / out-of-breath panting state (`0.0..=1.0`).
    exertion: f32,
    /// Elapsed speaking duration since the last inhalation in seconds.
    breath_group_elapsed_s: f32,
    /// Continuous phase accumulator for rhythmic panting pulses when `exertion > 0.0`.
    pant_phase: f32,
}

impl Default for LungModel {
    fn default() -> Self {
        Self::new()
    }
}

impl LungModel {
    /// Creates a new respiratory model initialized at comfortable resting lung volume (`2.8` L).
    #[must_use]
    pub const fn new() -> Self {
        // Initial volume fraction = (2.8 - 0.5) / (4.5 - 0.5) = 0.575.
        // Passive recoil = (0.575 - 0.15) * 1400.0 = 595.0 Pa.
        Self {
            lung_volume_l: REST_LUNG_VOLUME_L,
            target_pressure_pa: 0.0,
            recoil_pressure_pa: 595.0,
            exertion: 0.0,
            breath_group_elapsed_s: 0.0,
            pant_phase: 0.0,
        }
    }

    /// Returns the current lung volume in liters (`0.5..=4.5` L).
    #[must_use]
    pub const fn lung_volume_l(&self) -> f32 {
        self.lung_volume_l
    }

    /// Returns the most recently requested target subglottal pressure in Pascals.
    #[must_use]
    pub const fn target_pressure_pa(&self) -> f32 {
        self.target_pressure_pa
    }

    /// Returns the instantaneous passive elastic recoil pressure of the lungs and ribcage (Pa).
    #[must_use]
    pub const fn recoil_pressure_pa(&self) -> f32 {
        self.recoil_pressure_pa
    }

    /// Returns the current exertion / out-of-breath level in `[0.0, 1.0]`.
    #[must_use]
    pub const fn exertion(&self) -> f32 {
        self.exertion
    }

    /// Returns the elapsed speaking time in the current breath group in seconds.
    #[must_use]
    pub const fn breath_group_elapsed_s(&self) -> f32 {
        self.breath_group_elapsed_s
    }

    /// Returns the normalized usable lung volume fraction in `[0.0, 1.0]`.
    #[must_use]
    pub fn volume_fraction(&self) -> f32 {
        ((self.lung_volume_l - MIN_LUNG_VOLUME_L) / (MAX_LUNG_VOLUME_L - MIN_LUNG_VOLUME_L))
            .clamp(0.0, 1.0)
    }

    /// Refills lung volume by `amount_l` liters (clamped to functional vital capacity) and resets
    /// breath-group elapsed time.
    pub fn inhale(&mut self, amount_l: f32) {
        let delta = if amount_l.is_finite() {
            amount_l.max(0.0)
        } else {
            0.0
        };
        self.lung_volume_l = (self.lung_volume_l + delta).clamp(MIN_LUNG_VOLUME_L, MAX_LUNG_VOLUME_L);
        self.breath_group_elapsed_s = 0.0;
        self.recoil_pressure_pa = Self::compute_recoil(self.volume_fraction());
    }

    /// Sets the speaker's physical exertion / out-of-breath panting level (`0.0..=1.0`).
    pub fn set_exertion(&mut self, exertion: f32) {
        self.exertion = if exertion.is_finite() {
            exertion.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Advances lung volume, ribcage recoil, diaphragm stress push, and panting dynamics by `dt`
    /// seconds.
    ///
    /// - `target_pressure_pa`: prosodic target subglottal pressure in Pascals.
    /// - `glottal_flow_cm3_s`: instantaneous glottal volume velocity in cm³/s (`1 cm³ = 1e-3 L`).
    /// - `stress`: lexical/prosodic syllable stress (`0.0..=1.0`), adding a diaphragm push.
    /// - `is_breathing`: `true` during inhalation pauses, refilling lung volume.
    /// - `dt`: time step in seconds (`1 / sample_rate`).
    pub fn step(
        &mut self,
        target_pressure_pa: f32,
        glottal_flow_cm3_s: f32,
        stress: f32,
        is_breathing: bool,
        dt: f32,
    ) -> LungOutput {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let target = if target_pressure_pa.is_finite() {
            target_pressure_pa.max(0.0)
        } else {
            0.0
        };
        let flow = if glottal_flow_cm3_s.is_finite() {
            glottal_flow_cm3_s.max(0.0)
        } else {
            0.0
        };
        let stress_clamped = if stress.is_finite() {
            stress.clamp(0.0, 1.0)
        } else {
            0.0
        };

        self.target_pressure_pa = target;

        if is_breathing {
            // Inspiratory refill scales up slightly when out of breath; preserves fuller manual inhales.
            let refill_rate_l_s = 1.8 + 1.2 * self.exertion;
            let refill_cap_l = (3.4 + 0.9 * self.exertion).min(MAX_LUNG_VOLUME_L);
            if self.lung_volume_l < refill_cap_l {
                self.lung_volume_l = (self.lung_volume_l + refill_rate_l_s * dt)
                    .min(refill_cap_l)
                    .clamp(MIN_LUNG_VOLUME_L, MAX_LUNG_VOLUME_L);
            }
            self.breath_group_elapsed_s = 0.0;
        } else {
            // Exact physical air-volume drainage: 1 cm³/s = 1e-3 L/s.
            let drained_l = flow * dt * 1e-3;
            self.lung_volume_l =
                (self.lung_volume_l - drained_l).clamp(MIN_LUNG_VOLUME_L, MAX_LUNG_VOLUME_L);
            if flow > 10.0 || target > 50.0 {
                self.breath_group_elapsed_s += dt;
            }
        }

        let volume_fraction = self.volume_fraction();
        self.recoil_pressure_pa = Self::compute_recoil(volume_fraction);

        // Passive elastic recoil decays smoothly across a long breath group (~4.5 s time constant).
        let group_decay =
            (1.0 - 0.16 * (1.0 - (-self.breath_group_elapsed_s / 4.5).exp())).clamp(0.80, 1.0);
        let recoil_support = 0.94 + 0.12 * volume_fraction;

        // Below 25% usable lung capacity, subglottal pressure sags while vocal fry & breathiness rise.
        let low_vol = ((LOW_VOLUME_THRESHOLD - volume_fraction).max(0.0) / LOW_VOLUME_THRESHOLD)
            .clamp(0.0, 1.0);
        let empty_sag = 1.0 - 0.45 * low_vol;
        let fry_boost = (low_vol * low_vol * 0.45 + low_vol * 0.15).clamp(0.0, 0.60);

        // Diaphragm push spikes subglottal pressure gently on stressed syllables.
        let stress_push = 1.0 + 0.18 * stress_clamped;

        // Exertion drives rhythmic panting respiratory pressure pulses (1.6–3.0 Hz).
        let (pant_mod, pant_breath_pressure, pant_breathiness) = if self.exertion > 1e-4 {
            let pant_hz = 1.6 + 1.4 * self.exertion;
            self.pant_phase = (self.pant_phase + pant_hz * dt).fract();
            let wave = (self.pant_phase * TAU).sin();
            let p_mod = (1.0 + self.exertion * 0.26 * wave).clamp(0.65, 1.35);
            let breath_p = if is_breathing {
                self.exertion * 110.0 * (0.5 + 0.5 * wave)
            } else {
                0.0
            };
            let breath_b = self.exertion * 0.16 * (0.5 + 0.5 * wave);
            (p_mod, breath_p, breath_b)
        } else {
            (1.0, 0.0, 0.0)
        };

        let subglottal_pressure_pa = (target
            * group_decay
            * recoil_support
            * empty_sag
            * stress_push
            * pant_mod
            + pant_breath_pressure)
            .clamp(0.0, 3_000.0);
        let breathiness_boost = (low_vol * 0.22 + pant_breathiness).clamp(0.0, 0.45);

        LungOutput {
            subglottal_pressure_pa,
            breathiness_boost,
            fry_boost,
            volume_fraction,
        }
    }

    /// Computes passive elastic recoil pressure of the lung–thorax system in Pascals from
    /// normalized usable `volume_fraction`.
    #[inline]
    fn compute_recoil(volume_fraction: f32) -> f32 {
        ((volume_fraction - 0.15) * 1_400.0).clamp(-220.0, 1_200.0)
    }
}

/// Non-speech human vocalization and respiratory gesture primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonSpeechKind {
    /// Breathy descending-pitch open-glottis exhale swell.
    Sigh,
    /// Rhythmic `4.5–5.5 Hz` abdominal laughter pulses ("ha-ha-ha") with voicing bursts.
    Laugh,
    /// Pressed short low-`F0` high-gravel forceful abdominal grunt.
    Grunt,
    /// Double short harsh false-fold throat-clearing burst with high gravel and aspiration.
    ThroatClear,
    /// Sharp high-aspiration inhaled/abducted startle gasp.
    Gasp,
}

/// Instantaneous vocal-fold, respiratory, and jaw control frame for a non-speech vocalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonSpeechFrame {
    /// Fundamental-frequency scale factor relative to the speaker's `base_f0_hz`.
    pub f0_scale: f32,
    /// Subglottal driving pressure in Pascals.
    pub lung_pressure_pa: f32,
    /// Glottal adduction / voicing level (`0.0..=1.0`).
    pub voicing: f32,
    /// Additive glottal breathiness / aspiration boost (`0.0..=1.0`).
    pub breathiness_boost: f32,
    /// Additive ventricular false-fold gravel boost (`0.0..=1.0`).
    pub gravel_boost: f32,
    /// Target jaw openness (`0.0` = closed, `1.0` = wide open).
    pub jaw_open: f32,
}

/// Evaluates the physical control trajectory for a non-speech gesture of type `kind` at
/// normalized time `progress` in `[0.0, 1.0]` for a speaker with habitual pitch `base_f0_hz`.
#[must_use]
pub fn evaluate_non_speech(
    kind: NonSpeechKind,
    progress: f32,
    base_f0_hz: f32,
) -> NonSpeechFrame {
    let p = if progress.is_finite() {
        progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let f0 = if base_f0_hz.is_finite() {
        base_f0_hz.clamp(50.0, 450.0)
    } else {
        140.0
    };

    match kind {
        NonSpeechKind::Sigh => {
            // Soft exhale swell peaking near 22% progress, then gently trailing off.
            let rise = (p / 0.22).min(1.0);
            let fall = ((1.0 - p) / 0.78).clamp(0.0, 1.0);
            let env = (rise * PI * 0.5).sin() * fall.powf(1.3);

            NonSpeechFrame {
                f0_scale: (1.12 - 0.38 * p.powf(0.85)).clamp(0.70, 1.15),
                lung_pressure_pa: 620.0 * env,
                voicing: (0.58 * env * (1.0 - 0.65 * p)).clamp(0.0, 1.0),
                breathiness_boost: (0.68 * env).clamp(0.0, 1.0),
                gravel_boost: (0.14 * p * env).clamp(0.0, 1.0),
                jaw_open: (0.48 * env + 0.12).clamp(0.0, 1.0),
            }
        }
        NonSpeechKind::Laugh => {
            // 4.5–5.5 Hz rhythmic abdominal "ha-ha-ha" pulses modulated by natural bout taper.
            let pitch_norm = ((f0 - 90.0) / 220.0).clamp(0.0, 1.0);
            let pulses = 4.6 + 0.8 * pitch_norm; // 4.6..5.4 Hz over ~1 s bout
            let bout_env = ((p * PI).sin().max(0.0)).powf(0.35) * (1.0 - 0.42 * p);
            let pulse_u = (p * pulses).fract();
            let pulse_env = (pulse_u * PI).sin().max(0.0);
            // Each syllable begins aspirated ("h") then rises into a voiced burst ("a") and drops.
            let voiced_u = ((pulse_u - 0.18) / 0.64).clamp(0.0, 1.0);
            let voiced_burst = (voiced_u * PI).sin().max(0.0);
            let asp_burst = ((1.0 - (pulse_u / 0.35).min(1.0)) * PI * 0.5)
                .sin()
                .max(0.0);

            NonSpeechFrame {
                f0_scale: (1.28 - 0.30 * p + 0.12 * voiced_burst).clamp(0.85, 1.50),
                lung_pressure_pa: (260.0 + 900.0 * pulse_env) * bout_env,
                voicing: (0.92 * voiced_burst * bout_env).clamp(0.0, 1.0),
                breathiness_boost: ((0.16 + 0.52 * asp_burst) * bout_env).clamp(0.0, 1.0),
                gravel_boost: (0.12 * pulse_env * bout_env).clamp(0.0, 1.0),
                jaw_open: ((0.50 + 0.32 * pulse_env) * bout_env + 0.15).clamp(0.0, 1.0),
            }
        }
        NonSpeechKind::Grunt => {
            // Short pressed forceful low-F0 abdominal squeeze with strong false-fold gravel.
            let attack = (p / 0.16).min(1.0);
            let release = ((1.0 - p) / 0.40).clamp(0.0, 1.0);
            let env = (attack * PI * 0.5).sin() * (release * PI * 0.5).sin();
            let register_drop = ((f0 - 110.0).max(0.0) / 1_000.0).min(0.08);

            NonSpeechFrame {
                f0_scale: (0.76 - 0.10 * p - register_drop).clamp(0.55, 0.85),
                lung_pressure_pa: 1_380.0 * env,
                voicing: (0.95 * env).clamp(0.0, 1.0),
                breathiness_boost: (0.06 * env).clamp(0.0, 1.0),
                gravel_boost: (0.86 * env).clamp(0.0, 1.0),
                jaw_open: (0.28 * env + 0.08).clamp(0.0, 1.0),
            }
        }
        NonSpeechKind::ThroatClear => {
            // Double short harsh false-fold burst centered around p = 0.24 and p = 0.72 ("ahem-hem").
            let d1 = (p - 0.24) / 0.13;
            let d2 = (p - 0.72) / 0.14;
            let b1 = (-d1 * d1).exp();
            let b2 = (-d2 * d2).exp();
            let burst = (b1 * 0.92 + b2).clamp(0.0, 1.0);

            NonSpeechFrame {
                f0_scale: (0.78 + 0.14 * b2 - 0.06 * b1).clamp(0.65, 1.05),
                lung_pressure_pa: 1_180.0 * burst,
                voicing: (0.55 * burst).clamp(0.0, 1.0),
                breathiness_boost: (0.64 * burst).clamp(0.0, 1.0),
                gravel_boost: (0.95 * burst).clamp(0.0, 1.0),
                jaw_open: (0.26 + 0.18 * burst).clamp(0.0, 1.0),
            }
        }
        NonSpeechKind::Gasp => {
            // Sharp high-aspiration abducted startle burst.
            let rise = (p / 0.12).min(1.0);
            let tail = ((1.0 - p) / 0.88).clamp(0.0, 1.0).powf(1.6);
            let env = (rise * PI * 0.5).sin() * tail;

            NonSpeechFrame {
                f0_scale: (1.28 + 0.20 * env).clamp(1.15, 1.60),
                lung_pressure_pa: 1_050.0 * env,
                voicing: (0.14 * env).clamp(0.0, 1.0),
                breathiness_boost: (0.92 * env).clamp(0.0, 1.0),
                gravel_boost: (0.18 * env).clamp(0.0, 1.0),
                jaw_open: (0.78 * env + 0.12).clamp(0.0, 1.0),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lung_volume_drains_during_speech_and_elevates_fry_and_breathiness() {
        let mut lungs = LungModel::new();
        let initial_vol = lungs.lung_volume_l();
        assert!((initial_vol - REST_LUNG_VOLUME_L).abs() < 1e-4);

        let dt = 0.01_f32; // 10 ms control step
        let start = lungs.step(900.0, 350.0, 0.0, false, dt);
        assert!(start.volume_fraction > 0.50);
        assert!(start.fry_boost <= 1e-6);
        assert!(start.breathiness_boost <= 1e-6);

        // Speak continuously for 6 seconds at 360 cm³/s (~2.16 L drained).
        let mut end = start;
        for _ in 0..600 {
            end = lungs.step(900.0, 360.0, 0.0, false, dt);
            assert!(end.subglottal_pressure_pa.is_finite());
        }

        assert!(
            end.volume_fraction < 0.25,
            "expected lung volume fraction below 0.25 after long breath group, got {:.3}",
            end.volume_fraction
        );
        assert!(
            end.subglottal_pressure_pa < start.subglottal_pressure_pa * 0.82,
            "expected natural recoil pressure decay: start={:.1}, end={:.1}",
            start.subglottal_pressure_pa,
            end.subglottal_pressure_pa
        );
        assert!(
            end.fry_boost > 0.15,
            "expected low lung volume to elevate vocal fry boost, got {:.3}",
            end.fry_boost
        );
        assert!(
            end.breathiness_boost > 0.08,
            "expected low lung volume to elevate breathiness boost, got {:.3}",
            end.breathiness_boost
        );

        // Breathing refills lung volume and resets breath-group timer.
        let low_vol = lungs.lung_volume_l();
        for _ in 0..80 {
            let _ = lungs.step(0.0, 0.0, 0.0, true, dt);
        }
        assert!(lungs.lung_volume_l() > low_vol + 1.0);
        assert!(lungs.breath_group_elapsed_s() <= 1e-6);
    }

    #[test]
    fn lung_stress_push_and_manual_inhale_work_physically() {
        let mut lungs_a = LungModel::new();
        let mut lungs_b = LungModel::new();
        let dt = 0.001_f32;

        let unstressed = lungs_a.step(900.0, 250.0, 0.0, false, dt);
        let stressed = lungs_b.step(900.0, 250.0, 1.0, false, dt);
        assert!(
            stressed.subglottal_pressure_pa > unstressed.subglottal_pressure_pa * 1.12,
            "stressed syllable should produce diaphragm pressure spike: unstressed={:.1}, stressed={:.1}",
            unstressed.subglottal_pressure_pa,
            stressed.subglottal_pressure_pa
        );

        lungs_a.inhale(10.0);
        assert!((lungs_a.lung_volume_l() - MAX_LUNG_VOLUME_L).abs() < 1e-4);
        assert!((lungs_a.volume_fraction() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn lung_exertion_creates_rhythmic_panting_pulses() {
        let mut lungs = LungModel::new();
        lungs.set_exertion(0.9);
        let dt = 0.005_f32;

        let mut min_p = f32::INFINITY;
        let mut max_p = 0.0_f32;
        let mut max_breath = 0.0_f32;
        for _ in 0..200 {
            let out = lungs.step(800.0, 100.0, 0.0, false, dt);
            min_p = min_p.min(out.subglottal_pressure_pa);
            max_p = max_p.max(out.subglottal_pressure_pa);
            max_breath = max_breath.max(out.breathiness_boost);
        }
        assert!(
            max_p - min_p > 220.0,
            "expected rhythmic panting pressure pulses under high exertion: min={min_p:.1}, max={max_p:.1}"
        );
        assert!(
            max_breath > 0.10,
            "expected panting exertion to elevate breathiness: {max_breath:.3}"
        );
    }

    #[test]
    fn non_speech_sigh_has_descending_f0_and_breathy_swell() {
        let early = evaluate_non_speech(NonSpeechKind::Sigh, 0.18, 150.0);
        let late = evaluate_non_speech(NonSpeechKind::Sigh, 0.80, 150.0);
        assert!(
            early.f0_scale > late.f0_scale + 0.15,
            "sigh F0 should descend: early={:.3}, late={:.3}",
            early.f0_scale,
            late.f0_scale
        );
        assert!(early.breathiness_boost > 0.45);
        assert!(early.lung_pressure_pa > late.lung_pressure_pa);
    }

    #[test]
    fn non_speech_laugh_has_multiple_rhythmic_pulses() {
        let samples: Vec<NonSpeechFrame> = (0..=200)
            .map(|i| evaluate_non_speech(NonSpeechKind::Laugh, (i as f32) / 200.0, 140.0))
            .collect();
        let mut pressure_peaks = 0usize;
        for w in samples.windows(3) {
            if w[1].lung_pressure_pa > w[0].lung_pressure_pa
                && w[1].lung_pressure_pa >= w[2].lung_pressure_pa
                && w[1].lung_pressure_pa > 500.0
            {
                pressure_peaks += 1;
            }
        }
        assert!(
            (4..=6).contains(&pressure_peaks),
            "expected 4-6 rhythmic laugh pulses (~5 Hz), detected {pressure_peaks}"
        );
    }

    #[test]
    fn non_speech_grunt_throat_clear_and_gasp_have_distinct_profiles() {
        let grunt = evaluate_non_speech(NonSpeechKind::Grunt, 0.35, 130.0);
        assert!(grunt.f0_scale < 0.80, "grunt should have low F0 scale");
        assert!(grunt.gravel_boost > 0.70, "grunt should have high gravel");
        assert!(grunt.lung_pressure_pa > 1_000.0, "grunt should be forceful");
        assert!(grunt.voicing > 0.75, "grunt should be strongly pressed/voiced");

        let tc_first = evaluate_non_speech(NonSpeechKind::ThroatClear, 0.24, 130.0);
        let tc_dip = evaluate_non_speech(NonSpeechKind::ThroatClear, 0.48, 130.0);
        let tc_second = evaluate_non_speech(NonSpeechKind::ThroatClear, 0.72, 130.0);
        assert!(
            tc_first.lung_pressure_pa > tc_dip.lung_pressure_pa * 3.0
                && tc_second.lung_pressure_pa > tc_dip.lung_pressure_pa * 3.0,
            "throat clear should exhibit two distinct bursts separated by a dip"
        );
        assert!(tc_second.gravel_boost > 0.85 && tc_second.breathiness_boost > 0.55);

        let gasp = evaluate_non_speech(NonSpeechKind::Gasp, 0.14, 180.0);
        assert!(gasp.breathiness_boost > 0.75, "gasp should be highly aspirated");
        assert!(gasp.voicing < 0.25, "gasp should be mostly abducted/voiceless");
        assert!(gasp.jaw_open > 0.70, "gasp should open jaw wide");

        // All kinds remain finite for out-of-range / NaN inputs.
        for kind in [
            NonSpeechKind::Sigh,
            NonSpeechKind::Laugh,
            NonSpeechKind::Grunt,
            NonSpeechKind::ThroatClear,
            NonSpeechKind::Gasp,
        ] {
            for &prog in &[-0.5, 0.0, 0.5, 1.0, 1.5, f32::NAN] {
                let f = evaluate_non_speech(kind, prog, 120.0);
                assert!(f.f0_scale.is_finite());
                assert!(f.lung_pressure_pa.is_finite());
                assert!(f.voicing.is_finite());
                assert!(f.breathiness_boost.is_finite());
                assert!(f.gravel_boost.is_finite());
                assert!(f.jaw_open.is_finite());
            }
        }
    }
}
