//! Physical oral air-pressure buildup, stop-plosive release transients, and
//! Howe–McGowan (2005) jet-impingement-on-incisors aeroacoustic turbulence.
//!
//! Pure first-principles fluid mechanics in CGS/SI-consistent units (`1 Pa = 10 dyn/cm²`):
//! - [`OralPressureChamber`] integrates the compliant oral cavity volume behind an articulatory
//!   constriction (`C_oral dP/dt = U_in - U_out - U_velum`), naturally explaining why oral stops
//!   (`/p, t, k/`) accumulate subglottal-level pressure and release an impulsive plosive burst
//!   while nasals (`/m, n, ŋ/`) bleed pressure harmlessly through the open velopharyngeal port.
//! - [`JetIncisorAero`] generates dual-band fricative turbulence combining Strouhal-scaled
//!   incisor/obstacle impingement **dipole** radiation with free-jet shear **quadrupole** wash.

use std::f32::consts::PI;

use crate::rng::Rng;
use crate::tract::BiquadBandpass;

/// Conversion from Pascals (`N/m²`) to CGS `dyn/cm²` (`g / (cm·s²)`).
const PA_TO_DYN_CM2: f32 = 10.0;
/// Compliant oral cavity volume compliance (cm³/Pa), dominated by yielding cheek, tongue,
/// and pharyngeal soft-tissue wall compliance (~0.012 cm³/Pa -> ~25 ms stop pressure buildup).
const ORAL_COMPLIANCE_CM3_PER_PA: f32 = 0.012;
/// Nominal abducted transglottal effective area (cm²) governing subglottal-to-oral charging.
const NOMINAL_GLOTTAL_SUPPLY_AREA_CM2: f32 = 0.14;
/// Maximum velopharyngeal port area (cm²) when `velum_open == 1.0`.
const MAX_VELUM_PORT_AREA_CM2: f32 = 1.60;
/// Orifice vena-contracta discharge coefficient for a sharp articulatory constriction.
const ORIFICE_DISCHARGE_COEFF: f32 = 0.72;
/// Low-pressure viscous Poiseuille regularization constant (`dyn/cm²` scale) preventing
/// singular `sqrt(|P|)` derivatives as oral pressure crosses zero.
const VISCOUS_REG_EPS: f32 = 0.02;
/// Dynamic viscosity of warm humid air (`g / (cm·s)`).
const MU_AIR_G_CM_S: f32 = 1.85e-4;
/// Default warm air density (`g/cm³`).
const DEFAULT_AIR_DENSITY_G_CM3: f32 = 0.001_14;
/// Default warm humid air speed of sound (`cm/s`).
const DEFAULT_AIR_SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Oral cross-sectional area threshold (cm²) below which the oral tract is considered sealed.
const SEALED_AREA_THRESHOLD_CM2: f32 = 0.08;
/// Minimum intraoral pressure buildup (Pa) required to trigger a physical plosive release burst.
const BURST_PRESSURE_THRESHOLD_PA: f32 = 80.0;
/// Exponential decay time constant (s) of the stop-plosive pressure-release transient (~3.5 ms).
const BURST_DECAY_TAU_S: f32 = 0.0035;
/// Exponential retention time constant (s) of pre-release sealed pressure during continuous ramps.
const SEALED_MEMORY_TAU_S: f32 = 0.006;
/// Critical Reynolds number above which turbulent frication noise is generated.
const RE_CRIT: f32 = 1200.0;
/// Strouhal number governing jet-edge / incisor-impingement dipole peak scaling
/// (Howe & `McGowan` 2005).
const STROUHAL_INCISOR: f32 = 0.22;
/// Physical muscular/aerodynamic ceiling on constriction opening rate (`cm²/s`) used to bound
/// Howe–`McGowan` (2005) compressible Strouhal vortex-shedding transient pressure.
const MAX_OPENING_RATE_CM2_S: f32 = 600.0;
/// Dimensionless vortex-shedding pressure transfer coefficient (`p_burst ∝ ρ v_jet² sqrt(dA/dt)`).
const VORTEX_BURST_GAIN: f32 = 0.045;
/// Nominal alveolar front-cavity length (`cm`) used as reference for moving-obstacle centroid shifts.
const DEFAULT_FRONT_CAVITY_CM: f32 = 1.6;

/// Instantaneous aerodynamic state behind an oral constriction from [`OralPressureChamber`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OralAeroOutput {
    /// Supraglottal oral cavity air pressure behind the constriction in Pascals (`Pa`).
    pub oral_pressure_pa: f32,
    /// Orifice Bernoulli jet velocity through the minimum constriction in `cm/s`.
    pub jet_velocity_cm_s: f32,
    /// Dimensionless constriction Reynolds number (`Re = U_jet * d_eff / nu`).
    pub reynolds_number: f32,
    /// Physical stop-plosive release transient impulse (`>= 0.0`, positive during rapid release).
    pub burst_impulse: f32,
    /// Instantaneous positive constriction opening rate `dA/dt` in `cm²/s`.
    pub opening_rate_cm2_s: f32,
    /// Howe–`McGowan` (2005) compressible Strouhal vortex-shedding burst pressure in Pascals (`Pa`).
    pub vortex_burst_pa: f32,
}

/// Physical lumped-compliance oral pressure chamber modeling stop-plosive air-pressure buildup,
/// velopharyngeal nasal bleed, orifice Bernoulli jet velocity, and Howe–`McGowan` (2005)
/// compressible vortex-shedding release transients.
#[derive(Debug, Clone, Copy)]
pub struct OralPressureChamber {
    /// Effective oral cavity compliance `C_oral` in `cm³/Pa`.
    compliance_cm3_per_pa: f32,
    /// Instantaneous oral cavity gauge pressure in `Pa`.
    oral_pressure_pa: f32,
    /// Previous step's minimum oral cross-sectional area in `cm²`.
    prev_min_area_cm2: f32,
    /// Remembered sealed intraoral pressure (Pa) supporting both step and ramp stop releases.
    sealed_pressure_pa: f32,
    /// Damped release-burst transient envelope state.
    burst_state: f32,
    /// Most recent positive constriction opening rate `dA/dt` in `cm²/s`.
    last_opening_rate_cm2_s: f32,
    /// Damped compressible Strouhal vortex-shedding burst pressure state in `Pa`.
    vortex_burst_pa: f32,
}

impl Default for OralPressureChamber {
    fn default() -> Self {
        Self::new()
    }
}

impl OralPressureChamber {
    /// Creates a new zero-pressure [`OralPressureChamber`] with physiological human wall
    /// compliance (`0.012 cm³/Pa`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            compliance_cm3_per_pa: ORAL_COMPLIANCE_CM3_PER_PA,
            oral_pressure_pa: 0.0,
            prev_min_area_cm2: 1.0,
            sealed_pressure_pa: 0.0,
            burst_state: 0.0,
            last_opening_rate_cm2_s: 0.0,
            vortex_burst_pa: 0.0,
        }
    }

    /// Resets stored oral pressure, seal memory, and release-burst transient state to equilibrium.
    pub fn reset(&mut self) {
        self.oral_pressure_pa = 0.0;
        self.prev_min_area_cm2 = 1.0;
        self.sealed_pressure_pa = 0.0;
        self.burst_state = 0.0;
        self.last_opening_rate_cm2_s = 0.0;
        self.vortex_burst_pa = 0.0;
    }

    /// Returns the current intraoral gauge pressure in Pascals (`Pa`).
    #[must_use]
    pub const fn oral_pressure_pa(&self) -> f32 {
        self.oral_pressure_pa
    }

    /// Returns the most recent positive constriction opening rate `dA/dt` in `cm²/s`.
    #[must_use]
    pub const fn opening_rate_cm2_s(&self) -> f32 {
        self.last_opening_rate_cm2_s
    }

    /// Returns the current compressible Strouhal vortex-shedding burst pressure in Pascals (`Pa`).
    #[must_use]
    pub const fn vortex_burst_pa(&self) -> f32 {
        self.vortex_burst_pa
    }

    /// Advances the oral pressure chamber by `dt` seconds.
    ///
    /// Integrates `C_oral * dP_oral / dt = U_in - U_out - U_velum` via an unconditionally stable
    /// semi-implicit orifice Bernoulli step:
    /// - `U_in` charges the cavity from `(lung_pressure_pa - oral_pressure_pa)` and active
    ///   `glottal_flow_cm3_s` (capped cleanly when sealed).
    /// - `U_out` discharges through `min_oral_area_cm2` via Bernoulli orifice flow
    ///   `c_d * A_min * sqrt(2 * |P_oral| / rho)`.
    /// - `U_velum` bleeds pressure through the open velopharyngeal port (`velum_open`), preventing
    ///   nasals (`/m, n, ŋ/`) from building stop-plosive burst pressure.
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        lung_pressure_pa: f32,
        glottal_flow_cm3_s: f32,
        min_oral_area_cm2: f32,
        velum_open: f32,
        gas_density_g_cm3: f32,
        dt: f32,
    ) -> OralAeroOutput {
        let p_lung = if lung_pressure_pa.is_finite() {
            lung_pressure_pa.clamp(0.0, 5000.0)
        } else {
            0.0
        };
        let g_flow = if glottal_flow_cm3_s.is_finite() {
            glottal_flow_cm3_s.clamp(-1000.0, 2000.0)
        } else {
            0.0
        };
        let a_min = if min_oral_area_cm2.is_finite() {
            min_oral_area_cm2.clamp(1e-4, 20.0)
        } else {
            1.0
        };
        let velum = if velum_open.is_finite() {
            velum_open.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rho = if gas_density_g_cm3.is_finite() {
            gas_density_g_cm3.clamp(5e-5, 0.05)
        } else {
            DEFAULT_AIR_DENSITY_G_CM3
        };
        let dt_safe = if dt.is_finite() {
            dt.clamp(1e-6, 0.02)
        } else {
            1.0 / 44_100.0
        };

        let p_prev = self.oral_pressure_pa;

        // Smoothly regularized Bernoulli orifice conductance: G = c_d * A * 20 / sqrt(20*rho*|dP| + eps^2).
        // Approaches exact Bernoulli `c_d * A * sqrt(20 * |dP| / rho) / |dP|` for |dP| > 5 Pa and
        // smooth linear Poiseuille conductance as |dP| -> 0.
        let dp_in = (p_lung - p_prev).abs();
        let inv_denom_in =
            1.0 / (2.0 * PA_TO_DYN_CM2 * rho * dp_in + VISCOUS_REG_EPS * VISCOUS_REG_EPS).sqrt();
        let g_in = ORIFICE_DISCHARGE_COEFF
            * NOMINAL_GLOTTAL_SUPPLY_AREA_CM2
            * (2.0 * PA_TO_DYN_CM2)
            * inv_denom_in;

        // Viscous slit entrance factor reduces leakage through microscopic (< 0.03 cm²) closures.
        let slit_factor = (a_min / 0.03).clamp(0.0, 1.0);
        let cd_oral = ORIFICE_DISCHARGE_COEFF * (0.25 + 0.75 * slit_factor);
        let p_abs = p_prev.abs();
        let inv_denom_out =
            1.0 / (2.0 * PA_TO_DYN_CM2 * rho * p_abs + VISCOUS_REG_EPS * VISCOUS_REG_EPS).sqrt();
        let g_oral = cd_oral * a_min * (2.0 * PA_TO_DYN_CM2) * inv_denom_out;
        let a_velum = velum * MAX_VELUM_PORT_AREA_CM2;
        let g_velum = ORIFICE_DISCHARGE_COEFF * a_velum * (2.0 * PA_TO_DYN_CM2) * inv_denom_out;
        let g_out_total = g_oral + g_velum;

        // Active pulsatile glottal inflow scaled smoothly by remaining transglottal pressure
        // headroom so sealed oral pressure never overshoots subglottal lung pressure.
        let headroom = ((p_lung - p_prev) / p_lung.max(100.0)).clamp(0.0, 1.0);
        let u_glottal_net = g_flow.max(0.0) * headroom * 0.35;

        // Unconditionally stable semi-implicit pressure update.
        let compliance = self.compliance_cm3_per_pa;
        let p_next = (compliance * p_prev + dt_safe * (g_in * p_lung + u_glottal_net))
            / (compliance + dt_safe * (g_in + g_out_total));
        let p_clamped = if p_next.is_finite() {
            p_next.clamp(0.0, p_lung.max(p_prev).max(0.0))
        } else {
            0.0
        };
        self.oral_pressure_pa = p_clamped;

        // Track sealed pressure while the constriction is closed; decay memory when unsealed.
        if a_min < SEALED_AREA_THRESHOLD_CM2 {
            self.sealed_pressure_pa = p_clamped;
        } else {
            self.sealed_pressure_pa *= (-dt_safe / SEALED_MEMORY_TAU_S).exp();
        }

        // Detect rapid articulatory release from a pressurized sealed closure (supports both
        // discrete step openings and smooth spring-articulator ramps) and compute Howe–McGowan
        // (2005) compressible Strouhal vortex-shedding burst pressure `p_burst ∝ ρ v_jet² √(dA/dt)`.
        let area_delta = (a_min - self.prev_min_area_cm2).max(0.0);
        let area_rate = (area_delta / dt_safe).clamp(0.0, MAX_OPENING_RATE_CM2_S);
        self.last_opening_rate_cm2_s = area_rate;
        let p_release = p_prev.max(p_clamped).max(self.sealed_pressure_pa);

        let burst_decay = (-dt_safe / BURST_DECAY_TAU_S).exp();
        let vortex_inst_pa = if p_release > BURST_PRESSURE_THRESHOLD_PA
            && area_rate > 1.0
            && a_min >= SEALED_AREA_THRESHOLD_CM2
        {
            let p_rel_dyn = PA_TO_DYN_CM2 * p_release;
            let v_rel = (2.0 * p_rel_dyn)
                / (2.0 * rho * p_rel_dyn + VISCOUS_REG_EPS * VISCOUS_REG_EPS).sqrt();
            let dyn_pressure_pa = (0.5 * rho * v_rel * v_rel) / PA_TO_DYN_CM2;
            (VORTEX_BURST_GAIN * dyn_pressure_pa * area_rate.sqrt()).clamp(0.0, 1_200.0)
        } else {
            0.0
        };
        self.vortex_burst_pa = (self.vortex_burst_pa * burst_decay).max(vortex_inst_pa);
        if self.vortex_burst_pa < 1e-4 {
            self.vortex_burst_pa = 0.0;
        }

        let crossed_seal = self.prev_min_area_cm2 < SEALED_AREA_THRESHOLD_CM2
            && a_min >= SEALED_AREA_THRESHOLD_CM2;
        let fast_ramp_open = a_min < 0.35
            && area_rate > 8.0
            && self.sealed_pressure_pa > BURST_PRESSURE_THRESHOLD_PA;

        if p_release > BURST_PRESSURE_THRESHOLD_PA && (crossed_seal || fast_ramp_open) {
            let pressure_norm = ((p_release - BURST_PRESSURE_THRESHOLD_PA) / 720.0).clamp(0.0, 2.5);
            let rate_factor = (area_rate / 70.0).sqrt().clamp(0.30, 1.85);
            let kick = if crossed_seal {
                self.sealed_pressure_pa *= 0.25;
                pressure_norm * (area_delta / 0.12).clamp(0.35, 1.5) * rate_factor.clamp(0.65, 1.35)
            } else {
                pressure_norm * (area_delta / 0.12).clamp(0.0, 1.2) * rate_factor
            };
            self.burst_state = (self.burst_state + kick).clamp(0.0, 2.0);
        }

        // Decay the plosive release transient envelope (~3.5 ms).
        let burst_impulse = self.burst_state.clamp(0.0, 2.0);
        self.burst_state *= burst_decay;
        if self.burst_state < 1e-6 {
            self.burst_state = 0.0;
        }
        self.prev_min_area_cm2 = a_min;

        // Instantaneous Bernoulli jet velocity (cm/s) and orifice Reynolds number.
        let p_jet = p_clamped.max(0.0);
        let raw_jet_v = (2.0 * PA_TO_DYN_CM2 * p_jet)
            / (2.0 * PA_TO_DYN_CM2 * rho * p_jet + VISCOUS_REG_EPS * VISCOUS_REG_EPS).sqrt();
        // Microscopic sealed slits (< 0.03 cm²) experience strong laminar viscous retardation.
        let jet_velocity_cm_s = raw_jet_v * (0.20 + 0.80 * slit_factor);

        let nu_gas = (MU_AIR_G_CM_S / rho).clamp(0.02, 2.5);
        let d_eff_cm = 2.0 * (a_min / PI).sqrt();
        let reynolds_number = (cd_oral * jet_velocity_cm_s * d_eff_cm) / nu_gas;

        OralAeroOutput {
            oral_pressure_pa: p_clamped,
            jet_velocity_cm_s,
            reynolds_number,
            burst_impulse,
            opening_rate_cm2_s: area_rate,
            vortex_burst_pa: self.vortex_burst_pa,
        }
    }
}

/// Articulatory constriction phase driving [`PlosiveChamberState::step_stop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlosivePhase {
    /// Open oral tract (vowels, sonorants, fricatives, silence): zero plosive pressure charging.
    #[default]
    Open,
    /// Complete oral stop closure (`/p, b, t, d, k, g/`): builds intraoral pressure toward
    /// subglottal pressure unless vented through an open velum.
    Closure,
    /// Stop release burst: rapidly opens the constriction, shedding a bounded compressible
    /// Strouhal vortex transient while the front-cavity obstacle lengthens smoothly.
    Burst,
}

/// Compact compressible oral-chamber stop-plosive state tracking intraoral pressure buildup
/// during stop closures and emitting smooth, bounded Howe–`McGowan` (2005) front-cavity release
/// transient envelopes and moving-obstacle centroid shifts onto stop bursts.
#[derive(Debug, Clone, Copy)]
pub struct PlosiveChamberState {
    chamber: OralPressureChamber,
    smooth_area_cm2: f32,
    smooth_burst_env: f32,
    front_cavity_cm: f32,
}

impl Default for PlosiveChamberState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlosiveChamberState {
    /// Creates a new equilibrium [`PlosiveChamberState`] with zero stored intraoral pressure.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chamber: OralPressureChamber::new(),
            smooth_area_cm2: 1.8,
            smooth_burst_env: 0.0,
            front_cavity_cm: DEFAULT_FRONT_CAVITY_CM,
        }
    }

    /// Resets stored oral pressure, constriction area, front-cavity sweep, and burst envelope.
    pub fn reset(&mut self) {
        self.chamber.reset();
        self.smooth_area_cm2 = 1.8;
        self.smooth_burst_env = 0.0;
        self.front_cavity_cm = DEFAULT_FRONT_CAVITY_CM;
    }

    /// Returns the instantaneous intraoral gauge pressure in Pascals (`Pa`).
    #[must_use]
    pub const fn oral_pressure_pa(&self) -> f32 {
        self.chamber.oral_pressure_pa()
    }

    /// Returns the current bounded smooth plosive release burst envelope in `0.0..=0.55`.
    #[must_use]
    pub const fn burst_envelope(&self) -> f32 {
        self.smooth_burst_env
    }

    /// Returns the instantaneous compressible Strouhal vortex-shedding burst pressure (`Pa`).
    #[must_use]
    pub const fn vortex_burst_pa(&self) -> f32 {
        self.chamber.vortex_burst_pa()
    }

    /// Returns the current instantaneous front-cavity length in centimeters (`cm`).
    #[must_use]
    pub const fn front_cavity_cm(&self) -> f32 {
        self.front_cavity_cm
    }

    /// Advances the compressible plosive chamber by `dt` seconds.
    ///
    /// - [`PlosivePhase::Closure`]: seals constriction smoothly to `0.012 cm²` and charges oral
    ///   pressure toward subglottal pressure (`~820 Pa` voiceless, `~520 Pa` voiced).
    /// - [`PlosivePhase::Burst`]: opens rapidly toward `0.38 cm²`, releasing a smooth bounded
    ///   compressible Strouhal vortex-shedding transient (`tau_rise = 1.0 ms`, `tau_fall = 3.8 ms`)
    ///   while lengthening `front_cavity_cm` slightly as the articulator retracts from the obstacle.
    /// - [`PlosivePhase::Open`]: relaxes open to `1.8 cm²` with zero charging so vowels and
    ///   silence stay completely unaffected.
    ///
    /// Returns `(burst_envelope, obstacle_centroid_scale)`.
    pub fn step_stop(
        &mut self,
        phase: PlosivePhase,
        is_voiceless: bool,
        velum_open: f32,
        base_front_cavity_cm: f32,
        gas_density_g_cm3: f32,
        dt: f32,
    ) -> (f32, f32) {
        let dt_safe = if dt.is_finite() {
            dt.clamp(1e-6, 0.02)
        } else {
            1.0 / 44_100.0
        };
        let base_cav = if base_front_cavity_cm.is_finite() {
            base_front_cavity_cm.clamp(0.6, 6.5)
        } else {
            DEFAULT_FRONT_CAVITY_CM
        };

        let (target_area, area_tau, lung_p, target_cav) = match phase {
            PlosivePhase::Closure => (
                0.012_f32,
                0.0025_f32,
                if is_voiceless { 820.0 } else { 520.0 },
                base_cav,
            ),
            PlosivePhase::Burst => (
                0.38_f32,
                0.0018_f32,
                if is_voiceless { 820.0 } else { 520.0 },
                (base_cav + 0.35).clamp(0.6, 7.0),
            ),
            PlosivePhase::Open => (1.8_f32, 0.006_f32, 0.0_f32, base_cav),
        };

        let area_alpha = (1.0 - (-dt_safe / area_tau).exp()).clamp(1e-4, 1.0);
        self.smooth_area_cm2 += (target_area - self.smooth_area_cm2) * area_alpha;
        let cav_alpha = (1.0 - (-dt_safe / 0.0055).exp()).clamp(1e-4, 1.0);
        self.front_cavity_cm += (target_cav - self.front_cavity_cm) * cav_alpha;

        let aero = self.chamber.step(
            lung_p,
            0.0,
            self.smooth_area_cm2,
            velum_open,
            gas_density_g_cm3,
            dt_safe,
        );

        let raw_burst = if phase == PlosivePhase::Burst {
            (0.26 * aero.burst_impulse + 0.000_52 * aero.vortex_burst_pa).clamp(0.0, 0.55)
        } else {
            0.0
        };
        let env_tau = if raw_burst > self.smooth_burst_env {
            0.0010_f32
        } else {
            0.0038_f32
        };
        let env_alpha = (1.0 - (-dt_safe / env_tau).exp()).clamp(1e-4, 1.0);
        self.smooth_burst_env += (raw_burst - self.smooth_burst_env) * env_alpha;
        if self.smooth_burst_env < 1e-5 && raw_burst < 1e-5 {
            self.smooth_burst_env = 0.0;
        }

        let centroid_scale = (base_cav / self.front_cavity_cm.max(0.5)).clamp(0.84, 1.16);
        (self.smooth_burst_env, centroid_scale)
    }
}

/// Howe & `McGowan` (2005) jet-impingement-on-incisors dual-band aeroacoustic turbulence source.
///
/// Combines:
/// 1. A Strouhal-scaled incisor/obstacle impingement **dipole** peak (`f_peak ≈ St * U_jet / h_gap`)
///    tuned across alveolar (`/s/` `5.2–8.5 kHz`), postalveolar (`/sh/` `2.6–4.8 kHz`), and
///    dental/labiodental (`/f, th/` `1.8–7.5 kHz`) bands.
/// 2. A broadband free-jet shear **quadrupole** turbulence wash proportional to
///    `(Re - Re_crit)^1.5`.
#[derive(Debug, Clone)]
pub struct JetIncisorAero {
    /// Sharp bandpass filter shaping the incisor/edge-tone dipole impingement band.
    dipole_filter: BiquadBandpass,
    /// Broad bandpass filter shaping the free-jet shear quadrupole turbulence wash.
    quadrupole_filter: BiquadBandpass,
}

impl Default for JetIncisorAero {
    fn default() -> Self {
        Self::new()
    }
}

impl JetIncisorAero {
    /// Creates a new zero-initialized [`JetIncisorAero`] turbulence synthesizer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dipole_filter: BiquadBandpass::new(),
            quadrupole_filter: BiquadBandpass::new(),
        }
    }

    /// Resets internal dipole and quadrupole filter delay states.
    pub fn reset(&mut self) {
        self.dipole_filter.reset();
        self.quadrupole_filter.reset();
    }

    /// Generates one sample of dual-band turbulent frication noise.
    ///
    /// Returns exact `0.0` when `reynolds_number <= Re_crit` (`1200.0`) or `jet_velocity_cm_s`
    /// is non-positive, and finite spectrally shaped aeroacoustic turbulence above `Re_crit`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        reynolds_number: f32,
        jet_velocity_cm_s: f32,
        constriction_place_norm: f32,
        center_hz: f32,
        q: f32,
        gas_sound_speed_cm_s: f32,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> f32 {
        if !reynolds_number.is_finite()
            || reynolds_number <= RE_CRIT
            || !jet_velocity_cm_s.is_finite()
            || jet_velocity_cm_s <= 1.0
        {
            self.reset();
            return 0.0;
        }

        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8_000.0)
        } else {
            44_100.0
        };
        let nyquist_cap = sr * 0.44;
        let c_gas = if gas_sound_speed_cm_s.is_finite() {
            gas_sound_speed_cm_s.clamp(8_000.0, 150_000.0)
        } else {
            DEFAULT_AIR_SOUND_SPEED_CM_S
        };
        let gas_ratio = (c_gas / DEFAULT_AIR_SOUND_SPEED_CM_S).clamp(0.35, 3.0);
        let place = if constriction_place_norm.is_finite() {
            constriction_place_norm.clamp(0.0, 1.0)
        } else {
            0.85
        };
        let target_fc = if center_hz.is_finite() {
            center_hz.clamp(250.0, nyquist_cap)
        } else {
            4500.0
        };
        let target_q = if q.is_finite() {
            q.clamp(0.4, 15.0)
        } else {
            2.5
        };
        let u_jet = jet_velocity_cm_s.clamp(1.0, 25_000.0);

        // Place-dependent jet-to-obstacle gap `h_gap` (cm), sibilant/fricative frequency bounds,
        // incisor impingement efficiency, and dipole selectivity.
        let (h_gap_cm, band_lo_air, band_hi_air, dipole_q, obstacle_eff) = if place > 0.92 {
            // Labiodental / dental (/f, v, th, dh/): broadband distributed lip-teeth baffle.
            (
                0.16_f32,
                1800.0_f32,
                7500.0_f32,
                (target_q * 0.65).clamp(0.45, 2.2),
                0.55_f32,
            )
        } else if place >= 0.82 {
            // Alveolar sibilant (/s, z/): tight high-speed jet impinging directly on incisors.
            (
                0.11_f32,
                5200.0_f32,
                8500.0_f32,
                (target_q * 1.15).clamp(1.4, 10.0),
                1.0_f32,
            )
        } else if place >= 0.68 {
            // Postalveolar sibilant (/sh, zh/): sublingual front cavity + incisor obstacle.
            (
                0.21_f32,
                2600.0_f32,
                4800.0_f32,
                target_q.clamp(1.0, 8.0),
                0.90_f32,
            )
        } else {
            // Palatal / velar / glottal (/k, x, h/): wider channel, softer obstacle impingement.
            (
                0.28_f32,
                900.0_f32,
                4200.0_f32,
                target_q.clamp(0.6, 5.0),
                0.65_f32,
            )
        };

        // 1. Edge-tone / incisor-impingement dipole band: Strouhal scaling blended with acoustic
        // cavity center frequency, scaled by gas speed of sound.
        let f_strouhal = STROUHAL_INCISOR * (u_jet / h_gap_cm) * gas_ratio;
        let band_lo = (band_lo_air * gas_ratio).clamp(250.0, nyquist_cap * 0.92);
        let band_hi = (band_hi_air * gas_ratio).clamp(band_lo + 100.0, nyquist_cap);
        let f_dipole = (0.65 * (target_fc * gas_ratio) + 0.35 * f_strouhal).clamp(band_lo, band_hi);

        let re_excess = (reynolds_number - RE_CRIT).max(0.0);
        let mach = (u_jet / c_gas).clamp(0.0, 0.35);
        let mach_norm = mach / 0.09;
        let dipole_amp =
            (obstacle_eff * (mach_norm * mach_norm) * (re_excess / 1800.0).clamp(0.0, 1.5))
                .clamp(0.0, 1.2);

        self.dipole_filter.configure(f_dipole, dipole_q, sr);
        let dipole_out = self.dipole_filter.process(rng.next_bipolar()) * dipole_amp;

        // 2. Free-jet quadrupole shear turbulence: broadband mid-high wash ∝ (Re - Re_crit)^1.5.
        let f_quad = (f_dipole * 0.72).clamp(900.0, nyquist_cap * 0.92);
        self.quadrupole_filter.configure(f_quad, 0.75, sr);
        let quad_re = (re_excess / 2500.0).powf(1.5).clamp(0.0, 1.2);
        let quad_amp = quad_re * (0.22 + 0.18 * (1.0 - obstacle_eff));
        let quad_out = self.quadrupole_filter.process(rng.next_bipolar()) * quad_amp;

        (dipole_out + quad_out).clamp(-2.5, 2.5)
    }

    /// Generates one sample of dual-band turbulent frication/burst noise with Howe–`McGowan`
    /// (2005) moving-obstacle front-cavity centroid shifting and constriction opening-rate
    /// vortex-shedding gain scaling.
    ///
    /// As `front_cavity_len_cm` lengthens (e.g., tongue pulling back from the incisors/alveolar
    /// ridge), the quarter-wave obstacle-jet peak shifts smoothly downward; higher positive
    /// `opening_rate_cm2_s` (`dA/dt`) transiently strengthens vortex-shedding dipole radiation.
    #[allow(clippy::too_many_arguments)]
    pub fn step_moving_obstacle(
        &mut self,
        reynolds_number: f32,
        jet_velocity_cm_s: f32,
        constriction_place_norm: f32,
        front_cavity_len_cm: f32,
        opening_rate_cm2_s: f32,
        center_hz: f32,
        q: f32,
        gas_sound_speed_cm_s: f32,
        sample_rate_hz: f32,
        rng: &mut Rng,
    ) -> f32 {
        let sr = if sample_rate_hz.is_finite() {
            sample_rate_hz.max(8_000.0)
        } else {
            44_100.0
        };
        let c_gas = if gas_sound_speed_cm_s.is_finite() {
            gas_sound_speed_cm_s.clamp(8_000.0, 150_000.0)
        } else {
            DEFAULT_AIR_SOUND_SPEED_CM_S
        };
        let cav_len = if front_cavity_len_cm.is_finite() {
            front_cavity_len_cm.clamp(0.6, 6.5)
        } else {
            DEFAULT_FRONT_CAVITY_CM
        };
        let rate = if opening_rate_cm2_s.is_finite() {
            opening_rate_cm2_s.clamp(0.0, MAX_OPENING_RATE_CM2_S)
        } else {
            0.0
        };
        let gas_ratio = (c_gas / DEFAULT_AIR_SOUND_SPEED_CM_S).clamp(0.35, 3.0);
        // Quarter-wave front-cavity resonance normalized back to terrestrial air coordinates
        // (since `step` applies `gas_ratio` internally).
        let f_front_air = (DEFAULT_AIR_SOUND_SPEED_CM_S / (4.0 * cav_len)).clamp(900.0, 9_000.0);
        let base_fc = if center_hz.is_finite() {
            center_hz.clamp(250.0, sr * 0.44)
        } else {
            4500.0
        };
        let shifted_fc =
            (0.55 * base_fc + 0.45 * f_front_air).clamp(250.0, (sr * 0.44) / gas_ratio);
        let rate_boost = (1.0 + 0.035 * rate.sqrt()).clamp(1.0, 1.85);
        let sample = self.step(
            reynolds_number,
            jet_velocity_cm_s,
            constriction_place_norm,
            shifted_fc,
            q,
            c_gas,
            sr,
            rng,
        );
        (sample * rate_boost).clamp(-2.5, 2.5)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    #[test]
    fn sealed_closure_builds_pressure_while_open_velum_bleeds_it() {
        let dt = 1.0 / 44_100.0_f32;
        let lung_p = 820.0_f32;

        // 1. Sealed oral stop (/p, t, k/): velum closed, tight oral seal (0.01 cm²).
        let mut stop_chamber = OralPressureChamber::new();
        let mut stop_out = OralAeroOutput::default();
        for _ in 0..3000 {
            stop_out = stop_chamber.step(lung_p, 0.0, 0.01, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
            assert!(stop_out.oral_pressure_pa.is_finite());
        }
        assert!(
            stop_out.oral_pressure_pa > lung_p * 0.80,
            "expected sealed oral stop pressure to build toward lung pressure ({lung_p} Pa), got {:.1} Pa",
            stop_out.oral_pressure_pa
        );
        assert!(
            stop_out.oral_pressure_pa <= lung_p + 1e-2,
            "oral pressure must not exceed lung pressure: {:.1} Pa",
            stop_out.oral_pressure_pa
        );

        // 2. Nasal consonant (/m, n/): identical oral seal (0.01 cm²) with open velum (0.6).
        let mut nasal_chamber = OralPressureChamber::new();
        let mut nasal_out = OralAeroOutput::default();
        for _ in 0..3000 {
            nasal_out = nasal_chamber.step(lung_p, 120.0, 0.01, 0.6, DEFAULT_AIR_DENSITY_G_CM3, dt);
            assert!(nasal_out.oral_pressure_pa.is_finite());
        }
        assert!(
            nasal_out.oral_pressure_pa < 80.0,
            "expected open velum to bleed oral pressure (< 80 Pa), got {:.1} Pa",
            nasal_out.oral_pressure_pa
        );
    }

    #[test]
    fn opening_constriction_after_buildup_triggers_burst_and_high_jet_velocity() {
        let dt = 1.0 / 44_100.0_f32;
        let lung_p = 850.0_f32;

        // Build pressure during a 50 ms stop closure.
        let mut chamber = OralPressureChamber::new();
        for _ in 0..2205 {
            let out = chamber.step(lung_p, 0.0, 0.01, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
            assert!(out.burst_impulse.abs() < 1e-6, "no burst while sealed");
        }
        assert!(chamber.oral_pressure_pa() > 600.0);

        // Suddenly release the oral constriction to 0.30 cm².
        let release = chamber.step(lung_p, 0.0, 0.30, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
        assert!(
            release.burst_impulse > 0.25,
            "expected strong positive plosive burst_impulse on release, got {}",
            release.burst_impulse
        );
        assert!(
            release.jet_velocity_cm_s > 2000.0,
            "expected high orifice jet velocity on release (> 2000 cm/s), got {:.1}",
            release.jet_velocity_cm_s
        );
        assert!(
            release.reynolds_number > RE_CRIT,
            "expected turbulent Reynolds number on stop release, got {:.1}",
            release.reynolds_number
        );

        // Verify smooth ramp release (5 ms opening) also produces a positive burst impulse.
        chamber.reset();
        assert!((chamber.oral_pressure_pa() - 0.0).abs() < 1e-6);
        for _ in 0..2205 {
            let _ = chamber.step(lung_p, 0.0, 0.01, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
        }
        let mut peak_ramp_burst = 0.0_f32;
        for step_idx in 0..220 {
            let frac = (step_idx as f32) / 220.0;
            let area = 0.01 + 0.34 * frac;
            let out = chamber.step(lung_p, 0.0, area, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
            peak_ramp_burst = peak_ramp_burst.max(out.burst_impulse);
        }
        assert!(
            peak_ramp_burst > 0.20,
            "expected smooth ramp stop release to trigger burst_impulse, got {peak_ramp_burst}"
        );

        // Verify releasing an open-velum nasal seal triggers zero plosive burst.
        let mut nasal = OralPressureChamber::new();
        for _ in 0..2205 {
            let _ = nasal.step(lung_p, 100.0, 0.01, 0.6, DEFAULT_AIR_DENSITY_G_CM3, dt);
        }
        let nasal_release = nasal.step(lung_p, 100.0, 0.30, 0.6, DEFAULT_AIR_DENSITY_G_CM3, dt);
        assert!(
            nasal_release.burst_impulse.abs() < 1e-6,
            "nasal release should not trigger plosive burst, got {}",
            nasal_release.burst_impulse
        );
    }

    #[test]
    fn jet_incisor_aero_outputs_silence_below_re_crit_and_shaped_noise_above() {
        let sr = 44_100.0_f32;
        let mut aero = JetIncisorAero::new();
        let mut rng = Rng::new(1337);

        // 1. Strictly silent at or below Re_crit.
        for re in [0.0_f32, 600.0, RE_CRIT] {
            for _ in 0..128 {
                let sample = aero.step(
                    re,
                    2500.0,
                    0.87,
                    6500.0,
                    3.5,
                    DEFAULT_AIR_SOUND_SPEED_CM_S,
                    sr,
                    &mut rng,
                );
                assert_eq!(sample, 0.0, "expected silence at Re={re}, got {sample}");
            }
        }

        // 2. Shaped finite turbulence above Re_crit, with /s/ brighter than /sh/.
        let measure_centroid_ratio = |place: f32, center_hz: f32, q: f32| -> (f32, f32) {
            let mut aero_src = JetIncisorAero::new();
            let mut local_rng = Rng::new(4242);
            let mut buf = Vec::with_capacity(2048);
            let mut rms_sq = 0.0_f32;
            for _ in 0..2048 {
                let s = aero_src.step(
                    4600.0,
                    3300.0,
                    place,
                    center_hz,
                    q,
                    DEFAULT_AIR_SOUND_SPEED_CM_S,
                    sr,
                    &mut local_rng,
                );
                assert!(
                    s.is_finite() && s.abs() <= 2.5,
                    "unbounded aero sample: {s}"
                );
                rms_sq += s * s;
                buf.push(s);
            }
            let goertzel_mag = |freq_hz: f32| -> f32 {
                let omega = f64::from(TAU * freq_hz / sr);
                let coeff = 2.0 * omega.cos();
                let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
                for &x in &buf {
                    let s0 = f64::from(x) + coeff * s1 - s2;
                    s2 = s1;
                    s1 = s0;
                }
                (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() as f32
            };
            let hi_band = goertzel_mag(6200.0) + goertzel_mag(6800.0);
            let mid_band = goertzel_mag(3000.0) + goertzel_mag(3600.0);
            ((rms_sq / 2048.0).sqrt(), hi_band / mid_band.max(1e-6))
        };

        let (alveolar_rms, alveolar_ratio) = measure_centroid_ratio(0.87, 6500.0, 3.5);
        let (postalveolar_rms, postalveolar_ratio) = measure_centroid_ratio(0.75, 3300.0, 2.5);
        assert!(
            alveolar_rms > 1e-3,
            "expected audible /s/ turbulence, rms={alveolar_rms}"
        );
        assert!(
            postalveolar_rms > 1e-3,
            "expected audible /sh/ turbulence, rms={postalveolar_rms}"
        );
        assert!(
            alveolar_ratio > postalveolar_ratio * 2.0,
            "expected /s/ hi/mid ratio ({alveolar_ratio:.2}) > 2x /sh/ ({postalveolar_ratio:.2})"
        );
    }

    #[test]
    fn aero_models_handle_non_finite_and_exotic_gas_media() {
        let mut chamber = OralPressureChamber::new();
        let mut aero = JetIncisorAero::new();
        let mut rng = Rng::new(77);

        let nan_out = chamber.step(f32::NAN, f32::INFINITY, f32::NAN, f32::NAN, 0.0, f32::NAN);
        assert!(
            nan_out.oral_pressure_pa.is_finite()
                && nan_out.jet_velocity_cm_s.is_finite()
                && nan_out.reynolds_number.is_finite()
                && nan_out.burst_impulse.is_finite()
        );
        let nan_noise = aero.step(
            f32::NAN,
            f32::INFINITY,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            &mut rng,
        );
        assert_eq!(nan_noise, 0.0);

        // Helium & SF6 atmospheres stay bounded and finite.
        for (c_cm_s, rho) in [(97_000.0_f32, 0.000_178_f32), (13_400.0, 0.006_17)] {
            chamber.reset();
            aero.reset();
            for _ in 0..512 {
                let st = chamber.step(800.0, 80.0, 0.08, 0.0, rho, 1.0 / 44_100.0);
                let n = aero.step(
                    st.reynolds_number,
                    st.jet_velocity_cm_s,
                    0.86,
                    6000.0,
                    3.0,
                    c_cm_s,
                    44_100.0,
                    &mut rng,
                );
                assert!(st.oral_pressure_pa.is_finite() && n.is_finite());
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn compressible_release_burst_scales_with_opening_rate_and_stays_bounded() {
        let dt = 1.0 / 44_100.0_f32;
        let lung_p = 840.0_f32;

        let measure_ramp_release = |ramp_ms: f32| -> (f32, f32, f32) {
            let mut chamber = OralPressureChamber::new();
            // 45 ms sealed stop closure buildup.
            for _ in 0..1_985 {
                let st = chamber.step(lung_p, 0.0, 0.01, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
                assert!(st.burst_impulse.abs() < 1e-6 && st.vortex_burst_pa.abs() < 1e-6);
            }
            let steps = ((ramp_ms * 0.001) / dt).round().max(1.0) as usize;
            let mut peak_burst = 0.0_f32;
            let mut peak_vortex = 0.0_f32;
            let mut peak_rate = 0.0_f32;
            for idx in 1..=steps {
                let frac = (idx as f32) / (steps as f32);
                let area = 0.01 + 0.34 * frac;
                let st = chamber.step(lung_p, 0.0, area, 0.0, DEFAULT_AIR_DENSITY_G_CM3, dt);
                assert!(
                    st.burst_impulse.is_finite()
                        && st.burst_impulse <= 2.0
                        && st.vortex_burst_pa.is_finite()
                        && st.vortex_burst_pa <= 1_200.0
                );
                peak_burst = peak_burst.max(st.burst_impulse);
                peak_vortex = peak_vortex.max(st.vortex_burst_pa);
                peak_rate = peak_rate.max(st.opening_rate_cm2_s);
            }
            (peak_burst, peak_vortex, peak_rate)
        };

        let (fast_burst, fast_vortex, fast_rate) = measure_ramp_release(2.5);
        let (slow_burst, slow_vortex, slow_rate) = measure_ramp_release(20.0);

        assert!(
            fast_rate > slow_rate * 5.0,
            "fast release must have higher dA/dt: fast={fast_rate:.1}, slow={slow_rate:.1}"
        );
        assert!(
            fast_vortex > slow_vortex * 1.8 && fast_vortex > 120.0,
            "Howe-McGowan vortex burst pressure must scale with sqrt(dA/dt): fast={fast_vortex:.1} Pa, slow={slow_vortex:.1} Pa"
        );
        assert!(
            fast_burst > slow_burst * 1.4 && fast_burst <= 2.0,
            "faster constriction opening must emit stronger bounded burst impulse: fast={fast_burst:.3}, slow={slow_burst:.3}"
        );

        // PlosiveChamberState builds pressure cleanly on Closure and releases a bounded burst.
        let mut plosive = PlosiveChamberState::new();
        for _ in 0..2_000 {
            let (env, _) = plosive.step_stop(
                PlosivePhase::Closure,
                true,
                0.0,
                1.4,
                DEFAULT_AIR_DENSITY_G_CM3,
                dt,
            );
            assert!(env < 1e-4);
        }
        assert!(
            plosive.oral_pressure_pa() > 550.0,
            "expected stop closure pressure buildup > 550 Pa, got {:.1}",
            plosive.oral_pressure_pa()
        );
        let mut peak_env = 0.0_f32;
        let mut max_step_delta = 0.0_f32;
        let mut prev_env = 0.0_f32;
        let mut final_scale = 1.0_f32;
        for _ in 0..441 {
            let (env, scale) = plosive.step_stop(
                PlosivePhase::Burst,
                true,
                0.0,
                1.4,
                DEFAULT_AIR_DENSITY_G_CM3,
                dt,
            );
            max_step_delta = max_step_delta.max((env - prev_env).abs());
            prev_env = env;
            peak_env = peak_env.max(env);
            final_scale = scale;
        }
        assert!(
            peak_env > 0.10 && peak_env <= 0.55 && max_step_delta < 0.02,
            "plosive release envelope must be audible, bounded, and click-free: peak={peak_env:.3}, max_delta={max_step_delta:.4}"
        );
        assert!(
            final_scale < 0.96,
            "retracting obstacle should lengthen front cavity and shift centroid downward: scale={final_scale:.3}"
        );

        // Moving-obstacle jet shifts centroid downward as front-cavity length increases.
        let measure_moving_ratio = |front_cav_cm: f32| -> f32 {
            let mut src = JetIncisorAero::new();
            let mut rng = Rng::new(909);
            let sr = 44_100.0_f32;
            let mut buf = Vec::with_capacity(2048);
            for _ in 0..2048 {
                let y = src.step_moving_obstacle(
                    4_500.0,
                    3_400.0,
                    0.83,
                    front_cav_cm,
                    120.0,
                    5_500.0,
                    2.8,
                    DEFAULT_AIR_SOUND_SPEED_CM_S,
                    sr,
                    &mut rng,
                );
                assert!(y.is_finite() && y.abs() <= 2.5);
                buf.push(y);
            }
            let goertzel = |freq_hz: f32| -> f32 {
                let omega = f64::from(TAU * freq_hz / sr);
                let coeff = 2.0 * omega.cos();
                let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
                for &x in &buf {
                    let s0 = f64::from(x) + coeff * s1 - s2;
                    s2 = s1;
                    s1 = s0;
                }
                (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() as f32
            };
            goertzel(6_400.0) / goertzel(5_200.0).max(1e-6)
        };
        let short_cav_ratio = measure_moving_ratio(1.2);
        let long_cav_ratio = measure_moving_ratio(2.4);
        assert!(
            short_cav_ratio > long_cav_ratio * 1.15,
            "short front cavity must emphasize higher frequencies than retracted obstacle: short={short_cav_ratio:.3}, long={long_cav_ratio:.3}"
        );
    }
}
