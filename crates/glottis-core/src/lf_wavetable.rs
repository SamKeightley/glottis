//! 128-bin cyclic QCP glottal derivative wavetables, multi-effort bank, and 32-cycle residual manifold.

use crate::profile::{SpeakerProfile, WallMaterial};

/// Fixed normalized glottal closure instant (GCI) anchor (`φ = 0.60`, bin `77` of `128`)
/// used for `te`-warped direct glottal derivative wavetable lookup.
const GCI_PHASE: f32 = 0.60;
/// Exact discrete bin phase (`77 / 128 ≈ 0.6015625`) anchoring the QCP GCI trough at bin `77`.
const GCI_BIN_PHASE: f64 = 77.0 / 128.0;
/// Maximum number of distinct glottal residual cycles stored in a [`GlottalManifold`].
const MAX_MANIFOLD_CYCLES: usize = 32;
/// Number of organically distinct cycles synthesized by [`GlottalManifold::for_profile`].
const PROFILE_MANIFOLD_CYCLES: usize = 16;

/// Per-cycle mucosal perturbation parameters for synthesizing distinct [`GlottalManifold`] cycles.
#[derive(Debug, Clone, Copy)]
struct QcpManifoldPerturb {
    open_exp_delta: f64,
    phi_zero_delta: f64,
    phi_start_delta: f64,
    knee_center_delta: f64,
    knee_amp_scale: f64,
    tau_ret_scale: f64,
    rebound_center_delta: f64,
    rebound_amp_scale: f64,
    stoch_amp_delta: f64,
    stoch_peak_delta: f64,
}

impl QcpManifoldPerturb {
    /// Zero perturbation yielding the canonical baseline QCP cycle.
    const ZERO: Self = Self {
        open_exp_delta: 0.0,
        phi_zero_delta: 0.0,
        phi_start_delta: 0.0,
        knee_center_delta: 0.0,
        knee_amp_scale: 1.0,
        tau_ret_scale: 1.0,
        rebound_center_delta: 0.0,
        rebound_amp_scale: 1.0,
        stoch_amp_delta: 0.0,
        stoch_peak_delta: 0.0,
    };
}

/// Living multi-cycle QCP glottal residual manifold storing up to 32 organically distinct,
/// zero-DC, peak-normalized (`min == -1.0`), GCI-at-`φ = 0.60` glottal flow-derivative
/// templates and matched unit-mean post-GCI stochastic turbulence envelopes.
///
/// Stepped cycle-by-cycle on [`crate::LfGlottis`] via a smooth local Markov-chain neighbor walk
/// (`-2..=+2` modulo `cycles.len()`) with a click-free `0..0.12` cosine crossfade across
/// glottal phase wrap.
#[derive(Debug, Clone, PartialEq)]
pub struct GlottalManifold {
    /// Distinct zero-DC, `min == -1.0`, GCI-at-`φ = 0.60` flow-derivative templates (up to 32).
    pub cycles: Vec<[f32; 128]>,
    /// Matched unit-mean intra-cycle stochastic turbulence envelopes (same length as `cycles`).
    pub stochastic_envs: Vec<[f32; 128]>,
    /// Crossfade blend factor (`0.0` = pure parametric LF, `1.0` = pure manifold).
    pub blend: f32,
}

impl GlottalManifold {
    /// Validates and constructs a [`GlottalManifold`] from raw flow-derivative cycles and
    /// optional matched stochastic envelopes, sanitizing every cycle to exact zero DC and
    /// `min == -1.0`, normalizing stochastic envelopes to unit mean, and capping at 32 cycles.
    ///
    /// Returns `None` if `cycles` is empty, all cycles are degenerate/flat, or `blend <= 0.0`
    /// (or non-finite).
    #[must_use]
    pub fn from_cycles(
        cycles: &[[f32; 128]],
        stochastic_envs: &[[f32; 128]],
        blend: f32,
    ) -> Option<Self> {
        if cycles.is_empty() || !blend.is_finite() || blend <= 0.0 {
            return None;
        }
        let count = cycles.len().min(MAX_MANIFOLD_CYCLES);
        let mut clean_cycles = Vec::with_capacity(count);
        let mut clean_envs = Vec::with_capacity(count);

        for (idx, raw_cycle) in cycles.iter().take(count).enumerate() {
            let mut buf = [0.0_f64; 128];
            let mut sum = 0.0_f64;
            for (dst, &val) in buf.iter_mut().zip(raw_cycle.iter()) {
                let safe = if val.is_finite() { f64::from(val) } else { 0.0 };
                *dst = safe;
                sum += safe;
            }
            let mean = sum / 128.0;
            let mut min_val = 0.0_f64;
            for val in &mut buf {
                *val -= mean;
                min_val = min_val.min(*val);
            }
            if min_val >= -1e-6 {
                continue;
            }
            let scale = 1.0 / (-min_val);
            let sanitized_cycle: [f32; 128] = std::array::from_fn(|bin| (buf[bin] * scale) as f32);

            let sanitized_env: [f32; 128] = if let Some(raw_env) = stochastic_envs.get(idx) {
                let mut ebuf = [0.0_f64; 128];
                let mut esum = 0.0_f64;
                for (dst, &val) in ebuf.iter_mut().zip(raw_env.iter()) {
                    let safe = if val.is_finite() {
                        f64::from(val).clamp(0.05, 4.0)
                    } else {
                        1.0
                    };
                    *dst = safe;
                    esum += safe;
                }
                let emean = (esum / 128.0).max(1e-6);
                std::array::from_fn(|bin| (ebuf[bin] / emean) as f32)
            } else {
                [1.0; 128]
            };

            clean_cycles.push(sanitized_cycle);
            clean_envs.push(sanitized_env);
        }

        if clean_cycles.is_empty() {
            return None;
        }
        Some(Self {
            cycles: clean_cycles,
            stochastic_envs: clean_envs,
            blend: blend.clamp(0.0, 1.0),
        })
    }

    /// Synthesizes a 16-cycle living QCP glottal residual manifold around `profile`'s modal
    /// human glottal shape using smooth deterministic mucosal perturbations (opening dome skew,
    /// pre-closure `F1`/mucosal knee phase, return-phase width `±8%`, and post-GCI rebound).
    ///
    /// Returns `None` for non-`LivingMucosa` wall materials, avian syrinx voices
    /// (`syrinx_ratio > 0.05`), or ultra-pressed presets (`glottal_rd < 0.45`).
    #[must_use]
    pub fn for_profile(profile: &SpeakerProfile) -> Option<Self> {
        let shape = extract_qcp_speaker_shape(profile)?;
        let mut cycles = Vec::with_capacity(PROFILE_MANIFOLD_CYCLES);
        let mut stochastic_envs = Vec::with_capacity(PROFILE_MANIFOLD_CYCLES);

        for idx in 0..PROFILE_MANIFOLD_CYCLES {
            let theta = std::f64::consts::TAU * (idx as f64) / (PROFILE_MANIFOLD_CYCLES as f64);
            let pert = QcpManifoldPerturb {
                open_exp_delta: 0.10 * theta.sin() + 0.04 * (2.0 * theta + 0.6).cos(),
                phi_zero_delta: 0.005 * (theta + 0.9).cos() + 0.002 * (3.0 * theta + 0.4).sin(),
                phi_start_delta: 0.007 * (theta + 2.1).sin() - 0.003 * (2.0 * theta + 1.1).cos(),
                knee_center_delta: 0.016 * (theta + 1.4).sin() + 0.006 * (3.0 * theta + 0.8).cos(),
                knee_amp_scale: (1.0
                    + 0.18 * (theta + 0.5).cos()
                    + 0.08 * (2.0 * theta + 2.0).sin())
                .clamp(0.75, 1.28),
                tau_ret_scale: (1.0
                    + 0.060 * (theta + 2.6).cos()
                    + 0.020 * (3.0 * theta + 1.7).sin())
                .clamp(0.92, 1.08),
                rebound_center_delta: 0.010 * (theta + 3.1).sin()
                    + 0.004 * (2.0 * theta + 0.3).cos(),
                rebound_amp_scale: (1.0
                    + 0.16 * (theta + 1.8).cos()
                    + 0.07 * (3.0 * theta + 2.4).sin())
                .clamp(0.78, 1.25),
                stoch_amp_delta: 0.055 * (theta + 0.8).sin() + 0.025 * (2.0 * theta + 1.9).cos(),
                stoch_peak_delta: 0.008 * (theta + 2.3).cos(),
            };
            let (smooth, env) = synthesize_qcp_cycle_with_perturb(shape, 0.0, pert);
            cycles.push(std::array::from_fn(|bin| smooth[bin] as f32));
            stochastic_envs.push(env);
        }

        Some(Self {
            cycles,
            stochastic_envs,
            blend: 0.40,
        })
    }
}

/// Optional single-cycle inverse-filtered glottal flow wavetable blended with the LF pulse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlottalWavetable {
    /// Normalized single-cycle glottal pulse samples in `[0.0, 1.0]`.
    pub samples: [f32; 128],
    /// Direct zero-DC, peak-normalized (`min == -1.0`) single-cycle glottal flow derivative
    /// `dU_g/dφ` aligned with the glottal closure instant (GCI) at `φ = 0.60` (bin 77).
    pub derivative: [f32; 128],
    /// Intra-cycle stochastic turbulence modulation envelope `S_g(φ)` (mean `1.0`), capturing
    /// the physiological post-GCI return-phase constriction jet burst (`φ ∈ [0.60, 0.78]`).
    pub stochastic_env: [f32; 128],
    /// When `true`, `derivative` and `stochastic_env` are populated and used directly via cubic
    /// Catmull-Rom `te`-warped sampling instead of finite-differencing `samples`.
    pub has_derivative: bool,
    /// Crossfade blend factor (`0.0` = pure parametric LF, `1.0` = pure wavetable).
    pub blend: f32,
}

impl Default for GlottalWavetable {
    fn default() -> Self {
        Self {
            samples: [0.0; 128],
            derivative: [0.0; 128],
            stochastic_env: [1.0; 128],
            has_derivative: false,
            blend: 0.0,
        }
    }
}

/// Multi-effort bank of inverse-filtered single-cycle glottal wavetables (`soft`, `modal`,
/// `pressed`) crossfaded smoothly by dynamic vocal effort and lung pressure.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GlottalWavetableBank {
    /// Soft / breathy phonation glottal pulse (`effort ≈ 0.0`).
    pub soft: GlottalWavetable,
    /// Conversational modal glottal pulse (`effort ≈ 0.5`).
    pub modal: GlottalWavetable,
    /// Pressed / shouted glottal pulse (`effort ≈ 1.0`).
    pub pressed: GlottalWavetable,
}

/// Speaker-level physiological shape parameters steering QCP glottal wavetable synthesis.
#[derive(Debug, Clone, Copy)]
struct QcpSpeakerShape {
    /// Smooth anatomical voice-size axis (`0.0` = deep male, `1.0` = bright female).
    fem: f64,
    /// Baseline Fant `Rd` parameter (`0.45..=2.7`).
    rd: f64,
    /// Rothenberg / Alku `NAQ` glottal opening-vs-closing skew bias (`-0.25..=0.25`).
    skew_bias: f64,
    /// Superior–inferior mucosal-wave / `F1` interaction ripple (`0.0..=1.0`).
    ripple: f64,
}

impl GlottalWavetableBank {
    /// Synthesizes a QCP-derived 3-effort (`soft`, `modal`, `pressed`) human glottal derivative
    /// and post-GCI stochastic envelope bank tailored to `profile`.
    ///
    /// Returns `None` for non-human / non-`LivingMucosa` wall materials, dual-source avian syrinx
    /// voices (`syrinx_ratio > 0.05`), or extreme synthetic pressed presets (`glottal_rd < 0.45`)
    /// so those voices remain purely parametric.
    #[must_use]
    pub fn for_profile(profile: &SpeakerProfile) -> Option<Self> {
        let shape = extract_qcp_speaker_shape(profile)?;
        Some(Self {
            soft: synthesize_qcp_wavetable(shape, -1.0, 0.34),
            modal: synthesize_qcp_wavetable(shape, 0.0, 0.40),
            pressed: synthesize_qcp_wavetable(shape, 1.0, 0.36),
        })
    }

    /// Smoothly crossfades `soft`, `modal`, and `pressed` glottal pulses for `effort` in
    /// `[0.0, 1.0]` at normalized glottal `phase` in `[0.0, 1.0)`.
    ///
    /// Returns `Some((pulse_sample, effective_blend))` when at least one active table contributes
    /// positive blend weight, or `None` if all contributing tables have zero blend.
    #[must_use]
    pub fn blend_for_effort(&self, effort: f32, phase: f32) -> Option<(f32, f32)> {
        let e = if effort.is_finite() {
            effort.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let (low_tab, high_tab, frac) = if e <= 0.5 {
            (&self.soft, &self.modal, e * 2.0)
        } else {
            (&self.modal, &self.pressed, (e - 0.5) * 2.0)
        };

        let low_blend = if low_tab.blend.is_finite() {
            low_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_blend = if high_tab.blend.is_finite() {
            high_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let w_low = (1.0 - frac) * low_blend;
        let w_high = frac * high_blend;
        let total_blend = (w_low + w_high).clamp(0.0, 1.0);
        if total_blend <= 1e-6 {
            return None;
        }

        let s_low = sample_wavetable(&low_tab.samples, phase);
        let s_high = sample_wavetable(&high_tab.samples, phase);
        let blended = ((s_low * w_low + s_high * w_high) / total_blend).clamp(0.0, 1.0);
        Some((blended, total_blend))
    }

    /// Smoothly crossfades direct glottal flow derivative `dU_g/dφ` and post-GCI stochastic
    /// turbulence envelope `S_g(φ)` across `soft`, `modal`, and `pressed` tables using
    /// piecewise-monotonic `te`-warped cyclic Catmull-Rom cubic interpolation.
    ///
    /// Returns `Some((derivative_sample, stochastic_env_sample, effective_blend))` when at least
    /// one contributing table has `has_derivative && blend > 0.0`, or `None` otherwise.
    #[must_use]
    pub fn blend_derivative_for_effort(
        &self,
        effort: f32,
        phase: f32,
        te: f32,
    ) -> Option<(f32, f32, f32)> {
        let e = if effort.is_finite() {
            effort.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let (low_tab, high_tab, frac) = if e <= 0.5 {
            (&self.soft, &self.modal, e * 2.0)
        } else {
            (&self.modal, &self.pressed, (e - 0.5) * 2.0)
        };

        let low_blend = if low_tab.has_derivative && low_tab.blend.is_finite() {
            low_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_blend = if high_tab.has_derivative && high_tab.blend.is_finite() {
            high_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let w_low = (1.0 - frac) * low_blend;
        let w_high = frac * high_blend;
        let total_blend = (w_low + w_high).clamp(0.0, 1.0);
        if total_blend <= 1e-6 {
            return None;
        }

        let phi_tpl = warp_phase_to_gci(phase, te);
        let deriv_lo = if w_low > 0.0 {
            sample_wavetable_cubic(&low_tab.derivative, phi_tpl)
        } else {
            0.0
        };
        let deriv_hi = if w_high > 0.0 {
            sample_wavetable_cubic(&high_tab.derivative, phi_tpl)
        } else {
            0.0
        };
        let stoch_lo = if w_low > 0.0 {
            sample_wavetable_cubic(&low_tab.stochastic_env, phi_tpl)
        } else {
            1.0
        };
        let stoch_hi = if w_high > 0.0 {
            sample_wavetable_cubic(&high_tab.stochastic_env, phi_tpl)
        } else {
            1.0
        };

        let derivative = ((deriv_lo * w_low + deriv_hi * w_high) / total_blend).clamp(-1.35, 1.35);
        let stochastic_env =
            ((stoch_lo * w_low + stoch_hi * w_high) / total_blend).clamp(0.35, 2.20);
        Some((derivative, stochastic_env, total_blend))
    }

    /// Blends flow pulses using `te`-warped cubic sampling for direct-derivative tables and
    /// direct linear lookup for legacy flow-only tables.
    pub(super) fn blend_pulse_warped(
        &self,
        effort: f32,
        phase: f32,
        te: f32,
    ) -> Option<(f32, f32)> {
        let e = if effort.is_finite() {
            effort.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let (low_tab, high_tab, frac) = if e <= 0.5 {
            (&self.soft, &self.modal, e * 2.0)
        } else {
            (&self.modal, &self.pressed, (e - 0.5) * 2.0)
        };

        let low_blend = if low_tab.blend.is_finite() {
            low_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_blend = if high_tab.blend.is_finite() {
            high_tab.blend.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let w_low = (1.0 - frac) * low_blend;
        let w_high = frac * high_blend;
        let total_blend = (w_low + w_high).clamp(0.0, 1.0);
        if total_blend <= 1e-6 {
            return None;
        }

        let phi_tpl = warp_phase_to_gci(phase, te);
        let pulse_lo = if low_tab.has_derivative {
            sample_wavetable_cubic(&low_tab.samples, phi_tpl).clamp(0.0, 1.0)
        } else {
            sample_wavetable(&low_tab.samples, phase)
        };
        let pulse_hi = if high_tab.has_derivative {
            sample_wavetable_cubic(&high_tab.samples, phi_tpl).clamp(0.0, 1.0)
        } else {
            sample_wavetable(&high_tab.samples, phase)
        };
        let blended = ((pulse_lo * w_low + pulse_hi * w_high) / total_blend).clamp(0.0, 1.0);
        Some((blended, total_blend))
    }

    /// Sanitizes blend weights in-place, returning `true` if any table has positive blend.
    pub(super) fn sanitize(&mut self) -> bool {
        for tab in [&mut self.soft, &mut self.modal, &mut self.pressed] {
            tab.blend = if tab.blend.is_finite() {
                tab.blend.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        self.soft.blend > 0.0 || self.modal.blend > 0.0 || self.pressed.blend > 0.0
    }
}

/// Linearly interpolates a 128-sample cyclic glottal wavetable at normalized `phase` in `[0, 1)`.
#[inline]
pub(super) fn sample_wavetable(samples: &[f32; 128], phase: f32) -> f32 {
    let wrapped = phase.rem_euclid(1.0);
    let pos = wrapped * 128.0;
    let idx0 = (pos as usize) & 127;
    let idx1 = (idx0 + 1) & 127;
    let frac = pos - (idx0 as f32);
    samples[idx0] + (samples[idx1] - samples[idx0]) * frac
}

/// Cyclic Catmull-Rom cubic interpolation of a 128-sample glottal wavetable at normalized `phase`
/// in `[0, 1)`, preserving `C¹` continuity and full harmonic bandwidth without step aliasing.
#[inline]
pub(super) fn sample_wavetable_cubic(samples: &[f32; 128], phase: f32) -> f32 {
    let wrapped = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let pos = wrapped * 128.0;
    let floor_pos = pos.floor();
    let i1 = (floor_pos as usize) & 127;
    let i0 = (i1 + 127) & 127;
    let i2 = (i1 + 1) & 127;
    let i3 = (i1 + 2) & 127;
    let t = pos - floor_pos;
    let t2 = t * t;
    let t3 = t2 * t;

    let p0 = samples[i0];
    let p1 = samples[i1];
    let p2 = samples[i2];
    let p3 = samples[i3];

    let c0 = 2.0 * p1;
    let c1 = -p0 + p2;
    let c2 = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3;
    let c3 = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
    0.5 * (c0 + c1 * t + c2 * t2 + c3 * t3)
}

/// Piecewise-monotonic `te`-warping from the live glottal cycle's closure instant `te`
/// (`0.25..=0.88`) onto the template wavetable's fixed GCI anchor [`GCI_PHASE`] (`0.60`).
#[inline]
pub(super) fn warp_phase_to_gci(phase: f32, te: f32) -> f32 {
    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let te_c = if te.is_finite() {
        te.clamp(0.25, 0.88)
    } else {
        GCI_PHASE
    };
    if p <= te_c {
        (p / te_c.max(0.05)) * GCI_PHASE
    } else {
        GCI_PHASE + ((p - te_c) / (1.0 - te_c).max(0.05)) * (1.0 - GCI_PHASE)
    }
}

/// Integrates a zero-DC glottal flow derivative into a cyclic `[0.0, 1.0]` volume-velocity pulse.
pub(super) fn integrate_normalized_flow(deriv: &[f64; 128]) -> [f32; 128] {
    let mut flow = [0.0_f64; 128];
    let inv_n = 1.0 / 128.0;
    let mut acc = 0.0_f64;
    for (slot, pair) in flow[1..].iter_mut().zip(deriv.windows(2)) {
        acc += f64::midpoint(pair[0], pair[1]) * inv_n;
        *slot = acc;
    }
    let min_u = flow.iter().copied().fold(f64::INFINITY, f64::min);
    let max_u = flow.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (max_u - min_u).max(1e-9);
    std::array::from_fn(|idx| ((flow[idx] - min_u) / span).clamp(0.0, 1.0) as f32)
}

/// Extracts sanitized physiological QCP glottal shape parameters from `profile`, returning
/// `None` for non-`LivingMucosa` wall materials, avian syrinx voices (`syrinx_ratio > 0.05`),
/// or ultra-pressed presets (`glottal_rd < 0.45`).
fn extract_qcp_speaker_shape(profile: &SpeakerProfile) -> Option<QcpSpeakerShape> {
    if profile.anatomy.wall_material != WallMaterial::LivingMucosa {
        return None;
    }
    if !profile.anatomy.syrinx_ratio.is_finite() || profile.anatomy.syrinx_ratio > 0.05 {
        return None;
    }
    let rd = if profile.habits.glottal_rd.is_finite() {
        profile.habits.glottal_rd
    } else {
        1.0
    };
    if rd < 0.45 {
        return None;
    }

    let tract_len = if profile.anatomy.tract_length_cm.is_finite() {
        f64::from(profile.anatomy.tract_length_cm.clamp(11.0, 26.0))
    } else {
        16.5
    };
    let base_f0 = if profile.habits.base_f0_hz.is_finite() {
        f64::from(profile.habits.base_f0_hz.clamp(60.0, 450.0))
    } else {
        130.0
    };
    let skew_bias = if profile.anatomy.glottal_skew_bias.is_finite() {
        f64::from(profile.anatomy.glottal_skew_bias.clamp(-0.25, 0.25))
    } else {
        0.0
    };
    let ripple = if profile.anatomy.mucosal_ripple.is_finite() {
        f64::from(profile.anatomy.mucosal_ripple.clamp(0.0, 1.0))
    } else {
        0.18
    };

    let f0_fem = ((base_f0 - 115.0) / 95.0).clamp(0.0, 1.0);
    let vtl_fem = ((17.4 - tract_len) / 3.0).clamp(0.0, 1.0);
    let fem = (0.55 * f0_fem + 0.45 * vtl_fem).clamp(0.0, 1.0);
    Some(QcpSpeakerShape {
        fem,
        rd: f64::from(rd.clamp(0.45, 2.7)),
        skew_bias,
        ripple,
    })
}

/// Synthesizes the physiological post-GCI return-phase constriction jet envelope `S_g(φ)`
/// peaking near `φ ≈ 0.655 + peak_delta` with exact unit mean `1.0`.
fn synthesize_qcp_stochastic_env_perturbed(
    fem: f64,
    effort_step: f64,
    amp_delta: f64,
    peak_delta: f64,
) -> [f32; 128] {
    let jet_amp = (0.72 + 0.04 * fem + 0.10 * effort_step + amp_delta).clamp(0.50, 0.96);
    let peak_phi = (0.655 + peak_delta).clamp(0.635, 0.675);
    let start_phi = (peak_phi - 0.075).clamp(0.56, 0.60);
    let end_phi = (peak_phi + 0.165).clamp(0.80, 0.85);
    let rise_span = (peak_phi - start_phi).max(0.04);
    let fall_span = (end_phi - peak_phi).max(0.08);
    let mut raw = [0.0_f64; 128];
    for (idx, slot) in raw.iter_mut().enumerate() {
        let phi = (idx as f64) / 128.0;
        let bump = if (start_phi..peak_phi).contains(&phi) {
            let u = (phi - start_phi) / rise_span;
            0.5 - 0.5 * (std::f64::consts::PI * u).cos()
        } else if (peak_phi..=end_phi).contains(&phi) {
            let u = (phi - peak_phi) / fall_span;
            0.5 + 0.5 * (std::f64::consts::PI * u).cos()
        } else {
            0.0
        };
        let jet_bump = bump * (2.0 - bump);
        let open_relax = if (0.12..=0.56).contains(&phi) {
            let u = (phi - 0.12) / 0.44;
            0.5 - 0.5 * (std::f64::consts::TAU * u).cos()
        } else {
            0.0
        };
        *slot = 0.92 - 0.17 * open_relax + jet_amp * jet_bump;
    }
    let mean = raw.iter().sum::<f64>() / 128.0;
    let inv_mean = 1.0 / mean.max(1e-9);
    std::array::from_fn(|idx| (raw[idx] * inv_mean) as f32)
}

/// Balances positive opening lobe area against negative closing/return area, applies a gentle
/// 1-pass cyclic smoothing kernel `[0.09, 0.82, 0.09]`, and enforces exact zero DC and exact
/// negative peak `min == -1.0`.
fn normalize_qcp_derivative(open_lobe: &[f64; 128], neg_and_detail: &[f64; 128]) -> [f64; 128] {
    let open_sum: f64 = open_lobe.iter().sum();
    let neg_sum: f64 = neg_and_detail.iter().sum();
    let pos_gain = (-neg_sum / open_sum.max(1e-6)).clamp(0.20, 0.72);
    let raw: [f64; 128] =
        std::array::from_fn(|idx| pos_gain * open_lobe[idx] + neg_and_detail[idx]);

    let mut smooth: [f64; 128] = std::array::from_fn(|idx| {
        let prev = raw[(idx + 127) & 127];
        let curr = raw[idx];
        let next = raw[(idx + 1) & 127];
        0.09 * prev + 0.82 * curr + 0.09 * next
    });

    let mean = smooth.iter().sum::<f64>() / 128.0;
    for val in &mut smooth {
        *val -= mean;
    }
    let min_val = smooth.iter().copied().fold(0.0_f64, f64::min);
    let norm_scale = if min_val < -1e-6 {
        1.0 / (-min_val)
    } else {
        1.0
    };
    for val in &mut smooth {
        *val *= norm_scale;
    }
    smooth
}

/// Synthesizes one zero-DC, peak-normalized (`min == -1.0`), GCI-at-`φ = 0.60` QCP glottal
/// flow-derivative cycle and unit-mean post-GCI stochastic envelope with optional mucosal
/// perturbations `pert`.
#[allow(clippy::too_many_lines)]
fn synthesize_qcp_cycle_with_perturb(
    shape: QcpSpeakerShape,
    effort_step: f64,
    pert: QcpManifoldPerturb,
) -> ([f64; 128], [f32; 128]) {
    let rd_eff = (shape.rd - 0.16 * effort_step).clamp(0.45, 2.5);
    let rd_norm = ((rd_eff - 0.95) / 0.85).clamp(-0.6, 1.2);

    let phi_start = (0.245 - 0.165 * shape.fem + 0.015 * effort_step - 0.018 * rd_norm
        + pert.phi_start_delta)
        .clamp(0.02, 0.28);
    let phi_zero = (0.488 - 0.024 * shape.fem + 0.030 * shape.skew_bias + 0.008 * effort_step
        - 0.010 * rd_norm
        + pert.phi_zero_delta)
        .clamp(0.42, 0.53);
    let open_exp = (2.00 - 0.60 * shape.fem + 0.40 * shape.skew_bias + 0.14 * effort_step
        - 0.16 * rd_norm
        + pert.open_exp_delta)
        .clamp(1.15, 2.55);
    let u_pk = open_exp / (open_exp + 1.0);
    let open_peak_norm = u_pk.powf(open_exp) * (1.0 - u_pk);

    let close_lin = (0.28 - 0.14 * shape.fem + 0.03 * effort_step).clamp(0.10, 0.38);
    let close_pow = (2.05 + 0.55 * shape.fem - 0.12 * effort_step + 0.16 * rd_norm).clamp(1.6, 3.1);

    let effort_ret_scale = 1.0 - 0.16 * effort_step;
    let base_ra = 0.012 + 0.0135 * (rd_eff - 0.5).max(0.0);
    let tau_ret = (base_ra * (1.10 + 0.22 * shape.fem) * effort_ret_scale * pert.tau_ret_scale)
        .clamp(0.015, 0.056);
    let ret_span = 1.0 - GCI_BIN_PHASE;
    let exp_end = (-ret_span / tau_ret).exp();
    let inv_ret_span_norm = 1.0 / (1.0 - exp_end).max(1e-9);

    let rebound_center = (0.085 + 0.020 * shape.fem + pert.rebound_center_delta).clamp(0.055, 0.14);
    let rebound_half_w = 0.072;
    let rebound_amp =
        ((0.032 + 0.028 * (1.0 - shape.fem) + 0.024 * shape.ripple + 0.010 * effort_step.max(0.0))
            * pert.rebound_amp_scale)
            .clamp(0.012, 0.105);
    let knee_center = (0.425 - 0.015 * shape.fem + pert.knee_center_delta).clamp(0.36, 0.48);
    let knee_half_w = 0.075;
    let knee_amp =
        (0.024 + 0.048 * (1.0 - shape.fem)) * (0.30 + 0.70 * shape.ripple) * pert.knee_amp_scale;

    let mut open_lobe = [0.0_f64; 128];
    let mut neg_and_detail = [0.0_f64; 128];
    let open_span = (phi_zero - phi_start).max(0.12);
    let close_span = (GCI_BIN_PHASE - phi_zero).max(0.08);

    for (idx, (open_slot, detail_slot)) in open_lobe.iter_mut().zip(&mut neg_and_detail).enumerate()
    {
        let phi = (idx as f64) / 128.0;
        if phi > phi_start && phi < phi_zero {
            let u = (phi - phi_start) / open_span;
            *open_slot = (u.powf(open_exp) * (1.0 - u)) / open_peak_norm;
        } else if (phi_zero..=GCI_BIN_PHASE).contains(&phi) {
            let s = (phi - phi_zero) / close_span;
            *detail_slot = -(close_lin * s + (1.0 - close_lin) * s.powf(close_pow));
        } else if phi > GCI_BIN_PHASE {
            let t = phi - GCI_BIN_PHASE;
            let exp_val = (-t / tau_ret).exp();
            let mut ret = -((exp_val - exp_end) * inv_ret_span_norm);
            if t > 0.22 {
                let w = ((t - 0.22) / (ret_span - 0.22).max(0.05)).clamp(0.0, 1.0);
                ret *= 0.5 + 0.5 * (std::f64::consts::PI * w).cos();
            }
            let d_reb = t - rebound_center;
            if d_reb.abs() < rebound_half_w {
                let bump = 0.5 + 0.5 * (std::f64::consts::PI * d_reb / rebound_half_w).cos();
                ret += rebound_amp * bump;
            }
            *detail_slot = ret;
        }

        let d_knee = phi - knee_center;
        if d_knee.abs() < knee_half_w && phi > phi_start + 0.02 && phi < GCI_BIN_PHASE - 0.06 {
            let u = (d_knee + knee_half_w) / (2.0 * knee_half_w);
            let window = 0.5 - 0.5 * (std::f64::consts::TAU * u).cos();
            *detail_slot += knee_amp * window * (std::f64::consts::TAU * u).sin();
        }
    }

    let smooth = normalize_qcp_derivative(&open_lobe, &neg_and_detail);
    let stochastic_env = synthesize_qcp_stochastic_env_perturbed(
        shape.fem,
        effort_step,
        pert.stoch_amp_delta,
        pert.stoch_peak_delta,
    );
    (smooth, stochastic_env)
}

/// Synthesizes a single zero-DC, peak-normalized (`min == -1.0`) QCP-derived human glottal
/// wavetable at a given `effort_step` (`-1.0` = soft, `0.0` = modal, `+1.0` = pressed).
fn synthesize_qcp_wavetable(
    shape: QcpSpeakerShape,
    effort_step: f64,
    blend: f32,
) -> GlottalWavetable {
    let (smooth, stochastic_env) =
        synthesize_qcp_cycle_with_perturb(shape, effort_step, QcpManifoldPerturb::ZERO);
    let samples = integrate_normalized_flow(&smooth);
    let derivative: [f32; 128] = std::array::from_fn(|idx| smooth[idx] as f32);

    GlottalWavetable {
        samples,
        derivative,
        stochastic_env,
        has_derivative: true,
        blend: blend.clamp(0.0, 1.0),
    }
}
