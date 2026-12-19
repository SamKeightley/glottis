//! High-level physical speech synthesizer orchestrating prosody, director acting curves,
//! respiratory lung biomechanics, multi-speed gestural articulators, two-way coupled
//! vocal folds, in-tract aeroacoustics, and 4-radiator spatial physics.

use crate::area_tables::{
    AreaSpringBank, blend_anticipatory_closure, resample_mri_area_with_anatomy,
};
use crate::articulator::{ArticulatorBank, ArticulatorTarget};
use crate::director::{DirectorState, DirectorTrack};
use crate::glottis::{GlottalControl, GlottalOutput, TwoMassGlottis};
use crate::lf_glottis::{GlottalWavetable, GlottalWavetableBank, LfGlottis};
use crate::lungs::{LungModel, NonSpeechKind, evaluate_non_speech};
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{
    Allophone, ArticulationPhase, Phoneme, Utterance, VocalEventKind, evaluate_f0_hz,
    schedule_utterance,
};
use crate::rng::Rng;
use crate::spatial::{OralMicroAcoustics, SpatialConfig, SpatialRadiator, lombard_effort_offsets};
use crate::timbre::TimbreEq;
use crate::tract::{
    DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, TractNoiseInjection, VocalTract,
};

/// Selects which vocal-fold excitation model drives the vocal tract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlottisKind {
    /// Fant's `Rd`-parameterized Liljencrants–Fant glottal pulse (exact `F0`, crisp upper harmonics).
    #[default]
    Lf,
    /// Self-oscillating Ishizaka–Flanagan asymmetric coupled vocal-fold solver.
    TwoMass,
}

/// Internal runtime glottal source dispatching to [`LfGlottis`] or [`TwoMassGlottis`].
#[derive(Debug, Clone)]
pub(crate) enum GlottisSource {
    Lf(LfGlottis),
    TwoMass(TwoMassGlottis),
}

impl GlottisSource {
    #[must_use]
    pub(crate) const fn new(kind: GlottisKind) -> Self {
        match kind {
            GlottisKind::Lf => Self::Lf(LfGlottis::new()),
            GlottisKind::TwoMass => Self::TwoMass(TwoMassGlottis::new()),
        }
    }

    #[inline]
    pub(crate) fn step(
        &mut self,
        control: GlottalControl,
        anatomy: &Anatomy,
        habits: &SpeakingHabits,
        rng: &mut Rng,
        dt: f32,
    ) -> GlottalOutput {
        match self {
            Self::Lf(g) => g.step(control, anatomy, habits, rng, dt),
            Self::TwoMass(g) => g.step(control, anatomy, habits, rng, dt),
        }
    }
}

/// Configuration for [`Synthesizer`].
#[derive(Debug, Clone, Copy)]
pub struct SynthConfig {
    /// Output sample rate in Hz (e.g., `44_100` or `48_000`).
    pub sample_rate: u32,
    /// Deterministic RNG seed for reproducible aeroacoustic noise and micro-jitter.
    pub seed: u64,
    /// Glottal excitation model (`Lf` by default for crisp intelligibility & exact `F0`).
    pub glottis: GlottisKind,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            seed: 0x676C_6F74_7469_7301,
            glottis: GlottisKind::Lf,
        }
    }
}

/// Complete CPU reference physical vocal-tract synthesizer.
#[derive(Debug, Clone)]
pub struct Synthesizer {
    config: SynthConfig,
    profile: SpeakerProfile,
}

impl Synthesizer {
    /// Creates a new synthesizer for the given [`SpeakerProfile`] and [`SynthConfig`].
    #[must_use]
    pub const fn new(profile: SpeakerProfile, config: SynthConfig) -> Self {
        Self { config, profile }
    }

    /// Returns the active [`SpeakerProfile`].
    #[must_use]
    pub const fn profile(&self) -> &SpeakerProfile {
        &self.profile
    }

    /// Returns the active [`SynthConfig`].
    #[must_use]
    pub const fn config(&self) -> SynthConfig {
        self.config
    }

    /// Synthesizes an [`Utterance`] into normalized mono floating-point audio in `[-1.0, 1.0]`.
    #[must_use]
    pub fn synthesize(&self, utterance: &Utterance) -> Vec<f32> {
        self.synthesize_directed(utterance, None, SpatialConfig::default(), None)
    }

    /// Synthesizes an [`Utterance`] using an optional single-cycle LPC inverse-filtered
    /// [`GlottalWavetable`] harvested from a reference voice recording.
    #[must_use]
    pub fn synthesize_with_wavetable(
        &self,
        utterance: &Utterance,
        wavetable: Option<GlottalWavetable>,
    ) -> Vec<f32> {
        let bank = wavetable.map(|wt| GlottalWavetableBank {
            soft: wt,
            modal: wt,
            pressed: wt,
        });
        self.synthesize_directed(utterance, None, SpatialConfig::default(), bank)
    }

    /// Synthesizes an [`Utterance`] using an effort-indexed [`GlottalWavetableBank`]
    /// (`soft` / `modal` / `pressed`) crossfaded smoothly with instantaneous vocal effort.
    #[must_use]
    pub fn synthesize_with_wavetable_bank(
        &self,
        utterance: &Utterance,
        bank: Option<GlottalWavetableBank>,
    ) -> Vec<f32> {
        self.synthesize_directed(utterance, None, SpatialConfig::default(), bank)
    }

    /// Full Phase A + Phase B synthesis entrypoint with optional continuous [`DirectorTrack`],
    /// 4-radiator [`SpatialConfig`], and effort-indexed [`GlottalWavetableBank`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn synthesize_directed(
        &self,
        utterance: &Utterance,
        director: Option<&DirectorTrack>,
        spatial_cfg: SpatialConfig,
        wavetable_bank: Option<GlottalWavetableBank>,
    ) -> Vec<f32> {
        let scheduled = schedule_utterance(utterance, &self.profile.habits);
        let Some(last) = scheduled.last() else {
            return Vec::new();
        };

        let total_dur_s = last.end_s;
        let sample_rate = self.config.sample_rate.max(8_000);
        let sample_rate_hz = sample_rate as f32;
        let dt = 1.0 / sample_rate_hz;
        let total_samples = (total_dur_s * sample_rate_hz).ceil() as usize;

        // Scale segment count with both physical tract length and gas speed of sound so
        // helium, SF₆, trimix, giant, and human vocal tracts all preserve physical resonances.
        let initial_gas_c = self
            .profile
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0);
        let gas_len_scale = 35_000.0 / initial_gas_c;
        let exact_segments = ((self.profile.anatomy.tract_length_cm * gas_len_scale / 17.5)
            * (DEFAULT_TRACT_SEGMENTS as f32))
            .clamp(16.0, 120.0);
        let tract_segments = exact_segments.floor() as usize;
        let frac = exact_segments - (tract_segments as f32);
        let nasal_segments = ((self.profile.anatomy.nasal_length_cm * gas_len_scale / 12.2)
            * (DEFAULT_NASAL_SEGMENTS as f32))
            .round()
            .clamp(12.0, 72.0) as usize;

        let mut rng = Rng::new(self.config.seed);
        let mut articulators = ArticulatorBank::new(ArticulatorTarget::neutral());
        let mut glottis = GlottisSource::new(self.config.glottis);
        if let (GlottisSource::Lf(lf), Some(bank)) = (&mut glottis, wavetable_bank) {
            lf.set_wavetable_bank(bank);
        }
        let mut lungs = LungModel::new();
        let mut spatial_radiator = SpatialRadiator::new();
        let mut oral_micro = OralMicroAcoustics::new();
        let mut tract = VocalTract::new(tract_segments, nasal_segments);
        tract.set_fractional_delay(frac);
        tract.set_gas_sound_speed(initial_gas_c);
        tract.set_acoustic_env(
            self.profile.anatomy.piriform_length_cm,
            self.profile.anatomy.chest_resonance,
            self.profile.anatomy.room_mix,
        );
        let mut timbre_eq =
            TimbreEq::from_gains_db(self.profile.anatomy.timbre_eq_db, sample_rate_hz);

        let mut output = Vec::with_capacity(total_samples);
        let mut event_idx = 0usize;
        let mut prev_event_idx = usize::MAX;
        let mut target_areas = vec![2.0_f32; tract_segments];
        let mut closure_areas = vec![2.0_f32; tract_segments];
        let mut vowel_preview_areas = vec![2.0_f32; tract_segments];
        resample_mri_area_with_anatomy(
            Phoneme::Schwa,
            &self.profile.anatomy,
            false,
            &mut target_areas,
        );
        tract.areas_mut().copy_from_slice(&target_areas);
        let mut area_springs = AreaSpringBank::new(tract_segments);
        area_springs.reset(&target_areas);

        // 55 ms low-pass F0 smoother preserves responsive syllable pitch accents without FM warble.
        let mut smooth_f0 = self.profile.habits.base_f0_hz;
        let f0_smooth_alpha = 1.0 - (-dt / 0.055).exp();
        let mut last_supraglottal_bwd = 0.0_f32;
        let mut last_glottal_flow = 0.0_f32;

        for sample_idx in 0..total_samples {
            let t_s = (sample_idx as f32) * dt;
            while event_idx + 1 < scheduled.len() && t_s >= scheduled[event_idx].end_s {
                event_idx += 1;
            }
            let active = &scheduled[event_idx];

            // Event-boundary physiological triggers: inhalations & close-mic oral micro-transients.
            if event_idx != prev_event_idx {
                let prev_silent = prev_event_idx == usize::MAX
                    || scheduled.get(prev_event_idx).is_some_and(|p| {
                        matches!(p.phoneme, Phoneme::Silence | Phoneme::Breath)
                    });
                if active.phoneme == Phoneme::Breath
                    || active.director.vocal_kind == VocalEventKind::Gasp
                {
                    lungs.inhale(0.95);
                } else if spatial_cfg.oral_micro_transients {
                    let trigger_lip = (prev_silent && active.phoneme != Phoneme::Silence)
                        || (active.phase == ArticulationPhase::Burst
                            && matches!(active.phoneme, Phoneme::P | Phoneme::B));
                    if trigger_lip {
                        oral_micro.trigger_lip_part();
                    } else if (active.phase == ArticulationPhase::Burst
                        || active.allophone == Allophone::Flapped)
                        && matches!(active.phoneme, Phoneme::T | Phoneme::D)
                    {
                        oral_micro.trigger_tongue_release();
                    }
                }
                prev_event_idx = event_idx;
            }

            // Combine continuous DirectorTrack + per-event inline director modifiers.
            let mut dir_state = DirectorState::from_event_mod(active.director);
            if let Some(track) = director {
                let track_state = track.evaluate(t_s);
                dir_state.larynx_height_offset =
                    (dir_state.larynx_height_offset + track_state.larynx_height_offset)
                        .clamp(-1.0, 1.0);
                dir_state.epilarynx_twang_offset =
                    (dir_state.epilarynx_twang_offset + track_state.epilarynx_twang_offset)
                        .clamp(-0.5, 1.0);
                dir_state.false_fold_engagement = dir_state
                    .false_fold_engagement
                    .max(track_state.false_fold_engagement);
                dir_state.effort = f32::midpoint(dir_state.effort, track_state.effort).clamp(0.0, 1.0);
                dir_state.smile = (dir_state.smile + track_state.smile).clamp(-1.0, 1.0);
                dir_state.tremor = dir_state.tremor.max(track_state.tremor);
                dir_state.vibrato_depth = dir_state.vibrato_depth.max(track_state.vibrato_depth);
                dir_state.precision = (dir_state.precision * track_state.precision).clamp(0.4, 1.6);
                dir_state.exertion = dir_state.exertion.max(track_state.exertion);
                if (dir_state.mic_distance_m - crate::prosody::NEUTRAL_MIC_DISTANCE_M).abs() < 1e-3
                {
                    dir_state.mic_distance_m = track_state.mic_distance_m;
                }
                if dir_state.head_angle_deg.abs() < 1e-3 {
                    dir_state.head_angle_deg = track_state.head_angle_deg;
                }
                if dir_state.sing_f0_hz.is_none() {
                    dir_state.sing_f0_hz = track_state.sing_f0_hz;
                }
            }

            // Resolve active spatial configuration (combining caller config with inline tags).
            let effective_mic_dist = if (dir_state.mic_distance_m
                - crate::prosody::NEUTRAL_MIC_DISTANCE_M)
                .abs()
                > 1e-3
            {
                dir_state.mic_distance_m
            } else {
                spatial_cfg.mic_distance_m
            };
            let effective_head_angle = if dir_state.head_angle_deg.abs() > 1e-3 {
                dir_state.head_angle_deg
            } else {
                spatial_cfg.head_angle_deg
            };
            let effective_spatial = SpatialConfig {
                head_angle_deg: effective_head_angle,
                mic_distance_m: effective_mic_dist,
                proximity_enable: spatial_cfg.proximity_enable,
                oral_micro_transients: spatial_cfg.oral_micro_transients,
            };

            let (lombard_effort, lombard_f0_st, lombard_twang) =
                lombard_effort_offsets(effective_mic_dist);
            dir_state.effort = (dir_state.effort + lombard_effort).clamp(0.0, 1.0);
            dir_state.epilarynx_twang_offset =
                (dir_state.epilarynx_twang_offset + lombard_twang).clamp(-0.5, 1.0);

            let mut sample_profile = dir_state.apply_to_profile(&self.profile);
            if let Some(gas) = active.director.gas_override {
                let (c, rho) = gas.physical_constants();
                sample_profile.anatomy.gas_sound_speed_cm_s = c;
                sample_profile.anatomy.gas_density_g_cm3 = rho;
                tract.set_gas_sound_speed(c);
            }
            tract.set_acoustic_env(
                sample_profile.anatomy.piriform_length_cm,
                sample_profile.anatomy.chest_resonance,
                sample_profile.anatomy.room_mix,
            );
            lungs.set_exertion(dir_state.exertion);

            let event_dur = (active.end_s - active.start_s).max(1e-4);
            let event_u = ((t_s - active.start_s) / event_dur).clamp(0.0, 1.0);

            // Articulatory targets & allophonic physics.
            let mut target = active.phoneme.target();
            let mut area_phoneme = active.phoneme;
            let mut stiffness = sample_profile.habits.articulator_stiffness_hz;
            let mut dark_l = active.allophone == Allophone::DarkL;

            // Non-speech respiratory vocalization override (sigh, laugh, grunt, throat clear, gasp).
            let non_speech_frame = match active.director.vocal_kind {
                VocalEventKind::Speech => None,
                VocalEventKind::Sigh => Some(evaluate_non_speech(
                    NonSpeechKind::Sigh,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::Laugh => Some(evaluate_non_speech(
                    NonSpeechKind::Laugh,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::Grunt => Some(evaluate_non_speech(
                    NonSpeechKind::Grunt,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::ThroatClear => Some(evaluate_non_speech(
                    NonSpeechKind::ThroatClear,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
                VocalEventKind::Gasp => Some(evaluate_non_speech(
                    NonSpeechKind::Gasp,
                    event_u,
                    sample_profile.habits.base_f0_hz,
                )),
            };

            if let Some(ns) = non_speech_frame {
                area_phoneme = if ns.jaw_open > 0.45 {
                    Phoneme::Ah
                } else {
                    Phoneme::Schwa
                };
                target.lung_pressure_pa = ns.lung_pressure_pa;
                target.voicing = ns.voicing;
                sample_profile.habits.breathiness =
                    (sample_profile.habits.breathiness + ns.breathiness_boost).clamp(0.0, 0.75);
                sample_profile.habits.gravel =
                    (sample_profile.habits.gravel + ns.gravel_boost).clamp(0.0, 1.0);
                dark_l = false;
            } else {
                if !active.phoneme.is_vowel() && active.phoneme != Phoneme::Silence {
                    stiffness *= 1.45;
                }
                match active.phase {
                    ArticulationPhase::Closure => {
                        if active.phoneme.is_voiceless() {
                            target.voicing = 0.0;
                            target.lung_pressure_pa = 0.0;
                        } else {
                            // Subtle voiced pre-voicing / voice bar during b, d, g closure.
                            target.voicing = 0.35;
                            target.lung_pressure_pa = 320.0;
                        }
                        stiffness *= 1.5;
                    }
                    ArticulationPhase::Burst => {
                        // Rapidly open closure toward upcoming phoneme for a crisp release transient.
                        area_phoneme = scheduled
                            .get(event_idx + 2)
                            .or_else(|| scheduled.get(event_idx + 1))
                            .map_or(Phoneme::Schwa, |s| s.phoneme);
                        target.voicing = 0.0;
                        target.lung_pressure_pa = 880.0;
                        stiffness *= 2.0;
                    }
                    ArticulationPhase::Aspiration => {
                        area_phoneme = scheduled
                            .get(event_idx + 1)
                            .map_or(Phoneme::Schwa, |s| s.phoneme);
                        if active.phoneme.is_voiceless() {
                            target.voicing = 0.0;
                            target.lung_pressure_pa = 780.0;
                        } else {
                            target.voicing = 0.72;
                            target.lung_pressure_pa = 850.0;
                        }
                        stiffness *= 1.5;
                    }
                    ArticulationPhase::Normal => {
                        if active.allophone == Allophone::Flapped {
                            // Intervocalic alveolar tap [ɾ]: rapid voiced tongue-tip flick.
                            target.voicing = 0.90;
                            target.lung_pressure_pa = 780.0;
                            stiffness *= 2.3;
                        } else if active.allophone == Allophone::Unreleased {
                            target.voicing = if active.phoneme.is_voiceless() {
                                0.0
                            } else {
                                0.35
                            };
                            target.lung_pressure_pa = if active.phoneme.is_voiceless() {
                                120.0
                            } else {
                                360.0
                            };
                        } else if active.phoneme == Phoneme::H
                            && let Some(next_v) = scheduled.get(event_idx + 1)
                            && next_v.phoneme.is_vowel()
                        {
                            // Anticipatory `/h/` coarticulation through upcoming vowel's formants.
                            area_phoneme = next_v.phoneme;
                        }
                    }
                }

                // Anticipatory/carryover nasalization opens the velum smoothly before nasals.
                target.velum_open = target.velum_open.max(active.nasal_anticipate);

                // Dynamic stress-linked lung pressure + vocal effort scaling.
                let effort_pressure_scale = 0.72 + 0.56 * sample_profile.habits.vocal_effort;
                if active.phoneme.is_vowel() {
                    target.lung_pressure_pa *= (0.72 + 0.48 * active.stress) * effort_pressure_scale;
                } else if active.phase == ArticulationPhase::Normal
                    && active.phoneme != Phoneme::Silence
                    && active.phoneme != Phoneme::Breath
                {
                    target.lung_pressure_pa *= (0.80 + 0.26 * active.stress) * effort_pressure_scale;
                }

                if active.whisper {
                    target.voicing = 0.0;
                    target.lung_pressure_pa = target.lung_pressure_pa.max(620.0);
                } else if active.phoneme == Phoneme::Breath {
                    // Soft raised-sine inhalation swell prevents an abrupt gasp at phrase start.
                    let env = (event_u * std::f32::consts::PI).sin();
                    target.lung_pressure_pa = 18.0 * env * env;
                }
            }

            // Compute target vocal-tract cross-sectional area with anatomy, twang, eigenmodes,
            // dark /l/, and anticipatory vowel pre-shaping during stop closures.
            let upcoming_vowel = scheduled
                .get(event_idx + 1..)
                .and_then(|rest| rest.iter().take(4).find(|s| s.phoneme.is_vowel()))
                .map(|s| s.phoneme);
            if active.phase == ArticulationPhase::Closure
                && active.phoneme.is_plosive()
                && let Some(next_v) = upcoming_vowel
            {
                let place_region = match active.phoneme {
                    Phoneme::P | Phoneme::B => (0.85_f32, 1.00_f32),
                    Phoneme::T | Phoneme::D => (0.74_f32, 0.90_f32),
                    _ => (0.44_f32, 0.64_f32),
                };
                resample_mri_area_with_anatomy(
                    area_phoneme,
                    &sample_profile.anatomy,
                    false,
                    &mut closure_areas,
                );
                resample_mri_area_with_anatomy(
                    next_v,
                    &sample_profile.anatomy,
                    false,
                    &mut vowel_preview_areas,
                );
                blend_anticipatory_closure(
                    &closure_areas,
                    &vowel_preview_areas,
                    place_region,
                    &mut target_areas,
                );
            } else {
                resample_mri_area_with_anatomy(
                    area_phoneme,
                    &sample_profile.anatomy,
                    dark_l,
                    &mut target_areas,
                );
            }

            // Engage lateral side-branch anti-resonance (~2150 Hz) during `/l/`.
            let lateral = if active.phoneme == Phoneme::L && non_speech_frame.is_none() {
                if dark_l { 0.75 } else { 0.85 }
            } else {
                0.0
            };
            tract.set_lateral_coupling(lateral);

            // Multi-speed biomechanical gestural coarticulation (fast lips/tip, medium tongue, slow jaw).
            let current_state = articulators.step(target, stiffness, dt);
            area_springs.step_toward_gestural(&target_areas, stiffness, dt, tract.areas_mut());

            // Evaluate clause-aware F0 (or singing/non-speech pitch) + Lombard boost.
            let mut raw_f0 = if let Some(ns) = non_speech_frame {
                sample_profile.habits.base_f0_hz * ns.f0_scale
            } else {
                evaluate_f0_hz(
                    t_s,
                    total_dur_s,
                    active,
                    utterance.is_question,
                    &sample_profile.habits,
                )
            };
            if lombard_f0_st.abs() > 1e-3 && dir_state.sing_f0_hz.is_none() {
                raw_f0 *= 2.0_f32.powf(lombard_f0_st / 12.0);
            }
            // Intrinsic micro-prosody: vowels start ~1.2 st higher right after voiceless obstruents.
            if non_speech_frame.is_none()
                && dir_state.sing_f0_hz.is_none()
                && active.phoneme.is_vowel()
                && event_idx > 0
                && scheduled[event_idx - 1].phoneme.is_voiceless()
            {
                let since_onset = (t_s - active.start_s).max(0.0);
                if since_onset < 0.045 {
                    let boost_st = 1.25 * (1.0 - since_onset / 0.045);
                    raw_f0 *= 2.0_f32.powf(boost_st / 12.0);
                }
            }
            smooth_f0 += (raw_f0 - smooth_f0) * f0_smooth_alpha;
            let target_f0 = smooth_f0;

            let clause_span = (active.clause_end_s - active.clause_start_s).max(1e-4);
            let clause_progress = ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0);
            let phrase_end_factor = (clause_progress - 0.78).clamp(0.0, 0.22) / 0.22;

            // Real respiratory lung biomechanics (breath-group recoil, stress push, low-air fry).
            let is_breathing = active.phoneme == Phoneme::Breath
                || active.director.vocal_kind == VocalEventKind::Gasp;
            let lung_out = lungs.step(
                current_state.lung_pressure_pa,
                last_glottal_flow,
                active.stress,
                is_breathing,
                dt,
            );
            sample_profile.habits.breathiness =
                (sample_profile.habits.breathiness + lung_out.breathiness_boost * 0.45)
                    .clamp(0.0, 0.75);
            sample_profile.habits.fry_tendency =
                (sample_profile.habits.fry_tendency + lung_out.fry_boost * 0.35).clamp(0.0, 0.85);
            if active.gravel_boost > 0.0 && sample_profile.habits.gravel > 0.05 {
                sample_profile.habits.gravel = (sample_profile.habits.gravel
                    + active.gravel_boost * sample_profile.habits.gravel * 0.45)
                    .clamp(0.0, 1.0);
            }

            // Two-way coupled vocal-fold step with supraglottal acoustic back-pressure feedback.
            let glottal = glottis.step(
                GlottalControl {
                    target_f0_hz: target_f0,
                    lung_pressure_pa: lung_out.subglottal_pressure_pa,
                    voicing: current_state.voicing,
                    phrase_end_factor,
                    supraglottal_pressure_pa: (last_supraglottal_bwd * 380.0).clamp(-450.0, 450.0),
                },
                &sample_profile.anatomy,
                &sample_profile.habits,
                &mut rng,
                dt,
            );
            last_glottal_flow = glottal.volume_velocity_cm3_s;

            // In-tract aeroacoustic dipole noise injection at the actual constriction segment.
            let noise = if non_speech_frame.is_some()
                || matches!(
                    active.allophone,
                    Allophone::Unreleased | Allophone::Flapped
                ) {
                None
            } else {
                active
                    .phoneme
                    .noise_spec(active.phase)
                    .map(|(mut center_hz, q, mut gain)| {
                        let (seg_norm, in_tract_mix) = active
                            .phoneme
                            .constriction_segment_norm()
                            .unwrap_or((0.84, 0.55));
                        // Coarticulate burst & sibilant spectra with upcoming vowel.
                        if matches!(active.phoneme, Phoneme::K | Phoneme::G)
                            && active.phase == ArticulationPhase::Burst
                        {
                            center_hz = match upcoming_vowel {
                                Some(Phoneme::Ee | Phoneme::Ih | Phoneme::Eh | Phoneme::Ae) => {
                                    2950.0
                                }
                                Some(Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw) => {
                                    1350.0
                                }
                                _ => center_hz,
                            };
                        } else if matches!(
                            active.phoneme,
                            Phoneme::S | Phoneme::Z | Phoneme::Sh | Phoneme::Zh
                        ) && matches!(
                            upcoming_vowel,
                            Some(Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw)
                        ) {
                            center_hz *= 0.88;
                        }

                        if active.phase == ArticulationPhase::Burst {
                            let voiced_scale = if active.phoneme.is_voiceless() {
                                0.72
                            } else {
                                0.34
                            };
                            gain *= voiced_scale * (-3.0 * event_u).exp();
                        } else if active.phase == ArticulationPhase::Aspiration {
                            gain *= 0.25;
                        } else if active.phoneme == Phoneme::H {
                            gain *= 0.22;
                        } else if matches!(
                            active.phoneme,
                            Phoneme::Z | Phoneme::V | Phoneme::Dh | Phoneme::Zh
                        ) {
                            let flow_mod = (glottal.volume_velocity_cm3_s / 320.0).clamp(0.0, 1.3);
                            gain *= 0.48 + 0.52 * flow_mod;
                        }

                        TractNoiseInjection {
                            center_hz,
                            q,
                            gain,
                            segment_norm: seg_norm,
                            in_tract_mix,
                        }
                    })
            };

            let rad = tract.step_audio_coupled(
                glottal.excitation,
                glottal.volume_velocity_cm3_s,
                current_state.velum_open,
                sample_profile.anatomy.wall_damping,
                noise,
                sample_rate_hz,
                &mut rng,
            );
            last_supraglottal_bwd = rad.supraglottal_bwd;

            // 4-radiator spatial acoustics + subtle close-mic oral micro-transients.
            let is_pause = active.phoneme == Phoneme::Silence;
            let spatial_sample = spatial_radiator.process(rad, effective_spatial, sample_rate_hz);
            let micro_sample = if effective_spatial.oral_micro_transients {
                oral_micro.step(is_pause, effective_spatial.mic_distance_m, &mut rng, sample_rate_hz)
            } else {
                0.0
            };
            output.push(timbre_eq.process_sample(spatial_sample + micro_sample));
        }

        // Studio RMS-aware loudness leveling with smooth soft-knee limiting (healthy ~10–13 dB
        // crest factor so vowels stay rich and clear without transient spikes burying speech).
        let mut active_sq_sum = 0.0_f64;
        let mut active_count = 0u64;
        let peak = output.iter().fold(0.0_f32, |acc, &s| {
            if s.is_finite() {
                acc.max(s.abs())
            } else {
                acc
            }
        });
        let gate = peak * 0.04;
        for &s in &output {
            if s.is_finite() && s.abs() >= gate {
                active_sq_sum += f64::from(s) * f64::from(s);
                active_count += 1;
            }
        }
        if active_count > 0 && peak > 1e-6 {
            let active_rms = (active_sq_sum / (active_count as f64)).sqrt() as f32;
            let rms_gain = (0.24 / active_rms.max(1e-5)).min(3.0 / peak);
            for sample in &mut output {
                let scaled = if sample.is_finite() {
                    *sample * rms_gain
                } else {
                    0.0
                };
                *sample = scaled.tanh() * 0.90;
            }
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::GasMedium;

    #[test]
    fn synthesizes_demo_utterance_cleanly() {
        let synth = Synthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default());
        let audio = synth.synthesize(&Utterance::demo_phrase());
        assert!(audio.len() > 20_000);
        assert!(audio.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(rms > 0.01, "expected audible RMS energy, got {rms}");
    }

    #[test]
    fn different_anatomies_produce_distinct_waveforms() {
        let utterance = Utterance::demo_phrase();
        let male = Synthesizer::new(SpeakerProfile::neutral_male(), SynthConfig::default())
            .synthesize(&utterance);
        let female = Synthesizer::new(SpeakerProfile::neutral_female(), SynthConfig::default())
            .synthesize(&utterance);
        assert_ne!(male.len(), female.len()); // Different speaking rates
    }

    #[test]
    fn ten_second_utterance_and_extreme_profiles_stay_stable() {
        use crate::prosody::{Phoneme, PhonemeEvent};

        let cycle = [
            Phoneme::Ah,
            Phoneme::M,
            Phoneme::Ee,
            Phoneme::S,
            Phoneme::P,
            Phoneme::Oo,
            Phoneme::N,
            Phoneme::T,
            Phoneme::Sh,
            Phoneme::K,
            Phoneme::Eh,
            Phoneme::F,
        ];
        // 11 cycles comfortably exceed 10 seconds even with fused T+Sh affricate timing.
        let mut events = Vec::with_capacity(cycle.len() * 11 + 1);
        events.push(PhonemeEvent::new(Phoneme::Breath, 0.0));
        for _ in 0..11 {
            for &ph in &cycle {
                events.push(PhonemeEvent::new(ph, 0.6));
            }
        }
        let long_utterance = Utterance {
            events,
            is_question: false,
        };

        let config = SynthConfig::default();
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&long_utterance);
        assert!(
            audio.len() >= (config.sample_rate as usize) * 10,
            "expected >= 10 seconds of audio, got {} samples",
            audio.len()
        );
        assert!(
            audio.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "10-second utterance produced non-finite or unbounded output"
        );
        let rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(rms > 0.01, "expected audible RMS in 10s utterance, got {rms}");

        // Extreme short high-F0 tract (13.0 cm).
        let mut short_high = SpeakerProfile::neutral_female();
        short_high.anatomy.tract_length_cm = 13.0;
        short_high.anatomy.nasal_length_cm = 9.5;
        short_high.anatomy.fold_mass_scale = 0.55;
        short_high.anatomy.fold_stiffness_scale = 1.35;
        short_high.habits.base_f0_hz = 310.0;

        // Extreme long low-F0 tract (19.5 cm) + Giant Titan + Helium + SF6 + Syrinx.
        let mut long_low = SpeakerProfile::crisp_narrator();
        long_low.anatomy.tract_length_cm = 19.5;
        long_low.anatomy.nasal_length_cm = 13.8;
        long_low.anatomy.fold_mass_scale = 1.65;
        long_low.anatomy.fold_stiffness_scale = 0.78;
        long_low.habits.base_f0_hz = 72.0;

        let short_utterance = Utterance::demo_phrase();
        for profile in [
            short_high,
            long_low,
            SpeakerProfile::giant_titan(),
            SpeakerProfile::syrinx_chorus(),
            SpeakerProfile::neutral_male().with_gas(GasMedium::Helium),
            SpeakerProfile::neutral_male().with_gas(GasMedium::Sf6),
        ] {
            let out = Synthesizer::new(profile.clone(), config).synthesize(&short_utterance);
            assert!(
                !out.is_empty()
                    && out.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                "extreme profile `{}` produced unstable output",
                profile.name
            );
            let p_rms = (out.iter().map(|s| s * s).sum::<f32>() / (out.len() as f32)).sqrt();
            assert!(
                p_rms > 0.01,
                "extreme profile `{}` produced silent output: {p_rms}",
                profile.name
            );
        }
    }

    #[test]
    fn cardinal_vowels_have_distinct_formant_profiles() {
        use crate::clone::{LPC_TARGET_SR, downsample_linear, estimate_formants_lpc};
        use crate::prosody::{Phoneme, PhonemeEvent};

        let profile = SpeakerProfile::neutral_male();
        let config = SynthConfig::default();
        let synth = Synthesizer::new(profile, config);

        let measure_vowel = |phoneme: Phoneme| -> [f32; 3] {
            let utterance = Utterance {
                events: vec![PhonemeEvent::with_duration(phoneme, 0.5, 0.45)],
                is_question: false,
            };
            let audio = synth.synthesize(&utterance);
            let (down, sr) = downsample_linear(&audio, config.sample_rate as f32, LPC_TARGET_SR);

            // Analyze steady-state middle region (skip initial articulator settling).
            let start = (down.len() * 35) / 100;
            let end = (down.len() * 85) / 100;
            let frame_len = ((sr * 0.040).round() as usize).clamp(256, 1024);
            let hop = ((sr * 0.010).round() as usize).max(32);

            let mut f1s = Vec::new();
            let mut f2s = Vec::new();
            let mut f3s = Vec::new();
            let mut pos = start;
            while pos + frame_len <= end {
                if let Some([f1, f2, f3]) = estimate_formants_lpc(&down[pos..pos + frame_len], sr) {
                    f1s.push(f1);
                    f2s.push(f2);
                    f3s.push(f3);
                }
                pos += hop;
            }
            assert!(
                !f1s.is_empty(),
                "failed to extract LPC formants for vowel {phoneme:?}"
            );
            f1s.sort_by(f32::total_cmp);
            f2s.sort_by(f32::total_cmp);
            f3s.sort_by(f32::total_cmp);
            [f1s[f1s.len() / 2], f2s[f2s.len() / 2], f3s[f3s.len() / 2]]
        };

        let [a_f1, a_f2, a_f3] = measure_vowel(Phoneme::Ah);
        let [i_f1, i_f2, i_f3] = measure_vowel(Phoneme::Ee);
        let [u_f1, u_f2, u_f3] = measure_vowel(Phoneme::Oo);
        let summary = format!(
            "[/a/: F1={a_f1:.1}, F2={a_f2:.1}, F3={a_f3:.1}; /i/: F1={i_f1:.1}, F2={i_f2:.1}, F3={i_f3:.1}; /u/: F1={u_f1:.1}, F2={u_f2:.1}, F3={u_f3:.1}]"
        );

        assert!(
            (450.0..=1100.0).contains(&a_f1),
            "expected /a/ F1 ({a_f1:.1} Hz) in 450..=1100 Hz {summary}"
        );
        assert!(
            (900.0..=1600.0).contains(&a_f2),
            "expected /a/ F2 ({a_f2:.1} Hz) in 900..=1600 Hz {summary}"
        );
        assert!(
            (200.0..=550.0).contains(&i_f1),
            "expected /i/ F1 ({i_f1:.1} Hz) in 200..=550 Hz {summary}"
        );
        assert!(
            (200.0..=650.0).contains(&u_f1),
            "expected /u/ F1 ({u_f1:.1} Hz) in 200..=650 Hz {summary}"
        );
        assert!(
            a_f1 > i_f1 + 200.0,
            "expected /a/ F1 ({a_f1:.1} Hz) well above /i/ F1 ({i_f1:.1} Hz) {summary}"
        );
        assert!(
            a_f1 > u_f1 + 100.0,
            "expected /a/ F1 ({a_f1:.1} Hz) well above /u/ F1 ({u_f1:.1} Hz) {summary}"
        );
    }
}
