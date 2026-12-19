//! Pure-Rust DSP acoustic voice analyzer and anatomical [`SpeakerProfile`] cloner.
//!
//! Extracts physical vocal-tract and motor-habit parameters directly from a reference voice
//! recording (YIN pitch tracking, jitter/shimmer, harmonicity, Levinson–Durbin LPC formants,
//! vocal-tract length estimation, and syllable speaking rate) with zero external dependencies.

use std::f64::consts::{PI, TAU};

use crate::lf_glottis::GlottalWavetable;
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{Phoneme, PhonemeEvent, Utterance};
use crate::rng::Rng;
use crate::synth::{SynthConfig, Synthesizer};

/// Speed of sound in warm humid vocal-tract air (cm/s).
const SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Internal analysis sample rate (Hz) for clean LPC formant separation (Nyquist = 5.5 kHz).
pub(crate) const LPC_TARGET_SR: f32 = 11_025.0;
/// Zero-mean canonical international LTAS baseline (Byrne et al. 1994) at `TIMBRE_BANDS_HZ`
/// (`250, 500, 800, 1250, 2000, 3150, 4500, 6300 Hz`) used for differential timbre EQ fitting.
const CANONICAL_SPEECH_LTAS_DB: [f32; 8] = [6.0, 9.5, 6.5, 2.5, -1.0, -4.5, -8.5, -10.5];

/// Diagnostic summary returned alongside a cloned [`SpeakerProfile`].
#[derive(Debug, Clone)]
pub struct CloneReport {
    /// Fitted physical speaker profile ready to drive [`crate::Synthesizer`].
    pub profile: SpeakerProfile,
    /// Number of voiced analysis frames detected.
    pub voiced_frames: usize,
    /// Median measured fundamental frequency (`F0`) in Hz.
    pub median_f0_hz: f32,
    /// Measured 10th–90th percentile pitch range in semitones.
    pub f0_range_semitones: f32,
    /// Median estimated formants `[F1, F2, F3]` in Hz.
    pub formants_hz: [f32; 3],
    /// Mean harmonicity (0.0 = pure noise, 1.0 = purely periodic).
    pub harmonicity: f32,
    /// Estimated speaking rate multiplier relative to nominal speech.
    pub speaking_rate: f32,
    /// Optional single-cycle LPC inverse-filtered glottal pulse wavetable extracted from voiced audio.
    pub glottal_wavetable: Option<GlottalWavetable>,
    /// Effort-indexed pitch-synchronous glottal wavetables `[soft, modal, pressed]` extracted
    /// from low-, mid-, and high-RMS voiced frame terciles.
    pub effort_wavetables: [Option<GlottalWavetable>; 3],
}

/// Analyzes a mono voice recording and fits an anatomical [`SpeakerProfile`].
///
/// Works best on 3–30 seconds of clean speech (minimum ~0.2 seconds). Falls back smoothly to
/// neutral defaults if the input contains mostly silence.
#[must_use]
pub fn clone_voice_from_samples(
    samples: &[f32],
    sample_rate: u32,
    profile_name: impl Into<String>,
) -> CloneReport {
    clone_voice_internal(samples, sample_rate, profile_name.into(), true)
}

#[allow(clippy::too_many_lines)]
fn clone_voice_internal(
    samples: &[f32],
    sample_rate: u32,
    name: String,
    extract_wavetables: bool,
) -> CloneReport {
    let sr = sample_rate.max(8_000) as f32;
    let fallback = SpeakerProfile::neutral_male();

    if samples.len() < (sr * 0.08) as usize {
        return CloneReport {
            profile: SpeakerProfile { name, ..fallback },
            voiced_frames: 0,
            median_f0_hz: fallback.habits.base_f0_hz,
            f0_range_semitones: fallback.habits.f0_range_semitones,
            formants_hz: [500.0, 1500.0, 2500.0],
            harmonicity: 0.75,
            speaking_rate: 1.0,
            glottal_wavetable: None,
            effort_wavetables: [None, None, None],
        };
    }

    // Frame geometry: 32 ms window, 10 ms hop.
    let frame_len = ((sr * 0.032).round() as usize).clamp(256, 2048);
    let hop_len = ((sr * 0.010).round() as usize).max(80);

    // Global peak energy for adaptive voice-activity threshold.
    let mut frame_rms_all = Vec::new();
    let mut pos = 0usize;
    while pos + frame_len <= samples.len() {
        let rms = compute_rms(&samples[pos..pos + frame_len]);
        frame_rms_all.push(rms);
        pos += hop_len;
    }

    let max_rms = frame_rms_all
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    let vad_threshold = max_rms * 0.06;

    // Estimate syllable rate from smoothed RMS envelope peaks.
    let speaking_rate = estimate_speaking_rate(&frame_rms_all, vad_threshold, (hop_len as f32) / sr);

    // Downsample copy to ~11.025 kHz for clean YIN pitch tracking and 12th-order LPC formants.
    let (lpc_audio, lpc_sr) = downsample_linear(samples, sr, LPC_TARGET_SR);
    let lpc_frame_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let lpc_hop_len = ((lpc_sr * 0.010).round() as usize).max(32);

    let mut f0_values = Vec::new();
    let mut rms_voiced = Vec::new();
    let mut harmonicities = Vec::new();
    let mut f1_vals = Vec::new();
    let mut f2_vals = Vec::new();
    let mut f3_vals = Vec::new();
    let mut centroid_flux_vals = Vec::new();
    let mut prev_centroid: Option<f32> = None;

    for (frame_idx, &rms) in frame_rms_all.iter().enumerate() {
        if rms < vad_threshold {
            prev_centroid = None;
            continue;
        }

        // YIN pitch tracking & LPC formant extraction on the downsampled (~11 kHz) frame.
        let lpc_start = frame_idx * lpc_hop_len;
        if lpc_start + lpc_frame_len <= lpc_audio.len() {
            let lpc_frame = &lpc_audio[lpc_start..lpc_start + lpc_frame_len];
            if let Some((f0, aperiodicity)) = estimate_pitch_yin(lpc_frame, lpc_sr, 60.0, 420.0) {
                f0_values.push(f0);
                rms_voiced.push(rms);
                harmonicities.push((1.0 - aperiodicity).clamp(0.0, 1.0));
                let lpc_order = if f0 > 190.0 { 12 } else { 14 };
                let min_f1 = (f0 * 1.15).clamp(220.0, 320.0);
                if let Some([f1, f2, f3]) =
                    estimate_formants_lpc_with_order(lpc_frame, lpc_sr, lpc_order, min_f1)
                {
                    f1_vals.push(f1);
                    f2_vals.push(f2);
                    f3_vals.push(f3);
                    let centroid = (f1 + f2 + f3) / 3.0;
                    if let Some(prev) = prev_centroid {
                        centroid_flux_vals.push((centroid - prev).abs());
                    }
                    prev_centroid = Some(centroid);
                }
            }
        }
    }

    let voiced_frames = f0_values.len();
    let median_f0 = median(&mut f0_values.clone()).unwrap_or(fallback.habits.base_f0_hz);

    // Pitch range (10th to 90th percentile in semitones).
    let f0_range_semitones = if f0_values.len() >= 5 {
        let mut sorted = f0_values.clone();
        sorted.sort_by(f32::total_cmp);
        let p10 = sorted[sorted.len() / 10].max(45.0);
        let p90 = sorted[(sorted.len() * 9) / 10].max(p10);
        (12.0 * (p90 / p10).log2()).clamp(3.0, 14.0)
    } else {
        fallback.habits.f0_range_semitones
    };

    // Local jitter (relative frame-to-frame F0 perturbation).
    let jitter_amount = compute_relative_perturbation(&f0_values, 0.25)
        .unwrap_or(fallback.habits.jitter_amount)
        .clamp(0.002, 0.020);

    // Local shimmer (relative frame-to-frame amplitude perturbation).
    let shimmer_amount = compute_relative_perturbation(&rms_voiced, 0.45)
        .unwrap_or(fallback.habits.shimmer_amount)
        .clamp(0.005, 0.040);

    // Mean harmonicity -> breathiness & glottal rest chink.
    let mean_harm = if harmonicities.is_empty() {
        0.78
    } else {
        harmonicities.iter().sum::<f32>() / (harmonicities.len() as f32)
    };
    let breathiness = ((1.0 - mean_harm) * 0.45).clamp(0.03, 0.36);
    let glottal_rest_area_cm2 = (0.008 + breathiness * 0.11).clamp(0.006, 0.055);

    // Formants -> vocal tract length (F3 is the strongest anatomical length cue; real MRI
    // epilarynx narrowing elevates F3 ~8% above a uniform tube's 5c/4L, so L ≈ 5.45c / 4F3).
    let med_f1 = median(&mut f1_vals).unwrap_or(520.0);
    let med_f2 = median(&mut f2_vals).unwrap_or(1550.0);
    let med_f3 = median(&mut f3_vals).unwrap_or(2550.0);

    let tract_from_f3 = (5.45 * SOUND_SPEED_CM_S) / (4.0 * med_f3.max(1800.0));
    // Blend mildly with pitch-correlated anatomical prior for robustness on noisy clips.
    let pitch_prior_tract = (17.5 * (120.0 / median_f0.clamp(75.0, 280.0)).powf(0.24)).clamp(13.5, 19.2);
    let tract_length_cm = if f3_vals.len() >= 4 {
        (0.65 * tract_from_f3 + 0.35 * pitch_prior_tract).clamp(13.2, 19.5)
    } else {
        pitch_prior_tract
    };

    let nasal_length_cm = (tract_length_cm * 0.70).clamp(9.8, 13.8);
    let pharynx_ratio = (0.40 + ((tract_length_cm - 13.5) / 6.0) * 0.12).clamp(0.40, 0.54);

    // Vocal fold mass & stiffness scales inferred from habitual F0.
    let f0_ratio = (120.0 / median_f0.clamp(70.0, 320.0)).clamp(0.4, 1.8);
    let fold_mass_scale = f0_ratio.powf(0.85).clamp(0.55, 1.65);
    let fold_stiffness_scale = (1.0 / f0_ratio).powf(0.25).clamp(0.75, 1.40);

    // Articulator crispness from formant movement flux.
    let mean_flux = if centroid_flux_vals.is_empty() {
        110.0
    } else {
        centroid_flux_vals.iter().sum::<f32>() / (centroid_flux_vals.len() as f32)
    };
    let articulator_stiffness_hz = (13.0 + (mean_flux / 160.0) * 14.0).clamp(12.0, 34.0);

    let wall_damping = (0.010 + breathiness * 0.035).clamp(0.008, 0.032);
    let fry_tendency = if median_f0 < 140.0 { 0.14 } else { 0.08 };

    // Estimate 8-band LTAS spectral tilt -> Fant's Rd voice quality & differential timbre EQ
    // relative to canonical speech LTAS (avoids double-applying natural speech spectral tilt).
    let ltas_db = crate::timbre::measure_ltas_db(samples, sr);
    let glottal_rd = crate::timbre::estimate_glottal_rd_from_tilt(ltas_db, mean_harm);
    let mut timbre_eq_db = [0.0_f32; 8];
    for idx in 0..8 {
        let diff = ltas_db[idx] - CANONICAL_SPEECH_LTAS_DB[idx];
        let clamped = (diff * 0.30).clamp(-3.5, 3.5);
        // Avoid stacking extra sub-bass boost on 250 Hz when cloning deep voices.
        timbre_eq_db[idx] = if idx == 0 { clamped.min(1.2) } else { clamped };
    }

    // Nonlinear vocal-fold roughness (sub-harmonic diplophonia & gravel) and v2 anatomy cues.
    let subharmonic_ratio = estimate_subharmonic_ratio(&lpc_audio, lpc_sr, median_f0);
    let subharmonic = ((subharmonic_ratio - 0.04) * 1.6).clamp(0.0, 0.85);
    let aperiodicity_mean = (1.0 - mean_harm).clamp(0.0, 1.0);
    let gravel = (subharmonic * 0.75
        + (aperiodicity_mean - 0.12).max(0.0) * 0.45
        + (shimmer_amount - 0.015).max(0.0) * 4.0)
        .clamp(0.0, 0.85);
    let piriform_length_cm = (1.4 + ((tract_length_cm - 13.5) / 5.5) * 1.1).clamp(1.4, 2.8);
    let chest_resonance = estimate_chest_resonance(ltas_db, median_f0);
    let room_mix = fallback.anatomy.room_mix;

    // Speaker-specific Voice DNA anatomy: 4-mode log-area tract eigenmodes, epilarynx twang
    // (2.5–3.5 kHz singer's/speaker's formant cluster), and left/right vocal-fold asymmetry.
    let tract_eigenmodes =
        estimate_tract_eigenmodes([med_f1, med_f2, med_f3], tract_length_cm, ltas_db);
    let epilarynx_twang = estimate_epilarynx_twang(samples, sr, ltas_db);
    let asymmetry = estimate_fold_asymmetry(subharmonic, jitter_amount, aperiodicity_mean);

    let (glottal_wavetable, effort_wavetables) = if extract_wavetables && voiced_frames >= 3 {
        let table = extract_glottal_wavetable(&lpc_audio, lpc_sr, median_f0);
        let main_table = (table.blend > 0.0).then_some(table);
        let effort_tables = extract_effort_glottal_wavetables(&lpc_audio, lpc_sr, median_f0);
        (main_table, effort_tables)
    } else {
        (None, [None, None, None])
    };

    let profile = SpeakerProfile {
        name,
        anatomy: Anatomy {
            tract_length_cm,
            pharynx_ratio,
            nasal_length_cm,
            fold_mass_scale,
            fold_stiffness_scale,
            glottal_rest_area_cm2,
            wall_damping,
            piriform_length_cm,
            chest_resonance,
            room_mix,
            timbre_eq_db,
            tract_eigenmodes,
            epilarynx_twang,
            asymmetry,
            ..fallback.anatomy
        },
        habits: SpeakingHabits {
            base_f0_hz: median_f0.clamp(70.0, 320.0),
            f0_range_semitones,
            speaking_rate,
            articulator_stiffness_hz,
            jitter_amount,
            shimmer_amount,
            breathiness,
            fry_tendency,
            glottal_rd,
            gravel,
            subharmonic,
            ..fallback.habits
        },
    };

    CloneReport {
        profile,
        voiced_frames,
        median_f0_hz: median_f0,
        f0_range_semitones,
        formants_hz: [med_f1, med_f2, med_f3],
        harmonicity: mean_harm,
        speaking_rate,
        glottal_wavetable,
        effort_wavetables,
    }
}

/// Refines a cloned [`SpeakerProfile`] via deterministic synthesis-by-analysis optimization.
///
/// Perturbs vocal-tract anatomy (`tract_length_cm`, `pharynx_ratio`, `wall_damping`,
/// `glottal_rest_area_cm2`, `chest_resonance`) and speaking habits (`base_f0_hz`, `breathiness`,
/// `glottal_rd`, `gravel`, `subharmonic`), synthesizes a short `/a/-/i/-/u/` vowel probe for
/// each candidate, keeps updates reducing acoustic mismatch against `initial`, and finishes with
/// a closed-loop differential LTAS timbre EQ calibration when `reference_samples` are provided.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn optimize_cloned_profile(
    initial: CloneReport,
    reference_samples: &[f32],
    sample_rate: u32,
    iterations: usize,
) -> CloneReport {
    let target = if initial.voiced_frames == 0 && !reference_samples.is_empty() {
        clone_voice_from_samples(reference_samples, sample_rate, initial.profile.name.clone())
    } else {
        initial
    };

    if iterations == 0 || target.voiced_frames == 0 {
        return target;
    }

    let sr = sample_rate.max(8_000);
    let probe = vowel_probe_utterance();
    let mut best_profile = target.profile.clone();
    let mut best_loss = evaluate_profile_loss(&best_profile, &target, &probe, sr);
    let mut rng = Rng::new(0x676C_6F74_7469_7355);

    for iter in 0..iterations {
        let scale = 1.0 - 0.65 * ((iter as f32) / (iterations as f32));
        let mut candidate = best_profile.clone();

        // Coordinate-descent cycle across primary anatomical, Voice DNA eigenmode/twang/asymmetry,
        // and glottal voice-quality parameters, with coupled mutations to escape local valleys.
        let mode = iter % 12;
        match mode {
            0 => {
                candidate.anatomy.tract_length_cm = (candidate.anatomy.tract_length_cm
                    + rng.next_bipolar() * 0.9 * scale)
                    .clamp(13.2, 19.5);
                candidate.anatomy.nasal_length_cm =
                    (candidate.anatomy.tract_length_cm * 0.70).clamp(9.8, 13.8);
                candidate.anatomy.piriform_length_cm =
                    (1.4 + ((candidate.anatomy.tract_length_cm - 13.5) / 5.5) * 1.1)
                        .clamp(1.4, 2.8);
            }
            1 => {
                candidate.anatomy.pharynx_ratio = (candidate.anatomy.pharynx_ratio
                    + rng.next_bipolar() * 0.04 * scale)
                    .clamp(0.40, 0.54);
            }
            2 => {
                for coeff in &mut candidate.anatomy.tract_eigenmodes {
                    *coeff = (*coeff + rng.next_bipolar() * 0.10 * scale).clamp(-0.35, 0.35);
                }
            }
            3 => {
                candidate.anatomy.epilarynx_twang = (candidate.anatomy.epilarynx_twang
                    + rng.next_bipolar() * 0.16 * scale)
                    .clamp(0.0, 1.0);
            }
            4 => {
                candidate.habits.base_f0_hz = (candidate.habits.base_f0_hz
                    + rng.next_bipolar() * 12.0 * scale)
                    .clamp(70.0, 320.0);
            }
            5 => {
                candidate.habits.breathiness = (candidate.habits.breathiness
                    + rng.next_bipolar() * 0.06 * scale)
                    .clamp(0.03, 0.36);
                candidate.anatomy.glottal_rest_area_cm2 = (candidate.anatomy.glottal_rest_area_cm2
                    + rng.next_bipolar() * 0.010 * scale)
                    .clamp(0.006, 0.055);
            }
            6 => {
                candidate.habits.glottal_rd = (candidate.habits.glottal_rd
                    + rng.next_bipolar() * 0.22 * scale)
                    .clamp(0.65, 2.1);
            }
            7 => {
                candidate.habits.gravel = (candidate.habits.gravel
                    + rng.next_bipolar() * 0.14 * scale)
                    .clamp(0.0, 0.85);
                candidate.habits.subharmonic = (candidate.habits.subharmonic
                    + rng.next_bipolar() * 0.10 * scale)
                    .clamp(0.0, 0.85);
                candidate.anatomy.asymmetry = (candidate.anatomy.asymmetry
                    + rng.next_bipolar() * 0.08 * scale)
                    .clamp(0.0, 0.45);
            }
            8 => {
                candidate.anatomy.chest_resonance = (candidate.anatomy.chest_resonance
                    + rng.next_bipolar() * 0.18 * scale)
                    .clamp(0.05, 0.90);
                candidate.anatomy.wall_damping = (candidate.anatomy.wall_damping
                    + rng.next_bipolar() * 0.006 * scale)
                    .clamp(0.008, 0.032);
            }
            9 => {
                let target_mode = (iter / 12) % 4;
                candidate.anatomy.tract_eigenmodes[target_mode] =
                    (candidate.anatomy.tract_eigenmodes[target_mode]
                        + rng.next_bipolar() * 0.12 * scale)
                        .clamp(-0.35, 0.35);
            }
            10 => {
                candidate.anatomy.asymmetry = (candidate.anatomy.asymmetry
                    + rng.next_bipolar() * 0.10 * scale)
                    .clamp(0.0, 0.45);
                candidate.anatomy.epilarynx_twang = (candidate.anatomy.epilarynx_twang
                    + rng.next_bipolar() * 0.12 * scale)
                    .clamp(0.0, 1.0);
            }
            _ => {
                candidate.anatomy.tract_length_cm = (candidate.anatomy.tract_length_cm
                    + rng.next_bipolar() * 0.55 * scale)
                    .clamp(13.2, 19.5);
                candidate.anatomy.nasal_length_cm =
                    (candidate.anatomy.tract_length_cm * 0.70).clamp(9.8, 13.8);
                candidate.anatomy.pharynx_ratio = (candidate.anatomy.pharynx_ratio
                    + rng.next_bipolar() * 0.025 * scale)
                    .clamp(0.40, 0.54);
                candidate.anatomy.wall_damping = (candidate.anatomy.wall_damping
                    + rng.next_bipolar() * 0.004 * scale)
                    .clamp(0.008, 0.032);
                for coeff in &mut candidate.anatomy.tract_eigenmodes {
                    *coeff = (*coeff + rng.next_bipolar() * 0.06 * scale).clamp(-0.35, 0.35);
                }
                candidate.anatomy.epilarynx_twang = (candidate.anatomy.epilarynx_twang
                    + rng.next_bipolar() * 0.08 * scale)
                    .clamp(0.0, 1.0);
                candidate.anatomy.asymmetry = (candidate.anatomy.asymmetry
                    + rng.next_bipolar() * 0.05 * scale)
                    .clamp(0.0, 0.45);
                candidate.habits.base_f0_hz = (candidate.habits.base_f0_hz
                    + rng.next_bipolar() * 8.0 * scale)
                    .clamp(70.0, 320.0);
                candidate.habits.breathiness = (candidate.habits.breathiness
                    + rng.next_bipolar() * 0.04 * scale)
                    .clamp(0.03, 0.36);
                candidate.habits.glottal_rd = (candidate.habits.glottal_rd
                    + rng.next_bipolar() * 0.14 * scale)
                    .clamp(0.65, 2.1);
            }
        }

        let cand_loss = evaluate_profile_loss(&candidate, &target, &probe, sr);
        if cand_loss < best_loss {
            best_profile = candidate;
            best_loss = cand_loss;
        }
    }

    // Closed-loop differential LTAS timbre EQ calibration: compare the reference recording's
    // 8-band LTAS against the flat-EQ probe synthesis of `best_profile`, applying the damped
    // residual only if it does not degrade acoustic loss.
    if reference_samples.len() >= (sr as usize) / 4 {
        let mut flat_probe_profile = best_profile.clone();
        flat_probe_profile.anatomy.timbre_eq_db = [0.0; 8];
        let config = SynthConfig {
            sample_rate: sr,
            ..SynthConfig::default()
        };
        let synth_probe = Synthesizer::new(flat_probe_profile.clone(), config).synthesize(&probe);
        let ref_ltas = crate::timbre::measure_ltas_db(reference_samples, sr as f32);
        let synth_ltas = crate::timbre::measure_ltas_db(&synth_probe, sr as f32);
        for idx in 0..8 {
            let delta = ((ref_ltas[idx] - synth_ltas[idx]) * 0.40).clamp(-4.2, 4.2);
            flat_probe_profile.anatomy.timbre_eq_db[idx] = if idx == 0 {
                delta.min(1.5)
            } else {
                delta
            };
        }
        let eq_loss = evaluate_profile_loss(&flat_probe_profile, &target, &probe, sr);
        if eq_loss <= best_loss {
            best_profile = flat_probe_profile;
        }
    }

    CloneReport {
        profile: best_profile,
        ..target
    }
}

/// Short `/a/-/i/-/u/` vowel probe utterance for synthesis-by-analysis profile evaluation.
fn vowel_probe_utterance() -> Utterance {
    Utterance {
        events: vec![
            PhonemeEvent::with_duration(Phoneme::Ah, 0.7, 0.09),
            PhonemeEvent::with_duration(Phoneme::Ee, 0.7, 0.09),
            PhonemeEvent::with_duration(Phoneme::Oo, 0.7, 0.09),
        ],
        is_question: false,
    }
}

/// Synthesizes the vowel probe with `candidate` and computes acoustic loss against `target`.
fn evaluate_profile_loss(
    candidate: &SpeakerProfile,
    target: &CloneReport,
    probe: &Utterance,
    sample_rate: u32,
) -> f32 {
    let config = SynthConfig {
        sample_rate,
        ..SynthConfig::default()
    };
    let audio = Synthesizer::new(candidate.clone(), config).synthesize(probe);
    let measured = clone_voice_internal(&audio, sample_rate, String::new(), false);
    acoustic_loss(&measured, target)
}

/// Weighted relative acoustic distance across `(F0, F1, F2, F3, harmonicity, Rd, gravel, SHR, twang, asymmetry)`.
fn acoustic_loss(measured: &CloneReport, target: &CloneReport) -> f32 {
    if measured.voiced_frames == 0 {
        return 1e6;
    }
    let f0_err =
        ((measured.median_f0_hz - target.median_f0_hz) / target.median_f0_hz.max(50.0)).abs();
    let f1_err =
        ((measured.formants_hz[0] - target.formants_hz[0]) / target.formants_hz[0].max(200.0))
            .abs();
    let f2_err =
        ((measured.formants_hz[1] - target.formants_hz[1]) / target.formants_hz[1].max(600.0))
            .abs();
    let f3_err =
        ((measured.formants_hz[2] - target.formants_hz[2]) / target.formants_hz[2].max(1500.0))
            .abs();
    let harm_err = (measured.harmonicity - target.harmonicity).abs();
    let rd_err =
        (measured.profile.habits.glottal_rd - target.profile.habits.glottal_rd).abs() / 1.5;
    let gravel_err = (measured.profile.habits.gravel - target.profile.habits.gravel).abs();
    let sub_err =
        (measured.profile.habits.subharmonic - target.profile.habits.subharmonic).abs();
    let twang_err =
        (measured.profile.anatomy.epilarynx_twang - target.profile.anatomy.epilarynx_twang).abs();
    let asym_err = (measured.profile.anatomy.asymmetry - target.profile.anatomy.asymmetry).abs();

    2.5 * f0_err
        + 1.2 * f1_err
        + 1.4 * f2_err
        + 1.8 * f3_err
        + 1.5 * harm_err
        + 0.7 * rd_err
        + 0.6 * gravel_err
        + 0.6 * sub_err
        + 0.5 * twang_err
        + 0.5 * asym_err
}

/// Estimates the sub-harmonic amplitude ratio (`F0/2` relative to `F0`) in `[0.0, 1.0]` using
/// Goertzel power analysis over active voiced frames.
///
/// Elevated ratios indicate period-doubling diplophonia and rough/gravelly phonation.
#[must_use]
pub fn estimate_subharmonic_ratio(samples: &[f32], sample_rate_hz: f32, median_f0_hz: f32) -> f32 {
    if samples.len() < 128
        || !sample_rate_hz.is_finite()
        || !median_f0_hz.is_finite()
        || sample_rate_hz <= 0.0
        || median_f0_hz < 45.0
        || median_f0_hz >= 0.45 * sample_rate_hz
    {
        return 0.0;
    }

    let min_for_sub = (4.0 * sample_rate_hz / median_f0_hz).round() as usize;
    let nominal = (sample_rate_hz * 0.064).round() as usize;
    let frame_len = nominal.max(min_for_sub).clamp(128, 8192).min(samples.len());
    if frame_len < 128 {
        return 0.0;
    }
    let hop_len = (frame_len / 2).max(1);

    let max_abs = samples
        .iter()
        .fold(0.0_f32, |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc });
    if max_abs < 1e-6 {
        return 0.0;
    }
    let rms_threshold = max_abs * 0.08;

    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.5 * (1.0 - (TAU * (i as f64) / denom).cos()))
        .collect();
    let mut windowed = vec![0.0_f64; frame_len];

    let sr_f64 = f64::from(sample_rate_hz);
    let base_f0 = f64::from(median_f0_hz);
    let mut ratios = Vec::new();

    let mut start = 0usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        if compute_rms(frame) >= rms_threshold {
            let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / (frame_len as f64);
            let mut energy = 0.0_f64;
            for ((dst, &s), &w) in windowed.iter_mut().zip(frame).zip(&window) {
                let v = (f64::from(s) - mean) * w;
                *dst = v;
                energy += v * v;
            }

            if energy > 1e-12 {
                // Track expressive local pitch drift (±25%) around `median_f0_hz`.
                let mut best_f0 = base_f0;
                let mut best_p_f0 = 0.0_f64;
                for &scale in &[0.78_f64, 0.86, 0.93, 1.0, 1.07, 1.15, 1.24] {
                    let cand_f0 = (base_f0 * scale).clamp(40.0, 0.45 * sr_f64);
                    let p = goertzel_power(&windowed, sr_f64, cand_f0);
                    if p > best_p_f0 {
                        best_p_f0 = p;
                        best_f0 = cand_f0;
                    }
                }

                // Require meaningful fundamental energy so unvoiced fricatives are skipped.
                let min_f0_power = 0.002 * (frame_len as f64) * energy;
                if best_p_f0 > min_f0_power {
                    let p_sub = goertzel_power(&windowed, sr_f64, best_f0 * 0.5);
                    let ratio = (p_sub / best_p_f0).sqrt().clamp(0.0, 1.0) as f32;
                    ratios.push(ratio);
                }
            }
        }
        start += hop_len;
    }

    median(&mut ratios).unwrap_or(0.0).clamp(0.0, 1.0)
}

/// Extracts a normalized 128-sample single-cycle glottal pulse wavetable (`blend = 0.18`) from
/// the strongest voiced frames via 12th-order LPC inverse filtering and pitch-synchronous averaging.
///
/// Returns a disabled default wavetable (`blend = 0.0`) when insufficient voiced speech is present.
#[must_use]
pub fn extract_glottal_wavetable(
    samples: &[f32],
    sample_rate_hz: f32,
    median_f0_hz: f32,
) -> GlottalWavetable {
    if samples.len() < 256
        || !sample_rate_hz.is_finite()
        || !median_f0_hz.is_finite()
        || sample_rate_hz < 8_000.0
        || !(45.0..=500.0).contains(&median_f0_hz)
    {
        return GlottalWavetable::default();
    }

    let (audio, sr) = downsample_linear(samples, sample_rate_hz, LPC_TARGET_SR);
    let period_nom = sr / median_f0_hz;
    let frame_len = ((sr * 0.045).round() as usize)
        .max((period_nom * 3.5).ceil() as usize)
        .clamp(256, 2048);
    if audio.len() < frame_len {
        return GlottalWavetable::default();
    }
    let hop_len = (frame_len / 2).max(32);

    // Rank frames by RMS energy and keep the strongest voiced candidates.
    let mut candidates = Vec::new();
    let mut pos = 0usize;
    while pos + frame_len <= audio.len() {
        let rms = compute_rms(&audio[pos..pos + frame_len]);
        if rms.is_finite() && rms > 1e-5 {
            candidates.push((pos, rms));
        }
        pos += hop_len;
    }
    if candidates.is_empty() {
        return GlottalWavetable::default();
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let min_f0 = (median_f0_hz * 0.72).max(45.0);
    let max_f0 = (median_f0_hz * 1.28).min(480.0);
    let mut accum = [0.0_f64; 128];
    let mut cycle_count = 0usize;
    let mut used_frames = 0usize;

    for &(start, _) in candidates.iter().take(24) {
        if used_frames >= 8 {
            break;
        }
        let frame = &audio[start..start + frame_len];
        let Some((local_f0, aperiodicity)) = estimate_pitch_yin(frame, sr, min_f0, max_f0) else {
            continue;
        };
        if aperiodicity > 0.25 {
            continue;
        }
        let added = accumulate_frame_glottal_cycles(frame, sr, local_f0, &mut accum);
        if added > 0 {
            cycle_count += added;
            used_frames += 1;
        }
    }

    finalize_glottal_wavetable(&mut accum, cycle_count).unwrap_or_default()
}

/// Extracts effort-indexed pitch-synchronous glottal wavetables `[soft, modal, pressed]` by
/// partitioning voiced frames into low-, mid-, and high-RMS terciles and inverse-filtering each
/// tier separately.
#[must_use]
pub fn extract_effort_glottal_wavetables(
    samples: &[f32],
    sample_rate_hz: f32,
    median_f0_hz: f32,
) -> [Option<GlottalWavetable>; 3] {
    if samples.len() < 256
        || !sample_rate_hz.is_finite()
        || !median_f0_hz.is_finite()
        || sample_rate_hz < 8_000.0
        || !(45.0..=500.0).contains(&median_f0_hz)
    {
        return [None, None, None];
    }

    let (audio, sr) = downsample_linear(samples, sample_rate_hz, LPC_TARGET_SR);
    let period_nom = sr / median_f0_hz;
    let frame_len = ((sr * 0.045).round() as usize)
        .max((period_nom * 3.5).ceil() as usize)
        .clamp(256, 2048);
    if audio.len() < frame_len {
        return [None, None, None];
    }
    let hop_len = (frame_len / 3).max(32);

    let mut raw_frames = Vec::new();
    let mut max_rms = 0.0_f32;
    let mut pos = 0usize;
    while pos + frame_len <= audio.len() {
        let rms = compute_rms(&audio[pos..pos + frame_len]);
        if rms.is_finite() && rms > 1e-5 {
            max_rms = max_rms.max(rms);
            raw_frames.push((pos, rms));
        }
        pos += hop_len;
    }
    if raw_frames.is_empty() || max_rms <= 1e-5 {
        return [None, None, None];
    }

    let rms_floor = max_rms * 0.06;
    let min_f0 = (median_f0_hz * 0.72).max(45.0);
    let max_f0 = (median_f0_hz * 1.28).min(480.0);

    // Collect voiced frames `(start, rms, local_f0)` and sort ascending by RMS energy.
    let mut voiced = Vec::new();
    for (start, rms) in raw_frames {
        if rms < rms_floor {
            continue;
        }
        let frame = &audio[start..start + frame_len];
        if let Some((local_f0, aperiodicity)) = estimate_pitch_yin(frame, sr, min_f0, max_f0)
            && aperiodicity <= 0.28
        {
            voiced.push((start, rms, local_f0));
        }
    }

    if voiced.is_empty() {
        return [None, None, None];
    }
    voiced.sort_by(|a, b| a.1.total_cmp(&b.1));

    if voiced.len() < 3 {
        let modal = extract_wavetable_from_voiced_slice(&audio, sr, frame_len, &voiced);
        return [None, modal, None];
    }

    let n = voiced.len();
    let t1 = n / 3;
    let t2 = (2 * n) / 3;

    let soft = extract_wavetable_from_voiced_slice(&audio, sr, frame_len, &voiced[..t1]);
    let modal = extract_wavetable_from_voiced_slice(&audio, sr, frame_len, &voiced[t1..t2]);
    let pressed = extract_wavetable_from_voiced_slice(&audio, sr, frame_len, &voiced[t2..]);

    [soft, modal, pressed]
}

/// Builds a normalized [`GlottalWavetable`] from a pre-screened slice of `(start, rms, local_f0)` frames.
fn extract_wavetable_from_voiced_slice(
    audio: &[f32],
    sr: f32,
    frame_len: usize,
    voiced: &[(usize, f32, f32)],
) -> Option<GlottalWavetable> {
    if voiced.is_empty() {
        return None;
    }
    let mut accum = [0.0_f64; 128];
    let mut cycle_count = 0usize;
    let mut used_frames = 0usize;

    // Sample evenly across the tercile so long recordings stay fast and representative.
    let step = (voiced.len() / 16).max(1);
    for &(start, _, local_f0) in voiced.iter().step_by(step) {
        if used_frames >= 6 {
            break;
        }
        let frame = &audio[start..start + frame_len];
        let added = accumulate_frame_glottal_cycles(frame, sr, local_f0, &mut accum);
        if added > 0 {
            cycle_count += added;
            used_frames += 1;
        }
    }

    finalize_glottal_wavetable(&mut accum, cycle_count)
}

/// Runs 12th-order LPC inverse filtering and 18 Hz leaky integration on a voiced frame,
/// returning `(residual, integrated_flow)` with negative-going GCI polarity.
fn inverse_filter_glottal_frame(frame: &[f32], sr: f32) -> Option<(Vec<f64>, Vec<f64>)> {
    const LPC_ORDER: usize = 12;

    let frame_len = frame.len();
    if frame_len <= LPC_ORDER + 4 {
        return None;
    }

    let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / (frame_len as f64);
    let centered: Vec<f64> = frame.iter().map(|&s| f64::from(s) - mean).collect();
    let n_minus_1 = ((frame_len - 1).max(1)) as f64;
    let mut windowed = vec![0.0_f64; frame_len];
    for i in 0..frame_len {
        let pre = if i == 0 {
            centered[0]
        } else {
            centered[i] - 0.97 * centered[i - 1]
        };
        let win = 0.54 - 0.46 * (TAU * (i as f64) / n_minus_1).cos();
        windowed[i] = pre * win;
    }
    let a = compute_lpc_coeffs(&windowed, LPC_ORDER)?;

    let mut residual = vec![0.0_f64; frame_len];
    for i in LPC_ORDER..frame_len {
        let mut acc = centered[i];
        for k in 1..=LPC_ORDER {
            acc += a[k] * centered[i - k];
        }
        residual[i] = acc;
    }

    // Normalize polarity so the sharpest glottal closure instant (GCI) is negative.
    let mut res_min = 0.0_f64;
    let mut res_max = 0.0_f64;
    for &r in &residual[LPC_ORDER..] {
        res_min = res_min.min(r);
        res_max = res_max.max(r);
    }
    if res_max > res_min.abs() * 1.2 {
        for r in &mut residual[LPC_ORDER..] {
            *r = -*r;
        }
    }

    // Sample-rate-calibrated leaky integration (~18 Hz corner) preserves open-phase shape.
    let leak = (-TAU * 18.0 / f64::from(sr)).exp().clamp(0.94, 0.995);
    let mut flow = vec![0.0_f64; frame_len];
    let mut state = 0.0_f64;
    for i in LPC_ORDER..frame_len {
        state = leak * state + residual[i];
        flow[i] = state;
    }

    Some((residual, flow))
}

/// Inverse-filters a single voiced frame via 12th-order LPC, integrates the residual, and
/// accumulates up to 2 GCI-anchored pitch-synchronous cycles into `accum`.
fn accumulate_frame_glottal_cycles(
    frame: &[f32],
    sr: f32,
    local_f0: f32,
    accum: &mut [f64; 128],
) -> usize {
    const LPC_ORDER: usize = 12;

    let frame_len = frame.len();
    let period = f64::from(sr / local_f0);
    if frame_len <= LPC_ORDER + 4
        || period < 12.0
        || period * 1.4 >= (frame_len - LPC_ORDER) as f64
    {
        return 0;
    }

    let Some((residual, flow)) = inverse_filter_glottal_frame(frame, sr) else {
        return 0;
    };

    // Locate strongest GCI inside the safe interior and place it at phase 0.58.
    let pre_len = (0.58 * period).ceil() as usize;
    let post_len = (0.42 * period).ceil() as usize;
    let search_lo = LPC_ORDER + pre_len + 2;
    let search_hi = frame_len.saturating_sub(post_len + 2);
    if search_lo >= search_hi {
        return 0;
    }
    let mut gci = search_lo;
    let mut gci_val = residual[search_lo];
    for (idx, &val) in residual
        .iter()
        .enumerate()
        .take(search_hi)
        .skip(search_lo + 1)
    {
        if val < gci_val {
            gci_val = val;
            gci = idx;
        }
    }

    // Extract up to 2 cycles anchored on the GCI and pitch-synchronously resample to 128 bins.
    let mut added_in_frame = 0usize;
    for &offset_cycles in &[0.0_f64, 1.0, -1.0] {
        if added_in_frame >= 2 {
            break;
        }
        let cyc_start = (gci as f64) + offset_cycles * period - 0.58 * period;
        let cyc_end = cyc_start + period;
        if cyc_start < (LPC_ORDER as f64) || cyc_end >= ((frame_len - 2) as f64) {
            continue;
        }

        let mut cycle = [0.0_f64; 128];
        for (k, slot) in cycle.iter_mut().enumerate() {
            let t = cyc_start + ((k as f64) / 128.0) * period;
            let i0 = t.floor() as usize;
            let frac = t - (i0 as f64);
            *slot = flow[i0] + (flow[i0 + 1] - flow[i0]) * frac;
        }

        // Remove linear drift across the cycle so endpoints match at the closed phase.
        let y0 = cycle[0];
        let y1 = cycle[127];
        let mut c_min = f64::INFINITY;
        let mut c_max = f64::NEG_INFINITY;
        for (k, slot) in cycle.iter_mut().enumerate() {
            *slot -= y0 + (y1 - y0) * ((k as f64) / 127.0);
            c_min = c_min.min(*slot);
            c_max = c_max.max(*slot);
        }
        let range = c_max - c_min;
        if range > 1e-6 {
            for (dst, &val) in accum.iter_mut().zip(&cycle) {
                *dst += (val - c_min) / range;
            }
            added_in_frame += 1;
        }
    }

    added_in_frame
}

/// Normalizes an accumulated 128-bin glottal cycle buffer into `[0.0, 1.0]` with click-free edges.
fn finalize_glottal_wavetable(
    accum: &mut [f64; 128],
    cycle_count: usize,
) -> Option<GlottalWavetable> {
    if cycle_count == 0 {
        return None;
    }

    let inv_count = 1.0 / (cycle_count as f64);
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for slot in accum.iter_mut() {
        *slot *= inv_count;
        t_min = t_min.min(*slot);
        t_max = t_max.max(*slot);
    }
    let range = t_max - t_min;
    if range <= 1e-6 {
        return None;
    }

    let mut out = [0.0_f32; 128];
    for (dst, &val) in out.iter_mut().zip(accum.iter()) {
        *dst = ((val - t_min) / range).clamp(0.0, 1.0) as f32;
    }

    // Gentle 4-sample edge smoothing toward zero so phase wraparound is click-free.
    for k in 0..4 {
        let w = 0.5 * (1.0 - (PI * ((k + 1) as f64) / 5.0).cos()) as f32;
        out[k] *= w;
        out[127 - k] *= w;
    }

    Some(GlottalWavetable {
        samples: out,
        blend: 0.18,
    })
}

/// Fits speaker-specific 4-mode log-area vocal-tract eigenmodes `[palate_arch, pharynx_expansion,
/// oral_taper, lip_flare]` (clamped to `[-0.35, 0.35]`) from measured `(F1, F2, F3)` deviations
/// and 8-band LTAS spectral balance.
#[must_use]
pub fn estimate_tract_eigenmodes(
    formants_hz: [f32; 3],
    tract_length_cm: f32,
    ltas_db: [f32; 8],
) -> [f32; 4] {
    let f_base = SOUND_SPEED_CM_S / (4.0 * tract_length_cm.clamp(10.0, 34.0));
    let f1_ref = f_base * 1.04;
    let f2_ref = f_base * 3.10;
    let f3_ref = f_base * 5.20;

    let df1 = ((formants_hz[0] - f1_ref) / f1_ref.max(200.0)).clamp(-0.6, 0.6);
    let df2 = ((formants_hz[1] - f2_ref) / f2_ref.max(600.0)).clamp(-0.6, 0.6);
    let df3 = ((formants_hz[2] - f3_ref) / f3_ref.max(1500.0)).clamp(-0.6, 0.6);

    let mut ltas_diff = [0.0_f32; 8];
    for i in 0..8 {
        ltas_diff[i] = ltas_db[i] - CANONICAL_SPEECH_LTAS_DB[i];
    }
    let low_bal = (ltas_diff[0] + ltas_diff[1] + ltas_diff[2]) / 3.0;
    let mid_bal = f32::midpoint(ltas_diff[3], ltas_diff[4]);
    let high_bal = f32::midpoint(ltas_diff[6], ltas_diff[7]);

    let palate_arch = (-0.55 * df1 + 0.18 * df2 + 0.012 * mid_bal).clamp(-0.35, 0.35);
    let pharynx_expansion = (-0.35 * df1 + 0.30 * df2 + 0.015 * low_bal).clamp(-0.35, 0.35);
    let oral_taper = (-0.55 * df2 + 0.25 * df3).clamp(-0.35, 0.35);
    let lip_flare = (0.45 * df3 + 0.014 * high_bal).clamp(-0.35, 0.35);

    [palate_arch, pharynx_expansion, oral_taper, lip_flare]
}

/// Estimates epilaryngeal tube narrowing / "twang" projection in `[0.0, 1.0]` from the
/// `2.5–3.5 kHz` singer's-formant cluster energy ratio relative to `300–2000 Hz` speech energy.
#[must_use]
pub fn estimate_epilarynx_twang(samples: &[f32], sample_rate_hz: f32, ltas_db: [f32; 8]) -> f32 {
    const TWANG_FREQS_HZ: [f64; 5] = [2500.0, 2750.0, 3000.0, 3250.0, 3500.0];
    const BODY_FREQS_HZ: [f64; 5] = [300.0, 600.0, 1000.0, 1500.0, 2000.0];

    let ltas_twang = ((ltas_db[5] - CANONICAL_SPEECH_LTAS_DB[5] + 4.0) / 14.0).clamp(0.0, 1.0);
    if samples.len() < 128 || !sample_rate_hz.is_finite() || sample_rate_hz < 8_000.0 {
        return ltas_twang;
    }

    let max_abs = samples
        .iter()
        .fold(0.0_f32, |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc });
    if max_abs < 1e-6 {
        return 0.20;
    }

    let frame_len = ((sample_rate_hz * 0.032).round() as usize)
        .clamp(64, 2048)
        .min(samples.len());
    let hop_len = (frame_len / 2).max(1);
    let rms_threshold = max_abs * 0.04;

    let denom = ((frame_len - 1).max(1)) as f64;
    let window: Vec<f64> = (0..frame_len)
        .map(|i| 0.54 - 0.46 * (TAU * (i as f64) / denom).cos())
        .collect();
    let mut windowed = vec![0.0_f64; frame_len];
    let sr_f64 = f64::from(sample_rate_hz);

    let mut twang_power = 0.0_f64;
    let mut body_power = 0.0_f64;
    let mut active_frames = 0_usize;

    let mut start = 0_usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        if compute_rms(frame) >= rms_threshold {
            for ((dst, &s), &w) in windowed.iter_mut().zip(frame).zip(&window) {
                *dst = f64::from(s) * w;
            }
            for &freq in &TWANG_FREQS_HZ {
                if freq < 0.48 * sr_f64 {
                    twang_power += goertzel_power(&windowed, sr_f64, freq);
                }
            }
            for &freq in &BODY_FREQS_HZ {
                if freq < 0.48 * sr_f64 {
                    body_power += goertzel_power(&windowed, sr_f64, freq);
                }
            }
            active_frames += 1;
        }
        start += hop_len;
    }

    if active_frames == 0 {
        return ltas_twang;
    }

    let ratio_db = (10.0 * ((twang_power + 1e-18) / (body_power + 1e-18)).log10()) as f32;
    let ratio_twang = ((ratio_db + 18.0) / 20.0).clamp(0.0, 1.0);
    (0.70 * ratio_twang + 0.30 * ltas_twang).clamp(0.0, 1.0)
}

/// Estimates left/right vocal-fold asymmetry in `[0.0, 0.45]` from combined subharmonic
/// diplophonia, pitch jitter, and glottal aperiodicity cues.
fn estimate_fold_asymmetry(subharmonic: f32, jitter_amount: f32, aperiodicity_mean: f32) -> f32 {
    let sub_term = subharmonic.clamp(0.0, 1.0) * 0.36;
    let jitter_term = ((jitter_amount - 0.006).max(0.0) / 0.014).clamp(0.0, 1.0) * 0.14;
    let aperiodic_term = ((aperiodicity_mean - 0.12).max(0.0) / 0.38).clamp(0.0, 1.0) * 0.12;
    (sub_term + jitter_term + aperiodic_term).clamp(0.0, 0.45)
}

/// Estimates subglottal chest resonance strength from 250 Hz LTAS energy (`ltas_db[0]`) and `F0`.
fn estimate_chest_resonance(ltas_db: [f32; 8], median_f0_hz: f32) -> f32 {
    let low_boost = ((ltas_db[0] - 2.0) / 16.0).clamp(0.0, 1.0);
    let pitch_prior = ((220.0 - median_f0_hz.clamp(75.0, 260.0)) / 145.0).clamp(0.0, 1.0);
    (0.65 * low_boost + 0.35 * pitch_prior).clamp(0.10, 0.85)
}

/// Computes single-bin Goertzel squared magnitude for `freq_hz` on a pre-windowed frame.
fn goertzel_power(windowed: &[f64], sr: f64, freq_hz: f64) -> f64 {
    let coeff = 2.0 * (TAU * freq_hz / sr).cos();
    let mut prev1 = 0.0_f64;
    let mut prev2 = 0.0_f64;
    for &x in windowed {
        let cur = x + coeff * prev1 - prev2;
        prev2 = prev1;
        prev1 = cur;
    }
    (prev1 * prev1 + prev2 * prev2 - coeff * prev1 * prev2).max(0.0)
}

/// Computes autocorrelation LPC coefficients `A(z) = 1 + sum_{k=1..=order} a[k] z^{-k}` (`order <= 16`).
fn compute_lpc_coeffs(windowed: &[f64], order: usize) -> Option<[f64; 17]> {
    let n = windowed.len();
    if order == 0 || order > 16 || n <= order {
        return None;
    }
    let mut r = [0.0_f64; 17];
    for lag in 0..=order {
        let mut sum = 0.0_f64;
        for i in 0..(n - lag) {
            sum += windowed[i] * windowed[i + lag];
        }
        r[lag] = sum;
    }
    if r[0] < 1e-12 {
        return None;
    }

    let mut a = [0.0_f64; 17];
    let mut a_prev = [0.0_f64; 17];
    let mut err = r[0];
    a[0] = 1.0;

    for m in 1..=order {
        let mut acc = r[m];
        for j in 1..m {
            acc += a_prev[j] * r[m - j];
        }
        let k = -acc / err.max(1e-15);
        if k.abs() >= 0.9995 {
            return None;
        }
        a[m] = k;
        for j in 1..m {
            a[j] = a_prev[j] + k * a_prev[m - j];
        }
        err *= 1.0 - k * k;
        if err <= 1e-15 {
            return None;
        }
        a_prev = a;
    }
    Some(a)
}

/// Computes root-mean-square energy of a frame.
pub(crate) fn compute_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
    (sum_sq / (frame.len() as f32)).sqrt()
}

/// Estimates speaking rate multiplier from syllable-like energy envelope peaks (~4.2 syl/s = 1.0).
fn estimate_speaking_rate(frame_rms: &[f32], threshold: f32, hop_s: f32) -> f32 {
    if frame_rms.len() < 10 {
        return 1.0;
    }
    // Smooth RMS envelope over ~50 ms.
    let mut smooth = vec![0.0_f32; frame_rms.len()];
    for (i, slot) in smooth.iter_mut().enumerate() {
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(frame_rms.len());
        *slot = frame_rms[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
    }

    let mut voiced_count = 0usize;
    let mut peaks = 0usize;
    let mut last_peak: Option<usize> = None;
    let min_gap = ((0.11 / hop_s).round() as usize).max(3);

    for i in 1..(smooth.len() - 1) {
        if smooth[i] >= threshold {
            voiced_count += 1;
            if smooth[i] > smooth[i - 1] && smooth[i] >= smooth[i + 1] {
                let far_enough = last_peak.is_none_or(|p| i - p >= min_gap);
                if far_enough {
                    peaks += 1;
                    last_peak = Some(i);
                }
            }
        }
    }

    let voiced_dur_s = (voiced_count as f32) * hop_s;
    if voiced_dur_s < 0.35 || peaks < 2 {
        return 1.0;
    }
    let syllables_per_sec = (peaks as f32) / voiced_dur_s;
    (syllables_per_sec / 6.2).clamp(0.85, 1.15)
}

/// YIN cumulative mean normalized difference pitch estimator.
/// Returns `Some((f0_hz, cmnd_dip))` when a clear periodic voiced pitch is found.
pub(crate) fn estimate_pitch_yin(frame: &[f32], sr: f32, min_f0: f32, max_f0: f32) -> Option<(f32, f32)> {
    let half = frame.len() / 2;
    let min_lag = ((sr / max_f0).floor() as usize).max(2);
    let max_lag = ((sr / min_f0).ceil() as usize).min(half.saturating_sub(2));
    if min_lag >= max_lag {
        return None;
    }

    let mut diff = vec![0.0_f32; max_lag + 1];
    for tau in 1..=max_lag {
        let mut sum = 0.0_f32;
        for j in 0..half {
            let d = frame[j] - frame[j + tau];
            sum += d * d;
        }
        diff[tau] = sum;
    }

    // Cumulative mean normalized difference function (CMNDF).
    let mut cmnd = vec![1.0_f32; max_lag + 1];
    let mut running_sum = 0.0_f32;
    for tau in 1..=max_lag {
        running_sum += diff[tau];
        if running_sum > 1e-12 {
            cmnd[tau] = diff[tau] * (tau as f32) / running_sum;
        }
    }

    // Find first local minimum below threshold, or global minimum if reasonably periodic.
    let threshold = 0.22_f32;
    let mut best_tau: Option<usize> = None;
    for tau in min_lag..max_lag {
        if cmnd[tau] < threshold && cmnd[tau] <= cmnd[tau - 1] && cmnd[tau] <= cmnd[tau + 1] {
            best_tau = Some(tau);
            break;
        }
    }

    let tau = best_tau.or_else(|| {
        let mut min_idx = min_lag;
        let mut min_val = cmnd[min_lag];
        for (t, &val) in cmnd.iter().enumerate().take(max_lag + 1).skip(min_lag + 1) {
            if val < min_val {
                min_val = val;
                min_idx = t;
            }
        }
        (min_val < 0.35).then_some(min_idx)
    })?;

    // Parabolic interpolation around `tau` for sub-sample frequency precision.
    let refined_tau = if tau > 1 && tau < max_lag {
        let s0 = cmnd[tau - 1];
        let s1 = cmnd[tau];
        let s2 = cmnd[tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-9 {
            (tau as f32) + (s2 - s0) / denom
        } else {
            tau as f32
        }
    } else {
        tau as f32
    };

    if refined_tau <= 0.0 {
        return None;
    }
    Some((sr / refined_tau, cmnd[tau]))
}

/// Estimates `[F1, F2, F3]` in Hz via 14th-order autocorrelation LPC (Levinson–Durbin)
/// followed by polynomial root extraction (Durand–Kerner) so closely spaced formants
/// (such as `F1`/`F2` in `/a/` and `/u/`) are resolved cleanly without merging.
pub(crate) fn estimate_formants_lpc(frame: &[f32], sr: f32) -> Option<[f32; 3]> {
    estimate_formants_lpc_with_order(frame, sr, 14, 220.0)
}

/// Estimates `[F1, F2, F3]` in Hz via `order`-th-order autocorrelation LPC (`order <= 16`),
/// rejecting poles below `min_f1_hz` (such as fundamental `F0` locking on high-pitched voices)
/// and enforcing physical `[F1, F2, F3]` band separation.
fn estimate_formants_lpc_with_order(
    frame: &[f32],
    sr: f32,
    order: usize,
    min_f1_hz: f32,
) -> Option<[f32; 3]> {
    const MAX_ORDER: usize = 16;
    let order = order.clamp(6, MAX_ORDER);
    let n = frame.len();
    if n <= order + 4 {
        return None;
    }

    // Remove DC offset, apply low-frequency tilt flattening (canceling the residual -6 dB/oct
    // below ~1.1 kHz from the 2x-oversampled leaky lip-radiation filter) plus standard pre-emphasis
    // and Hamming window so LPC resolves F1 cleanly without F0 dominance.
    let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / (n as f64);
    let mut windowed = vec![0.0_f64; n];
    let n_minus_1 = (n - 1) as f64;
    let pre_emphasis = 0.97_f64;
    let shelf_pole = (-TAU * 1050.0 / f64::from(sr)).exp().clamp(0.0, 0.85);
    let mut prev_cur = 0.0_f64;
    let mut prev_shelf = 0.0_f64;
    let mut prev_pre_in = 0.0_f64;
    for i in 0..n {
        let cur = f64::from(frame[i]) - mean;
        let shelf = if i == 0 {
            cur
        } else {
            cur - 0.98 * prev_cur + shelf_pole * prev_shelf
        };
        let pre = if i == 0 {
            shelf
        } else {
            shelf - pre_emphasis * prev_pre_in
        };
        prev_cur = cur;
        prev_shelf = shelf;
        prev_pre_in = shelf;
        let win = 0.54 - 0.46 * (TAU * (i as f64) / n_minus_1).cos();
        windowed[i] = pre * win;
    }

    // Autocorrelation lags r[0..=order].
    let mut r = [0.0_f64; MAX_ORDER + 1];
    for lag in 0..=order {
        let mut sum = 0.0_f64;
        for i in 0..(n - lag) {
            sum += windowed[i] * windowed[i + lag];
        }
        r[lag] = sum;
    }
    if r[0] < 1e-12 {
        return None;
    }

    // Levinson–Durbin recursion for LPC polynomial A(z) = 1 + sum_{k=1..p} a[k] z^{-k}.
    let mut a = [0.0_f64; MAX_ORDER + 1];
    let mut a_prev = [0.0_f64; MAX_ORDER + 1];
    let mut err = r[0];

    for m in 1..=order {
        let mut acc = r[m];
        for j in 1..m {
            acc += a_prev[j] * r[m - j];
        }
        let k = -acc / err.max(1e-15);
        if k.abs() >= 0.9995 {
            return None;
        }
        a[m] = k;
        for j in 1..m {
            a[j] = a_prev[j] + k * a_prev[m - j];
        }
        err *= 1.0 - k * k;
        if err <= 1e-15 {
            return None;
        }
        a_prev = a;
    }

    // Find roots of the monic polynomial z^p + a[1] z^{p-1} + ... + a[p] using Durand–Kerner.
    let mut roots = [(0.0_f64, 0.0_f64); MAX_ORDER];
    find_monic_roots(&a[1..=order], &mut roots[..order]);

    select_formants_from_roots(&roots[..order], sr, min_f1_hz)
}

/// Extracts `[F1, F2, F3]` in Hz from complex LPC roots, merging split poles and enforcing
/// physical vocal-tract formant band separation.
fn select_formants_from_roots(roots: &[(f64, f64)], sr: f32, min_f1_hz: f32) -> Option<[f32; 3]> {
    let sr_f64 = f64::from(sr);
    let mut raw_poles: Vec<(f32, f32)> = Vec::with_capacity(roots.len() / 2);
    for &(zr, zi) in roots {
        if zi <= 1e-5 {
            continue;
        }
        let mag = zr.hypot(zi);
        if !(0.25..1.0).contains(&mag) {
            continue;
        }
        let freq = (zi.atan2(zr) * sr_f64 / TAU) as f32;
        let bandwidth = (-mag.ln() * sr_f64 / PI) as f32;
        if (min_f1_hz..=4400.0).contains(&freq) && bandwidth < 1050.0 {
            raw_poles.push((freq, bandwidth));
        }
    }

    raw_poles.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Merge closely spaced split poles (< 200 Hz apart), retaining the sharper resonance.
    let mut poles: Vec<(f32, f32)> = Vec::with_capacity(raw_poles.len());
    for (freq, bw) in raw_poles {
        if let Some(last) = poles.last_mut()
            && freq - last.0 < 200.0
        {
            if bw < last.1 {
                *last = (freq, bw);
            }
            continue;
        }
        poles.push((freq, bw));
    }

    // Select `[F1, F2, F3]` respecting physical vocal-tract formant bands so a low subglottal
    // or harmonic pole cannot shift `F2` into the `F3` slot.
    let f1 = poles
        .iter()
        .find(|&&(f, _)| (min_f1_hz..=1150.0).contains(&f))
        .map(|&(f, _)| f)?;
    let f2_min = (f1 + 220.0).max(650.0);
    let f2 = poles
        .iter()
        .find(|&&(f, _)| (f2_min..=2950.0).contains(&f))
        .map(|&(f, _)| f)?;
    let f3_min = (f2 + 280.0).max(1850.0);
    let f3 = poles
        .iter()
        .find(|&&(f, _)| (f3_min..=4400.0).contains(&f))
        .map(|&(f, _)| f)?;

    Some([f1, f2, f3])
}

/// Finds all complex roots of the monic polynomial `z^p + a[1] z^{p-1} + ... + a[p]`
/// via Durand–Kerner iteration.
fn find_monic_roots(coeffs: &[f64], roots: &mut [(f64, f64)]) {
    let p = coeffs.len();
    for (k, slot) in roots.iter_mut().enumerate() {
        let angle = TAU * (k as f64) / (p as f64) + 0.123_456;
        *slot = (0.85 * angle.cos(), 0.85 * angle.sin());
    }
    for _ in 0..48 {
        let mut max_delta = 0.0_f64;
        for i in 0..p {
            let (zr, zi) = roots[i];
            let (mut pr, mut pi) = (1.0_f64, 0.0_f64);
            for &ak in coeffs {
                (pr, pi) = (pr * zr - pi * zi + ak, pr * zi + pi * zr);
            }
            let (mut dr, mut di) = (1.0_f64, 0.0_f64);
            for (j, &(wr, wi)) in roots.iter().enumerate() {
                if i == j {
                    continue;
                }
                let (xr, xi) = (zr - wr, zi - wi);
                (dr, di) = (dr * xr - di * xi, dr * xi + di * xr);
            }
            let denom = dr * dr + di * di;
            if denom <= 1e-30 {
                continue;
            }
            let qr = (pr * dr + pi * di) / denom;
            let qi = (pi * dr - pr * di) / denom;
            roots[i] = (zr - qr, zi - qi);
            max_delta = max_delta.max(qr.hypot(qi));
        }
        if max_delta < 1e-8 {
            break;
        }
    }
}

/// Anti-aliased boxcar downsampling of mono audio to `target_sr` if `src_sr > target_sr`.
pub(crate) fn downsample_linear(samples: &[f32], src_sr: f32, target_sr: f32) -> (Vec<f32>, f32) {
    if src_sr <= target_sr * 1.05 {
        return (samples.to_vec(), src_sr);
    }
    let ratio = src_sr / target_sr;
    let window = (ratio.ceil() as usize).max(1);
    let out_len = ((samples.len() as f32) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = ((i as f32) * ratio) as usize;
        let end = (start + window).min(samples.len());
        let avg = samples[start..end].iter().sum::<f32>() / ((end - start).max(1) as f32);
        out.push(avg);
    }
    (out, target_sr)
}

/// Computes mean relative cycle/frame perturbation (ignoring large jumps like pitch octave skips).
fn compute_relative_perturbation(values: &[f32], max_jump_ratio: f32) -> Option<f32> {
    if values.len() < 3 {
        return None;
    }
    let mut sum = 0.0_f32;
    let mut count = 0usize;
    for pair in values.windows(2) {
        let avg = f32::midpoint(pair[0], pair[1]).max(1e-6);
        let rel = (pair[1] - pair[0]).abs() / avg;
        if rel <= max_jump_ratio {
            sum += rel;
            count += 1;
        }
    }
    (count > 0).then(|| sum / (count as f32))
}

/// Computes the median of a slice (mutating its order).
pub(crate) fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some(f32::midpoint(values[mid - 1], values[mid]))
    } else {
        Some(values[mid])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::Utterance;
    use crate::synth::{SynthConfig, Synthesizer};

    #[test]
    fn clones_distinct_male_and_female_anatomies() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();

        let male_audio = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);
        let female_audio =
            Synthesizer::new(SpeakerProfile::neutral_female(), config).synthesize(&utt);

        let male_clone = clone_voice_from_samples(&male_audio, config.sample_rate, "cloned-male");
        let female_clone =
            clone_voice_from_samples(&female_audio, config.sample_rate, "cloned-female");

        assert!(male_clone.voiced_frames > 15);
        assert!(female_clone.voiced_frames > 15);
        assert!(
            female_clone.median_f0_hz > male_clone.median_f0_hz + 30.0,
            "expected higher cloned F0 for female ({}) vs male ({})",
            female_clone.median_f0_hz,
            male_clone.median_f0_hz
        );
        assert!(
            female_clone.profile.anatomy.tract_length_cm
                < male_clone.profile.anatomy.tract_length_cm,
            "expected shorter tract for female ({}, formants={:?}, f0={}) vs male ({}, formants={:?}, f0={})",
            female_clone.profile.anatomy.tract_length_cm,
            female_clone.formants_hz,
            female_clone.median_f0_hz,
            male_clone.profile.anatomy.tract_length_cm,
            male_clone.formants_hz,
            male_clone.median_f0_hz
        );
    }

    #[test]
    fn optimize_cloned_profile_keeps_loss_non_increasing() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let reference = Synthesizer::new(SpeakerProfile::neutral_female(), config).synthesize(&utt);

        let initial = clone_voice_from_samples(&reference, config.sample_rate, "opt-female");
        let probe = vowel_probe_utterance();
        let initial_loss =
            evaluate_profile_loss(&initial.profile, &initial, &probe, config.sample_rate);

        let optimized =
            optimize_cloned_profile(initial.clone(), &reference, config.sample_rate, 10);
        let optimized_loss =
            evaluate_profile_loss(&optimized.profile, &initial, &probe, config.sample_rate);

        assert!(optimized_loss.is_finite());
        assert!(
            optimized_loss <= initial_loss + 1e-6,
            "expected non-increasing loss: initial={initial_loss}, optimized={optimized_loss}"
        );
        assert!(optimized.profile.anatomy.tract_length_cm.is_finite());
        assert!(optimized.profile.habits.base_f0_hz.is_finite());
    }

    #[test]
    fn subharmonic_ratio_distinguishes_clean_and_diplophonic_signals() {
        let sr = 16_000.0_f32;
        let f0 = 120.0_f32;
        let len = 8_000usize;
        let clean: Vec<f32> = (0..len)
            .map(|i| (std::f32::consts::TAU * f0 * (i as f32) / sr).sin())
            .collect();
        let diplophonic: Vec<f32> = (0..len)
            .map(|i| {
                let t = (i as f32) / sr;
                (std::f32::consts::TAU * f0 * t).sin()
                    + 0.45 * (std::f32::consts::TAU * (f0 * 0.5) * t).sin()
            })
            .collect();

        let r_clean = estimate_subharmonic_ratio(&clean, sr, f0);
        let r_dip = estimate_subharmonic_ratio(&diplophonic, sr, f0);
        assert!(r_clean < 0.08, "expected low ratio for clean tone, got {r_clean}");
        assert!(
            r_dip > 0.30 && r_dip <= 1.0,
            "expected elevated ratio for diplophonic tone, got {r_dip}"
        );
    }

    #[test]
    fn extract_glottal_wavetable_returns_normalized_pulse() {
        let config = SynthConfig::default();
        let utt = vowel_probe_utterance();
        let audio = Synthesizer::new(SpeakerProfile::crisp_narrator(), config).synthesize(&utt);
        let table = extract_glottal_wavetable(&audio, config.sample_rate as f32, 96.0);
        assert!(
            (table.blend - 0.18).abs() < 1e-6,
            "expected blend 0.18, got {}",
            table.blend
        );
        let min_v = table.samples.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = table.samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(min_v >= 0.0 && max_v <= 1.0);
        assert!(max_v - min_v > 0.5, "expected non-flat wavetable pulse");

        let silent = vec![0.0_f32; 4_000];
        let empty = extract_glottal_wavetable(&silent, 16_000.0, 120.0);
        assert!(empty.blend.abs() < 1e-6);
    }

    #[test]
    fn cloning_estimates_bounded_eigenmodes_twang_and_asymmetry() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let male_audio = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);
        let gravel_audio =
            Synthesizer::new(SpeakerProfile::gravelly_veteran(), config).synthesize(&utt);

        let male_report = clone_voice_from_samples(&male_audio, config.sample_rate, "male-dna");
        let gravel_report =
            clone_voice_from_samples(&gravel_audio, config.sample_rate, "gravel-dna");

        for report in [&male_report, &gravel_report] {
            for &mode in &report.profile.anatomy.tract_eigenmodes {
                assert!(mode.is_finite() && (-0.35..=0.35).contains(&mode));
            }
            let twang = report.profile.anatomy.epilarynx_twang;
            assert!(twang.is_finite() && (0.0..=1.0).contains(&twang));
            let asym = report.profile.anatomy.asymmetry;
            assert!(asym.is_finite() && (0.0..=0.45).contains(&asym));
        }

        // Epilarynx twang responds strongly to 2.5–3.5 kHz singer's-formant cluster energy.
        let sr = 16_000.0_f32;
        let len = 8_000_usize;
        let twangy_tone: Vec<f32> = (0..len)
            .map(|i| (std::f32::consts::TAU * 3000.0 * (i as f32) / sr).sin())
            .collect();
        let dark_tone: Vec<f32> = (0..len)
            .map(|i| (std::f32::consts::TAU * 400.0 * (i as f32) / sr).sin())
            .collect();
        let twang_hi = estimate_epilarynx_twang(
            &twangy_tone,
            sr,
            crate::timbre::measure_ltas_db(&twangy_tone, sr),
        );
        let twang_lo = estimate_epilarynx_twang(
            &dark_tone,
            sr,
            crate::timbre::measure_ltas_db(&dark_tone, sr),
        );
        assert!(
            twang_hi > twang_lo + 0.5,
            "expected 3 kHz energy to drive much higher epilarynx twang ({twang_hi} vs {twang_lo})"
        );

        // Elevated subharmonic / jitter cues yield higher fold asymmetry.
        let asym_clean = estimate_fold_asymmetry(0.01, 0.005, 0.08);
        let asym_rough = estimate_fold_asymmetry(0.45, 0.015, 0.28);
        assert!(asym_rough > asym_clean + 0.15);
    }

    #[test]
    fn effort_wavetables_extract_soft_modal_pressed_terciles() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let base_audio =
            Synthesizer::new(SpeakerProfile::crisp_narrator(), config).synthesize(&utt);

        // Concatenate soft (0.25x), modal (0.6x), and pressed (1.0x) amplitude tiers to span
        // distinct RMS terciles.
        let mut tiered = Vec::with_capacity(base_audio.len() * 3);
        for &gain in &[0.25_f32, 0.60, 1.00] {
            tiered.extend(base_audio.iter().map(|&s| s * gain));
        }

        let report = clone_voice_from_samples(&tiered, config.sample_rate, "effort-tiered");
        for (tier_idx, slot) in report.effort_wavetables.iter().enumerate() {
            let table = slot
                .as_ref()
                .unwrap_or_else(|| panic!("expected effort wavetable for tercile {tier_idx}"));
            assert!(table.blend > 0.0 && table.blend <= 1.0);
            let min_v = table.samples.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = table
                .samples
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(min_v >= 0.0 && max_v <= 1.0);
            assert!(
                max_v - min_v > 0.4,
                "expected non-flat pulse in effort tier {tier_idx}"
            );
        }
    }
}
