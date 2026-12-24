//! Pure-Rust DSP acoustic voice analyzer and anatomical [`SpeakerProfile`] cloner.
//!
//! Extracts physical vocal-tract and motor-habit parameters directly from a reference voice
//! recording (YIN pitch tracking, jitter/shimmer, harmonicity, Levinson–Durbin LPC formants,
//! vocal-tract length estimation, and syllable speaking rate) with zero external dependencies.

use std::f64::consts::{PI, TAU};

use crate::lf_glottis::{GlottalManifold, GlottalWavetable};
use crate::profile::{Anatomy, SpeakerProfile, SpeakingHabits};
use crate::prosody::{Phoneme, PhonemeEvent, Utterance};
use crate::rng::Rng;
use crate::synth::{SynthConfig, Synthesizer};
use crate::consonant_table::{SpeakerConsonant, SpeakerConsonantTable};
use crate::vowel_table::{SPEAKER_VOWELS, SpeakerVowel, SpeakerVowelTable};

/// Source vowel inventory used to bucket measured speaker vowels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceLanguage {
    /// Full English vowel inventory.
    English,
    /// Six-vowel Ukrainian inventory, mapped to the closest available speaker-vowel slots.
    Ukrainian,
    /// Use the full available inventory without language-specific restrictions.
    #[default]
    LanguageAgnostic,
}

/// Speed of sound in warm humid vocal-tract air (cm/s).
const SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Internal analysis sample rate (Hz) for clean `QCP-WLP` formant separation through `F4`/`F5`
/// (Nyquist = `8.0 kHz`), resolving child, female, and male vocal tracts cleanly.
pub(crate) const LPC_TARGET_SR: f32 = 16_000.0;
/// Maximum supported LPC filter order for Levinson–Durbin, `QCP-WLP`, and Durand–Kerner root finding.
const MAX_LPC_ORDER: usize = 20;
/// Target glottal closure instant (GCI) bin (`φ = 77/128 ≈ 0.6016`) in harvested 128-bin
/// glottal flow-derivative wavetables.
const GCI_TARGET_BIN: usize = 77;
/// Zero-mean canonical international LTAS baseline (Byrne et al. 1994) at `TIMBRE_BANDS_HZ`
/// (`250, 500, 800, 1250, 2000, 3150, 4500, 6300 Hz`) used for differential timbre EQ fitting.
const CANONICAL_SPEECH_LTAS_DB: [f32; 8] = [6.0, 9.5, 6.5, 2.5, -1.0, -4.5, -8.5, -10.5];

/// Selects a physically calibrated LPC order for `sample_rate_hz` and `f0_hz`.
///
/// At `16 kHz` (Nyquist `8 kHz`), female/child voices (`f0_hz >= 165 Hz`) have wider formant
/// spacing (`order = 16` avoids peak splitting), while adult male voices (`f0_hz < 165 Hz`) span
/// ~8 formants plus radiation/source poles below Nyquist (`order = 18`).
#[inline]
fn lpc_order_for_f0(f0_hz: f32, sample_rate_hz: f32) -> usize {
    if sample_rate_hz > 13_500.0 {
        if f0_hz >= 165.0 { 16 } else { 18 }
    } else if sample_rate_hz < 10_000.0 {
        10
    } else if f0_hz > 190.0 {
        12
    } else {
        14
    }
}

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
    /// Optional living multi-cycle `QCP-WLP` glottal residual manifold (up to 32 distinct cycles)
    /// harvested from the strongest voiced frames of the reference audio.
    pub glottal_manifold: Option<GlottalManifold>,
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
            glottal_manifold: None,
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

    // Downsample copy to 16 kHz (Nyquist = 8 kHz) for clean YIN pitch tracking and adaptive
    // 16th/18th-order QCP-WLP formant extraction resolving F1..F4 across child, female, and male tracts.
    let (lpc_audio, lpc_sr) = downsample_linear(samples, sr, LPC_TARGET_SR);
    let lpc_frame_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let lpc_hop_len = ((lpc_sr * 0.010).round() as usize).max(32);

    // Pass 1: YIN pitch tracking across active speech frames to determine habitual `median_f0`.
    let mut voiced_candidates: Vec<(usize, f32)> = Vec::new();
    let mut f0_values = Vec::new();
    let mut rms_voiced = Vec::new();
    let mut harmonicities = Vec::new();

    for (frame_idx, &rms) in frame_rms_all.iter().enumerate() {
        if rms < vad_threshold {
            continue;
        }
        let lpc_start = frame_idx * lpc_hop_len;
        if lpc_start + lpc_frame_len <= lpc_audio.len() {
            let lpc_frame = &lpc_audio[lpc_start..lpc_start + lpc_frame_len];
            if let Some((f0, aperiodicity)) = estimate_pitch_yin(lpc_frame, lpc_sr, 60.0, 420.0) {
                f0_values.push(f0);
                rms_voiced.push(rms);
                harmonicities.push((1.0 - aperiodicity).clamp(0.0, 1.0));
                voiced_candidates.push((frame_idx, f0));
            }
        }
    }

    let voiced_frames = f0_values.len();
    let median_f0 = median(&mut f0_values.clone()).unwrap_or(fallback.habits.base_f0_hz);

    // Pass 2: 16 kHz QCP-WLP formant extraction with speaker-adapted LPC order (`16` for
    // female/child `F0 >= 165 Hz`, `18` for adult male `F0 < 165 Hz`), capturing F1..F4 cleanly.
    let lpc_order = lpc_order_for_f0(median_f0, lpc_sr);
    let mut f1_vals = Vec::new();
    let mut f2_vals = Vec::new();
    let mut f3_vals = Vec::new();
    let mut f4_vals = Vec::new();
    let mut centroid_flux_vals = Vec::new();
    let mut prev_centroid: Option<(usize, f32)> = None;

    for &(frame_idx, f0) in &voiced_candidates {
        let lpc_start = frame_idx * lpc_hop_len;
        let lpc_frame = &lpc_audio[lpc_start..lpc_start + lpc_frame_len];
        let min_f1 = (f0 * 1.15).clamp(220.0, 340.0);
        if let Some(([f1, f2, f3], f4_opt)) =
            estimate_formants_qcp_with_f4(lpc_frame, lpc_sr, Some(f0), lpc_order, min_f1)
        {
            f1_vals.push(f1);
            f2_vals.push(f2);
            f3_vals.push(f3);
            if let Some(f4) = f4_opt {
                f4_vals.push(f4);
            }
            let centroid = (f1 + f2 + f3) / 3.0;
            if let Some((prev_idx, prev_c)) = prev_centroid
                && frame_idx == prev_idx + 1
            {
                centroid_flux_vals.push((centroid - prev_c).abs());
            }
            prev_centroid = Some((frame_idx, centroid));
        } else {
            prev_centroid = None;
        }
    }

    // Pitch range (10th to 90th percentile in semitones). The report keeps the
    // measured span. Speaking uses a conversational cap so a shouted or
    // concatenated reference cannot drive every later line to the contour ceiling.
    let f0_range_semitones = if f0_values.len() >= 5 {
        let mut sorted = f0_values.clone();
        sorted.sort_by(f32::total_cmp);
        let p10 = sorted[sorted.len() / 10].max(45.0);
        let p90 = sorted[(sorted.len() * 9) / 10].max(p10);
        (12.0 * (p90 / p10).log2()).clamp(3.0, 14.0)
    } else {
        fallback.habits.f0_range_semitones
    };
    let speaking_f0_range = f0_range_semitones.min(8.4);
    let prosodic_dynamics = if f0_values.len() >= 5 {
        (0.70 + (f0_range_semitones - 3.0) * 0.07).clamp(0.55, 1.45)
    } else {
        fallback.habits.prosodic_dynamics
    };
    let hop_s = (hop_len as f32) / sr;
    let declination_slope =
        estimate_declination_slope(&voiced_candidates, fallback.habits.declination_slope);
    let accent_peak_alignment =
        estimate_accent_peak_alignment(&voiced_candidates, fallback.habits.accent_peak_alignment);
    let tempo_elasticity = estimate_tempo_elasticity(
        &frame_rms_all,
        vad_threshold,
        hop_s,
        fallback.habits.tempo_elasticity,
    );
    let voiced_rms_median = median(&mut rms_voiced.clone()).unwrap_or(max_rms * 0.35);
    let vocal_effort = estimate_vocal_effort(&rms_voiced, max_rms, fallback.habits.vocal_effort);
    let breath_intake_level = estimate_breath_intake_level(
        &frame_rms_all,
        vad_threshold,
        voiced_rms_median,
        fallback.habits.breath_intake_level,
        samples,
        frame_len,
        hop_len,
        sr,
    );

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

    // Formants -> vocal tract length via exact quarter-wave uniform-tube acoustics:
    // F3 = 5c / (4L) => L_f3 = 43_750 / F3, F4 = 7c / (4L) => L_f4 = 61_250 / F4.
    let med_f1 = median(&mut f1_vals).unwrap_or(520.0);
    let med_f2 = median(&mut f2_vals).unwrap_or(1550.0);
    let med_f3 = median(&mut f3_vals).unwrap_or(2550.0);
    let med_f4 = (f4_vals.len() >= 4)
        .then(|| median(&mut f4_vals))
        .flatten();

    // Smooth continuous physiological F0 prior:
    // ~100 Hz -> 18.0 cm, ~118 Hz -> 17.5 cm, ~197 Hz -> 15.3 cm, ~260 Hz -> 14.2 cm.
    let f0_prior_cm =
        (17.7 - 2.6 * ((median_f0 - 110.0) / 95.0).clamp(-0.35, 1.35)).clamp(13.2, 19.2);
    let tract_length_cm = if f3_vals.len() >= 4 {
        let tract_from_f3 = (5.0 * SOUND_SPEED_CM_S) / (4.0 * med_f3.clamp(1850.0, 3800.0));
        let raw_acoustic = if let Some(f4) = med_f4 {
            let tract_from_f4 = (7.0 * SOUND_SPEED_CM_S) / (4.0 * f4.clamp(2850.0, 4750.0));
            0.55 * tract_from_f3 + 0.45 * tract_from_f4
        } else {
            tract_from_f3
        };
        let l_acoustic =
            raw_acoustic.clamp((f0_prior_cm - 2.2).max(13.0), (f0_prior_cm + 2.0).min(19.2));
        (0.65 * l_acoustic + 0.35 * f0_prior_cm).clamp(13.2, 19.2)
    } else {
        f0_prior_cm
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

    // Harvest direct QCP-WLP glottal flow derivatives & stochastic turbulence envelopes first so
    // the measured glottal return-phase width (`ret_width`) informs `glottal_rd` estimation.
    let (glottal_wavetable, effort_wavetables, glottal_manifold) =
        if extract_wavetables && voiced_frames >= 3 {
            let table = extract_glottal_wavetable(&lpc_audio, lpc_sr, median_f0);
            let main_table = (table.blend > 0.0).then_some(table);
            let effort_tables = extract_effort_glottal_wavetables(&lpc_audio, lpc_sr, median_f0);
            let manifold = extract_glottal_manifold(&lpc_audio, lpc_sr, median_f0);
            (main_table, effort_tables, manifold)
        } else {
            (None, [None, None, None], None)
        };

    // Estimate 8-band LTAS spectral tilt -> Fant's Rd voice quality (fusing HF spectral tilt with
    // harvested QCP return-phase width) & differential timbre EQ relative to canonical speech LTAS.
    let ltas_db = crate::timbre::measure_ltas_db(samples, sr);
    let glottal_rd =
        estimate_glottal_rd(ltas_db, mean_harm, median_f0, glottal_wavetable.as_ref());
    let mut timbre_eq_db = [0.0_f32; 8];
    for idx in 0..8 {
        let diff = ltas_db[idx] - CANONICAL_SPEECH_LTAS_DB[idx];
        let clamped = (diff * 0.30).clamp(-3.5, 3.5);
        // Avoid stacking extra sub-bass boost on 250 Hz or sibilant boost on 4.5/6.3 kHz.
        timbre_eq_db[idx] = if idx == 0 {
            clamped.min(1.2)
        } else if idx >= 6 {
            clamped.clamp(-3.5, 0.8)
        } else {
            clamped
        };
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
    // (2.5–3.5 kHz singer's/speaker's formant cluster), left/right vocal-fold asymmetry, and
    // proportionally scaled subglottal/sinus/mucosal dimensions.
    let tract_eigenmodes =
        estimate_tract_eigenmodes([med_f1, med_f2, med_f3], tract_length_cm, ltas_db);
    let epilarynx_twang = estimate_epilarynx_twang(samples, sr, ltas_db);
    let asymmetry = estimate_fold_asymmetry(subharmonic, jitter_amount, aperiodicity_mean);
    let trachea_length_cm = (tract_length_cm * (12.5 / 17.5)).clamp(9.0, 18.0);
    let subglottal_coupling = (0.18 + chest_resonance * 0.42).clamp(0.0, 1.0);
    let maxillary_sinus_hz = (720.0 * (17.5 / tract_length_cm.max(10.0))).clamp(500.0, 1100.0);
    let mucosal_ripple = (0.16 + gravel * 0.24 + asymmetry * 0.30).clamp(0.0, 1.0);
    let voicing_onset_softness = (0.26 + breathiness * 1.40).clamp(0.0, 1.0);
    let phrase_final_creak_onset = (0.84_f32 - fry_tendency * 0.55_f32).clamp(0.55, 0.95);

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
            trachea_length_cm,
            subglottal_coupling,
            maxillary_sinus_hz,
            mucosal_ripple,
            mic_profile: crate::profile::MicProfile::StudioCondenser,
            ..fallback.anatomy
        },
        habits: SpeakingHabits {
            base_f0_hz: median_f0.clamp(70.0, 320.0),
            f0_range_semitones: speaking_f0_range,
            speaking_rate,
            articulator_stiffness_hz,
            jitter_amount,
            shimmer_amount,
            breathiness,
            fry_tendency,
            glottal_rd,
            gravel,
            subharmonic,
            vocal_effort,
            prosodic_dynamics,
            voicing_onset_softness,
            phrase_final_creak_onset,
            breath_intake_level,
            declination_slope,
            accent_peak_alignment,
            tempo_elasticity,
            vot_scale: measure_speaker_vot_scale(samples, sample_rate),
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
        glottal_manifold,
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
                candidate.anatomy.trachea_length_cm =
                    (candidate.anatomy.tract_length_cm * (12.5 / 17.5)).clamp(9.0, 18.0);
                candidate.anatomy.maxillary_sinus_hz =
                    (720.0 * (17.5 / candidate.anatomy.tract_length_cm.max(10.0)))
                        .clamp(500.0, 1100.0);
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
                    .clamp(0.55, 2.1);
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
                candidate.anatomy.trachea_length_cm =
                    (candidate.anatomy.tract_length_cm * (12.5 / 17.5)).clamp(9.0, 18.0);
                candidate.anatomy.maxillary_sinus_hz =
                    (720.0 * (17.5 / candidate.anatomy.tract_length_cm.max(10.0)))
                        .clamp(500.0, 1100.0);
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
                    .clamp(0.55, 2.1);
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
            let delta = ((ref_ltas[idx] - synth_ltas[idx]) * 0.55).clamp(-4.5, 4.5);
            // Cap lowest bass band (`250 Hz`) and top sibilant band (`6.3 kHz`) since the
            // vowel-only probe lacks `/s, sh/` frication and would otherwise over-boost sibilance.
            flat_probe_profile.anatomy.timbre_eq_db[idx] = if idx == 0 {
                delta.min(1.5)
            } else if idx == 6 {
                delta.clamp(-3.5, 2.0)
            } else if idx >= 7 {
                delta.clamp(-3.5, 1.0)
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

/// Extracts a normalized 128-sample single-cycle glottal wavetable (`blend = 0.55`,
/// `has_derivative = true`) from the strongest voiced frames via `16 kHz` `QCP-WLP` inverse
/// filtering and pitch-synchronous averaging anchored at `GCI = bin 77` (`φ ≈ 0.60`).
///
/// Populates the direct zero-DC flow derivative (`derivative[128]`, `min == -1.0`), the
/// cycle-to-cycle Drugman DSM stochastic turbulence envelope (`stochastic_env[128]`, exact unit
/// mean), and the cyclically integrated `[0.0, 1.0]` volume-velocity pulse (`samples[128]`).
/// Returns [`GlottalWavetable::default()`] (`blend = 0.0`, `has_derivative = false`) when
/// insufficient voiced speech is present.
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
    let mut cycles: Vec<[f64; 128]> = Vec::with_capacity(24);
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
        let added = collect_frame_derivative_cycles(frame, sr, local_f0, &mut cycles);
        if added > 0 {
            used_frames += 1;
        }
    }

    finalize_glottal_wavetable(&cycles).unwrap_or_default()
}

/// Normalizes a single 128-bin `QCP-WLP` flow-derivative cycle with mild cyclic 3-point
/// smoothing (`[0.15, 0.70, 0.15]`), exact zero DC offset, and closure peak `min == -1.0`.
fn normalize_manifold_derivative_cycle(raw_cycle: &[f64; 128]) -> Option<[f32; 128]> {
    let dc0 = raw_cycle.iter().sum::<f64>() / 128.0;
    let mut centered = [0.0_f64; 128];
    for (dst, &val) in centered.iter_mut().zip(raw_cycle.iter()) {
        *dst = val - dc0;
    }

    let mut smoothed = [0.0_f64; 128];
    for (k, slot) in smoothed.iter_mut().enumerate() {
        *slot = 0.15 * centered[(k + 127) & 127]
            + 0.70 * centered[k]
            + 0.15 * centered[(k + 1) & 127];
    }

    for _ in 0..2 {
        let dc = smoothed.iter().sum::<f64>() / 128.0;
        let mut min_d = 0.0_f64;
        for val in &mut smoothed {
            *val -= dc;
            min_d = min_d.min(*val);
        }
        if !min_d.is_finite() || min_d >= -1e-6 {
            return None;
        }
        let inv_neg_min = 1.0 / (-min_d);
        let mut clamped_upper = false;
        for val in &mut smoothed {
            let scaled = *val * inv_neg_min;
            if scaled > 1.25 {
                *val = 1.25;
                clamped_upper = true;
            } else {
                *val = scaled.max(-1.0);
            }
        }
        if !clamped_upper {
            break;
        }
    }

    let mut derivative = [0.0_f32; 128];
    for (dst, &val) in derivative.iter_mut().zip(&smoothed) {
        *dst = val.clamp(-1.0, 1.25) as f32;
    }
    let f32_dc = (derivative.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0) as f32;
    for val in &mut derivative {
        *val -= f32_dc;
    }
    let f32_min = derivative.iter().copied().fold(0.0_f32, f32::min);
    if !f32_min.is_finite() || f32_min >= -1e-6 {
        return None;
    }
    let inv_f32_min = 1.0 / (-f32_min);
    for val in &mut derivative {
        *val = (*val * inv_f32_min).clamp(-1.0, 1.25);
    }
    Some(derivative)
}

/// Computes a smooth, unit-mean per-cycle stochastic turbulence envelope blending the ensemble
/// Drugman DSM envelope `shared_env` (`75%`) with the cycle's smoothed residual magnitude (`25%`).
fn build_cycle_stochastic_env(
    raw_cycle: &[f64; 128],
    raw_mean: &[f64; 128],
    shared_env: &[f32; 128],
) -> [f32; 128] {
    let mut local = [0.0_f64; 128];
    for ((dst, &val), &mean_val) in local.iter_mut().zip(raw_cycle).zip(raw_mean) {
        *dst = (val - mean_val).abs();
    }
    let local_mean = local.iter().sum::<f64>() / 128.0;
    if !local_mean.is_finite() || local_mean <= 1e-5 {
        return *shared_env;
    }

    for _ in 0..2 {
        let mut next = [0.0_f64; 128];
        for (k, slot) in next.iter_mut().enumerate() {
            *slot = 0.0625 * local[(k + 126) & 127]
                + 0.25 * local[(k + 127) & 127]
                + 0.375 * local[k]
                + 0.25 * local[(k + 1) & 127]
                + 0.0625 * local[(k + 2) & 127];
        }
        local = next;
    }
    let smooth_mean = local.iter().sum::<f64>() / 128.0;
    if !smooth_mean.is_finite() || smooth_mean <= 1e-9 {
        return *shared_env;
    }

    let mut blended = [0.0_f64; 128];
    let mut sum = 0.0_f64;
    for ((dst, &loc), &shared) in blended.iter_mut().zip(&local).zip(shared_env) {
        let loc_norm = (loc / smooth_mean).clamp(0.45, 1.95);
        let val = (0.75 * f64::from(shared) + 0.25 * loc_norm).clamp(0.45, 1.95);
        *dst = val;
        sum += val;
    }
    let inv_mean = 128.0 / sum.max(1e-9);
    std::array::from_fn(|bin| (blended[bin] * inv_mean).clamp(0.45, 1.95) as f32)
}

/// Harvests up to 32 distinct phase-aligned `QCP-WLP` glottal flow-derivative cycles from the
/// strongest voiced frames of `samples` (`16 kHz` `QCP-WLP` inverse filtering anchored at
/// `GCI = bin 77`, `φ ≈ 0.60`), returning a living multi-cycle [`GlottalManifold`] (`blend = 0.36`).
///
/// Each cycle is normalized to exact zero DC with closure peak `min == -1.0` and paired with a
/// smooth unit-mean post-GCI stochastic turbulence envelope. Returns `None` when insufficient
/// voiced speech is present.
#[must_use]
pub fn extract_glottal_manifold(
    samples: &[f32],
    sample_rate_hz: f32,
    median_f0_hz: f32,
) -> Option<GlottalManifold> {
    const MAX_CYCLES: usize = 32;

    if samples.len() < 256
        || !sample_rate_hz.is_finite()
        || !median_f0_hz.is_finite()
        || sample_rate_hz < 8_000.0
        || !(45.0..=500.0).contains(&median_f0_hz)
    {
        return None;
    }

    let (audio, sr) = downsample_linear(samples, sample_rate_hz, LPC_TARGET_SR);
    let period_nom = sr / median_f0_hz;
    let frame_len = ((sr * 0.045).round() as usize)
        .max((period_nom * 3.5).ceil() as usize)
        .clamp(256, 2048);
    if audio.len() < frame_len {
        return None;
    }
    let hop_len = (frame_len / 2).max(32);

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
        return None;
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let min_f0 = (median_f0_hz * 0.72).max(45.0);
    let max_f0 = (median_f0_hz * 1.28).min(480.0);
    let mut raw_cycles: Vec<[f64; 128]> = Vec::with_capacity(MAX_CYCLES);

    for &(start, _) in candidates.iter().take(48) {
        if raw_cycles.len() >= MAX_CYCLES {
            break;
        }
        let frame = &audio[start..start + frame_len];
        let Some((local_f0, aperiodicity)) = estimate_pitch_yin(frame, sr, min_f0, max_f0) else {
            continue;
        };
        if aperiodicity > 0.25 {
            continue;
        }
        let _ = collect_frame_derivative_cycles(frame, sr, local_f0, &mut raw_cycles);
    }

    if raw_cycles.is_empty() {
        return None;
    }
    raw_cycles.truncate(MAX_CYCLES);

    let inv_count = 1.0 / (raw_cycles.len() as f64);
    let mut raw_mean = [0.0_f64; 128];
    for cyc in &raw_cycles {
        for (dst, &val) in raw_mean.iter_mut().zip(cyc.iter()) {
            *dst += val * inv_count;
        }
    }
    let shared_stoch = compute_stochastic_envelope(&raw_cycles, &raw_mean);

    let mut cycles: Vec<[f32; 128]> = Vec::with_capacity(raw_cycles.len());
    let mut stochs: Vec<[f32; 128]> = Vec::with_capacity(raw_cycles.len());
    for cyc in &raw_cycles {
        if let Some(norm_deriv) = normalize_manifold_derivative_cycle(cyc) {
            let local_stoch = if raw_cycles.len() >= 4 {
                build_cycle_stochastic_env(cyc, &raw_mean, &shared_stoch)
            } else {
                shared_stoch
            };
            cycles.push(norm_deriv);
            stochs.push(local_stoch);
        }
    }

    GlottalManifold::from_cycles(&cycles, &stochs, 0.36)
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

/// Builds a normalized [`GlottalWavetable`] (with direct flow derivative and stochastic
/// turbulence envelope) from a pre-screened slice of `(start, rms, local_f0)` frames.
fn extract_wavetable_from_voiced_slice(
    audio: &[f32],
    sr: f32,
    frame_len: usize,
    voiced: &[(usize, f32, f32)],
) -> Option<GlottalWavetable> {
    if voiced.is_empty() {
        return None;
    }
    let mut cycles: Vec<[f64; 128]> = Vec::with_capacity(18);
    let mut used_frames = 0usize;

    // Sample evenly across the tercile so long recordings stay fast and representative.
    let step = (voiced.len() / 16).max(1);
    for &(start, _, local_f0) in voiced.iter().step_by(step) {
        if used_frames >= 6 {
            break;
        }
        let frame = &audio[start..start + frame_len];
        let added = collect_frame_derivative_cycles(frame, sr, local_f0, &mut cycles);
        if added > 0 {
            used_frames += 1;
        }
    }

    finalize_glottal_wavetable(&cycles)
}

/// Constructs the Attenuated Main Excitation (AME) weighting function `w(n)` for
/// Quasi-Closed-Phase Weighted Linear Prediction (QCP-WLP; Airaksinen et al., IEEE/ACM TASLP 2014).
///
/// Around each glottal closure instant (`gci_positions`), the main excitation interval spanning
/// `[gci - pq_ratio * period, gci + (dq_ratio - pq_ratio) * period]` is attenuated down to
/// `d_min` (typically `0.001`), while the quasi-closed phase retains full weight `1.0`. Smooth
/// 3-sample raised-cosine ramps transition cleanly at interval boundaries to suppress Gibbs ringing.
#[must_use]
pub fn build_ame_weights(
    frame_len: usize,
    gci_positions: &[usize],
    period_samples: f32,
    dq_ratio: f32,
    pq_ratio: f32,
    d_min: f32,
) -> Vec<f32> {
    let mut weights = vec![1.0_f32; frame_len];
    if frame_len == 0
        || gci_positions.is_empty()
        || !period_samples.is_finite()
        || period_samples < 4.0
    {
        return weights;
    }

    let dq = if dq_ratio.is_finite() {
        dq_ratio.clamp(0.05, 0.90)
    } else {
        0.40
    };
    let pq = if pq_ratio.is_finite() {
        pq_ratio.clamp(0.0, 0.45)
    } else {
        0.08
    };
    let floor_w = if d_min.is_finite() {
        d_min.clamp(1e-6, 1.0)
    } else {
        0.001
    };

    let dq_len = (dq * period_samples).max(1.0);
    let pq_len = pq * period_samples;
    let ramp = 3.0_f32.min((dq_len * 0.45).max(1.0));
    let pi_f32 = std::f32::consts::PI;

    for &gci in gci_positions {
        let g = gci as f32;
        let t_start = g - pq_len;
        let t_end = t_start + dq_len;
        let lo_bound = (t_start - ramp).floor().max(0.0) as usize;
        let hi_bound = ((t_end + ramp).ceil().max(0.0) as usize).min(frame_len - 1);
        if lo_bound > hi_bound {
            continue;
        }

        for (idx, slot) in weights
            .iter_mut()
            .enumerate()
            .take(hi_bound + 1)
            .skip(lo_bound)
        {
            let pos = idx as f32;
            let w_val = if pos >= t_start && pos <= t_end {
                floor_w
            } else if pos < t_start {
                let u = ((t_start - pos) / ramp).clamp(0.0, 1.0);
                let cosine = f32::midpoint(1.0, -(pi_f32 * u).cos());
                floor_w + (1.0 - floor_w) * cosine
            } else {
                let u = ((pos - t_end) / ramp).clamp(0.0, 1.0);
                let cosine = f32::midpoint(1.0, -(pi_f32 * u).cos());
                floor_w + (1.0 - floor_w) * cosine
            };
            *slot = slot.min(w_val);
        }
    }

    weights
}

/// Solves the Weighted Linear Prediction (QCP-WLP) normal equations for an all-pole vocal-tract
/// inverse filter `A(z) = 1 + sum_{k=1..=order} a[k] z^{-k}`, returning `a` of length `order + 1`
/// with `a[0] = 1.0`.
///
/// Uses safe `f64` Cholesky factorization with tiny Tikhonov ridge regularization
/// (`1e-6 * diag_mean`) for guaranteed positive definiteness, followed by a Schur–Cohn step-down
/// reflection-coefficient stability check (`|k_m| < 0.995`). Returns `None` if the input is
/// degenerate, ill-conditioned, or yields poles too close to (or outside) the unit circle.
#[must_use]
pub fn compute_qcp_lpc_coeffs(
    windowed: &[f32],
    weights: &[f32],
    order: usize,
) -> Option<Vec<f32>> {
    let n = windowed.len();
    if order == 0 || order > 32 || n <= order + 2 || weights.len() != n {
        return None;
    }
    if !windowed.iter().all(|s| s.is_finite()) || !weights.iter().all(|w| w.is_finite()) {
        return None;
    }

    // Build symmetric positive semi-definite weighted covariance matrix R (order x order)
    // and right-hand side vector r (order).
    let mut mat = vec![0.0_f64; order * order];
    let mut rhs = vec![0.0_f64; order];

    for idx in order..n {
        let w = f64::from(weights[idx]).max(0.0);
        if w <= 0.0 {
            continue;
        }
        let s_n = f64::from(windowed[idx]);
        for row in 0..order {
            let s_j = f64::from(windowed[idx - (row + 1)]);
            let ws_j = w * s_j;
            rhs[row] -= ws_j * s_n;
            let row_off = row * order;
            for col in row..order {
                let s_k = f64::from(windowed[idx - (col + 1)]);
                mat[row_off + col] += ws_j * s_k;
            }
        }
    }

    // Mirror upper triangle to lower triangle and compute diagonal mean energy.
    let mut diag_sum = 0.0_f64;
    for row in 0..order {
        diag_sum += mat[row * order + row];
        for col in (row + 1)..order {
            mat[col * order + row] = mat[row * order + col];
        }
    }
    let diag_mean = diag_sum / (order as f64);
    if !diag_mean.is_finite() || diag_mean <= 1e-12 {
        return None;
    }

    // Tiny Tikhonov ridge regularization ensures strict positive definiteness.
    let ridge = 1e-6 * diag_mean;
    for diag in 0..order {
        mat[diag * order + diag] += ridge;
    }

    // Cholesky factorization: mat = L * L^T.
    let mut lower = vec![0.0_f64; order * order];
    let min_pivot = 1e-15 * diag_mean;
    for row in 0..order {
        let row_off = row * order;
        for col in 0..=row {
            let col_off = col * order;
            let mut sum = mat[row_off + col];
            for k in 0..col {
                sum -= lower[row_off + k] * lower[col_off + k];
            }
            if row == col {
                if !sum.is_finite() || sum <= min_pivot {
                    return None;
                }
                lower[row_off + row] = sum.sqrt();
            } else {
                lower[row_off + col] = sum / lower[col_off + col];
            }
        }
    }

    // Forward substitution: L * y = rhs.
    let mut y = vec![0.0_f64; order];
    for row in 0..order {
        let row_off = row * order;
        let mut sum = rhs[row];
        for col in 0..row {
            sum -= lower[row_off + col] * y[col];
        }
        y[row] = sum / lower[row_off + row];
    }

    // Backward substitution: L^T * a = y.
    let mut a = vec![0.0_f64; order];
    for row in (0..order).rev() {
        let mut sum = y[row];
        for col in (row + 1)..order {
            sum -= lower[col * order + row] * a[col];
        }
        let val = sum / lower[row * order + row];
        if !val.is_finite() {
            return None;
        }
        a[row] = val;
    }

    if !is_lpc_polynomial_stable(&a, 0.995) {
        return None;
    }

    let mut out = Vec::with_capacity(order + 1);
    out.push(1.0_f32);
    for coeff in a {
        out.push(coeff as f32);
    }
    Some(out)
}

/// Checks pole stability of `A(z) = 1 + sum_{k=1..=p} a[k-1] z^{-k}` via Schur–Cohn step-down
/// recursion, returning `true` iff every reflection coefficient satisfies `|k_m| < max_refl`.
fn is_lpc_polynomial_stable(a: &[f64], max_refl: f64) -> bool {
    let order = a.len();
    let mut cur = a.to_vec();
    let mut next = vec![0.0_f64; order];
    for deg in (1..=order).rev() {
        let refl = cur[deg - 1];
        if !refl.is_finite() || refl.abs() >= max_refl {
            return false;
        }
        let denom = 1.0 - refl * refl;
        if denom <= 1e-6 {
            return false;
        }
        for j in 0..(deg - 1) {
            next[j] = (cur[j] - refl * cur[deg - 2 - j]) / denom;
        }
        cur[..(deg - 1)].copy_from_slice(&next[..(deg - 1)]);
    }
    true
}

/// Detects pitch-spaced negative glottal closure instant (GCI) peaks in `residual[start_idx..]`.
fn detect_frame_gci_positions(
    residual: &[f64],
    start_idx: usize,
    period_samples: f32,
) -> Vec<usize> {
    let n = residual.len();
    if n <= start_idx + 2 || !period_samples.is_finite() || period_samples < 8.0 {
        return Vec::new();
    }

    // Anchor on the strongest negative excitation peak in the valid interior.
    let mut anchor = start_idx;
    let mut min_val = residual[start_idx];
    for (idx, &val) in residual.iter().enumerate().skip(start_idx + 1) {
        if val < min_val {
            min_val = val;
            anchor = idx;
        }
    }

    let period = f64::from(period_samples);
    let search_rad = ((0.22 * period).round() as usize).max(2);
    let mut gcis = vec![anchor];

    // Walk backward by integer pitch periods.
    let mut pred = (anchor as f64) - period;
    while pred >= (start_idx as f64) {
        let center = pred.round() as usize;
        let lo = center.saturating_sub(search_rad).max(start_idx);
        let hi = (center + search_rad).min(n - 1);
        let mut best_i = lo;
        let mut best_v = residual[lo];
        for (idx, &val) in residual.iter().enumerate().take(hi + 1).skip(lo + 1) {
            if val < best_v {
                best_v = val;
                best_i = idx;
            }
        }
        gcis.push(best_i);
        pred = (best_i as f64) - period;
    }

    // Walk forward by integer pitch periods.
    let mut pred_fwd = (anchor as f64) + period;
    while pred_fwd < (n as f64) {
        let center = pred_fwd.round() as usize;
        let lo = center.saturating_sub(search_rad).max(start_idx);
        let hi = (center + search_rad).min(n - 1);
        let mut best_i = lo;
        let mut best_v = residual[lo];
        for (idx, &val) in residual.iter().enumerate().take(hi + 1).skip(lo + 1) {
            if val < best_v {
                best_v = val;
                best_i = idx;
            }
        }
        gcis.push(best_i);
        pred_fwd = (best_i as f64) + period;
    }

    gcis.sort_unstable();
    let min_gap = ((0.45 * period).round() as usize).max(2);
    let mut deduped: Vec<usize> = Vec::with_capacity(gcis.len());
    for g in gcis {
        if let Some(&prev) = deduped.last()
            && g.saturating_sub(prev) < min_gap
        {
            if residual[g] < residual[prev]
                && let Some(last) = deduped.last_mut()
            {
                *last = g;
            }
            continue;
        }
        deduped.push(g);
    }
    deduped
}

/// Applies FIR inverse filter `A(z)` to `centered`, normalizes negative GCI polarity,
/// and applies an 18 Hz leaky integrator to recover glottal volume velocity.
fn run_inverse_filter_and_integrate(
    centered: &[f64],
    a: &[f64],
    sr: f32,
) -> (Vec<f64>, Vec<f64>) {
    let frame_len = centered.len();
    let order = a.len().saturating_sub(1);
    let mut residual = vec![0.0_f64; frame_len];
    for i in order..frame_len {
        let mut acc = centered[i];
        for k in 1..=order {
            acc += a[k] * centered[i - k];
        }
        residual[i] = acc;
    }

    // Normalize polarity so the sharpest glottal closure instant (GCI) is negative.
    let mut res_min = 0.0_f64;
    let mut res_max = 0.0_f64;
    for &r in &residual[order..] {
        res_min = res_min.min(r);
        res_max = res_max.max(r);
    }
    if res_max > res_min.abs() * 1.2 {
        for r in &mut residual[order..] {
            *r = -*r;
        }
    }

    // Sample-rate-calibrated leaky integration (~18 Hz corner) preserves open-phase shape.
    let leak = (-TAU * 18.0 / f64::from(sr)).exp().clamp(0.94, 0.995);
    let mut flow = vec![0.0_f64; frame_len];
    let mut state = 0.0_f64;
    for i in order..frame_len {
        state = leak * state + residual[i];
        flow[i] = state;
    }

    (residual, flow)
}

/// Evaluates normalized closed-phase formant ripple energy of an inverse-filtered glottal flow
/// over quasi-closed-phase samples (`weights[i] > 0.85`). Lower values indicate cleaner vocal-tract
/// pole cancellation.
fn closed_phase_ripple_score(flow: &[f64], weights: &[f32], start_idx: usize) -> f64 {
    let n = flow.len();
    if n <= start_idx + 4 || weights.len() != n {
        return f64::INFINITY;
    }

    let valid = &flow[start_idx..];
    let mean = valid.iter().sum::<f64>() / (valid.len() as f64);
    let var = valid
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / (valid.len() as f64);
    if !var.is_finite() || var <= 1e-18 {
        return f64::INFINITY;
    }

    let mut d1_sum = 0.0_f64;
    let mut d2_sum = 0.0_f64;
    let mut count = 0_usize;
    for i in (start_idx + 2)..n {
        if weights[i] > 0.85 {
            let d1 = flow[i] - flow[i - 1];
            let d2 = flow[i] - 2.0 * flow[i - 1] + flow[i - 2];
            d1_sum += d1 * d1;
            d2_sum += d2 * d2;
            count += 1;
        }
    }
    if count == 0 {
        return f64::INFINITY;
    }

    let inv_c = 1.0 / (count as f64);
    (0.5 * d1_sum * inv_c + 0.5 * d2_sum * inv_c) / var
}

/// Runs adaptive-order `QCP-WLP` inverse filtering (with graceful autocorrelation LPC fallback)
/// and 18 Hz leaky integration on a voiced frame, returning `(residual, integrated_flow)` with
/// negative-going GCI polarity.
fn inverse_filter_glottal_frame(
    frame: &[f32],
    sr: f32,
    local_f0: f32,
    lpc_order: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let frame_len = frame.len();
    if lpc_order == 0 || lpc_order > MAX_LPC_ORDER || frame_len <= lpc_order + 4 {
        return None;
    }

    let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / (frame_len as f64);
    let centered: Vec<f64> = frame.iter().map(|&s| f64::from(s) - mean).collect();
    let n_minus_1 = ((frame_len - 1).max(1)) as f64;
    let mut pre_f32 = vec![0.0_f32; frame_len];
    let mut windowed = vec![0.0_f64; frame_len];
    for i in 0..frame_len {
        let pre = if i == 0 {
            centered[0]
        } else {
            centered[i] - 0.97 * centered[i - 1]
        };
        pre_f32[i] = pre as f32;
        let win = 0.54 - 0.46 * (TAU * (i as f64) / n_minus_1).cos();
        windowed[i] = pre * win;
    }
    let a_std = compute_lpc_coeffs(&windowed, lpc_order)?;
    let (std_residual, std_flow) =
        run_inverse_filter_and_integrate(&centered, &a_std[..=lpc_order], sr);

    // Attempt QCP-WLP vocal-tract estimation using AME weights centered on local GCIs.
    if local_f0.is_finite() && local_f0 > 40.0 {
        let period = sr / local_f0;
        let gcis = detect_frame_gci_positions(&std_residual, lpc_order, period);
        if !gcis.is_empty() {
            let weights = build_ame_weights(frame_len, &gcis, period, 0.40, 0.08, 0.001);
            if let Some(a_qcp_f32) = compute_qcp_lpc_coeffs(&pre_f32, &weights, lpc_order) {
                let a_qcp: Vec<f64> = a_qcp_f32.iter().map(|&v| f64::from(v)).collect();
                let (qcp_residual, qcp_flow) =
                    run_inverse_filter_and_integrate(&centered, &a_qcp, sr);
                let std_ripple = closed_phase_ripple_score(&std_flow, &weights, lpc_order);
                let qcp_ripple = closed_phase_ripple_score(&qcp_flow, &weights, lpc_order);
                if qcp_ripple.is_finite() && qcp_ripple <= std_ripple {
                    return Some((qcp_residual, qcp_flow));
                }
            }
        }
    }

    Some((std_residual, std_flow))
}

/// Resamples a single GCI-anchored flow-derivative cycle around `gci_sub` onto 128 phase bins,
/// removing DC offset and normalizing the negative closure peak to `-1.0`.
fn resample_aligned_derivative_cycle(
    residual: &[f64],
    lpc_order: usize,
    gci_sub: f64,
    period: f64,
) -> Option<[f64; 128]> {
    const GCI_PHASE: f64 = (GCI_TARGET_BIN as f64) / 128.0;

    let cyc_start = gci_sub - GCI_PHASE * period;
    let cyc_end = cyc_start + period * (127.0 / 128.0);
    if cyc_start < (lpc_order as f64) || cyc_end >= ((residual.len() - 2) as f64) {
        return None;
    }

    let mut d_cycle = [0.0_f64; 128];
    for (k, slot) in d_cycle.iter_mut().enumerate() {
        let t = cyc_start + ((k as f64) / 128.0) * period;
        let i0 = t.floor() as usize;
        let frac = t - (i0 as f64);
        *slot = residual[i0] + (residual[i0 + 1] - residual[i0]) * frac;
    }

    let dc = d_cycle.iter().sum::<f64>() / 128.0;
    let mut min_v = 0.0_f64;
    for v in &mut d_cycle {
        *v -= dc;
        min_v = min_v.min(*v);
    }
    if !min_v.is_finite() || min_v >= -1e-6 {
        return None;
    }
    let inv_neg_min = 1.0 / (-min_v);
    for v in &mut d_cycle {
        *v = (*v * inv_neg_min).clamp(-1.0, 1.5);
    }
    let dc2 = d_cycle.iter().sum::<f64>() / 128.0;
    for v in &mut d_cycle {
        *v -= dc2;
    }

    // Reject outlier cycles whose primary closure valley drifted away from `GCI_TARGET_BIN`.
    (d_cycle[GCI_TARGET_BIN] <= -0.35).then_some(d_cycle)
}

/// Inverse-filters a single voiced frame via adaptive-order `QCP-WLP` and collects up to 3
/// GCI-aligned normalized flow-derivative cycles into `cycles` with each negative closure peak
/// centered at `GCI_TARGET_BIN` (`bin 77` of `128`, `φ ≈ 0.60`).
fn collect_frame_derivative_cycles(
    frame: &[f32],
    sr: f32,
    local_f0: f32,
    cycles: &mut Vec<[f64; 128]>,
) -> usize {
    const GCI_PHASE: f64 = (GCI_TARGET_BIN as f64) / 128.0;

    let lpc_order = lpc_order_for_f0(local_f0, sr);
    let frame_len = frame.len();
    let period = f64::from(sr / local_f0);
    if frame_len <= lpc_order + 4
        || !period.is_finite()
        || period < 12.0
        || period * 1.35 >= (frame_len - lpc_order) as f64
    {
        return 0;
    }

    let Some((residual, _flow)) = inverse_filter_glottal_frame(frame, sr, local_f0, lpc_order)
    else {
        return 0;
    };

    let pre_len = (GCI_PHASE * period).ceil() as usize;
    let post_len = ((1.0 - GCI_PHASE) * period).ceil() as usize;
    let search_lo = lpc_order + pre_len + 2;
    let search_hi = frame_len.saturating_sub(post_len + 2);
    if search_lo >= search_hi {
        return 0;
    }

    let mut anchor = search_lo;
    let mut anchor_val = residual[search_lo];
    for (idx, &val) in residual
        .iter()
        .enumerate()
        .take(search_hi)
        .skip(search_lo + 1)
    {
        if val < anchor_val {
            anchor_val = val;
            anchor = idx;
        }
    }
    if !anchor_val.is_finite() || anchor_val >= -1e-7 {
        return 0;
    }

    let refine_rad = ((0.16 * period).round() as usize).max(2);
    let mut added_in_frame = 0usize;
    for &offset_cycles in &[0.0_f64, 1.0, -1.0] {
        if added_in_frame >= 3 {
            break;
        }
        let approx = (anchor as f64) + offset_cycles * period;
        if approx < (search_lo as f64) - (refine_rad as f64) {
            continue;
        }
        let approx_u = approx.round().max(0.0) as usize;
        let lo = approx_u.saturating_sub(refine_rad).max(search_lo);
        let hi = approx_u.saturating_add(refine_rad).min(search_hi - 1);
        if lo > hi {
            continue;
        }

        let mut best_i = lo;
        let mut best_v = residual[lo];
        for (idx, &val) in residual.iter().enumerate().take(hi + 1).skip(lo + 1) {
            if val < best_v {
                best_v = val;
                best_i = idx;
            }
        }
        if !best_v.is_finite() || best_v >= -1e-7 {
            continue;
        }

        let gci_sub = if best_i > lpc_order && best_i + 1 < frame_len {
            let r0 = residual[best_i - 1];
            let r1 = residual[best_i];
            let r2 = residual[best_i + 1];
            let denom = r0 - 2.0 * r1 + r2;
            if denom > 1e-12 {
                (best_i as f64) + ((r0 - r2) / (2.0 * denom)).clamp(-0.5, 0.5)
            } else {
                best_i as f64
            }
        } else {
            best_i as f64
        };

        if let Some(d_cycle) =
            resample_aligned_derivative_cycle(&residual, lpc_order, gci_sub, period)
        {
            cycles.push(d_cycle);
            added_in_frame += 1;
        }
    }

    added_in_frame
}

/// Builds a clean unit-mean physiological post-GCI stochastic turbulence envelope (`[0.45, 1.95]`)
/// with gentle emphasis immediately following GCI (`φ = 0.60 -> 0.70`), used when fewer than
/// 4 voiced cycles were harvested.
fn default_post_gci_stochastic_env() -> [f32; 128] {
    let mut env = [0.0_f64; 128];
    let mut sum = 0.0_f64;
    for (k, slot) in env.iter_mut().enumerate() {
        let phi = (k as f64) / 128.0;
        let mut d = (phi - 0.70).abs();
        if d > 0.5 {
            d = 1.0 - d;
        }
        let bump = if d < 0.18 {
            f64::midpoint(1.0, (PI * d / 0.18).cos())
        } else {
            0.0
        };
        let val = 0.85 + 0.55 * bump;
        *slot = val;
        sum += val;
    }
    let inv_mean = 128.0 / sum;
    let mut out = [1.0_f32; 128];
    for (dst, &v) in out.iter_mut().zip(&env) {
        *dst = (v * inv_mean).clamp(0.45, 1.95) as f32;
    }
    out
}

/// Computes the smoothed, exact-unit-mean cycle-to-cycle stochastic turbulence envelope
/// (`stochastic_env[128]`, clamped to `[0.45, 1.95]`) from aligned normalized derivative cycles
/// (Drugman DSM). Falls back to [`default_post_gci_stochastic_env`] when fewer than 4 cycles
/// were harvested or cycle-to-cycle variance is negligible.
fn compute_stochastic_envelope(cycles: &[[f64; 128]], raw_mean: &[f64; 128]) -> [f32; 128] {
    if cycles.len() < 4 {
        return default_post_gci_stochastic_env();
    }

    let inv_n = 1.0 / (cycles.len() as f64);
    let mut env = [0.0_f64; 128];
    for (k, slot) in env.iter_mut().enumerate() {
        let m = raw_mean[k];
        let mut sq_sum = 0.0_f64;
        for cyc in cycles {
            let diff = cyc[k] - m;
            sq_sum += diff * diff;
        }
        *slot = (sq_sum * inv_n).sqrt();
    }

    let raw_env_mean = env.iter().sum::<f64>() / 128.0;
    if !raw_env_mean.is_finite() || raw_env_mean <= 1e-5 {
        return default_post_gci_stochastic_env();
    }

    // Two passes of cyclic 5-tap binomial smoothing `[1, 4, 6, 4, 1] / 16`.
    for _ in 0..2 {
        let mut next = [0.0_f64; 128];
        for (k, slot) in next.iter_mut().enumerate() {
            *slot = 0.0625 * env[(k + 126) & 127]
                + 0.25 * env[(k + 127) & 127]
                + 0.375 * env[k]
                + 0.25 * env[(k + 1) & 127]
                + 0.0625 * env[(k + 2) & 127];
        }
        env = next;
    }

    // Normalize to exact unit mean (`mean == 1.0`) while clamping strictly to `[0.45, 1.95]`.
    let smooth_mean = env.iter().sum::<f64>() / 128.0;
    if !smooth_mean.is_finite() || smooth_mean <= 1e-9 {
        return default_post_gci_stochastic_env();
    }
    for v in &mut env {
        *v /= smooth_mean;
    }
    for _ in 0..8 {
        for v in &mut env {
            *v = v.clamp(0.45, 1.95);
        }
        let cur_mean = env.iter().sum::<f64>() / 128.0;
        let delta = 1.0 - cur_mean;
        if delta.abs() < 1e-7 {
            break;
        }
        let free_count = env
            .iter()
            .filter(|&&v| (delta > 0.0 && v < 1.95 - 1e-6) || (delta < 0.0 && v > 0.45 + 1e-6))
            .count();
        if free_count == 0 {
            break;
        }
        let step = (delta * 128.0) / (free_count as f64);
        for v in &mut env {
            if (delta > 0.0 && *v < 1.95 - 1e-6) || (delta < 0.0 && *v > 0.45 + 1e-6) {
                *v = (*v + step).clamp(0.45, 1.95);
            }
        }
    }

    let mut out = [1.0_f32; 128];
    for (dst, &v) in out.iter_mut().zip(&env) {
        *dst = v.clamp(0.45, 1.95) as f32;
    }
    out
}

/// Integrates a zero-DC 128-bin flow-derivative template cyclically, removes residual linear
/// drift, and normalizes the glottal volume-velocity pulse cleanly into `[0.0, 1.0]`.
fn integrate_derivative_to_samples(derivative: &[f32; 128]) -> Option<[f32; 128]> {
    let mut flow = [0.0_f64; 128];
    let mut acc = 0.0_f64;
    for (dst, &d) in flow.iter_mut().zip(derivative.iter()) {
        acc += f64::from(d);
        *dst = acc;
    }
    let y0 = flow[0];
    let y1 = flow[127];
    let mut f_min = f64::INFINITY;
    let mut f_max = f64::NEG_INFINITY;
    for (k, slot) in flow.iter_mut().enumerate() {
        *slot -= y0 + (y1 - y0) * ((k as f64) / 127.0);
        f_min = f_min.min(*slot);
        f_max = f_max.max(*slot);
    }
    let range = f_max - f_min;
    if !range.is_finite() || range <= 1e-6 {
        return None;
    }

    let mut samples = [0.0_f32; 128];
    for (dst, &v) in samples.iter_mut().zip(&flow) {
        *dst = ((v - f_min) / range).clamp(0.0, 1.0) as f32;
    }

    // Gentle 4-sample edge smoothing toward zero so phase wraparound is click-free.
    for k in 0..4 {
        let w = f64::midpoint(1.0, -(PI * ((k + 1) as f64) / 5.0).cos()) as f32;
        samples[k] *= w;
        samples[127 - k] *= w;
    }
    Some(samples)
}

/// Finalizes aligned normalized `QCP-WLP` flow-derivative cycles into a complete
/// [`GlottalWavetable`] with zero-DC `derivative[128]` (`min == -1.0`), exact-unit-mean
/// `stochastic_env[128]`, cyclically integrated `[0.0, 1.0]` `samples[128]`,
/// `has_derivative = true`, and `blend = 0.55`.
fn finalize_glottal_wavetable(cycles: &[[f64; 128]]) -> Option<GlottalWavetable> {
    if cycles.is_empty() {
        return None;
    }

    let inv_count = 1.0 / (cycles.len() as f64);
    let mut raw_mean = [0.0_f64; 128];
    for cyc in cycles {
        for (dst, &v) in raw_mean.iter_mut().zip(cyc.iter()) {
            *dst += v * inv_count;
        }
    }

    let stochastic_env = compute_stochastic_envelope(cycles, &raw_mean);

    // 1. Remove exact DC from mean flow-derivative template.
    let dc0 = raw_mean.iter().sum::<f64>() / 128.0;
    for v in &mut raw_mean {
        *v -= dc0;
    }

    // 2. Mild 1-pass cyclic 3-point binomial smoothing `[0.15, 0.70, 0.15]`.
    let mut smoothed = [0.0_f64; 128];
    for (k, slot) in smoothed.iter_mut().enumerate() {
        *slot = 0.15 * raw_mean[(k + 127) & 127]
            + 0.70 * raw_mean[k]
            + 0.15 * raw_mean[(k + 1) & 127];
    }

    // 3. Re-zero DC and normalize so `min(derivative) == -1.0` (clamped `-1.0..=1.25`).
    for _ in 0..2 {
        let dc = smoothed.iter().sum::<f64>() / 128.0;
        let mut min_d = 0.0_f64;
        for v in &mut smoothed {
            *v -= dc;
            min_d = min_d.min(*v);
        }
        if !min_d.is_finite() || min_d >= -1e-6 {
            return None;
        }
        let inv_neg_min = 1.0 / (-min_d);
        let mut clamped_upper = false;
        for v in &mut smoothed {
            let scaled = *v * inv_neg_min;
            if scaled > 1.25 {
                *v = 1.25;
                clamped_upper = true;
            } else {
                *v = scaled.max(-1.0);
            }
        }
        if !clamped_upper {
            break;
        }
    }

    let mut derivative = [0.0_f32; 128];
    for (dst, &v) in derivative.iter_mut().zip(&smoothed) {
        *dst = v.clamp(-1.0, 1.25) as f32;
    }
    let f32_dc = (derivative.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.0) as f32;
    for v in &mut derivative {
        *v -= f32_dc;
    }
    let f32_min = derivative.iter().copied().fold(0.0_f32, f32::min);
    if !f32_min.is_finite() || f32_min >= -1e-6 {
        return None;
    }
    let inv_f32_min = 1.0 / (-f32_min);
    for v in &mut derivative {
        *v = (*v * inv_f32_min).clamp(-1.0, 1.25);
    }

    let samples = integrate_derivative_to_samples(&derivative)?;

    Some(GlottalWavetable {
        samples,
        derivative,
        stochastic_env,
        has_derivative: true,
        blend: 0.55,
    })
}

/// Measures the normalized post-GCI glottal return-phase width (`ret_width`) of a harvested
/// flow-derivative template: the contiguous post-closure phase fraction starting at the GCI
/// negative peak where `derivative[k] < -0.20` (Fant's `Ta / T0` return-phase proxy).
fn measure_derivative_return_width(derivative: &[f32; 128]) -> f32 {
    let mut gci_bin = 0usize;
    let mut min_val = derivative[0];
    for (idx, &v) in derivative.iter().enumerate().skip(1) {
        if v < min_val {
            min_val = v;
            gci_bin = idx;
        }
    }
    if !min_val.is_finite() || min_val >= -0.20 {
        return 0.08;
    }

    let mut width_bins = 1usize;
    for step in 1..=32 {
        let idx = (gci_bin + step) & 127;
        if derivative[idx] < -0.20 {
            width_bins += 1;
        } else {
            break;
        }
    }
    (width_bins as f32) / 128.0
}

/// Estimates Fant's LF glottal waveshape parameter `Rd` in `[0.55, 2.10]` by fusing:
/// 1. `F1`-anchored high-frequency LTAS spectral tilt (`500/800 Hz` vs `3.15/4.5/6.3 kHz`) with
///    `F0`-aware formant-band compensation and harmonicity, and
/// 2. Harvested `QCP-WLP` glottal return-phase width (`ret_width`) when available.
fn estimate_glottal_rd(
    ltas_db: [f32; 8],
    mean_harm: f32,
    median_f0_hz: f32,
    wavetable: Option<&GlottalWavetable>,
) -> f32 {
    let harm = mean_harm.clamp(0.0, 1.0);
    // Anchor on 500/800 Hz (F1 energy across both male and female voices, avoiding the sub-F0
    // 250 Hz gap on female speech) against high-frequency return-phase rolloff (3.15–6.3 kHz).
    let low_mid = f32::midpoint(ltas_db[1], ltas_db[2]);
    let high_band = (ltas_db[5] + ltas_db[6] + ltas_db[7]) / 3.0;
    // Higher-pitched female/child tracts place F3/F4 directly inside 3.15–4.5 kHz, lifting raw
    // high-band energy by ~2.4 dB relative to male voices of identical glottal Rd.
    let f0_norm = ((median_f0_hz - 135.0) / 80.0).clamp(0.0, 1.0);
    let hf_tilt_db = (low_mid - high_band) + 2.4 * f0_norm;

    let rd_tilt = (0.94
        + (hf_tilt_db - 15.8) * 0.038
        + (0.82 - harm) * 0.85
        + 0.06 * f0_norm)
        .clamp(0.55, 2.10);

    if let Some(wt) = wavetable
        && wt.has_derivative
    {
        let ret_width = measure_derivative_return_width(&wt.derivative);
        let rd_ret = (0.42 + 6.5 * ret_width).clamp(0.55, 2.10);
        (0.55 * rd_tilt + 0.45 * rd_ret).clamp(0.55, 2.10)
    } else {
        rd_tilt
    }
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

fn spectral_flatness_from_powers(powers: &[f32]) -> f32 {
    if powers.is_empty() {
        return 0.0;
    }
    let log_mean = powers
        .iter()
        .map(|power| power.max(1e-20).ln())
        .sum::<f32>()
        / powers.len() as f32;
    let arithmetic_mean = powers.iter().sum::<f32>() / powers.len() as f32;
    (log_mean.exp() / arithmetic_mean.max(1e-20)).clamp(0.0, 1.0)
}

fn frame_spectral_flatness(
    frame: &[f32],
    sample_rate: f32,
    low_hz: f32,
    high_hz: f32,
    bins: usize,
) -> f32 {
    if frame.len() < 16 || bins < 2 || sample_rate <= 0.0 {
        return 0.0;
    }
    let samples: Vec<f64> = frame.iter().map(|sample| f64::from(*sample)).collect();
    let powers: Vec<f32> = (0..bins)
        .map(|index| {
            let fraction = index as f32 / (bins - 1) as f32;
            let frequency = low_hz + (high_hz - low_hz) * fraction;
            goertzel_power(&samples, f64::from(sample_rate), f64::from(frequency)) as f32
        })
        .collect();
    spectral_flatness_from_powers(&powers)
}

fn zero_crossing_rate_hz(frame: &[f32], sample_rate: f32) -> f32 {
    if frame.len() < 2 || sample_rate <= 0.0 {
        return 0.0;
    }
    let mean = frame.iter().map(|sample| f64::from(*sample)).sum::<f64>() / frame.len() as f64;
    let mut crossings = 0usize;
    let mut previous = f64::from(frame[0]) - mean;
    for sample in &frame[1..] {
        let current = f64::from(*sample) - mean;
        if (current >= 0.0 && previous < 0.0) || (current < 0.0 && previous >= 0.0) {
            crossings += 1;
        }
        previous = current;
    }
    crossings as f32 * sample_rate / (2.0 * (frame.len() - 1) as f32)
}

/// Computes autocorrelation LPC coefficients `A(z) = 1 + sum_{k=1..=order} a[k] z^{-k}`
/// (`order <= MAX_LPC_ORDER`).
fn compute_lpc_coeffs(windowed: &[f64], order: usize) -> Option<[f64; MAX_LPC_ORDER + 1]> {
    let n = windowed.len();
    if order == 0 || order > MAX_LPC_ORDER || n <= order {
        return None;
    }
    let mut r = [0.0_f64; MAX_LPC_ORDER + 1];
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

    let mut a = [0.0_f64; MAX_LPC_ORDER + 1];
    let mut a_prev = [0.0_f64; MAX_LPC_ORDER + 1];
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

/// Writes sibilant identity from measured tables. Vowel identity is applied by the vowel table.
pub fn apply_measured_identity(
    profile: &mut SpeakerProfile,
    _vowels: &SpeakerVowelTable,
    consonants: &SpeakerConsonantTable,
) {
    if let Some(sibilant) = consonants
        .get(Phoneme::S)
        .or_else(|| consonants.get(Phoneme::Sh))
    {
        // Anatomy identity stays on the old 7.6 kHz scale. The stored consonant
        // peak itself may sit higher and is applied while speaking.
        let identity_peak = sibilant.peak_hz.clamp(1_600.0, 7_600.0);
        profile.anatomy.sibilant_sharpness =
            ((identity_peak - 6_000.0) / 1_800.0).clamp(-1.0, 1.0);
        profile.anatomy.incisor_gap_mm =
            (2.4 - (identity_peak - 4_500.0) / 2_500.0).clamp(0.5, 4.0);
    }
    profile.anatomy.clamp_dna();
}

fn voiced_runs(voiced: &[(usize, f32)]) -> Vec<&[(usize, f32)]> {
    let mut runs = Vec::new();
    let mut start = 0usize;
    while start < voiced.len() {
        let mut end = start + 1;
        while end < voiced.len() && voiced[end].0 <= voiced[end - 1].0.saturating_add(3) {
            end += 1;
        }
        runs.push(&voiced[start..end]);
        start = end;
    }
    runs
}

fn estimate_declination_slope(voiced: &[(usize, f32)], fallback: f32) -> f32 {
    let mut drops = Vec::new();
    for run in voiced_runs(voiced) {
        if run.len() < 28 {
            continue;
        }
        let third = (run.len() / 3).max(1);
        let mut early: Vec<f32> = run[..third].iter().map(|frame| frame.1).collect();
        let mut late: Vec<f32> = run[run.len() - third..].iter().map(|frame| frame.1).collect();
        if let (Some(start_hz), Some(end_hz)) = (median(&mut early), median(&mut late)) {
            if start_hz > 50.0 && end_hz > 50.0 && end_hz <= start_hz * 1.02 {
                drops.push(12.0 * (start_hz / end_hz).log2());
            }
        }
    }
    median(&mut drops)
        .map(|drop_st| (drop_st / 2.4).clamp(0.4, 1.8))
        .unwrap_or(fallback)
}

fn estimate_accent_peak_alignment(voiced: &[(usize, f32)], fallback: f32) -> f32 {
    let mut positions = Vec::new();
    for run in voiced_runs(voiced) {
        if run.len() < 16 {
            continue;
        }
        let mut peak_at = 0usize;
        let mut peak_hz = 0.0_f32;
        for (index, frame) in run.iter().enumerate() {
            if frame.1 > peak_hz {
                peak_hz = frame.1;
                peak_at = index;
            }
        }
        positions.push(peak_at as f32 / (run.len() - 1) as f32);
    }
    median(&mut positions)
        .map(|position| ((position - 0.45) * 2.2).clamp(-1.0, 1.0))
        .unwrap_or(fallback)
}

fn estimate_tempo_elasticity(
    frame_rms: &[f32],
    threshold: f32,
    hop_s: f32,
    fallback: f32,
) -> f32 {
    if frame_rms.len() < 12 || hop_s <= 0.0 {
        return fallback;
    }
    let silence_frames = (0.350 / hop_s).ceil() as usize;
    let mut segments = Vec::new();
    let mut segment_start = 0usize;
    let mut index = 0usize;
    while index < frame_rms.len() {
        if frame_rms[index] >= threshold {
            index += 1;
            continue;
        }
        let silence_start = index;
        while index < frame_rms.len() && frame_rms[index] < threshold {
            index += 1;
        }
        if index - silence_start >= silence_frames {
            if silence_start > segment_start {
                segments.push(&frame_rms[segment_start..silence_start]);
            }
            segment_start = index;
        }
    }
    if segment_start < frame_rms.len() {
        segments.push(&frame_rms[segment_start..]);
    }
    if segments.len() > 1 {
        let estimates: Vec<f32> = segments
            .into_iter()
            .map(|segment| estimate_tempo_segment(segment, threshold, hop_s, fallback))
            .filter(|estimate| *estimate != fallback)
            .collect();
        return median(&mut estimates.clone()).unwrap_or(fallback);
    }
    estimate_tempo_segment(frame_rms, threshold, hop_s, fallback)
}

fn estimate_tempo_segment(frame_rms: &[f32], threshold: f32, hop_s: f32, fallback: f32) -> f32 {
    if frame_rms.len() < 12 {
        return fallback;
    }
    let mut smooth = vec![0.0_f32; frame_rms.len()];
    for (index, slot) in smooth.iter_mut().enumerate() {
        let lo = index.saturating_sub(2);
        let hi = (index + 3).min(frame_rms.len());
        *slot = frame_rms[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
    }
    let min_gap = ((0.11 / hop_s).round() as usize).max(3);
    let mut last_peak: Option<usize> = None;
    let mut intervals = Vec::new();
    for index in 1..(smooth.len() - 1) {
        if smooth[index] < threshold {
            continue;
        }
        if smooth[index] > smooth[index - 1] && smooth[index] >= smooth[index + 1] {
            let far_enough = last_peak.is_none_or(|peak| index - peak >= min_gap);
            if far_enough {
                if let Some(peak) = last_peak {
                    intervals.push((index - peak) as f32 * hop_s);
                }
                last_peak = Some(index);
            }
        }
    }
    if intervals.len() < 4 {
        return fallback;
    }
    let mean = intervals.iter().sum::<f32>() / intervals.len() as f32;
    if mean <= 1e-4 {
        return fallback;
    }
    let variance = intervals
        .iter()
        .map(|interval| {
            let delta = interval - mean;
            delta * delta
        })
        .sum::<f32>()
        / intervals.len() as f32;
    let cv = variance.sqrt() / mean;
    (0.35 + cv).clamp(0.0, 1.0)
}

fn estimate_vocal_effort(rms_voiced: &[f32], max_rms: f32, fallback: f32) -> f32 {
    let mut values = rms_voiced.to_vec();
    let Some(median_rms) = median(&mut values) else {
        return fallback;
    };
    (0.34 + (median_rms / max_rms.max(1e-6)) * 0.55).clamp(0.28, 0.82)
}

fn estimate_breath_intake_level(
    frame_rms: &[f32],
    vad_threshold: f32,
    voiced_median: f32,
    fallback: f32,
    samples: &[f32],
    frame_len: usize,
    hop_len: usize,
    sample_rate: f32,
) -> f32 {
    if voiced_median <= 1e-6 {
        return fallback;
    }
    let floor = vad_threshold * 0.25;
    let mut candidates = Vec::new();
    for (index, &rms) in frame_rms.iter().enumerate() {
        if rms <= floor || rms >= vad_threshold {
            candidates.push(None);
            continue;
        }
        let start = index * hop_len;
        let Some(frame) = samples.get(start..start.saturating_add(frame_len)) else {
            candidates.push(None);
            continue;
        };
        let flatness = frame_spectral_flatness(frame, sample_rate, 300.0, 7_000.0, 12);
        candidates.push((flatness >= 0.12).then_some(rms));
    }

    let mut breaths = Vec::new();
    let stationary_frames = (0.350 * sample_rate / hop_len as f32).ceil() as usize;
    let mut index = 0usize;
    while index < candidates.len() {
        if candidates[index].is_none() {
            index += 1;
            continue;
        }
        let start = index;
        while index < candidates.len() && candidates[index].is_some() {
            index += 1;
        }
        let run: Vec<f32> = candidates[start..index].iter().flatten().copied().collect();
        let mean = run.iter().sum::<f32>() / run.len() as f32;
        let variance = run
            .iter()
            .map(|rms| (rms - mean).powi(2))
            .sum::<f32>()
            / run.len() as f32;
        if run.len() < stationary_frames || mean <= 1e-8 || variance.sqrt() / mean >= 0.08 {
            breaths.extend(run);
        }
    }
    if breaths.len() < 4 {
        return fallback;
    }
    let Some(breath_rms) = median(&mut breaths) else {
        return fallback;
    };
    (breath_rms / voiced_median * 1.8).clamp(0.08, 0.85)
}

/// Estimates speaking rate from syllable-like energy peaks.
///
/// This peak counter reads about `6.2` voiced peaks per second on neutral synthesis,
/// so that value maps to speaking-rate `1.0`.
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
    (syllables_per_sec / 6.2).clamp(0.62, 1.45)
}

/// Estimates a speaker voice-onset-time scale from unvoiced bursts before voicing.
///
/// Returns `1.0` when the recording has too few clear stop releases. `1.0` means a
/// median onset near 50 ms.
#[must_use]
pub fn measure_speaker_vot_scale(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.len() < 512 || sample_rate < 8_000 {
        return 1.0;
    }
    let sr = sample_rate as f32;
    let frame_len = ((sr * 0.020).round() as usize).clamp(128, 2048);
    let hop_len = ((sr * 0.005).round() as usize).max(16);
    let hop_s = hop_len as f32 / sr;
    let mut rms = Vec::new();
    let mut voiced = Vec::new();
    let mut start = 0usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        rms.push(compute_rms(frame));
        voiced.push(
            estimate_pitch_yin(frame, sr, 60.0, 420.0)
                .is_some_and(|(_, aperiodicity)| aperiodicity < 0.42),
        );
        start += hop_len;
    }
    if rms.len() < 8 {
        return 1.0;
    }
    let peak = rms.iter().copied().fold(0.0_f32, f32::max).max(1e-6);
    let threshold = peak * 0.08;
    let mut onsets = Vec::new();
    for index in 1..voiced.len() {
        if !voiced[index] || voiced[index - 1] {
            continue;
        }
        let mut back = index;
        while back > 0 && !voiced[back - 1] && rms[back - 1] >= threshold * 0.55 {
            back -= 1;
            if index - back > 24 {
                break;
            }
        }
        let dur = (index - back) as f32 * hop_s;
        let closure_frames = (0.025 / hop_s).ceil() as usize;
        let mut closure_start = back;
        while closure_start > 0 && rms[closure_start - 1] < threshold * 0.15 {
            closure_start -= 1;
        }
        let has_closure = back.saturating_sub(closure_start) >= closure_frames;
        let burst_jump = back > 0 && rms[back] >= rms[back - 1] * 4.0;
        let burst_frame = (back * hop_len).min(samples.len());
        let burst_end = burst_frame.saturating_add(frame_len).min(samples.len());
        let burst_peak = samples[burst_frame..burst_end]
            .iter()
            .fold(0.0_f32, |max, sample| max.max(sample.abs()));
        let impulsive_burst = rms[back] > 1e-6 && burst_peak / rms[back] >= 3.5;
        if has_closure && burst_jump && impulsive_burst && (0.020..=0.120).contains(&dur) {
            onsets.push(dur);
        }
    }
    let Some(median_vot) = median(&mut onsets) else {
        return 1.0;
    };
    if onsets.len() < 3 {
        return 1.0;
    }
    (median_vot / 0.050).clamp(0.65, 1.55)
}

/// Measures the median internal pause in reference audio, in seconds.
///
/// Leading and trailing silence are ignored. Returns `0.0` when the recording has
/// no clear internal pause.
#[must_use]
pub fn measure_speaker_pause_s(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.len() < 256 || sample_rate < 8_000 {
        return 0.0;
    }
    let sr = sample_rate as f32;
    let frame_len = ((sr * 0.032).round() as usize).clamp(128, 2048);
    let hop_len = ((sr * 0.010).round() as usize).max(32);
    let mut rms = Vec::new();
    let mut pos = 0usize;
    while pos + frame_len <= samples.len() {
        rms.push(compute_rms(&samples[pos..pos + frame_len]));
        pos += hop_len;
    }
    if rms.len() < 8 {
        return 0.0;
    }
    let peak = rms.iter().copied().fold(0.0_f32, f32::max).max(1e-6);
    let threshold = peak * 0.06;
    let hop_s = hop_len as f32 / sr;
    let mut gaps = Vec::new();
    let mut index = 0usize;
    let mut seen_speech = false;
    while index < rms.len() {
        if rms[index] >= threshold {
            seen_speech = true;
            index += 1;
            continue;
        }
        let start = index;
        while index < rms.len() && rms[index] < threshold {
            index += 1;
        }
        let gap_s = (index - start) as f32 * hop_s;
        if seen_speech && index < rms.len() && (0.060..=0.700).contains(&gap_s) {
            gaps.push(gap_s);
        }
    }
    median(&mut gaps).unwrap_or(0.0)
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

/// Estimates `[F1, F2, F3]` in Hz via sample-rate-adapted autocorrelation LPC (Levinson–Durbin,
/// `order = 18` at `16 kHz` or `14` at `<= 13.5 kHz`) followed by Durand–Kerner root extraction
/// so closely spaced formants (such as `F1`/`F2` in `/a/` and `/u/`) resolve cleanly.
#[cfg(test)]
pub(crate) fn estimate_formants_lpc(frame: &[f32], sr: f32) -> Option<[f32; 3]> {
    let order = if sr > 13_500.0 { 18 } else { 14 };
    estimate_formants_lpc_with_order_f4(frame, sr, order, 220.0).map(|(f123, _)| f123)
}

/// Estimates `[F1, F2, F3]` in Hz using Quasi-Closed-Phase Weighted Linear Prediction
/// (`QCP-WLP`) when a valid fundamental frequency `f0_hz` is available, automatically falling back
/// to stabilized autocorrelation LPC if QCP fails stability checks or yields incomplete formants.
pub(crate) fn estimate_formants_qcp(
    frame: &[f32],
    sr: f32,
    f0_hz: Option<f32>,
    order: usize,
    min_f1_hz: f32,
) -> Option<[f32; 3]> {
    let eff_order = if sr > 13_500.0 && order <= 14 {
        lpc_order_for_f0(f0_hz.unwrap_or(120.0), sr)
    } else {
        order
    };
    estimate_formants_qcp_with_f4(frame, sr, f0_hz, eff_order, min_f1_hz).map(|(f123, _)| f123)
}

/// Estimates `([F1, F2, F3], Option<F4>)` in Hz using `QCP-WLP` (supporting orders up to
/// [`MAX_LPC_ORDER`]) with graceful autocorrelation LPC fallback.
fn estimate_formants_qcp_with_f4(
    frame: &[f32],
    sr: f32,
    f0_hz: Option<f32>,
    order: usize,
    min_f1_hz: f32,
) -> Option<([f32; 3], Option<f32>)> {
    estimate_formants_qcp_with_f4_and_bandwidths(frame, sr, f0_hz, order, min_f1_hz)
        .map(|(f123, f4, _)| (f123, f4))
}

fn estimate_formants_qcp_with_f4_and_bandwidths(
    frame: &[f32],
    sr: f32,
    f0_hz: Option<f32>,
    order: usize,
    min_f1_hz: f32,
) -> Option<([f32; 3], Option<f32>, [f32; 4])> {
    let order = order.clamp(6, MAX_LPC_ORDER);
    let n = frame.len();
    if n <= order + 4 {
        return None;
    }

    if let Some(f0) = f0_hz
        && f0.is_finite()
        && (50.0..=500.0).contains(&f0)
    {
        let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / (n as f64);
        let centered: Vec<f64> = frame.iter().map(|&s| f64::from(s) - mean).collect();
        let n_minus_1 = (n - 1) as f64;
        let pre_emphasis = 0.97_f64;
        let shelf_pole = (-TAU * 1050.0 / f64::from(sr)).exp().clamp(0.0, 0.85);

        let mut pre_flat = vec![0.0_f32; n];
        let mut windowed = vec![0.0_f64; n];
        let mut prev_cur = 0.0_f64;
        let mut prev_shelf = 0.0_f64;
        let mut prev_pre_in = 0.0_f64;
        for i in 0..n {
            let cur = centered[i];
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
            pre_flat[i] = pre as f32;
            let win = 0.54 - 0.46 * (TAU * (i as f64) / n_minus_1).cos();
            windowed[i] = pre * win;
        }

        if let Some(a_init) = compute_lpc_coeffs(&windowed, order) {
            let (init_res, _) =
                run_inverse_filter_and_integrate(&centered, &a_init[..=order], sr);
            let period = sr / f0;
            let gcis = detect_frame_gci_positions(&init_res, order, period);
            if !gcis.is_empty() {
                let weights = build_ame_weights(n, &gcis, period, 0.38, 0.08, 0.002);
                if let Some(a_qcp) = compute_qcp_lpc_coeffs(&pre_flat, &weights, order) {
                    let coeffs_f64: Vec<f64> =
                        a_qcp[1..=order].iter().map(|&c| f64::from(c)).collect();
                    let mut roots = [(0.0_f64, 0.0_f64); MAX_LPC_ORDER];
                    find_monic_roots(&coeffs_f64, &mut roots[..order]);
                    if let Some(formants) =
                        select_formants4_with_bandwidths_from_roots(&roots[..order], sr, min_f1_hz)
                    {
                        return Some(formants);
                    }
                }
            }
        }
    }

    estimate_formants_lpc_with_order_and_bandwidths(frame, sr, order, min_f1_hz)
}

/// Estimates `([F1, F2, F3], Option<F4>)` in Hz via `order`-th-order autocorrelation LPC
/// (`order <= MAX_LPC_ORDER`), rejecting poles below `min_f1_hz` (such as fundamental `F0`
/// locking on high-pitched voices) and enforcing physical `[F1, F2, F3, F4]` band separation.
fn estimate_formants_lpc_with_order_f4(
    frame: &[f32],
    sr: f32,
    order: usize,
    min_f1_hz: f32,
) -> Option<([f32; 3], Option<f32>)> {
    estimate_formants_lpc_with_order_and_bandwidths(frame, sr, order, min_f1_hz)
        .map(|(f123, f4, _)| (f123, f4))
}

fn estimate_formants_lpc_with_order_and_bandwidths(
    frame: &[f32],
    sr: f32,
    order: usize,
    min_f1_hz: f32,
) -> Option<([f32; 3], Option<f32>, [f32; 4])> {
    let order = order.clamp(6, MAX_LPC_ORDER);
    let n = frame.len();
    if n <= order + 4 {
        return None;
    }

    // Remove DC offset, apply low-frequency tilt flattening (canceling residual -6 dB/oct
    // below ~1.1 kHz from lip radiation) plus standard pre-emphasis and Hamming window.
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

    let a = compute_lpc_coeffs(&windowed, order)?;

    // Find roots of the monic polynomial z^p + a[1] z^{p-1} + ... + a[p] using Durand–Kerner.
    let mut roots = [(0.0_f64, 0.0_f64); MAX_LPC_ORDER];
    find_monic_roots(&a[1..=order], &mut roots[..order]);

    select_formants4_with_bandwidths_from_roots(&roots[..order], sr, min_f1_hz)
}

/// Extracts `([F1, F2, F3], Option<F4>)` in Hz from complex LPC roots, merging split poles,
/// preferring crisp vocal-tract resonances (`bw < 550 Hz`) over broad tilt poles, and tracking
/// female/child `F3` up to `3800 Hz` and `F4` up to `4750 Hz`.
fn select_formants4_with_bandwidths_from_roots(
    roots: &[(f64, f64)],
    sr: f32,
    min_f1_hz: f32,
) -> Option<([f32; 3], Option<f32>, [f32; 4])> {
    let sr_f64 = f64::from(sr);
    let max_freq = (0.48 * sr).min(5_200.0);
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
        if (min_f1_hz..=max_freq).contains(&freq) && bandwidth < 1050.0 {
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

    // Prefer genuine sharp formant poles (`bw < 550 Hz`) so broad spectral-tilt poles cannot
    // steal `F2` or `F3`, falling back to `< 1050 Hz` only on heavily damped frames.
    let sharp_poles: Vec<(f32, f32)> = poles
        .iter()
        .copied()
        .filter(|&(_, bw)| bw < 550.0)
        .collect();
    let [p1, p2, p3] = pick_formant_poles(&sharp_poles, min_f1_hz)
        .or_else(|| pick_formant_poles(&poles, min_f1_hz))?;
    let [f1, f2, f3] = [p1.0, p2.0, p3.0];

    let f4_min = (f3 + 320.0).max(2850.0);
    let f4_pole = poles
        .iter()
        .find(|&&(f, bw)| {
            bw < 700.0
                && (f4_min..=4750.0).contains(&f)
                && f >= f3 * 1.15
                && f <= f3 * 1.75
        })
        .copied();
    let f4 = f4_pole.map(|(freq, _)| freq);
    let bandwidths = [p1.1, p2.1, p3.1, f4_pole.map_or(0.0, |(_, bw)| bw)];

    Some(([f1, f2, f3], f4, bandwidths))
}

fn pick_formant_poles(
    poles: &[(f32, f32)],
    min_f1_hz: f32,
) -> Option<[(f32, f32); 3]> {
    let p1 = poles
        .iter()
        .find(|&&(f, _)| (min_f1_hz..=1150.0).contains(&f))
        .copied()?;
    let f2_min = (p1.0 + 220.0).max(650.0);
    let p2 = poles
        .iter()
        .find(|&&(f, _)| (f2_min..=3150.0).contains(&f))
        .copied()?;
    let f3_min = (p2.0 + 280.0).max(1850.0);
    let p3 = poles
        .iter()
        .find(|&&(f, _)| (f3_min..=3800.0).contains(&f))
        .copied()?;
    Some([p1, p2, p3])
}

/// Finds all complex roots of the monic polynomial `z^p + a[1] z^{p-1} + ... + a[p]`
/// via Gauss–Seidel Durand–Kerner iteration (supports up to `p = MAX_LPC_ORDER`).
fn find_monic_roots(coeffs: &[f64], roots: &mut [(f64, f64)]) {
    let p = coeffs.len();
    for (k, slot) in roots.iter_mut().enumerate() {
        let angle = TAU * (k as f64) / (p as f64) + 0.123_456;
        *slot = (0.85 * angle.cos(), 0.85 * angle.sin());
    }
    for _ in 0..64 {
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
            if !qr.is_finite() || !qi.is_finite() {
                continue;
            }
            roots[i] = (zr - qr, zi - qi);
            max_delta = max_delta.max(qr.hypot(qi));
        }
        if max_delta < 1e-8 {
            break;
        }
    }
}

/// Boxcar downsampling of mono audio to `target_sr` if `src_sr > target_sr`.
pub(crate) fn downsample_linear(samples: &[f32], src_sr: f32, target_sr: f32) -> (Vec<f32>, f32) {
    if src_sr <= target_sr * 1.05 {
        return (samples.to_vec(), src_sr);
    }
    // f32 cannot represent every sample index past 2^24, so use f64 for long input buffers.
    let ratio = f64::from(src_sr) / f64::from(target_sr);
    let window = (ratio.ceil() as usize).max(1);
    let out_len = ((samples.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = ((i as f64) * ratio) as usize;
        if start >= samples.len() {
            break;
        }
        let end = (start + window).min(samples.len());
        let avg = samples[start..end].iter().sum::<f32>() / ((end - start).max(1) as f32);
        out.push(avg);
    }
    (out, target_sr)
}

/// Zero-phase Blackman-windowed sinc low-pass resampling before LPC decimation.
fn downsample_lpc_antialiased(
    samples: &[f32],
    src_sr: f32,
    target_sr: f32,
) -> (Vec<f32>, f32) {
    if src_sr <= target_sr {
        return (samples.to_vec(), src_sr);
    }
    let ratio = f64::from(src_sr) / f64::from(target_sr);
    let out_len = ((samples.len() as f64) / ratio).floor() as usize;
    let cutoff = 0.42 * f64::from(target_sr) / f64::from(src_sr);
    const HALF_TAPS: isize = 48;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = i as f64 * ratio;
        let center_index = center.floor() as isize;
        let frac = center - center_index as f64;
        let mut weighted = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for tap in -HALF_TAPS..=HALF_TAPS {
            let offset = tap as f64 - frac;
            let window_pos = offset / (HALF_TAPS as f64 + 1.0);
            let window = 0.42
                + 0.5 * (std::f64::consts::PI * window_pos).cos()
                + 0.08 * (TAU * window_pos).cos();
            let arg = TAU * cutoff * offset;
            let sinc = if arg.abs() < 1e-12 {
                1.0
            } else {
                arg.sin() / arg
            };
            let weight = 2.0 * cutoff * sinc * window;
            let sample_index = center_index + tap;
            if let Ok(index) = usize::try_from(sample_index)
                && let Some(&sample) = samples.get(index)
            {
                weighted += f64::from(sample) * weight;
                weight_sum += weight;
            }
        }
        out.push(if weight_sum.abs() > 1e-12 {
            (weighted / weight_sum) as f32
        } else {
            0.0
        });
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

/// Measures fricative noise peaks from reference audio for storage in a speaker profile.
#[must_use]
pub fn measure_speaker_consonants(samples: &[f32], sample_rate: u32) -> SpeakerConsonantTable {
    let mut table = SpeakerConsonantTable::empty();
    if samples.len() < 512 || sample_rate < 8_000 {
        return table;
    }
    let sr = sample_rate as f32;
    let frame_len = ((sr * 0.024).round() as usize).clamp(256, 2048);
    let hop_len = ((sr * 0.010).round() as usize).max(64);
    // 1.6–12.0 kHz. Bands above the recording's usable Nyquist are skipped below,
    // so 16 kHz references stay unchanged and 44.1/48 kHz references keep sibilant peaks.
    let bands: Vec<f32> = (0..27).map(|step| 1_600.0 + step as f32 * 400.0).collect();
    let mut peaks: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut centroids: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut observations = Vec::new();
    let max_rms = {
        let mut peak = 1e-6_f32;
        let mut start = 0usize;
        while start + frame_len <= samples.len() {
            peak = peak.max(compute_rms(&samples[start..start + frame_len]));
            start += hop_len;
        }
        peak
    };

    let mut start = 0usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        let rms = compute_rms(frame);
        let mut observation = None;
        if rms > max_rms * 0.08 {
            let voiced = estimate_pitch_yin(frame, sr, 60.0, 420.0)
                .is_some_and(|(_, aperiodicity)| aperiodicity < 0.38);
            let windowed: Vec<f64> = frame.iter().map(|&sample| f64::from(sample)).collect();
            let mut weighted = 0.0_f32;
            let mut total = 0.0_f32;
            let mut peak_hz = bands[0];
            let mut peak_power = 0.0_f32;
            let mut powers = Vec::new();
            for &freq in &bands {
                if freq >= sr * 0.45 {
                    continue;
                }
                let power = goertzel_power(&windowed, f64::from(sr), f64::from(freq)) as f32;
                powers.push(power);
                weighted += power * freq;
                total += power;
                if power > peak_power {
                    peak_power = power;
                    peak_hz = freq;
                }
            }
            if total > 1e-8 {
                let centroid = weighted / total;
                let flatness = spectral_flatness_from_powers(&powers);
                let zcr_hz = zero_crossing_rate_hz(frame, sr);
                // A high sibilant peak stays measurable even when YIN reports a weak pitch.
                let sibilant_like = peak_hz >= 5_200.0 && centroid >= 4_600.0;
                if (!voiced || sibilant_like) && flatness >= 0.04 && zcr_hz >= 1_200.0 {
                    let slot = if sibilant_like {
                        Some(0)
                    } else if (2_400.0..5_200.0).contains(&peak_hz) && centroid >= 2_600.0 {
                        Some(1)
                    } else if centroid < 3_400.0 {
                        Some(2)
                    } else if centroid < 4_600.0 {
                        Some(3)
                    } else {
                        None
                    };
                    if let Some(slot) = slot {
                        observation = Some((slot, peak_hz, centroid));
                    }
                }
            }
        }
        observations.push(observation);
        start += hop_len;
    }

    let min_run = (0.040 * sr / hop_len as f32).ceil() as usize;
    let mut index = 0usize;
    while index < observations.len() {
        let Some((slot, _, _)) = observations[index] else {
            index += 1;
            continue;
        };
        let run_start = index;
        while index < observations.len()
            && observations[index].is_some_and(|observation| observation.0 == slot)
        {
            index += 1;
        }
        if index - run_start >= min_run {
            for observation in observations[run_start..index].iter().flatten() {
                peaks[slot].push(observation.1);
                centroids[slot].push(observation.2);
            }
        }
    }

    let phonemes = [
        Phoneme::S,
        Phoneme::Sh,
        Phoneme::F,
        Phoneme::Th,
    ];
    for (index, phoneme) in phonemes.into_iter().enumerate() {
        if peaks[index].len() < 4 {
            continue;
        }
        let frames = peaks[index].len().min(u16::MAX as usize) as u16;
        let (Some(peak), Some(centroid)) = (median(&mut peaks[index]), median(&mut centroids[index]))
        else {
            continue;
        };
        table.set(
            phoneme,
            SpeakerConsonant {
                peak_hz: peak,
                centroid_hz: centroid,
                frames,
            },
        );
    }
    table
}

/// Measures steady vowel formants from reference audio for storage in a speaker profile.
///
/// The source language selects the vowel inventory used to bucket stable three-hop observations.
#[must_use]
pub fn measure_speaker_vowels(
    samples: &[f32],
    sample_rate: u32,
    source_language: SourceLanguage,
) -> SpeakerVowelTable {
    let mut table = SpeakerVowelTable::empty();
    if samples.len() < 256 || sample_rate < 8_000 {
        return table;
    }
    let sr = sample_rate as f32;
    let (lpc_audio, lpc_sr) = downsample_lpc_antialiased(samples, sr, LPC_TARGET_SR);
    if sr > LPC_TARGET_SR
        && compute_rms(&lpc_audio) < compute_rms(samples) * 0.01
    {
        return table;
    }
    let frame_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let hop_len = ((lpc_sr * 0.010).round() as usize).max(32);
    if lpc_audio.len() < frame_len {
        return table;
    }

    let mut observations: Vec<Option<([f32; 4], [f32; 4])>> = Vec::new();
    let mut f3_vals = Vec::new();
    let mut start = 0usize;
    while start + frame_len <= lpc_audio.len() {
        let frame = &lpc_audio[start..start + frame_len];
        let observation = if let Some((f0, aperiodicity)) =
            estimate_pitch_yin(frame, lpc_sr, 60.0, 420.0)
            && aperiodicity < 0.45
        {
            let order = lpc_order_for_f0(f0, lpc_sr);
            let min_f1 = (f0 * 1.15).clamp(220.0, 340.0);
            if let Some(([f1, f2, f3], f4_opt, bandwidths)) =
                estimate_formants_qcp_with_f4_and_bandwidths(
                    frame,
                    lpc_sr,
                    Some(f0),
                    order,
                    min_f1,
                )
            {
                let f4 = f4_opt
                    .filter(|hz| *hz > f3 + 250.0 && (2_700.0..=4_300.0).contains(hz))
                    .unwrap_or(0.0);
                f3_vals.push(f3);
                Some(([f1, f2, f3, f4], bandwidths))
            } else {
                None
            }
        } else {
            None
        };
        observations.push(observation);
        start += hop_len;
    }
    let Some(median_f3) = median(&mut f3_vals) else {
        return table;
    };
    let reference_f3 = if source_language == SourceLanguage::Ukrainian {
        2_600.0
    } else {
        2_500.0
    };
    let tract_scale = (median_f3 / reference_f3).clamp(0.72, 1.45);

    let inventory = vowel_inventory(source_language);
    let mut buckets: [Vec<([f32; 4], [f32; 4])>; 12] = std::array::from_fn(|_| Vec::new());
    for window in observations.windows(3) {
        let (Some((previous, _)), Some((current, current_bw)), Some((next, _))) =
            (window[0], window[1], window[2])
        else {
            continue;
        };
        if !stable_formant_triplet(previous, current, next) {
            continue;
        }
        let mut best = None;
        let mut best_dist = f32::MAX;
        for &(phoneme, canon) in &inventory {
            let Some(index) = SPEAKER_VOWELS.iter().position(|&slot| slot == phoneme) else {
                continue;
            };
            let dist = vowel_distance(current, canon, tract_scale);
            if dist < best_dist {
                best_dist = dist;
                best = Some(index);
            }
        }
        if best_dist <= 0.11
            && let Some(index) = best
        {
            buckets[index].push((current, current_bw));
        }
    }

    for (index, phoneme) in SPEAKER_VOWELS.iter().copied().enumerate() {
        if buckets[index].len() < 4 {
            continue;
        }
        let mut f1 = Vec::with_capacity(buckets[index].len());
        let mut f2 = Vec::with_capacity(buckets[index].len());
        let mut f3 = Vec::with_capacity(buckets[index].len());
        let mut f4 = Vec::with_capacity(buckets[index].len());
        let mut b1 = Vec::with_capacity(buckets[index].len());
        let mut b2 = Vec::with_capacity(buckets[index].len());
        let mut b3 = Vec::with_capacity(buckets[index].len());
        let mut b4 = Vec::with_capacity(buckets[index].len());
        for (formants, bandwidths) in &buckets[index] {
            f1.push(formants[0]);
            f2.push(formants[1]);
            f3.push(formants[2]);
            b1.push(bandwidths[0]);
            b2.push(bandwidths[1]);
            b3.push(bandwidths[2]);
            if formants[3] > 80.0 {
                f4.push(formants[3]);
                b4.push(bandwidths[3]);
            }
        }
        let (Some(m1), Some(m2), Some(m3)) = (median(&mut f1), median(&mut f2), median(&mut f3))
        else {
            continue;
        };
        let m4 = if f4.len() >= 4 {
            median(&mut f4).unwrap_or(0.0)
        } else {
            0.0
        };
        let mb1 = median(&mut b1).unwrap_or(0.0);
        let mb2 = median(&mut b2).unwrap_or(0.0);
        let mb3 = median(&mut b3).unwrap_or(0.0);
        let mb4 = if b4.len() >= 4 {
            median(&mut b4).unwrap_or(0.0)
        } else {
            0.0
        };
        table.set(
            phoneme,
            SpeakerVowel {
                f_hz: [m1, m2, m3, m4],
                b_hz: [mb1, mb2, mb3, mb4],
                frames: buckets[index].len().min(u16::MAX as usize) as u16,
            },
        );
    }
    table
}

fn vowel_inventory(source_language: SourceLanguage) -> Vec<(Phoneme, [f32; 4])> {
    match source_language {
        SourceLanguage::English | SourceLanguage::LanguageAgnostic => SPEAKER_VOWELS
            .iter()
            .copied()
            .map(|phoneme| (phoneme, canonical_vowel_hz(phoneme)))
            .collect(),
        SourceLanguage::Ukrainian => vec![
            (Phoneme::Ee, [300.0, 2_500.0, 3_200.0, 4_100.0]),
            (Phoneme::Ih, [420.0, 1_900.0, 2_600.0, 3_500.0]),
            (Phoneme::Eh, [550.0, 1_800.0, 2_600.0, 3_500.0]),
            (Phoneme::Ah, [750.0, 1_200.0, 2_500.0, 3_400.0]),
            (Phoneme::Aw, [570.0, 950.0, 2_500.0, 3_400.0]),
            (Phoneme::Oo, [350.0, 900.0, 2_300.0, 3_300.0]),
        ],
    }
}

fn stable_formant_pair(a: [f32; 4], b: [f32; 4]) -> bool {
    (a[0] - b[0]).abs() <= 45.0 && (a[1] - b[1]).abs() <= 90.0
}

fn stable_formant_triplet(previous: [f32; 4], current: [f32; 4], next: [f32; 4]) -> bool {
    stable_formant_pair(previous, current) && stable_formant_pair(current, next)
}

fn canonical_vowel_hz(phoneme: Phoneme) -> [f32; 4] {
    match phoneme {
        Phoneme::Ah => [730.0, 1090.0, 2440.0, 3400.0],
        Phoneme::Ae => [660.0, 1720.0, 2410.0, 3400.0],
        Phoneme::Ee => [270.0, 2290.0, 3010.0, 3600.0],
        Phoneme::Ih => [390.0, 1990.0, 2550.0, 3500.0],
        Phoneme::Eh => [530.0, 1840.0, 2480.0, 3500.0],
        Phoneme::Uh => [640.0, 1190.0, 2390.0, 3400.0],
        Phoneme::Oo => [300.0, 870.0, 2240.0, 3300.0],
        Phoneme::Uu => [440.0, 1020.0, 2240.0, 3300.0],
        Phoneme::Oh => [480.0, 900.0, 2400.0, 3350.0],
        Phoneme::Aw => [570.0, 840.0, 2410.0, 3400.0],
        Phoneme::Er => [490.0, 1350.0, 1690.0, 3200.0],
        _ => [500.0, 1500.0, 2500.0, 3500.0],
    }
}

fn vowel_distance(measured: [f32; 4], canonical: [f32; 4], tract_scale: f32) -> f32 {
    let mut dist = 0.0_f32;
    let weights = [1.3_f32, 1.6, 0.7, 0.25];
    let mut weight_sum = 0.0_f32;
    for index in 0..4 {
        if measured[index] <= 80.0 {
            continue;
        }
        let expected = (canonical[index] * tract_scale).max(80.0);
        let rel = (measured[index] - expected) / expected;
        dist += weights[index] * rel * rel;
        weight_sum += weights[index];
    }
    if weight_sum > 0.0 {
        dist / weight_sum
    } else {
        f32::MAX
    }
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
    use crate::prosody::{Phoneme, Utterance};
    use crate::synth::{SynthConfig, Synthesizer};
    use crate::text::text_to_utterance;

    fn synthetic_formant_vowel(formants: [f32; 4], sample_rate: u32, duration_s: f32) -> Vec<f32> {
        let length = (sample_rate as f32 * duration_s) as usize;
        let radii = [90.0_f32, 120.0, 150.0, 200.0]
            .map(|bandwidth| (-std::f32::consts::PI * bandwidth / sample_rate as f32).exp());
        let angles = formants.map(|frequency| {
            std::f32::consts::TAU * frequency / sample_rate as f32
        });
        let mut states = [[0.0_f32; 2]; 4];
        let mut output = Vec::with_capacity(length);
        for sample_index in 0..length {
            let mut value = if sample_index % (sample_rate as usize / 120) == 0 {
                1.0
            } else {
                0.0
            };
            for index in 0..4 {
                let radius = radii[index];
                let filtered = value
                    + 2.0 * radius * angles[index].cos() * states[index][0]
                    - radius * radius * states[index][1];
                states[index][1] = states[index][0];
                states[index][0] = filtered;
                value = filtered;
            }
            output.push(value);
        }
        let peak = output.iter().copied().map(f32::abs).fold(0.0, f32::max);
        if peak > 0.0 {
            output.iter_mut().for_each(|sample| *sample *= 0.8 / peak);
        }
        output
    }

    #[test]
    fn vowel_candidates_require_three_stable_formant_hops() {
        let steady = [500.0, 1_500.0, 2_500.0, 3_500.0];
        assert!(stable_formant_triplet(
            steady,
            [520.0, 1_550.0, 2_520.0, 3_510.0],
            [530.0, 1_580.0, 2_530.0, 3_520.0],
        ));
        assert!(!stable_formant_triplet(
            steady,
            [550.0, 1_550.0, 2_520.0, 3_510.0],
            [610.0, 1_580.0, 2_530.0, 3_520.0],
        ));
    }

    #[test]
    fn slower_reference_keeps_a_speaking_rate_below_the_old_floor() {
        let hop_s = 0.010;
        let syllable = |period: usize| {
            let mut envelope = vec![0.45_f32; 400];
            let mut index = 16;
            while index + 8 < envelope.len() {
                for offset in 0..8 {
                    envelope[index + offset] = 0.70 + 0.30 * (offset as f32 / 7.0);
                }
                index += period;
            }
            envelope
        };
        let slow_rate = estimate_speaking_rate(&syllable(28), 0.2, hop_s);
        let fast_rate = estimate_speaking_rate(&syllable(14), 0.2, hop_s);
        assert!(slow_rate < 0.85, "slow rate stayed pinned at {slow_rate}");
        assert!(fast_rate > slow_rate + 0.15);
    }

    #[test]
    fn falling_phrase_raises_declination_above_a_flat_phrase() {
        let falling: Vec<(usize, f32)> = (0..60)
            .map(|index| (index, 140.0 - index as f32 * 0.45))
            .collect();
        let flat: Vec<(usize, f32)> = (0..60).map(|index| (index, 120.0)).collect();
        let falling_slope = estimate_declination_slope(&falling, 1.0);
        let flat_slope = estimate_declination_slope(&flat, 1.0);
        assert!(
            falling_slope > flat_slope + 0.15,
            "falling {falling_slope} flat {flat_slope}"
        );
    }

    #[test]
    fn a_high_band_peak_does_not_saturate_sibilant_identity() {
        let mut consonants = SpeakerConsonantTable::empty();
        consonants.set(
            Phoneme::S,
            crate::consonant_table::SpeakerConsonant {
                peak_hz: 12_000.0,
                centroid_hz: 9_200.0,
                frames: 10,
            },
        );
        let mut profile = SpeakerProfile::neutral_male();
        apply_measured_identity(
            &mut profile,
            &SpeakerVowelTable::empty(),
            &consonants,
        );
        assert!(
            profile.anatomy.sibilant_sharpness < 0.95,
            "sharpness saturated at {}",
            profile.anatomy.sibilant_sharpness
        );
        assert!(
            profile.anatomy.incisor_gap_mm > 0.9,
            "incisor gap collapsed to {}",
            profile.anatomy.incisor_gap_mm
        );
    }

    #[test]
    fn measured_vowels_do_not_shift_anatomy_against_the_stored_table() {
        let mut vowels = SpeakerVowelTable::empty();
        vowels.set(
            Phoneme::Ah,
            crate::vowel_table::SpeakerVowel {
                f_hz: [700.0, 1_100.0, 2_500.0, 3_400.0],
                b_hz: [80.0, 90.0, 120.0, 160.0],
                frames: 8,
            },
        );
        vowels.set(
            Phoneme::Ee,
            crate::vowel_table::SpeakerVowel {
                f_hz: [280.0, 2_450.0, 3_000.0, 3_600.0],
                b_hz: [60.0, 90.0, 120.0, 160.0],
                frames: 8,
            },
        );
        let mut profile = SpeakerProfile::neutral_male();
        let baseline = profile.anatomy;
        apply_measured_identity(&mut profile, &vowels, &SpeakerConsonantTable::empty());
        assert_eq!(profile.anatomy.vowel_space_expansion, baseline.vowel_space_expansion);
        assert_eq!(profile.anatomy.tongue_fronting_bias, baseline.tongue_fronting_bias);
    }

    #[test]
    fn cloned_profile_keeps_delivery_habits_inside_their_ranges() {
        let config = SynthConfig::default();
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&text_to_utterance("The zone is quiet tonight."));
        let report = clone_voice_from_samples(&audio, config.sample_rate, "delivery");
        let habits = report.profile.habits;
        assert!((70.0..=320.0).contains(&habits.base_f0_hz));
        assert!(habits.f0_range_semitones <= 8.4);
        assert!((0.4..=1.8).contains(&habits.declination_slope));
        assert!((-1.0..=1.0).contains(&habits.accent_peak_alignment));
        assert!((0.0..=1.0).contains(&habits.tempo_elasticity));
        assert!((0.0..=1.0).contains(&habits.breath_intake_level));
        assert!((0.0..=1.0).contains(&habits.vocal_effort));
        assert!((0.5..=1.5).contains(&habits.prosodic_dynamics));
        assert!(
            (report.median_f0_hz - SpeakerProfile::neutral_male().habits.base_f0_hz).abs() < 22.0,
            "cloned median {} drifted from the spoken base",
            report.median_f0_hz
        );
    }

    #[test]
    fn speaker_vot_scale_lengthens_stop_aspiration() {
        let mut short = SpeakerProfile::neutral_male().habits;
        let mut long = short;
        short.vot_scale = 0.75;
        long.vot_scale = 1.40;
        let utterance = text_to_utterance("Talk softly.");
        let short_asp = crate::prosody::schedule_utterance(&utterance, &short)
            .iter()
            .find(|span| {
                span.phoneme == Phoneme::T
                    && span.phase == crate::prosody::ArticulationPhase::Aspiration
            })
            .map(|span| span.end_s - span.start_s)
            .expect("short aspiration");
        let long_asp = crate::prosody::schedule_utterance(&utterance, &long)
            .iter()
            .find(|span| {
                span.phoneme == Phoneme::T
                    && span.phase == crate::prosody::ArticulationPhase::Aspiration
            })
            .map(|span| span.end_s - span.start_s)
            .expect("long aspiration");
        assert!(
            long_asp > short_asp + 0.008,
            "vot scale did not lengthen aspiration: {short_asp} vs {long_asp}"
        );
    }

    #[test]
    fn repeated_sa_onsets_do_not_measure_stop_vot() {
        let config = SynthConfig::default();
        let audio = Synthesizer::new(SpeakerProfile::neutral_male(), config)
            .synthesize(&text_to_utterance("sa sa sa sa"));
        let scale = measure_speaker_vot_scale(&audio, config.sample_rate);
        assert!(
            (scale - 1.0).abs() < 0.01,
            "fricative-vowel onsets produced VOT scale {scale}"
        );
    }

    #[test]
    fn measures_stop_vot_after_a_closure_and_release() {
        let sample_rate = 16_000u32;
        let mut audio = vec![0.0_f32; sample_rate as usize / 10];
        let mut noise = 0x1234_abcd_u32;
        for _ in 0..5 {
            audio.extend(vec![0.0; sample_rate as usize / 10]);
            audio.extend([0.9, -0.9]);
            for _ in 0..sample_rate as usize / 20 {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                audio.push(((noise >> 8) as f32 / 16_777_216.0 - 0.5) * 0.08);
            }
            for index in 0..sample_rate as usize / 5 {
                let time = index as f32 / sample_rate as f32;
                audio.push(0.2 * (std::f32::consts::TAU * 120.0 * time).sin());
            }
        }
        let scale = measure_speaker_vot_scale(&audio, sample_rate);
        assert!(
            (scale - 1.0).abs() > 0.01,
            "stop releases did not produce VOT measurement: {scale}"
        );
    }

    #[test]
    fn short_stop_bursts_do_not_count_as_sustained_fricatives() {
        let sample_rate = 16_000u32;
        let mut samples = vec![0.0_f32; sample_rate as usize / 2];
        let impulse_index = samples.len() / 2;
        samples[impulse_index] = 0.9;
        let table = measure_speaker_consonants(&samples, sample_rate);
        assert!(!table.is_present());
    }

    #[test]
    fn stationary_broadband_noise_does_not_inflate_breath_intake() {
        let sample_rate = 16_000.0_f32;
        let frame_len = 512;
        let hop_len = 160;
        let mut state = 0x1234_abcd_u32;
        let samples: Vec<f32> = (0..sample_rate as usize)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.04
            })
            .collect();
        let frame_rms: Vec<f32> = (0..=(samples.len() - frame_len) / hop_len)
            .map(|index| compute_rms(&samples[index * hop_len..index * hop_len + frame_len]))
            .collect();
        let fallback = 0.37;
        let measured = estimate_breath_intake_level(
            &frame_rms,
            0.1,
            0.2,
            fallback,
            &samples,
            frame_len,
            hop_len,
            sample_rate,
        );
        assert_eq!(measured, fallback);
    }

    #[test]
    fn measures_an_internal_pause() {
        let sample_rate = 16_000;
        let mut samples = vec![0.2_f32; sample_rate / 2];
        samples.extend(vec![0.0; sample_rate / 5]);
        samples.extend(vec![0.2; sample_rate / 2]);
        let pause = measure_speaker_pause_s(&samples, sample_rate as u32);
        assert!((pause - 0.20).abs() < 0.05, "pause {pause}");
    }

    #[test]
    fn measures_a_high_band_sibilant_above_eight_kilohertz() {
        let sample_rate = 48_000u32;
        let mut noise = 0x1234_abcd_u32;
        let samples: Vec<f32> = (0..sample_rate)
            .map(|index| {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let white = (noise >> 8) as f32 / 16_777_216.0 - 0.5;
                let t = index as f32 / sample_rate as f32;
                white * 0.18 + 0.16 * (std::f32::consts::TAU * 9_000.0 * t).sin()
            })
            .collect();
        let table = measure_speaker_consonants(&samples, sample_rate);
        let sibilant = table.get(Phoneme::S).expect("high-band /s/");
        assert!(
            sibilant.peak_hz >= 8_400.0,
            "expected a peak above 8 kHz, got {}",
            sibilant.peak_hz
        );
    }

    #[test]
    fn measures_speaker_fricatives_from_synthesized_speech() {
        let config = SynthConfig::default();
        let synth = Synthesizer::new(SpeakerProfile::neutral_male(), config);
        let audio = synth.synthesize(&text_to_utterance("See the sister fish."));
        let table = measure_speaker_consonants(&audio, config.sample_rate);
        assert!(
            table.get(Phoneme::S).is_some() || table.get(Phoneme::Sh).is_some(),
            "expected a measured sibilant"
        );
    }

    #[test]
    fn measures_speaker_vowels_from_synthesized_speech() {
        let config = SynthConfig::default();
        let synth = Synthesizer::new(SpeakerProfile::neutral_male(), config);
        let audio = synth.synthesize(&text_to_utterance(
            "See the father go, and sit on the bird.",
        ));
        let table = measure_speaker_vowels(
            &audio,
            config.sample_rate,
            SourceLanguage::LanguageAgnostic,
        );
        assert!(
            table.len() >= 4,
            "expected several measured vowels, got {}",
            table.len()
        );
        let ah = table.get(crate::prosody::Phoneme::Ah).expect("ah");
        let front = table
            .get(crate::prosody::Phoneme::Ee)
            .or_else(|| table.get(crate::prosody::Phoneme::Ih))
            .or_else(|| table.get(crate::prosody::Phoneme::Eh))
            .expect("front vowel");
        assert!(front.f_hz[1] > ah.f_hz[1] + 400.0);
        assert!(ah.f_hz[0] > front.f_hz[0]);
    }

    #[test]
    fn ukrainian_vowel_measurement_uses_six_slots_and_pole_bandwidths() {
        let sample_rate = 16_000;
        let ukrainian_formants = [
            [300.0, 2_500.0, 3_200.0, 4_100.0],
            [420.0, 1_900.0, 2_600.0, 3_500.0],
            [550.0, 1_800.0, 2_600.0, 3_500.0],
            [750.0, 1_200.0, 2_500.0, 3_400.0],
            [570.0, 950.0, 2_500.0, 3_400.0],
            [350.0, 900.0, 2_300.0, 3_300.0],
        ];
        let mut audio = Vec::new();
        for formants in ukrainian_formants {
            audio.extend(synthetic_formant_vowel(formants, sample_rate, 0.35));
        }
        let table = measure_speaker_vowels(&audio, sample_rate, SourceLanguage::Ukrainian);
        assert_eq!(table.len(), 6);
        for phoneme in [
            Phoneme::Ee,
            Phoneme::Ih,
            Phoneme::Eh,
            Phoneme::Ah,
            Phoneme::Aw,
            Phoneme::Oo,
        ] {
            let vowel = table.get(phoneme).unwrap_or_else(|| panic!("missing {phoneme:?}"));
            assert!(vowel.b_hz[..3].iter().all(|&bandwidth| bandwidth > 0.0));
        }
        for english_only in [
            Phoneme::Ae,
            Phoneme::Uh,
            Phoneme::Uu,
            Phoneme::Oh,
            Phoneme::Er,
            Phoneme::Schwa,
        ] {
            assert!(table.get(english_only).is_none());
        }
    }

    #[test]
    fn high_frequency_energy_does_not_alias_into_vowel_measurement() {
        let sample_rate = 48_000_u32;
        let samples: Vec<f32> = (0..sample_rate)
            .map(|index| {
                let time = index as f32 / sample_rate as f32;
                0.2 * (std::f32::consts::TAU * 9_000.0 * time).sin()
                    + 0.2 * (std::f32::consts::TAU * 16_500.0 * time).sin()
                    + 0.2 * (std::f32::consts::TAU * 17_500.0 * time).sin()
            })
            .collect();
        let table = measure_speaker_vowels(
            &samples,
            sample_rate,
            SourceLanguage::LanguageAgnostic,
        );
        assert!(
            !table.is_present(),
            "out-of-band tones created {} vowel measurements",
            table.len()
        );
    }

    #[test]
    fn downsample_linear_indexes_past_f32_sample_precision() {
        // 33,564,198 samples at 48 kHz is long enough that f32 index math
        // used to start a window two samples past the end of the buffer.
        let samples = vec![0.25_f32; 33_564_198];
        let (down, sr) = downsample_linear(&samples, 48_000.0, 16_000.0);
        assert_eq!(sr, 16_000.0);
        assert_eq!(down.len(), 11_188_066);
        assert!(down.iter().all(|sample| sample.is_finite()));
    }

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
        assert!(table.has_derivative, "expected harvested direct derivative");
        assert!(
            (table.blend - 0.55).abs() < 1e-6,
            "expected blend 0.55, got {}",
            table.blend
        );
        let min_v = table.samples.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = table.samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(min_v >= 0.0 && max_v <= 1.0);
        assert!(max_v - min_v > 0.5, "expected non-flat wavetable pulse");

        let d_mean = table.derivative.iter().copied().sum::<f32>() / 128.0;
        let d_min = table
            .derivative
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let d_max = table
            .derivative
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            d_mean.abs() < 1e-4,
            "expected zero-DC derivative, got mean={d_mean}"
        );
        assert!(
            (d_min + 1.0).abs() < 1e-4 && d_max <= 1.25 + 1e-5,
            "expected derivative min == -1.0 and max <= 1.25, got [{d_min}, {d_max}]"
        );

        let s_mean = table.stochastic_env.iter().copied().sum::<f32>() / 128.0;
        assert!(
            table
                .stochastic_env
                .iter()
                .all(|&v| v.is_finite() && (0.45..=1.95).contains(&v)),
            "stochastic_env must stay finite in [0.45, 1.95]"
        );
        assert!(
            (s_mean - 1.0).abs() < 1e-3,
            "expected unit-mean stochastic_env, got mean={s_mean}"
        );

        let silent = vec![0.0_f32; 4_000];
        let empty = extract_glottal_wavetable(&silent, 16_000.0, 120.0);
        assert!(empty.blend.abs() < 1e-6);
        assert!(!empty.has_derivative);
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
            assert!(table.has_derivative, "expected derivative in tier {tier_idx}");
            assert!(
                (table.blend - 0.55).abs() < 1e-6,
                "expected blend 0.55 in tier {tier_idx}, got {}",
                table.blend
            );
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
            let d_mean = table.derivative.iter().copied().sum::<f32>() / 128.0;
            let d_min = table
                .derivative
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            assert!(
                d_mean.abs() < 1e-4 && (d_min + 1.0).abs() < 1e-4,
                "tier {tier_idx} derivative must be zero-DC with min == -1.0: mean={d_mean}, min={d_min}"
            );
            let s_mean = table.stochastic_env.iter().copied().sum::<f32>() / 128.0;
            assert!(
                table
                    .stochastic_env
                    .iter()
                    .all(|&v| v.is_finite() && (0.45..=1.95).contains(&v))
                    && (s_mean - 1.0).abs() < 1e-3,
                "tier {tier_idx} stochastic_env must be finite unit-mean in [0.45, 1.95]: mean={s_mean}"
            );
        }
    }

    #[test]
    fn build_ame_weights_attenuates_gci_and_preserves_quasi_closed_phase() {
        let period = 80.0_f32;
        let gcis = [60_usize, 140, 220];
        let d_min = 0.001_f32;
        let weights = build_ame_weights(300, &gcis, period, 0.40, 0.08, d_min);
        assert_eq!(weights.len(), 300);
        assert!(weights.iter().all(|w| w.is_finite() && (d_min..=1.0).contains(w)));

        // Every GCI sample must be attenuated right down to `d_min`.
        for &g in &gcis {
            assert!(
                (weights[g] - d_min).abs() < 1e-5,
                "expected weight ~{d_min} at GCI {g}, got {}",
                weights[g]
            );
        }

        // Midpoint of quasi-closed phase (~0.68 * period after GCI) must be 1.0.
        for &g in &[60_usize, 140] {
            let closed_idx = g + 54;
            assert!(
                (weights[closed_idx] - 1.0).abs() < 1e-5,
                "expected weight 1.0 in quasi-closed phase at {closed_idx}, got {}",
                weights[closed_idx]
            );
        }

        // Smooth boundary ramps avoid single-sample hard jumps.
        let ramp_sample = weights[52]; // Just before 60 - 0.08*80 = 53.6
        assert!(
            ramp_sample > d_min && ramp_sample < 1.0,
            "expected smooth cosine ramp sample in ({d_min}, 1.0), got {ramp_sample}"
        );

        // Edge cases: empty GCIs or degenerate period yield uniform 1.0 weights.
        assert_eq!(build_ame_weights(16, &[], period, 0.4, 0.08, d_min), vec![1.0; 16]);
        assert_eq!(build_ame_weights(0, &gcis, period, 0.4, 0.08, d_min), Vec::<f32>::new());
    }

    /// Synthesizes a clean deterministic `LfGlottis` flow-derivative pulse train of length `n`
    /// at `f0_hz` / `sr_hz`.
    fn synthesize_clean_lf_derivative(n: usize, f0_hz: f64, sr_hz: f64) -> Vec<f64> {
        use crate::glottis::GlottalControl;
        use crate::lf_glottis::LfGlottis;

        let mut profile = SpeakerProfile::neutral_male();
        profile.habits.jitter_amount = 0.0;
        profile.habits.shimmer_amount = 0.0;
        profile.habits.breathiness = 0.0;
        profile.habits.fry_tendency = 0.0;
        profile.habits.gravel = 0.0;
        profile.habits.subharmonic = 0.0;
        profile.habits.glottal_rd = 0.85;
        profile.anatomy.glottal_rest_area_cm2 = 0.0;

        let mut lf = LfGlottis::new();
        let mut rng = Rng::new(42);
        let dt = (1.0 / sr_hz) as f32;
        let mut flow = vec![0.0_f64; n];
        for slot in &mut flow {
            let out = lf.step(
                GlottalControl {
                    target_f0_hz: f0_hz as f32,
                    lung_pressure_pa: 900.0,
                    voicing: 1.0,
                    phrase_end_factor: 0.0,
                    supraglottal_pressure_pa: 0.0,
                },
                &profile.anatomy,
                &profile.habits,
                &mut rng,
                dt,
            );
            *slot = f64::from(out.volume_velocity_cm3_s);
        }
        let mut exc = vec![0.0_f64; n];
        for i in 1..n {
            exc[i] = flow[i] - flow[i - 1];
        }
        exc
    }

    #[test]
    fn qcp_lpc_recovers_synthetic_formants_accurately_and_handles_degenerate_input() {
        // High-F0 (185 Hz) LF glottal derivative exciting a 4-pole vocal-tract resonator
        // (F1 = 580 Hz, B1 = 75 Hz; F2 = 1720 Hz, B2 = 105 Hz).
        let sr = 11_025.0_f64;
        let f0 = 185.0_f64;
        let period = sr / f0;
        let n = 640_usize;

        let (f1_true, b1_true) = (580.0_f64, 75.0_f64);
        let (f2_true, b2_true) = (1720.0_f64, 105.0_f64);
        let r1 = (-PI * b1_true / sr).exp();
        let r2 = (-PI * b2_true / sr).exp();
        let c1 = -2.0 * r1 * (TAU * f1_true / sr).cos();
        let c2 = r1 * r1;
        let d1 = -2.0 * r2 * (TAU * f2_true / sr).cos();
        let d2 = r2 * r2;
        let a_true = [1.0, c1 + d1, c2 + c1 * d1 + d2, c1 * d2 + c2 * d1, c2 * d2];

        let exc = synthesize_clean_lf_derivative(n, f0, sr);
        let mut speech = vec![0.0_f64; n];
        for i in 0..n {
            let mut y = exc[i];
            for lag in 1..=4 {
                if i >= lag {
                    y -= a_true[lag] * speech[i - lag];
                }
            }
            speech[i] = y;
        }
        let mut pre = vec![0.0_f64; n];
        for i in 1..n {
            pre[i] = speech[i] - 0.97 * speech[i - 1];
        }

        let skip = 140_usize;
        let seg_f64 = &pre[skip..];
        let seg_f32: Vec<f32> = seg_f64.iter().map(|&v| v as f32).collect();
        let seg_gcis = detect_frame_gci_positions(&exc[skip..], 4, period as f32);
        assert!(seg_gcis.len() >= 4, "expected multiple GCIs in synthetic LF train");

        let weights = build_ame_weights(seg_f32.len(), &seg_gcis, period as f32, 0.40, 0.08, 0.001);
        let qcp_a = compute_qcp_lpc_coeffs(&seg_f32, &weights, 4)
            .expect("expected stable 4th-order QCP-WLP solution");
        assert_eq!(qcp_a.len(), 5);
        assert!((qcp_a[0] - 1.0).abs() < 1e-6);

        let m = seg_f64.len();
        let windowed: Vec<f64> = (0..m)
            .map(|i| {
                let w = 0.54 - 0.46 * (TAU * (i as f64) / ((m - 1) as f64)).cos();
                seg_f64[i] * w
            })
            .collect();
        let std_a = compute_lpc_coeffs(&windowed, 4).expect("expected standard LPC solution");

        let extract_two_formants = |coeffs: &[f64]| -> (f64, f64) {
            let mut roots = [(0.0_f64, 0.0_f64); 4];
            find_monic_roots(coeffs, &mut roots);
            let mut freqs: Vec<f64> = roots
                .iter()
                .filter(|&&(_, zi)| zi > 1e-6)
                .map(|&(zr, zi)| zi.atan2(zr) * sr / TAU)
                .collect();
            freqs.sort_by(f64::total_cmp);
            (freqs[0], freqs[1])
        };

        let qcp_c: Vec<f64> = qcp_a[1..=4].iter().map(|&c| f64::from(c)).collect();
        let (qcp_f1, qcp_f2) = extract_two_formants(&qcp_c);
        let (std_f1, std_f2) = extract_two_formants(&std_a[1..=4]);

        let qcp_err = (qcp_f1 - f1_true).abs() + (qcp_f2 - f2_true).abs();
        let std_err = (std_f1 - f1_true).abs() + (std_f2 - f2_true).abs();
        assert!(
            qcp_err < 70.0 && (qcp_f1 - f1_true).abs() < 20.0,
            "QCP-WLP formant error too large: est=({qcp_f1:.1}, {qcp_f2:.1}) vs true=({f1_true}, {f2_true})"
        );
        assert!(
            qcp_err < std_err,
            "expected QCP-WLP error ({qcp_err:.2} Hz) < unweighted LPC error ({std_err:.2} Hz)"
        );

        // Degenerate / silent / invalid inputs never panic or produce NaN.
        let silent = vec![0.0_f32; 128];
        let ones = vec![1.0_f32; 128];
        assert!(compute_qcp_lpc_coeffs(&silent, &ones, 8).is_none());
        assert!(compute_qcp_lpc_coeffs(&seg_f32, &vec![0.0; seg_f32.len()], 4).is_none());
        assert!(compute_qcp_lpc_coeffs(&seg_f32, &ones, 4).is_none());
        assert!(compute_qcp_lpc_coeffs(&seg_f32, &weights, 0).is_none());
        let mut with_nan = seg_f32;
        with_nan[10] = f32::NAN;
        assert!(compute_qcp_lpc_coeffs(&with_nan, &weights, 4).is_none());
    }

    #[test]
    fn cloning_16khz_qcp_recovers_female_tract_length_within_tolerance() {
        assert!((LPC_TARGET_SR - 16_000.0).abs() < 1e-3);

        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();

        let mut female_src = SpeakerProfile::neutral_female();
        female_src.habits.base_f0_hz = 200.0;
        female_src.anatomy.tract_length_cm = 14.8;
        female_src.habits.glottal_rd = 0.98;
        female_src.habits.breathiness = 0.08;

        let female_audio = Synthesizer::new(female_src, config).synthesize(&utt);
        let female_report =
            clone_voice_from_samples(&female_audio, config.sample_rate, "cloned-female-200hz");

        let est_len = female_report.profile.anatomy.tract_length_cm;
        assert!(
            (13.6..=16.0).contains(&est_len),
            "16 kHz QCP cloning must recover female tract_length_cm within 14.8 ± 1.2 cm (got {est_len:.2} cm, f0={:.1} Hz, formants={:?})",
            female_report.median_f0_hz,
            female_report.formants_hz
        );
        assert!(
            (0.75..=1.40).contains(&female_report.profile.habits.glottal_rd),
            "conversational female glottal_rd must not collapse to hard-pressed 0.70 (got {:.2})",
            female_report.profile.habits.glottal_rd
        );

        let mut male_src = SpeakerProfile::neutral_male();
        male_src.habits.base_f0_hz = 100.0;
        male_src.anatomy.tract_length_cm = 17.8;
        let male_audio = Synthesizer::new(male_src, config).synthesize(&utt);
        let male_report =
            clone_voice_from_samples(&male_audio, config.sample_rate, "cloned-male-100hz");
        let male_len = male_report.profile.anatomy.tract_length_cm;
        assert!(
            (16.6..=19.0).contains(&male_len),
            "16 kHz QCP cloning must recover male tract_length_cm within 17.8 ± 1.2 cm (got {male_len:.2} cm, formants={:?})",
            male_report.formants_hz
        );
        assert!(
            male_len > est_len + 1.5,
            "expected clear anatomical separation between male ({male_len:.2} cm) and female ({est_len:.2} cm)"
        );
    }

    #[test]
    fn direct_qcp_harvesting_populates_aligned_derivative_and_stochastic_env() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let audio = Synthesizer::new(SpeakerProfile::neutral_female(), config).synthesize(&utt);
        let report = clone_voice_from_samples(&audio, config.sample_rate, "qcp-wt-female");

        let wt = report
            .glottal_wavetable
            .expect("expected harvested main glottal wavetable");
        assert!(wt.has_derivative);
        assert!((wt.blend - 0.55).abs() < 1e-6);

        let d_mean = wt.derivative.iter().copied().sum::<f32>() / 128.0;
        let (gci_bin, d_min) = wt
            .derivative
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or((0, 0.0), |(i, &v)| (i, v));
        assert!(
            d_mean.abs() < 1e-4,
            "expected exact zero-DC derivative, got mean={d_mean}"
        );
        assert!(
            (d_min + 1.0).abs() < 1e-4,
            "expected derivative min == -1.0, got {d_min}"
        );
        assert!(
            (72..=82).contains(&gci_bin),
            "expected GCI minimum aligned near bin {GCI_TARGET_BIN}, got bin {gci_bin}"
        );
        assert!(
            wt.derivative
                .iter()
                .all(|&v| v.is_finite() && (-1.0001..=1.2501).contains(&v))
        );

        let s_mean = wt.stochastic_env.iter().copied().sum::<f32>() / 128.0;
        assert!(
            wt.stochastic_env
                .iter()
                .all(|&v| v.is_finite() && (0.45..=1.95).contains(&v)),
            "expected finite stochastic_env in [0.45, 1.95]"
        );
        assert!(
            (s_mean - 1.0).abs() < 1e-3,
            "expected unit-mean stochastic_env, got {s_mean}"
        );

        // Verify glottal_rd estimator distinguishes pressed, conversational female, and breathy voices.
        let pressed_ltas = [2.0, 5.0, 4.0, 1.5, 0.0, -2.0, -4.5, -6.0];
        let female_ltas = [2.5, 8.5, 6.5, 2.5, -0.5, -4.5, -7.0, -8.0];
        let breathy_ltas = [10.0, 12.0, 8.0, 2.0, -4.0, -8.5, -9.5, -10.0];
        let rd_pressed = estimate_glottal_rd(pressed_ltas, 0.90, 110.0, None);
        let rd_female = estimate_glottal_rd(female_ltas, 0.82, 197.0, None);
        let rd_breathy = estimate_glottal_rd(breathy_ltas, 0.45, 200.0, None);
        assert!(
            (0.55..=0.75).contains(&rd_pressed),
            "expected pressed Rd in 0.55..=0.75, got {rd_pressed:.2}"
        );
        assert!(
            (0.88..=1.18).contains(&rd_female),
            "expected conversational female Rd in 0.88..=1.18, got {rd_female:.2}"
        );
        assert!(
            (1.35..=2.10).contains(&rd_breathy),
            "expected breathy Rd in 1.35..=2.10, got {rd_breathy:.2}"
        );
    }

    #[test]
    fn extract_glottal_manifold_harvests_multicycle_residual_and_populates_clone_report() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let audio = Synthesizer::new(SpeakerProfile::crisp_narrator(), config).synthesize(&utt);

        let direct = extract_glottal_manifold(&audio, config.sample_rate as f32, 96.0)
            .expect("expected harvested multi-cycle glottal manifold");
        assert!(
            (2..=32).contains(&direct.cycles.len()),
            "expected 2..=32 harvested manifold cycles, got {}",
            direct.cycles.len()
        );
        assert_eq!(direct.cycles.len(), direct.stochastic_envs.len());
        assert!(
            (direct.blend - 0.36).abs() < 1e-6,
            "expected manifold blend 0.36, got {}",
            direct.blend
        );

        for (idx, (cyc, env)) in direct
            .cycles
            .iter()
            .zip(&direct.stochastic_envs)
            .enumerate()
        {
            let c_mean = cyc.iter().copied().sum::<f32>() / 128.0;
            let c_min = cyc.iter().copied().fold(f32::INFINITY, f32::min);
            assert!(
                cyc.iter().all(|v| v.is_finite()),
                "manifold cycle {idx} contained non-finite samples"
            );
            assert!(
                c_mean.abs() < 1e-4,
                "manifold cycle {idx} must be zero-DC, got mean={c_mean}"
            );
            assert!(
                (c_min + 1.0).abs() < 1e-4,
                "manifold cycle {idx} must have min == -1.0, got {c_min}"
            );

            let e_mean = env.iter().copied().sum::<f32>() / 128.0;
            assert!(
                env.iter().all(|&v| v.is_finite() && v > 0.0),
                "manifold stochastic_env {idx} must be strictly positive & finite"
            );
            assert!(
                (e_mean - 1.0).abs() < 1e-3,
                "manifold stochastic_env {idx} must be unit-mean, got {e_mean}"
            );
        }

        // Silent audio returns None gracefully.
        let silent = vec![0.0_f32; 4_000];
        assert!(extract_glottal_manifold(&silent, 16_000.0, 120.0).is_none());

        // CloneReport populates `glottal_manifold` and `optimize_cloned_profile` preserves it.
        let report = clone_voice_from_samples(&audio, config.sample_rate, "manifold-narrator");
        let report_manifold = report
            .glottal_manifold
            .clone()
            .expect("expected CloneReport.glottal_manifold to be populated");
        assert!((2..=32).contains(&report_manifold.cycles.len()));

        let optimized = optimize_cloned_profile(report, &audio, config.sample_rate, 4);
        assert_eq!(
            optimized.glottal_manifold,
            Some(report_manifold),
            "optimize_cloned_profile must preserve CloneReport.glottal_manifold"
        );
    }
}
