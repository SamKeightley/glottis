//! Physical speech-to-speech (voice-to-voice) conversion.
//!
//! Extracts time-varying pitch, energy, voicing, and `(F1, F2)` formant trajectories from a
//! source voice recording in ~10 ms frames, transposes the relative pitch contour onto a target
//! [`SpeakerProfile`], maps formants to smooth vocal-tract articulator postures, and re-synthesizes
//! the speech through [`TwoMassGlottis`] and [`VocalTract`] scaled to the target anatomy.

use crate::articulator::{ArticulatorBank, ArticulatorTarget, build_tract_areas};
use crate::clone::{
    LPC_TARGET_SR, compute_rms, downsample_linear, estimate_formants_lpc, estimate_pitch_yin,
    median,
};
use crate::glottis::{GlottalControl, TwoMassGlottis};
use crate::profile::SpeakerProfile;
use crate::rng::Rng;
use crate::synth::SynthConfig;
use crate::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, VocalTract};

/// Analyzed acoustic-to-articulatory control frame sampled at ~10 ms intervals.
#[derive(Debug, Clone, Copy)]
struct ControlFrame {
    target_f0_hz: f32,
    articulator: ArticulatorTarget,
}

/// Converts a mono source voice recording into the physical anatomy and vocal habits of
/// `target_profile`, preserving speech timing, energy dynamics, relative intonation contour,
/// and formant articulation.
///
/// Returns normalized mono audio at `config.sample_rate` peak-normalized to `-1 dBFS` (`0.89`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn convert_voice(
    source_samples: &[f32],
    source_sr: u32,
    target_profile: &SpeakerProfile,
    config: SynthConfig,
) -> Vec<f32> {
    if source_samples.is_empty() {
        return Vec::new();
    }

    let src_sr = source_sr.max(8_000);
    let src_sr_f = src_sr as f32;
    let out_sr = config.sample_rate.max(8_000);
    let out_sr_f = out_sr as f32;
    let total_samples =
        (((source_samples.len() as u64) * u64::from(out_sr)) / u64::from(src_sr)).max(1) as usize;

    let frames = analyze_source_frames(source_samples, src_sr_f, target_profile);
    let hop_s = 0.010_f32;
    let dt = 1.0 / out_sr_f;
    let total_dur_s = (total_samples as f32) * dt;

    // Scale waveguide segment counts to the target speaker's vocal-tract dimensions.
    let tract_segments = ((target_profile.anatomy.tract_length_cm / 17.5)
        * (DEFAULT_TRACT_SEGMENTS as f32))
        .round()
        .clamp(24.0, 64.0) as usize;
    let nasal_segments = ((target_profile.anatomy.nasal_length_cm / 12.2)
        * (DEFAULT_NASAL_SEGMENTS as f32))
        .round()
        .clamp(16.0, 44.0) as usize;

    let mut rng = Rng::new(config.seed);
    let initial_target = frames
        .first()
        .map_or_else(ArticulatorTarget::neutral, |f| f.articulator);
    let mut articulators = ArticulatorBank::new(initial_target);
    let mut glottis = TwoMassGlottis::new();
    let mut tract = VocalTract::new(tract_segments, nasal_segments);

    let control_stride = (out_sr / 1000).max(1) as usize; // ~1 kHz articulator update
    let mut current_state = initial_target;
    build_tract_areas(&current_state, &target_profile.anatomy, tract.areas_mut());

    let mut output = Vec::with_capacity(total_samples);
    let max_frame_idx = frames.len().saturating_sub(1);

    for sample_idx in 0..total_samples {
        let t_s = (sample_idx as f32) * dt;
        let frame_pos = (t_s / hop_s).max(0.0);
        let idx0 = (frame_pos.floor() as usize).min(max_frame_idx);
        let idx1 = (idx0 + 1).min(max_frame_idx);
        let frac = (frame_pos - (idx0 as f32)).clamp(0.0, 1.0);

        let f0_a = frames[idx0].target_f0_hz;
        let f0_b = frames[idx1].target_f0_hz;
        let target_f0 = f0_a + (f0_b - f0_a) * frac;

        if sample_idx % control_stride == 0 {
            let target = lerp_articulator(&frames[idx0].articulator, &frames[idx1].articulator, frac);
            current_state = articulators.step(
                target,
                target_profile.habits.articulator_stiffness_hz,
                dt * (control_stride as f32),
            );
            build_tract_areas(&current_state, &target_profile.anatomy, tract.areas_mut());
        }

        let phrase_end_factor = ((t_s / total_dur_s.max(1e-4)) - 0.80).clamp(0.0, 0.20) * 5.0;

        let glottal = glottis.step(
            GlottalControl {
                target_f0_hz: target_f0,
                lung_pressure_pa: current_state.lung_pressure_pa,
                voicing: current_state.voicing,
                phrase_end_factor,
            },
            &target_profile.anatomy,
            &target_profile.habits,
            &mut rng,
            dt,
        );

        let radiated = tract.step(
            glottal.excitation,
            glottal.volume_velocity_cm3_s,
            current_state.velum_open,
            target_profile.anatomy.wall_damping,
            &mut rng,
        );
        output.push(radiated);
    }

    // Peak-normalize to -1 dBFS (0.89) for immediate audibility without clipping.
    let peak = output.iter().fold(0.0_f32, |acc, &s| {
        if s.is_finite() {
            acc.max(s.abs())
        } else {
            acc
        }
    });
    if peak > 1e-6 {
        let gain = 0.89 / peak;
        for sample in &mut output {
            *sample = (*sample * gain).clamp(-1.0, 1.0);
        }
    }

    output
}

/// Analyzes source audio in ~10 ms hops into transposed `F0` and articulatory control frames.
#[allow(clippy::too_many_lines)]
fn analyze_source_frames(
    source_samples: &[f32],
    src_sr: f32,
    target_profile: &SpeakerProfile,
) -> Vec<ControlFrame> {
    let frame_len = ((src_sr * 0.032).round() as usize).clamp(256, 2048);
    let hop_len = ((src_sr * 0.010).round() as usize).max(80);

    let mut frame_rms = Vec::new();
    if source_samples.len() < frame_len {
        frame_rms.push(compute_rms(source_samples));
    } else {
        let mut pos = 0usize;
        while pos + frame_len <= source_samples.len() {
            frame_rms.push(compute_rms(&source_samples[pos..pos + frame_len]));
            pos += hop_len;
        }
    }

    let max_rms = frame_rms
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    let active_threshold = max_rms * 0.06;

    let (lpc_audio, lpc_sr) = downsample_linear(source_samples, src_sr, LPC_TARGET_SR);
    let lpc_frame_len = ((lpc_sr * 0.040).round() as usize).clamp(256, 1024);
    let lpc_hop_len = ((lpc_sr * 0.010).round() as usize).max(32);

    let mut raw_f0: Vec<Option<f32>> = Vec::with_capacity(frame_rms.len());
    let mut raw_voicing: Vec<f32> = Vec::with_capacity(frame_rms.len());
    let mut raw_formants: Vec<Option<[f32; 3]>> = Vec::with_capacity(frame_rms.len());
    let mut voiced_f0s = Vec::new();

    for (frame_idx, &rms) in frame_rms.iter().enumerate() {
        if rms < active_threshold {
            raw_f0.push(None);
            raw_voicing.push(0.0);
            raw_formants.push(None);
            continue;
        }

        let lpc_start = frame_idx * lpc_hop_len;
        if lpc_start + lpc_frame_len <= lpc_audio.len() {
            let lpc_frame = &lpc_audio[lpc_start..lpc_start + lpc_frame_len];
            if let Some((f0, aperiodicity)) = estimate_pitch_yin(lpc_frame, lpc_sr, 60.0, 420.0) {
                voiced_f0s.push(f0);
                raw_f0.push(Some(f0));
                raw_voicing.push((1.0 - aperiodicity * 1.4).clamp(0.15, 1.0));
            } else {
                raw_f0.push(None);
                raw_voicing.push(0.0);
            }
            raw_formants.push(estimate_formants_lpc(lpc_frame, lpc_sr));
        } else {
            raw_f0.push(None);
            raw_voicing.push(0.0);
            raw_formants.push(None);
        }
    }

    let source_median_f0 = median(&mut voiced_f0s).unwrap_or(target_profile.habits.base_f0_hz);
    let target_base_f0 = target_profile.habits.base_f0_hz.clamp(60.0, 400.0);

    let mut frames = Vec::with_capacity(frame_rms.len());
    let mut prev_f0 = target_base_f0;
    let neutral = ArticulatorTarget::neutral();
    let mut prev_tongue_index = neutral.tongue_index;
    let mut prev_tongue_diam = neutral.tongue_diameter_cm;
    let mut prev_lip_diam = neutral.lip_diameter_cm;

    for i in 0..frame_rms.len() {
        // Transpose relative pitch contour (in semitones) onto the target speaker's base F0.
        let target_f0 = if let Some(src_f0) = raw_f0[i] {
            let rel_semitones = (12.0 * (src_f0 / source_median_f0.max(40.0)).log2()).clamp(-12.0, 12.0);
            let transposed = (target_base_f0 * 2.0_f32.powf(rel_semitones / 12.0)).clamp(55.0, 520.0);
            // Light temporal smoothing to suppress single-frame pitch glitches.
            prev_f0 * 0.25 + transposed * 0.75
        } else {
            // Gently relax toward target speaker's habitual F0 during unvoiced/silent spans.
            prev_f0 * 0.85 + target_base_f0 * 0.15
        };
        prev_f0 = target_f0;

        // Map RMS envelope to subglottal lung pressure above phonation threshold (550..1150 Pa).
        let norm_rms = (frame_rms[i] / max_rms).clamp(0.0, 1.0);
        let lung_pressure_pa = if norm_rms < 0.08 {
            0.0
        } else {
            (550.0 + norm_rms.powf(0.55) * 600.0).clamp(0.0, 1150.0)
        };

        let voicing = if raw_voicing[i] > 0.1 {
            raw_voicing[i].max(0.85)
        } else if norm_rms >= 0.15 {
            0.75
        } else {
            0.0
        };

        // Map (F1, F2) formants to smooth vocal-tract postures.
        let (tongue_index, tongue_diameter_cm, lip_diameter_cm) =
            if let Some([f1, f2, _f3]) = raw_formants[i] {
                let (ti, td, ld) = formants_to_posture(f1, f2);
                (
                    prev_tongue_index * 0.30 + ti * 0.70,
                    prev_tongue_diam * 0.30 + td * 0.70,
                    prev_lip_diam * 0.30 + ld * 0.70,
                )
            } else {
                (
                    prev_tongue_index * 0.85 + neutral.tongue_index * 0.15,
                    prev_tongue_diam * 0.85 + neutral.tongue_diameter_cm * 0.15,
                    prev_lip_diam * 0.85 + neutral.lip_diameter_cm * 0.15,
                )
            };

        prev_tongue_index = tongue_index;
        prev_tongue_diam = tongue_diameter_cm;
        prev_lip_diam = lip_diameter_cm;

        frames.push(ControlFrame {
            target_f0_hz: target_f0,
            articulator: ArticulatorTarget {
                tongue_index,
                tongue_diameter_cm,
                tip_index: neutral.tip_index,
                tip_diameter_cm: neutral.tip_diameter_cm,
                lip_diameter_cm,
                velum_open: 0.0,
                lung_pressure_pa,
                voicing,
            },
        });
    }

    frames
}

/// Maps measured `(F1, F2)` formant frequencies (Hz) to `(tongue_index, tongue_diameter_cm, lip_diameter_cm)`.
fn formants_to_posture(f1_hz: f32, f2_hz: f32) -> (f32, f32, f32) {
    // Normalize F1 (height/openness: ~260 Hz close -> ~800 Hz open)
    // and F2 (frontness/rounding: ~800 Hz back/rounded -> ~2400 Hz front/unrounded).
    let f1_norm = ((f1_hz - 260.0) / 540.0).clamp(0.0, 1.0);
    let f2_norm = ((f2_hz - 800.0) / 1600.0).clamp(0.0, 1.0);

    let tongue_index = (0.30 + 0.38 * f2_norm).clamp(0.28, 0.70);

    let closeness = 1.0 - f1_norm;
    let extremity = ((f2_norm - 0.5).abs() * 2.0).max(closeness * 0.8);
    let tongue_diameter_cm = (2.2 - 1.45 * extremity).clamp(0.60, 2.40);

    let rounding = (1.0 - f2_norm) * (1.0 - 0.7 * f1_norm);
    let lip_diameter_cm = (2.0 + 0.85 * f1_norm - 1.35 * rounding).clamp(0.65, 2.90);

    (tongue_index, tongue_diameter_cm, lip_diameter_cm)
}

/// Linearly interpolates two [`ArticulatorTarget`] postures.
fn lerp_articulator(a: &ArticulatorTarget, b: &ArticulatorTarget, t: f32) -> ArticulatorTarget {
    let mix = |x: f32, y: f32| x + (y - x) * t;
    ArticulatorTarget {
        tongue_index: mix(a.tongue_index, b.tongue_index),
        tongue_diameter_cm: mix(a.tongue_diameter_cm, b.tongue_diameter_cm),
        tip_index: mix(a.tip_index, b.tip_index),
        tip_diameter_cm: mix(a.tip_diameter_cm, b.tip_diameter_cm),
        lip_diameter_cm: mix(a.lip_diameter_cm, b.lip_diameter_cm),
        velum_open: mix(a.velum_open, b.velum_open),
        lung_pressure_pa: mix(a.lung_pressure_pa, b.lung_pressure_pa),
        voicing: mix(a.voicing, b.voicing),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clone::clone_voice_from_samples;
    use crate::prosody::Utterance;
    use crate::synth::Synthesizer;

    #[test]
    fn converts_voice_preserving_duration_and_target_identity() {
        let config = SynthConfig::default();
        let utt = Utterance::demo_phrase();
        let source = Synthesizer::new(SpeakerProfile::neutral_male(), config).synthesize(&utt);

        let male_out = convert_voice(
            &source,
            config.sample_rate,
            &SpeakerProfile::neutral_male(),
            config,
        );
        let female_out = convert_voice(
            &source,
            config.sample_rate,
            &SpeakerProfile::neutral_female(),
            config,
        );

        assert_eq!(male_out.len(), source.len());
        assert_eq!(female_out.len(), source.len());

        assert!(male_out.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        assert!(female_out.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

        let male_rms = compute_rms(&male_out);
        let female_rms = compute_rms(&female_out);
        assert!(male_rms > 0.01, "expected audible male output, got RMS {male_rms}");
        assert!(
            female_rms > 0.01,
            "expected audible female output, got RMS {female_rms}"
        );

        let male_analysis = clone_voice_from_samples(&male_out, config.sample_rate, "conv-male");
        let female_analysis =
            clone_voice_from_samples(&female_out, config.sample_rate, "conv-female");

        assert!(
            female_analysis.median_f0_hz > male_analysis.median_f0_hz + 30.0,
            "expected higher pitch for female target ({}) vs male target ({})",
            female_analysis.median_f0_hz,
            male_analysis.median_f0_hz
        );

        let male_formant_mean = male_analysis.formants_hz.iter().sum::<f32>() / 3.0;
        let female_formant_mean = female_analysis.formants_hz.iter().sum::<f32>() / 3.0;
        assert!(
            (female_formant_mean - male_formant_mean).abs() > 25.0,
            "expected distinct spectral character: male={male_formant_mean:.1} Hz, female={female_formant_mean:.1} Hz"
        );
    }
}
