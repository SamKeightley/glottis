//! GPU-accelerated (with CPU fallback) batched evolutionary anatomical vocal-tract fitter.
//!
//! Jointly evolves an 8-dimensional population of candidate [`glottis_core::Anatomy`] Voice DNA
//! profiles (`tract_length_cm`, `pharynx_ratio`, `nasal_length_cm`, `wall_damping`, and 4-mode
//! log-area `tract_eigenmodes[0..4]`) by evaluating batched 1D branched waveguide impulse
//! responses in parallel and scoring their extracted formant frequencies against
//! [`glottis_core::CloneReport::formants_hz`].

use core::f32::consts::{PI, TAU};

use glottis_core::articulator::{ArticulatorTarget, build_tract_areas};
use glottis_core::rng::Rng;
use glottis_core::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, VocalTract};
use glottis_core::{Anatomy, CloneReport, SpeakerProfile};

use crate::default_nasal_areas;

/// Speed of sound in warm humid vocal-tract air (cm/s).
const SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Number of waveguide impulse-response steps evaluated per generation.
const IMPULSE_STEPS: usize = 256;
/// Zero-padded radix-2 FFT size for sub-100 Hz bin spacing before parabolic interpolation.
const FFT_SIZE: usize = 512;
/// Nominal velum opening used during impulse-response evaluation so nasal coupling is active.
const EVAL_VELUM_OPEN: f32 = 0.12;
/// Baseline soft-tissue damping used in the shared GPU uniform buffer.
const BASE_WALL_DAMPING: f32 = 0.014;

/// Anatomical parameter bounds matching `glottis-core`.
const TRACT_LEN_MIN: f32 = 13.2;
const TRACT_LEN_MAX: f32 = 19.5;
const PHARYNX_RATIO_MIN: f32 = 0.40;
const PHARYNX_RATIO_MAX: f32 = 0.54;
const NASAL_LEN_MIN: f32 = 9.8;
const NASAL_LEN_MAX: f32 = 13.8;
const WALL_DAMPING_MIN: f32 = 0.008;
const WALL_DAMPING_MAX: f32 = 0.032;
const EIGENMODE_MIN: f32 = -0.35;
const EIGENMODE_MAX: f32 = 0.35;

/// Configuration for batched evolutionary anatomical voice fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchFitConfig {
    /// Number of candidate [`Anatomy`] profiles evaluated in parallel per generation.
    pub population_size: usize,
    /// Number of evolutionary generations to run.
    pub generations: usize,
    /// Deterministic PRNG seed controlling candidate mutations.
    pub seed: u64,
}

impl Default for BatchFitConfig {
    fn default() -> Self {
        Self {
            population_size: 32,
            generations: 8,
            seed: 0x676C_6F74_7469_7301,
        }
    }
}

/// Evolves a population of candidate [`Anatomy`] profiles over `config.generations`, scoring
/// each candidate's waveguide impulse-response formant match against `initial.formants_hz`.
///
/// When compiled with `--features wgpu-backend` and a compatible GPU adapter is available,
/// each generation's impulse responses are evaluated in a single batched GPU dispatch via
/// [`crate::backend::GpuWaveguideEngine`]; otherwise it falls back cleanly to batched CPU
/// waveguide evaluation.
#[must_use]
pub fn fit_anatomy_batched(initial: &CloneReport, config: BatchFitConfig) -> SpeakerProfile {
    let mut profile = initial.profile.clone();
    profile.anatomy = clamp_anatomy(profile.anatomy);

    let pop_size = config.population_size.max(1);
    if config.generations == 0 {
        return profile;
    }

    let mut evaluator = BatchEvaluator::new(pop_size);
    let mut rng = Rng::new(config.seed);

    let mut best_anatomy = profile.anatomy;
    let mut elites = vec![best_anatomy];
    let mut best_loss = f32::INFINITY;

    for generation in 0..config.generations {
        let scale = 1.0 - 0.65 * ((generation as f32) / (config.generations as f32));
        let mut population = Vec::with_capacity(pop_size);
        population.push(best_anatomy);

        for idx in 1..pop_size {
            let parent = elites[idx % elites.len()];
            population.push(mutate_anatomy(parent, scale, &mut rng));
        }

        let responses = evaluator.evaluate_population(&population);

        let mut scored: Vec<(f32, Anatomy)> = population
            .iter()
            .zip(responses.iter())
            .map(|(&cand, ir)| {
                let loss = score_candidate(cand, ir, initial.formants_hz, profile.anatomy);
                (loss, cand)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));

        if let Some(&(top_loss, top_anatomy)) = scored.first()
            && top_loss < best_loss
        {
            best_loss = top_loss;
            best_anatomy = top_anatomy;
        }

        let elite_count = (pop_size / 4).clamp(1, 4);
        elites = scored
            .iter()
            .take(elite_count)
            .map(|&(_, anat)| anat)
            .collect();
        if elites.is_empty() {
            elites.push(best_anatomy);
        }
    }

    profile.anatomy = clamp_anatomy(best_anatomy);
    profile
}

/// Clamps all 8 fitted anatomical Voice DNA dimensions into physically realistic bounds.
fn clamp_anatomy(mut anatomy: Anatomy) -> Anatomy {
    anatomy.tract_length_cm = anatomy.tract_length_cm.clamp(TRACT_LEN_MIN, TRACT_LEN_MAX);
    anatomy.pharynx_ratio = anatomy
        .pharynx_ratio
        .clamp(PHARYNX_RATIO_MIN, PHARYNX_RATIO_MAX);
    anatomy.nasal_length_cm = anatomy.nasal_length_cm.clamp(NASAL_LEN_MIN, NASAL_LEN_MAX);
    anatomy.wall_damping = anatomy
        .wall_damping
        .clamp(WALL_DAMPING_MIN, WALL_DAMPING_MAX);
    for mode in &mut anatomy.tract_eigenmodes {
        let safe = if mode.is_finite() { *mode } else { 0.0 };
        *mode = safe.clamp(EIGENMODE_MIN, EIGENMODE_MAX);
    }
    anatomy
}

/// Applies bounded stochastic mutations to all 8 anatomical Voice DNA dimensions
/// (`tract_length_cm`, `pharynx_ratio`, `nasal_length_cm`, `wall_damping`, `tract_eigenmodes[0..4]`).
fn mutate_anatomy(base: Anatomy, scale: f32, rng: &mut Rng) -> Anatomy {
    let mut cand = base;
    cand.tract_length_cm += rng.next_bipolar() * 1.1 * scale;
    cand.pharynx_ratio += rng.next_bipolar() * 0.035 * scale;
    cand.nasal_length_cm += rng.next_bipolar() * 0.85 * scale;
    cand.wall_damping += rng.next_bipolar() * 0.005 * scale;
    for mode in &mut cand.tract_eigenmodes {
        *mode += rng.next_bipolar() * 0.14 * scale;
    }
    clamp_anatomy(cand)
}

/// Applies speaker-specific 4-mode log-area cosine perturbations (`anatomy.tract_eigenmodes`)
/// to a vocal-tract area profile (glottis -> lips) so palate arch, pharynx expansion, oral taper,
/// and lip flare directly shape the batched waveguide impulse responses.
fn apply_tract_eigenmodes(areas_cm2: &mut [f32], eigenmodes: [f32; 4]) {
    let n = areas_cm2.len();
    if n < 2 || eigenmodes.iter().all(|&m| m.abs() < 1e-6) {
        return;
    }
    let denom = (n - 1) as f32;
    for (i, area) in areas_cm2.iter_mut().enumerate() {
        let x = (i as f32) / denom;
        let mut log_delta = 0.0_f32;
        for (m_idx, &coeff) in eigenmodes.iter().enumerate() {
            let harmonic = (m_idx + 1) as f32;
            log_delta += coeff * (harmonic * PI * x).cos();
        }
        let mult = log_delta.clamp(-1.2, 1.2).exp();
        *area = (*area * mult).clamp(0.05, 16.0);
    }
}

/// Builds per-voice tract and nasal area arrays for a population of candidate anatomies,
/// applying each candidate's 4-mode `tract_eigenmodes` log-area cosine perturbations.
fn build_population_areas(population: &[Anatomy]) -> (Vec<f32>, Vec<f32>) {
    let neutral = ArticulatorTarget::neutral();
    let base_nasal = default_nasal_areas(DEFAULT_NASAL_SEGMENTS);

    let mut areas = Vec::with_capacity(population.len() * DEFAULT_TRACT_SEGMENTS);
    let mut nasal_areas = Vec::with_capacity(population.len() * DEFAULT_NASAL_SEGMENTS);
    let mut voice_areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];

    for anatomy in population {
        build_tract_areas(&neutral, anatomy, &mut voice_areas);
        apply_tract_eigenmodes(&mut voice_areas, anatomy.tract_eigenmodes);
        areas.extend_from_slice(&voice_areas);

        // Modulate nasal cavity cross-section mildly with candidate nasal length.
        let nasal_scale = (anatomy.nasal_length_cm / 12.2).clamp(0.75, 1.25);
        for &a in &base_nasal {
            nasal_areas.push((a * nasal_scale).max(0.35));
        }
    }

    (areas, nasal_areas)
}

/// Batched impulse-response evaluator that prefers `wgpu` and falls back to CPU.
struct BatchEvaluator {
    #[cfg(feature = "wgpu-backend")]
    gpu: Option<crate::backend::GpuWaveguideEngine>,
    #[cfg(feature = "wgpu-backend")]
    excitations: Vec<Vec<f32>>,
    #[cfg(not(feature = "wgpu-backend"))]
    _batch_size: usize,
}

impl BatchEvaluator {
    #[cfg(feature = "wgpu-backend")]
    fn new(batch_size: usize) -> Self {
        let config = crate::GpuTractConfig {
            batch_size: batch_size as u32,
            tract_segments: DEFAULT_TRACT_SEGMENTS as u32,
            nasal_segments: DEFAULT_NASAL_SEGMENTS as u32,
            velum_index: ((DEFAULT_TRACT_SEGMENTS * 45) / 100) as u32,
            wall_retention: 1.0 - BASE_WALL_DAMPING,
            lip_reflection: -0.82,
            nostril_reflection: -0.85,
            velum_open: EVAL_VELUM_OPEN,
        };
        let gpu = crate::backend::GpuWaveguideEngine::new_headless(config).ok();
        let mut excitations = Vec::with_capacity(IMPULSE_STEPS);
        for step in 0..IMPULSE_STEPS {
            let val = if step == 0 { 1.0_f32 } else { 0.0_f32 };
            excitations.push(vec![val; batch_size]);
        }
        Self { gpu, excitations }
    }

    #[cfg(not(feature = "wgpu-backend"))]
    const fn new(batch_size: usize) -> Self {
        Self {
            _batch_size: batch_size,
        }
    }

    /// Evaluates `IMPULSE_STEPS` of the 1D branched waveguide impulse response for every candidate,
    /// returning one radiated waveform (`Vec<f32>`) per candidate.
    #[cfg_attr(not(feature = "wgpu-backend"), allow(clippy::unused_self))]
    fn evaluate_population(&mut self, population: &[Anatomy]) -> Vec<Vec<f32>> {
        #[cfg(feature = "wgpu-backend")]
        if let Some(gpu) = self.gpu.as_mut() {
            let (areas, nasal_areas) = build_population_areas(population);
            if let Ok(steps_by_voice) = gpu.run_batch(&areas, &nasal_areas, &self.excitations) {
                return transpose_and_radiate(population.len(), &steps_by_voice);
            }
        }

        evaluate_population_cpu(population)
    }
}

/// Transposes GPU `[step][voice]` raw lip outputs into per-voice radiated impulse responses.
#[cfg(feature = "wgpu-backend")]
fn transpose_and_radiate(voice_count: usize, steps_by_voice: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut responses = vec![Vec::with_capacity(steps_by_voice.len()); voice_count];
    let mut prev = vec![0.0_f32; voice_count];

    for step in steps_by_voice {
        for voice in 0..voice_count {
            let combined = step[voice];
            let radiated = combined - 0.92 * prev[voice];
            prev[voice] = combined;
            responses[voice].push(radiated);
        }
    }
    responses
}

/// Batched CPU fallback evaluating each candidate's impulse response via [`VocalTract`].
fn evaluate_population_cpu(population: &[Anatomy]) -> Vec<Vec<f32>> {
    let (areas, _nasal_areas) = build_population_areas(population);
    let mut responses = Vec::with_capacity(population.len());
    let mut rng = Rng::new(0x5A17_0001);

    for (idx, anatomy) in population.iter().enumerate() {
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        let start = idx * DEFAULT_TRACT_SEGMENTS;
        tract
            .areas_mut()
            .copy_from_slice(&areas[start..start + DEFAULT_TRACT_SEGMENTS]);

        let mut ir = Vec::with_capacity(IMPULSE_STEPS);
        for step in 0..IMPULSE_STEPS {
            let exc = if step == 0 { 1.0_f32 } else { 0.0_f32 };
            let out = tract.step(exc, 0.0, EVAL_VELUM_OPEN, anatomy.wall_damping, &mut rng);
            ir.push(out);
        }
        responses.push(ir);
    }
    responses
}

/// Scores a candidate anatomy by comparing its impulse-response formants against `target_formants`.
fn score_candidate(
    candidate: Anatomy,
    ir: &[f32],
    target_formants: [f32; 3],
    prior_anatomy: Anatomy,
) -> f32 {
    // Physical effective sample rate of a `DEFAULT_TRACT_SEGMENTS` waveguide of length `L`.
    let sound_speed = if candidate.gas_sound_speed_cm_s.is_finite()
        && candidate.gas_sound_speed_cm_s > 0.0
    {
        candidate.gas_sound_speed_cm_s.clamp(8_000.0, 150_000.0)
    } else {
        SOUND_SPEED_CM_S
    };
    let fs_eff =
        (sound_speed * (DEFAULT_TRACT_SEGMENTS as f32)) / (2.0 * candidate.tract_length_cm);

    // Apply candidate wall-damping differential envelope and a smooth right-half Hann window.
    let damp_delta = (candidate.wall_damping - BASE_WALL_DAMPING).clamp(-0.025, 0.025);
    let step_decay = (1.0 - damp_delta).clamp(0.96, 1.04);

    let mut re = [0.0_f32; FFT_SIZE];
    let mut im = [0.0_f32; FFT_SIZE];
    let len = ir.len().min(FFT_SIZE);
    let mut env = 1.0_f32;
    for i in 0..len {
        let hann = f32::midpoint(1.0, (PI * (i as f32) / (len as f32)).cos());
        re[i] = ir[i] * hann * env;
        env *= step_decay;
    }

    fft_in_place(&mut re, &mut im);

    let half = FFT_SIZE / 2;
    let mut mag = [0.0_f32; FFT_SIZE / 2];
    for k in 0..half {
        mag[k] = re[k].hypot(im[k]);
    }

    let [f1, f2, f3] = extract_formants_from_spectrum(&mag, fs_eff);

    let e1 = ((f1 - target_formants[0]) / target_formants[0].max(200.0)).abs();
    let e2 = ((f2 - target_formants[1]) / target_formants[1].max(600.0)).abs();
    let e3 = ((f3 - target_formants[2]) / target_formants[2].max(1500.0)).abs();

    // Mild anatomical regularization so nasal length and eigenmodes stay physically well-behaved.
    let nasal_ratio_err = ((candidate.nasal_length_cm / candidate.tract_length_cm) - 0.70).abs();
    let damping_prior_err = ((candidate.wall_damping - prior_anatomy.wall_damping) / 0.02).abs();
    let eigen_norm = candidate
        .tract_eigenmodes
        .iter()
        .map(|&m| m * m)
        .sum::<f32>()
        .sqrt();

    1.0 * e1
        + 1.4 * e2
        + 2.0 * e3
        + 0.15 * nasal_ratio_err
        + 0.05 * damping_prior_err
        + 0.06 * eigen_norm
}

/// Extracts `[F1, F2, F3]` formant peak frequencies (Hz) from a positive-frequency magnitude spectrum.
fn extract_formants_from_spectrum(mag: &[f32], sample_rate: f32) -> [f32; 3] {
    let bin_hz = sample_rate / (FFT_SIZE as f32);
    let f1 = find_peak_hz(mag, bin_hz, 240.0, 950.0, 500.0);
    let f2 = find_peak_hz(mag, bin_hz, (f1 + 250.0).max(850.0), 2450.0, 1500.0);
    let f3 = find_peak_hz(mag, bin_hz, (f2 + 300.0).max(1850.0), 3850.0, 2500.0);
    [f1, f2, f3]
}

/// Finds the strongest spectral peak in `[min_hz, max_hz]` with parabolic bin interpolation.
fn find_peak_hz(mag: &[f32], bin_hz: f32, min_hz: f32, max_hz: f32, fallback_hz: f32) -> f32 {
    if mag.len() < 3 || bin_hz <= 0.0 {
        return fallback_hz;
    }
    let lo = ((min_hz / bin_hz).floor() as usize).clamp(1, mag.len() - 2);
    let hi = ((max_hz / bin_hz).ceil() as usize).clamp(lo, mag.len() - 2);

    let mut best_local: Option<(usize, f32)> = None;
    let mut best_any = (lo, mag[lo]);

    for k in lo..=hi {
        let v = mag[k];
        if v > best_any.1 {
            best_any = (k, v);
        }
        if v >= mag[k - 1]
            && v >= mag[k + 1]
            && best_local.is_none_or(|(_, prev_best)| v > prev_best)
        {
            best_local = Some((k, v));
        }
    }

    let (peak_bin, _) = best_local.unwrap_or(best_any);
    let left = mag[peak_bin - 1];
    let center = mag[peak_bin];
    let right = mag[peak_bin + 1];
    let denom = left - 2.0 * center + right;
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    ((peak_bin as f32) + delta) * bin_hz
}

/// In-place radix-2 Cooley–Tukey FFT for power-of-two lengths.
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2_usize;
    while len <= n {
        let half = len / 2;
        let angle_step = -TAU / (len as f32);
        let (w_step_im, w_step_re) = angle_step.sin_cos();

        let mut start = 0_usize;
        while start < n {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let t_re = w_re * re[v_idx] - w_im * im[v_idx];
                let t_im = w_re * im[v_idx] + w_im * re[v_idx];

                re[v_idx] = re[u_idx] - t_re;
                im[v_idx] = im[u_idx] - t_im;
                re[u_idx] += t_re;
                im[u_idx] += t_im;

                let next_re = w_re * w_step_re - w_im * w_step_im;
                let next_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_re;
                w_im = next_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_anatomy_batched_produces_valid_bounded_speaker_profile() {
        let initial = CloneReport {
            profile: SpeakerProfile::neutral_male(),
            voiced_frames: 48,
            median_f0_hz: 195.0,
            f0_range_semitones: 7.5,
            formants_hz: [560.0, 1780.0, 2950.0],
            harmonicity: 0.84,
            speaking_rate: 1.05,
            glottal_wavetable: None,
            effort_wavetables: [None, None, None],
        };

        let config = BatchFitConfig {
            population_size: 16,
            generations: 6,
            seed: 42,
        };

        let fitted = fit_anatomy_batched(&initial, config);

        assert_eq!(fitted.name, initial.profile.name);
        assert_eq!(fitted.habits, initial.profile.habits);

        let a = fitted.anatomy;
        assert!(a.tract_length_cm.is_finite());
        assert!(a.pharynx_ratio.is_finite());
        assert!(a.nasal_length_cm.is_finite());
        assert!(a.wall_damping.is_finite());
        for &mode in &a.tract_eigenmodes {
            assert!(
                mode.is_finite() && (EIGENMODE_MIN..=EIGENMODE_MAX).contains(&mode),
                "tract_eigenmode out of bounds: {mode}"
            );
        }

        assert!(
            (TRACT_LEN_MIN..=TRACT_LEN_MAX).contains(&a.tract_length_cm),
            "tract_length_cm out of bounds: {}",
            a.tract_length_cm
        );
        assert!(
            (PHARYNX_RATIO_MIN..=PHARYNX_RATIO_MAX).contains(&a.pharynx_ratio),
            "pharynx_ratio out of bounds: {}",
            a.pharynx_ratio
        );
        assert!(
            (NASAL_LEN_MIN..=NASAL_LEN_MAX).contains(&a.nasal_length_cm),
            "nasal_length_cm out of bounds: {}",
            a.nasal_length_cm
        );
        assert!(
            (WALL_DAMPING_MIN..=WALL_DAMPING_MAX).contains(&a.wall_damping),
            "wall_damping out of bounds: {}",
            a.wall_damping
        );
    }

    #[test]
    fn fit_anatomy_batched_evolves_eigenmodes_and_reduces_formant_loss() {
        let initial = CloneReport {
            profile: SpeakerProfile::neutral_male(),
            voiced_frames: 64,
            median_f0_hz: 175.0,
            f0_range_semitones: 7.0,
            formants_hz: [640.0, 1880.0, 3020.0],
            harmonicity: 0.85,
            speaking_rate: 1.0,
            glottal_wavetable: None,
            effort_wavetables: [None, None, None],
        };

        let mut evaluator = BatchEvaluator::new(1);
        let init_ir = evaluator.evaluate_population(&[initial.profile.anatomy]);
        let initial_loss = score_candidate(
            initial.profile.anatomy,
            &init_ir[0],
            initial.formants_hz,
            initial.profile.anatomy,
        );

        let fitted = fit_anatomy_batched(
            &initial,
            BatchFitConfig {
                population_size: 24,
                generations: 8,
                seed: 1337,
            },
        );

        let fit_ir = evaluator.evaluate_population(&[fitted.anatomy]);
        let fitted_loss = score_candidate(
            fitted.anatomy,
            &fit_ir[0],
            initial.formants_hz,
            initial.profile.anatomy,
        );

        for &mode in &fitted.anatomy.tract_eigenmodes {
            assert!(
                mode.is_finite() && (EIGENMODE_MIN..=EIGENMODE_MAX).contains(&mode),
                "fitted tract_eigenmode out of bounds: {mode}"
            );
        }
        assert!(
            fitted
                .anatomy
                .tract_eigenmodes
                .iter()
                .any(|&m| m.abs() > 1e-4),
            "expected batched fitter to evolve non-zero tract_eigenmodes: {:?}",
            fitted.anatomy.tract_eigenmodes
        );
        assert!(
            fitted_loss < initial_loss,
            "expected batched 8D fitter to reduce formant loss ({fitted_loss} vs {initial_loss})"
        );
    }
}
