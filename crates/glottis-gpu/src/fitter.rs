//! GPU-accelerated (with CPU fallback) batched evolutionary anatomical vocal-tract & Voice DNA
//! fitter.
//!
//! Provides:
//! - [`fit_anatomy_batched`]: 8-dimensional batched evolutionary anatomical fitter
//!   (`tract_length_cm`, `pharynx_ratio`, `nasal_length_cm`, `wall_damping`, and 4-mode log-area
//!   `tract_eigenmodes[0..4]`) against [`glottis_core::CloneReport::formants_hz`].
//! - [`fit_voice_dna_gpu`]: Massively parallel 12-dimensional inverse-physics Voice DNA fitter
//!   jointly evolving the 8 core anatomical dimensions plus `piriform_asymmetry_cm`,
//!   `vallecula_depth_cm`, `epilarynx_twang`, and `habits.glottal_rd` against both batched 1D
//!   waveguide `F1/F2/F3` formant accuracy and 13-band Byrne (1994) LTAS spectral-envelope
//!   accuracy (`population_size` chunked cleanly up to `4096`+).

use core::f32::consts::{PI, TAU};

use glottis_core::articulator::{ArticulatorTarget, build_tract_areas};
use glottis_core::benchmark::{BYRNE_BANDS_HZ, measure_13band_ltas_db};
use glottis_core::rng::Rng;
use glottis_core::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, VocalTract};
use glottis_core::{Anatomy, CloneReport, SpeakerProfile};

use crate::default_nasal_areas;

/// Speed of sound in warm humid vocal-tract air (cm/s).
const SOUND_SPEED_CM_S: f32 = 35_000.0;
/// Reference adult male vocal-tract length in centimeters (Fant 1960).
const REF_TRACT_LENGTH_CM: f32 = 17.5;
/// Number of waveguide impulse-response steps evaluated per generation.
const IMPULSE_STEPS: usize = 256;
/// Zero-padded radix-2 FFT size for sub-100 Hz bin spacing before parabolic interpolation.
const FFT_SIZE: usize = 512;
/// Nominal velum opening used during impulse-response evaluation so nasal coupling is active.
const EVAL_VELUM_OPEN: f32 = 0.12;
/// Baseline soft-tissue damping used in the shared GPU uniform buffer.
const BASE_WALL_DAMPING: f32 = 0.014;
/// Maximum number of parallel voices dispatched per single GPU waveguide batch chunk
/// (enabling populations up to `4096`+ within compact staging VRAM).
const MAX_GPU_CHUNK_SIZE: usize = 512;
/// Relative bandwidth of an ANSI S1.11 one-third-octave band (`2^(1/6) - 2^(-1/6)`).
const ONE_THIRD_OCTAVE_BW_RATIO: f32 = 0.231_563_12;

/// Anatomical and Voice DNA parameter bounds matching `glottis-core`.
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
const PIRIFORM_ASYM_MIN: f32 = 0.0;
const PIRIFORM_ASYM_MAX: f32 = 0.85;
const VALLECULA_DEPTH_MIN: f32 = 0.65;
const VALLECULA_DEPTH_MAX: f32 = 2.35;
const EPILARYNX_TWANG_MIN: f32 = 0.0;
const EPILARYNX_TWANG_MAX: f32 = 1.0;
const GLOTTAL_RD_MIN: f32 = 0.55;
const GLOTTAL_RD_MAX: f32 = 2.10;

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

/// Massively parallel 12-dimension evolutionary inverse-physics Voice DNA fitter.
///
/// Jointly evolves all 12 physical Voice DNA dimensions across large parallel populations
/// (cleanly chunking GPU dispatches for `population_size` up to `4096`+):
/// - `1.` `tract_length_cm` (`13.2..=19.5`)
/// - `2.` `pharynx_ratio` (`0.40..=0.54`)
/// - `3.` `nasal_length_cm` (`9.8..=13.8`)
/// - `4.` `wall_damping` (`0.008..=0.032`)
/// - `5–8.` 4-mode `tract_eigenmodes[0..4]` (`-0.35..=0.35`)
/// - `9.` `piriform_asymmetry_cm` (`0.0..=0.85`)
/// - `10.` `vallecula_depth_cm` (`0.65..=2.35`)
/// - `11.` `epilarynx_twang` (`0.0..=1.0`)
/// - `12.` `habits.glottal_rd` (`0.55..=2.10`)
///
/// Every candidate is scored jointly against:
/// - Batched 1D branched waveguide formant accuracy (`F1/F2/F3` against `initial.formants_hz`),
///   dispatched in parallel via `wgpu` `crate::backend::GpuWaveguideEngine` when compiled with
///   `--features wgpu-backend` (with seamless CPU fallback otherwise); and
/// - 13-band Byrne (1994) LTAS spectral-envelope accuracy against
///   [`glottis_core::benchmark::measure_13band_ltas_db`] when `reference_samples` contains active
///   speech audio, modeling twin asymmetric piriform notches, vallecula dip, epilaryngeal
///   `2.8–3.2 kHz` twang clustering, and Fant `Rd` glottal tilt directly on each candidate's
///   waveguide spectrum.
#[must_use]
pub fn fit_voice_dna_gpu(
    initial: &CloneReport,
    reference_samples: &[f32],
    sample_rate_hz: f32,
    config: BatchFitConfig,
) -> SpeakerProfile {
    let mut profile = initial.profile.clone();
    let init_cand = clamp_voice_dna(VoiceDnaCandidate {
        anatomy: profile.anatomy,
        glottal_rd: profile.habits.glottal_rd,
    });
    profile.anatomy = init_cand.anatomy;
    profile.habits.glottal_rd = init_cand.glottal_rd;

    let pop_size = config.population_size.clamp(1, 16_384);
    if config.generations == 0 {
        return profile;
    }

    let scoring_ctx =
        build_dna_scoring_context(initial, &init_cand, reference_samples, sample_rate_hz);
    let mut evaluator = BatchEvaluator::new(pop_size);
    let mut rng = Rng::new(config.seed);

    let mut best_cand = init_cand;
    let mut elites = vec![best_cand];
    let mut best_loss = f32::INFINITY;
    let tract_lo = (init_cand.anatomy.tract_length_cm - 1.15).max(TRACT_LEN_MIN);
    let tract_hi = (init_cand.anatomy.tract_length_cm + 1.15).min(TRACT_LEN_MAX);

    for generation in 0..config.generations {
        let scale = 1.0 - 0.68 * ((generation as f32) / (config.generations as f32));
        let mut population = Vec::with_capacity(pop_size);
        population.push(best_cand);

        for idx in 1..pop_size {
            let mut candidate = if elites.len() >= 2 && idx.is_multiple_of(3) {
                let first_parent = elites[idx % elites.len()];
                let second_parent = elites[(idx / 3 + 1) % elites.len()];
                let child = recombine_voice_dna(&first_parent, &second_parent, &mut rng);
                mutate_voice_dna(&child, scale * 0.75, &mut rng)
            } else {
                let parent = elites[idx % elites.len()];
                mutate_voice_dna(&parent, scale, &mut rng)
            };
            candidate.anatomy.tract_length_cm =
                candidate.anatomy.tract_length_cm.clamp(tract_lo, tract_hi);
            population.push(candidate);
        }

        let anatomies: Vec<Anatomy> = population.iter().map(|c| c.anatomy).collect();
        let responses = evaluator.evaluate_population_inner(&anatomies, true);

        let mut scored: Vec<(f32, VoiceDnaCandidate)> = population
            .iter()
            .zip(&responses)
            .map(|(cand, ir)| (score_voice_dna_candidate(cand, ir, &scoring_ctx), *cand))
            .collect();
        scored.sort_by(|left, right| left.0.total_cmp(&right.0));

        if let Some(&(top_loss, top_cand)) = scored.first()
            && top_loss < best_loss
        {
            best_loss = top_loss;
            best_cand = top_cand;
        }

        let elite_count = (pop_size / 6).clamp(2, 16).min(pop_size);
        elites = scored
            .iter()
            .take(elite_count)
            .map(|&(_, cand)| cand)
            .collect();
        if elites.is_empty() {
            elites.push(best_cand);
        }
    }

    let final_cand = clamp_voice_dna(best_cand);
    profile.anatomy = final_cand.anatomy;
    profile.habits.glottal_rd = final_cand.glottal_rd;
    profile
}

/// 12-dimensional physical Voice DNA candidate combining [`Anatomy`] and Fant `Rd`.
#[derive(Debug, Clone, Copy)]
struct VoiceDnaCandidate {
    anatomy: Anatomy,
    glottal_rd: f32,
}

/// Shared immutable scoring targets and priors for [`fit_voice_dna_gpu`].
struct DnaScoringContext {
    target_formants: [f32; 3],
    prior: VoiceDnaCandidate,
    f0_ref_hz: f32,
    target_ltas_db: Option<[f32; 13]>,
}

/// Constructs [`DnaScoringContext`] including optional 13-band Byrne LTAS reference measurements.
fn build_dna_scoring_context(
    initial: &CloneReport,
    prior: &VoiceDnaCandidate,
    reference_samples: &[f32],
    sample_rate_hz: f32,
) -> DnaScoringContext {
    let f0_ref_hz = if initial.median_f0_hz.is_finite() && initial.median_f0_hz >= 55.0 {
        initial.median_f0_hz.clamp(55.0, 450.0)
    } else if initial.profile.habits.base_f0_hz.is_finite()
        && initial.profile.habits.base_f0_hz >= 55.0
    {
        initial.profile.habits.base_f0_hz.clamp(55.0, 450.0)
    } else {
        120.0
    };

    let ref_peak =
        reference_samples.iter().fold(
            0.0_f32,
            |acc, &s| if s.is_finite() { acc.max(s.abs()) } else { acc },
        );
    let target_ltas_db = if reference_samples.len() >= 64
        && sample_rate_hz.is_finite()
        && sample_rate_hz >= 8_000.0
        && ref_peak >= 1e-5
    {
        Some(measure_13band_ltas_db(reference_samples, sample_rate_hz))
    } else {
        None
    };

    DnaScoringContext {
        target_formants: initial.formants_hz,
        prior: *prior,
        f0_ref_hz,
        target_ltas_db,
    }
}

/// Clamps all 12 Voice DNA dimensions cleanly into their physical operating bounds.
fn clamp_voice_dna(mut cand: VoiceDnaCandidate) -> VoiceDnaCandidate {
    let finite_or = |val: f32, fallback: f32| if val.is_finite() { val } else { fallback };
    cand.anatomy = clamp_anatomy(cand.anatomy);
    cand.anatomy.piriform_asymmetry_cm = finite_or(cand.anatomy.piriform_asymmetry_cm, 0.34)
        .clamp(PIRIFORM_ASYM_MIN, PIRIFORM_ASYM_MAX);
    cand.anatomy.vallecula_depth_cm = finite_or(cand.anatomy.vallecula_depth_cm, 1.30)
        .clamp(VALLECULA_DEPTH_MIN, VALLECULA_DEPTH_MAX);
    cand.anatomy.epilarynx_twang = finite_or(cand.anatomy.epilarynx_twang, 0.24)
        .clamp(EPILARYNX_TWANG_MIN, EPILARYNX_TWANG_MAX);
    cand.glottal_rd = finite_or(cand.glottal_rd, 0.95).clamp(GLOTTAL_RD_MIN, GLOTTAL_RD_MAX);
    cand
}

/// Recombines two elite 12-D Voice DNA candidates via smooth per-gene interpolation.
fn recombine_voice_dna(
    first_parent: &VoiceDnaCandidate,
    second_parent: &VoiceDnaCandidate,
    rng: &mut Rng,
) -> VoiceDnaCandidate {
    let mut mix = |a: f32, b: f32| -> f32 {
        let w = f32::midpoint(rng.next_bipolar(), 1.0).clamp(0.0, 1.0);
        a + (b - a) * w
    };
    let mut child = *first_parent;
    child.anatomy.tract_length_cm = mix(
        first_parent.anatomy.tract_length_cm,
        second_parent.anatomy.tract_length_cm,
    );
    child.anatomy.pharynx_ratio = mix(
        first_parent.anatomy.pharynx_ratio,
        second_parent.anatomy.pharynx_ratio,
    );
    child.anatomy.nasal_length_cm = mix(
        first_parent.anatomy.nasal_length_cm,
        second_parent.anatomy.nasal_length_cm,
    );
    child.anatomy.wall_damping = mix(
        first_parent.anatomy.wall_damping,
        second_parent.anatomy.wall_damping,
    );
    for idx in 0..4 {
        child.anatomy.tract_eigenmodes[idx] = mix(
            first_parent.anatomy.tract_eigenmodes[idx],
            second_parent.anatomy.tract_eigenmodes[idx],
        );
    }
    child.anatomy.piriform_asymmetry_cm = mix(
        first_parent.anatomy.piriform_asymmetry_cm,
        second_parent.anatomy.piriform_asymmetry_cm,
    );
    child.anatomy.vallecula_depth_cm = mix(
        first_parent.anatomy.vallecula_depth_cm,
        second_parent.anatomy.vallecula_depth_cm,
    );
    child.anatomy.epilarynx_twang = mix(
        first_parent.anatomy.epilarynx_twang,
        second_parent.anatomy.epilarynx_twang,
    );
    child.glottal_rd = mix(first_parent.glottal_rd, second_parent.glottal_rd);
    clamp_voice_dna(child)
}

/// Applies bounded stochastic mutations to all 12 Voice DNA dimensions.
fn mutate_voice_dna(base: &VoiceDnaCandidate, scale: f32, rng: &mut Rng) -> VoiceDnaCandidate {
    let mut cand = *base;
    cand.anatomy = mutate_anatomy(base.anatomy, scale, rng);
    cand.anatomy.piriform_asymmetry_cm += rng.next_bipolar() * 0.24 * scale;
    cand.anatomy.vallecula_depth_cm += rng.next_bipolar() * 0.48 * scale;
    cand.anatomy.epilarynx_twang += rng.next_bipolar() * 0.30 * scale;
    cand.glottal_rd += rng.next_bipolar() * 0.42 * scale;
    clamp_voice_dna(cand)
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

/// Applies Sundberg / Titze–Story epilaryngeal tube narrowing (`u < 0.17`) and mild
/// laryngopharyngeal expansion (`0.17..0.32`) in log-area space for `epilarynx_twang`.
fn apply_epilarynx_twang(areas_cm2: &mut [f32], twang_raw: f32) {
    let n = areas_cm2.len();
    if n < 4 {
        return;
    }
    let twang = if twang_raw.is_finite() {
        twang_raw.clamp(EPILARYNX_TWANG_MIN, EPILARYNX_TWANG_MAX)
    } else {
        0.24
    };
    let twang_drive = ((twang - 0.18) / 0.82).clamp(-0.22, 1.0);
    if twang_drive.abs() < 1e-4 {
        return;
    }
    let denom = (n - 1) as f32;
    for (i, area) in areas_cm2.iter_mut().enumerate() {
        let u = (i as f32) / denom;
        let mut log_a = area.max(0.05).ln();
        if u < 0.17 {
            let w_epi = if u <= 0.11 {
                1.0_f32
            } else {
                f32::midpoint(1.0, (PI * (u - 0.11) / 0.06).cos())
            };
            if twang_drive >= 0.0 {
                let target_horn = (0.48_f32 + 0.14 * (u / 0.17)).ln();
                let blend = (twang_drive * w_epi * 0.90).clamp(0.0, 0.92);
                log_a = log_a * (1.0 - blend) + target_horn * blend;
            } else {
                log_a += -0.60 * twang_drive * w_epi;
            }
        } else if twang_drive > 0.0 && u < 0.32 {
            let dist = ((u - 0.24) / 0.08).abs();
            if dist < 1.0 {
                let w_exp = f32::midpoint(1.0, (PI * dist).cos());
                log_a += 0.38 * twang_drive * w_exp;
            }
        }
        *area = log_a.exp().clamp(0.05, 16.0);
    }
}

/// Builds per-voice tract and nasal area arrays for a population of candidate anatomies,
/// applying each candidate's 4-mode `tract_eigenmodes` and optional `epilarynx_twang` shaping.
fn build_population_areas_impl(
    population: &[Anatomy],
    include_twang: bool,
) -> (Vec<f32>, Vec<f32>) {
    let neutral = ArticulatorTarget::neutral();
    let base_nasal = default_nasal_areas(DEFAULT_NASAL_SEGMENTS);

    let mut areas = Vec::with_capacity(population.len() * DEFAULT_TRACT_SEGMENTS);
    let mut nasal_areas = Vec::with_capacity(population.len() * DEFAULT_NASAL_SEGMENTS);
    let mut voice_areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];

    for anatomy in population {
        build_tract_areas(&neutral, anatomy, &mut voice_areas);
        apply_tract_eigenmodes(&mut voice_areas, anatomy.tract_eigenmodes);
        if include_twang {
            apply_epilarynx_twang(&mut voice_areas, anatomy.epilarynx_twang);
        }
        areas.extend_from_slice(&voice_areas);

        // Modulate nasal cavity cross-section mildly with candidate nasal length.
        let nasal_scale = (anatomy.nasal_length_cm / 12.2).clamp(0.75, 1.25);
        for &a in &base_nasal {
            nasal_areas.push((a * nasal_scale).max(0.35));
        }
    }

    (areas, nasal_areas)
}

/// Batched impulse-response evaluator that prefers chunked `wgpu` compute dispatches (supporting
/// arbitrary population sizes up to `4096`+) and falls back cleanly to CPU.
struct BatchEvaluator {
    chunk_size: usize,
    #[cfg(feature = "wgpu-backend")]
    gpu: Option<crate::backend::GpuWaveguideEngine>,
    #[cfg(feature = "wgpu-backend")]
    excitations: Vec<Vec<f32>>,
}

impl BatchEvaluator {
    fn new(batch_size: usize) -> Self {
        Self::with_chunk_size(batch_size, MAX_GPU_CHUNK_SIZE)
    }

    #[cfg(feature = "wgpu-backend")]
    fn with_chunk_size(batch_size: usize, max_chunk: usize) -> Self {
        let chunk_size = batch_size.clamp(1, max_chunk.max(1));
        let config = crate::GpuTractConfig {
            batch_size: chunk_size as u32,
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
            excitations.push(vec![val; chunk_size]);
        }
        Self {
            chunk_size,
            gpu,
            excitations,
        }
    }

    #[cfg(not(feature = "wgpu-backend"))]
    fn with_chunk_size(batch_size: usize, max_chunk: usize) -> Self {
        Self {
            chunk_size: batch_size.clamp(1, max_chunk.max(1)),
        }
    }

    /// Evaluates `IMPULSE_STEPS` of the 1D branched waveguide impulse response for every candidate
    /// in the 8-D fitter, returning one radiated waveform (`Vec<f32>`) per candidate.
    fn evaluate_population(&mut self, population: &[Anatomy]) -> Vec<Vec<f32>> {
        self.evaluate_population_inner(population, false)
    }

    /// Evaluates `IMPULSE_STEPS` across `population`, chunking large populations at
    /// `self.chunk_size` so `4096`-candidate GPU runs fit comfortably in staging VRAM.
    fn evaluate_population_inner(
        &mut self,
        population: &[Anatomy],
        include_twang: bool,
    ) -> Vec<Vec<f32>> {
        if population.is_empty() {
            return Vec::new();
        }

        #[cfg(feature = "wgpu-backend")]
        if let Some(gpu) = self.gpu.as_mut() {
            let mut all_responses = Vec::with_capacity(population.len());
            let mut gpu_ok = true;
            for chunk in population.chunks(self.chunk_size) {
                let chunk_len = chunk.len();
                let (areas, nasal_areas) = if chunk_len == self.chunk_size {
                    build_population_areas_impl(chunk, include_twang)
                } else {
                    let mut padded = Vec::with_capacity(self.chunk_size);
                    padded.extend_from_slice(chunk);
                    while padded.len() < self.chunk_size {
                        padded.push(chunk[0]);
                    }
                    build_population_areas_impl(&padded, include_twang)
                };
                if let Ok(steps_by_voice) = gpu.run_batch(&areas, &nasal_areas, &self.excitations) {
                    let mut chunk_ir = transpose_and_radiate(self.chunk_size, &steps_by_voice);
                    chunk_ir.truncate(chunk_len);
                    all_responses.extend(chunk_ir);
                } else {
                    gpu_ok = false;
                    break;
                }
            }
            if gpu_ok && all_responses.len() == population.len() {
                return all_responses;
            }
        }

        let mut cpu_responses = Vec::with_capacity(population.len());
        for chunk in population.chunks(self.chunk_size) {
            cpu_responses.extend(evaluate_population_cpu_impl(chunk, include_twang));
        }
        cpu_responses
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
fn evaluate_population_cpu_impl(population: &[Anatomy], include_twang: bool) -> Vec<Vec<f32>> {
    let (areas, _nasal_areas) = build_population_areas_impl(population, include_twang);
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

/// Computes the candidate's effective waveguide sample rate and positive-frequency FFT magnitude
/// spectrum (`FFT_SIZE / 2` bins) with candidate wall-damping differential decay and Hann window.
fn compute_candidate_spectrum(candidate: Anatomy, ir: &[f32]) -> (f32, [f32; FFT_SIZE / 2]) {
    let sound_speed =
        if candidate.gas_sound_speed_cm_s.is_finite() && candidate.gas_sound_speed_cm_s > 0.0 {
            candidate.gas_sound_speed_cm_s.clamp(8_000.0, 150_000.0)
        } else {
            SOUND_SPEED_CM_S
        };
    let fs_eff =
        (sound_speed * (DEFAULT_TRACT_SEGMENTS as f32)) / (2.0 * candidate.tract_length_cm);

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

    let mut mag = [0.0_f32; FFT_SIZE / 2];
    for k in 0..(FFT_SIZE / 2) {
        mag[k] = re[k].hypot(im[k]);
    }
    (fs_eff, mag)
}

/// Scores a candidate anatomy by comparing its impulse-response formants against `target_formants`.
fn score_candidate(
    candidate: Anatomy,
    ir: &[f32],
    target_formants: [f32; 3],
    prior_anatomy: Anatomy,
) -> f32 {
    let (fs_eff, mag) = compute_candidate_spectrum(candidate, ir);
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

/// Scores a 12-D Voice DNA candidate jointly on waveguide formant accuracy (`F1/F2/F3`) and
/// 13-band Byrne LTAS spectral-envelope accuracy (modeling piriform split notches, vallecula dip,
/// epilaryngeal `2.8–3.2 kHz` twang cluster, and Fant `Rd` high-frequency tilt).
fn score_voice_dna_candidate(cand: &VoiceDnaCandidate, ir: &[f32], ctx: &DnaScoringContext) -> f32 {
    let (fs_eff, mag) = compute_candidate_spectrum(cand.anatomy, ir);
    let [f1, f2, f3] = extract_formants_from_spectrum(&mag, fs_eff);

    let e1 = ((f1 - ctx.target_formants[0]) / ctx.target_formants[0].max(200.0)).abs();
    let e2 = ((f2 - ctx.target_formants[1]) / ctx.target_formants[1].max(600.0)).abs();
    let e3 = ((f3 - ctx.target_formants[2]) / ctx.target_formants[2].max(1_500.0)).abs();
    let formant_loss = 1.0 * e1 + 1.4 * e2 + 2.0 * e3;

    let ltas_loss = if let Some(target_ltas) = ctx.target_ltas_db {
        let pred_ltas = predict_13band_ltas_db(cand, &mag, fs_eff, ctx.f0_ref_hz);
        let start_band = usize::from(ctx.f0_ref_hz >= 175.0);
        let count = (BYRNE_BANDS_HZ.len() - start_band) as f32;
        let pred_mean = pred_ltas[start_band..].iter().sum::<f32>() / count;
        let target_mean = target_ltas[start_band..].iter().sum::<f32>() / count;
        let mse = pred_ltas[start_band..]
            .iter()
            .zip(&target_ltas[start_band..])
            .map(|(&pred_db, &targ_db)| {
                let diff = (pred_db - pred_mean) - (targ_db - target_mean);
                diff * diff
            })
            .sum::<f32>()
            / count;
        0.08 * mse.sqrt()
    } else {
        0.0
    };

    let tract_prior_err =
        ((cand.anatomy.tract_length_cm - ctx.prior.anatomy.tract_length_cm) / 1.2).abs();
    let nasal_ratio_err =
        ((cand.anatomy.nasal_length_cm / cand.anatomy.tract_length_cm) - 0.70).abs();
    let damping_prior_err =
        ((cand.anatomy.wall_damping - ctx.prior.anatomy.wall_damping) / 0.02).abs();
    let eigen_norm = cand
        .anatomy
        .tract_eigenmodes
        .iter()
        .map(|&m| m * m)
        .sum::<f32>()
        .sqrt();
    let dna_prior_err = ((cand.anatomy.piriform_asymmetry_cm
        - ctx.prior.anatomy.piriform_asymmetry_cm)
        / 0.85)
        .abs()
        + ((cand.anatomy.vallecula_depth_cm - ctx.prior.anatomy.vallecula_depth_cm) / 1.70).abs()
        + (cand.anatomy.epilarynx_twang - ctx.prior.anatomy.epilarynx_twang).abs()
        + ((cand.glottal_rd - ctx.prior.glottal_rd) / 1.55).abs();

    formant_loss
        + ltas_loss
        + 0.55 * tract_prior_err
        + 0.15 * nasal_ratio_err
        + 0.05 * damping_prior_err
        + 0.06 * eigen_norm
        + 0.015 * dna_prior_err
}

/// Evaluates the exact continuous-time magnitude-squared ratio (in dB) of a unity-DC
/// second-order anti-resonator/resonator pole–zero pair `(f_z, bw_z) / (f_p, bw_p)`.
#[inline]
fn pole_zero_db(freq_hz: f32, zero_hz: f32, zero_bw: f32, pole_hz: f32, pole_bw: f32) -> f32 {
    let zero_f = zero_hz.max(40.0);
    let pole_f = pole_hz.max(40.0);
    let freq_sq = freq_hz * freq_hz;
    let zero_sq = zero_f * zero_f;
    let pole_sq = pole_f * pole_f;
    let num = ((freq_sq - zero_sq) / zero_sq).powi(2) + ((freq_hz * zero_bw) / zero_sq).powi(2);
    let den = ((freq_sq - pole_sq) / pole_sq).powi(2) + ((freq_hz * pole_bw) / pole_sq).powi(2);
    10.0 * (num / den.max(1e-12)).max(1e-6).log10()
}

/// Samples a positive-frequency FFT magnitude array at `freq_hz` via linear bin interpolation.
#[inline]
fn sample_spectrum_mag(mag: &[f32], bin_hz: f32, freq_hz: f32) -> f32 {
    if mag.len() < 2 || bin_hz <= 0.0 {
        return 1e-6;
    }
    let pos = (freq_hz / bin_hz).clamp(0.0, (mag.len() - 1) as f32);
    let idx0 = (pos.floor() as usize).min(mag.len() - 2);
    let frac = pos - (idx0 as f32);
    (mag[idx0] * (1.0 - frac) + mag[idx0 + 1] * frac).max(1e-6)
}

/// Predicts a candidate's zero-mean 13-band Byrne (1994) LTAS contour (dB) directly from its
/// waveguide spectrum combined with analytical physical models of:
/// - Twin asymmetric piriform fossa split notches (`piriform_asymmetry_cm`, Dang & Honda 1997),
/// - Epiglottal vallecula side-branch dip (`vallecula_depth_cm`, Takemoto et al. 2013),
/// - Epilaryngeal `2.8–3.2 kHz` twang cluster & upper shelf (`epilarynx_twang`), and
/// - Fant (1995) `Rd` glottal flow-derivative spectral tilt (`f_a = F0 / (2π R_a)`).
fn predict_13band_ltas_db(
    cand: &VoiceDnaCandidate,
    mag: &[f32],
    fs_eff: f32,
    f0_ref_hz: f32,
) -> [f32; 13] {
    let bin_hz = fs_eff / (FFT_SIZE as f32);
    let gas_c = if cand.anatomy.gas_sound_speed_cm_s.is_finite()
        && cand.anatomy.gas_sound_speed_cm_s > 0.0
    {
        cand.anatomy.gas_sound_speed_cm_s.clamp(8_000.0, 150_000.0)
    } else {
        SOUND_SPEED_CM_S
    };

    // Twin asymmetric piriform fossa anti-resonances (`3.7–5.5 kHz`).
    let piri_len = if cand.anatomy.piriform_length_cm.is_finite() {
        cand.anatomy.piriform_length_cm.clamp(1.4, 2.8)
    } else {
        2.1
    };
    let piri_asym = cand
        .anatomy
        .piriform_asymmetry_cm
        .clamp(PIRIFORM_ASYM_MIN, PIRIFORM_ASYM_MAX);
    let left_len_cm = (piri_len - 0.5 * piri_asym).clamp(1.2, 3.2);
    let right_len_cm = (piri_len + 0.5 * piri_asym).clamp(1.2, 3.4);
    let left_piri_hz = (gas_c / (4.0 * left_len_cm)).clamp(1_500.0, 9_500.0);
    let right_piri_hz = (gas_c / (4.0 * right_len_cm)).clamp(1_500.0, 9_500.0);

    // Epiglottal vallecula side-branch anti-resonance (`~2.2–4.8 kHz`).
    let vall_depth = cand
        .anatomy
        .vallecula_depth_cm
        .clamp(VALLECULA_DEPTH_MIN, VALLECULA_DEPTH_MAX);
    let vall_len_scale = (REF_TRACT_LENGTH_CM / cand.anatomy.tract_length_cm)
        .powf(0.25)
        .clamp(0.75, 1.35);
    let vall_zero_hz =
        ((gas_c / (4.0 * vall_depth * 1.95)) * vall_len_scale).clamp(1_400.0, 7_500.0);
    let vall_pole_hz = vall_zero_hz * 1.03;

    // Epilaryngeal `2.8–3.2 kHz` twang resonance cluster & high-shelf boost.
    let twang = cand
        .anatomy
        .epilarynx_twang
        .clamp(EPILARYNX_TWANG_MIN, EPILARYNX_TWANG_MAX);
    let epi_drive = ((twang - 0.24) / 0.76).clamp(0.0, 1.0);
    let freq_scale = ((REF_TRACT_LENGTH_CM / cand.anatomy.tract_length_cm)
        * (gas_c / SOUND_SPEED_CM_S))
        .clamp(0.45, 2.40);
    let epi_hz = (2_950.0 * freq_scale.powf(0.45)).clamp(2_600.0, 3_400.0);
    let epi_pole_bw = 540.0 + (295.0 - 540.0) * epi_drive;

    // Fant (1995) `Rd` return-phase spectral-tilt corner `f_a = F0 / (2π R_a)`.
    let rd = cand.glottal_rd.clamp(GLOTTAL_RD_MIN, GLOTTAL_RD_MAX);
    let ra = ((-1.0 + 4.8 * rd) / 100.0).clamp(0.008, 0.115);
    let fa_hz = (f0_ref_hz / (TAU * ra)).clamp(140.0, 4_500.0);
    let source_corner_hz = (1.8 * f0_ref_hz).clamp(160.0, 650.0);

    // Three symmetric log-spaced probes inside each 1/3-octave band (-1/9, 0, +1/9 octave).
    let probe_scales: [f32; 3] = [2.0_f32.powf(-1.0 / 9.0), 1.0, 2.0_f32.powf(1.0 / 9.0)];

    let mut raw_db = [0.0_f32; 13];
    let mut sum_db = 0.0_f32;
    for (band_idx, &fc) in BYRNE_BANDS_HZ.iter().enumerate() {
        let mut band_power = 0.0_f32;
        for &scale in &probe_scales {
            let m = sample_spectrum_mag(mag, bin_hz, fc * scale);
            band_power += m * m;
        }
        let bw_hz = fc * ONE_THIRD_OCTAVE_BW_RATIO;
        let tract_db = 10.0 * ((band_power / 3.0) * bw_hz).max(1e-12).log10();

        let piri_db = pole_zero_db(fc, left_piri_hz, 290.0, left_piri_hz, 405.0)
            + pole_zero_db(fc, right_piri_hz, 290.0, right_piri_hz, 405.0);
        let vall_db = pole_zero_db(fc, vall_zero_hz, 300.0, vall_pole_hz, 360.0);
        let epi_db = pole_zero_db(fc, epi_hz, 540.0, epi_hz, epi_pole_bw)
            + (2.4 * twang) * (fc / (fc + 1_480.0));

        // Glottal flow-derivative + lip-radiation source contour + Fant Rd high-frequency tilt.
        let sub_f0_rolloff = if fc < f0_ref_hz {
            -18.0 * (f0_ref_hz / fc.max(40.0)).log2()
        } else {
            0.0
        };
        let base_source_db = -10.0 * (1.0 + (fc / source_corner_hz).powi(2)).log10();
        let rd_tilt_db = -10.0 * (1.0 + (fc / fa_hz).powi(2)).log10();

        let total_db =
            tract_db + piri_db + vall_db + epi_db + sub_f0_rolloff + base_source_db + rd_tilt_db;
        raw_db[band_idx] = total_db;
        sum_db += total_db;
    }

    let mean_db = sum_db / (BYRNE_BANDS_HZ.len() as f32);
    core::array::from_fn(|b| raw_db[b] - mean_db)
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
        let _gpu_guard = crate::acquire_gpu_test_lock();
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
            glottal_manifold: None,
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
        let _gpu_guard = crate::acquire_gpu_test_lock();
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
            glottal_manifold: None,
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

    #[test]
    fn fit_voice_dna_gpu_evolves_12d_bounds_and_reduces_joint_loss() {
        use glottis_core::{SynthConfig, Synthesizer, text_to_utterance};
        let _gpu_guard = crate::acquire_gpu_test_lock();

        // Synthesize a distinctive bright, twangy target voice reference with real 13-band LTAS.
        let mut target_profile = SpeakerProfile::neutral_male();
        target_profile.anatomy.tract_length_cm = 15.6;
        target_profile.anatomy.piriform_asymmetry_cm = 0.68;
        target_profile.anatomy.vallecula_depth_cm = 1.95;
        target_profile.anatomy.epilarynx_twang = 0.82;
        target_profile.habits.glottal_rd = 0.60;
        let synth_cfg = SynthConfig {
            sample_rate: 44_100,
            seed: 77,
            ..SynthConfig::default()
        };
        let utterance = text_to_utterance("see ah");
        let ref_samples = Synthesizer::new(target_profile, synth_cfg).synthesize(&utterance);

        let initial = CloneReport {
            profile: SpeakerProfile::neutral_male(),
            voiced_frames: 72,
            median_f0_hz: 155.0,
            f0_range_semitones: 7.5,
            formants_hz: [610.0, 1840.0, 2980.0],
            harmonicity: 0.86,
            speaking_rate: 1.0,
            glottal_wavetable: None,
            effort_wavetables: [None, None, None],
            glottal_manifold: None,
        };

        let init_cand = clamp_voice_dna(VoiceDnaCandidate {
            anatomy: initial.profile.anatomy,
            glottal_rd: initial.profile.habits.glottal_rd,
        });
        let scoring_ctx = build_dna_scoring_context(&initial, &init_cand, &ref_samples, 44_100.0);
        assert!(
            scoring_ctx.target_ltas_db.is_some(),
            "expected active reference audio to produce a 13-band Byrne LTAS target"
        );

        let mut evaluator = BatchEvaluator::new(1);
        let init_ir = evaluator.evaluate_population_inner(&[init_cand.anatomy], true);
        let initial_loss = score_voice_dna_candidate(&init_cand, &init_ir[0], &scoring_ctx);

        let fitted = fit_voice_dna_gpu(
            &initial,
            &ref_samples,
            44_100.0,
            BatchFitConfig {
                population_size: 48,
                generations: 8,
                seed: 2026,
            },
        );

        let fit_cand = VoiceDnaCandidate {
            anatomy: fitted.anatomy,
            glottal_rd: fitted.habits.glottal_rd,
        };
        let fit_ir = evaluator.evaluate_population_inner(&[fit_cand.anatomy], true);
        let fitted_loss = score_voice_dna_candidate(&fit_cand, &fit_ir[0], &scoring_ctx);

        // Verify all 12 Voice DNA dimensions are finite and strictly within physical bounds.
        let anat = fitted.anatomy;
        assert!((TRACT_LEN_MIN..=TRACT_LEN_MAX).contains(&anat.tract_length_cm));
        assert!((PHARYNX_RATIO_MIN..=PHARYNX_RATIO_MAX).contains(&anat.pharynx_ratio));
        assert!((NASAL_LEN_MIN..=NASAL_LEN_MAX).contains(&anat.nasal_length_cm));
        assert!((WALL_DAMPING_MIN..=WALL_DAMPING_MAX).contains(&anat.wall_damping));
        for &mode in &anat.tract_eigenmodes {
            assert!(mode.is_finite() && (EIGENMODE_MIN..=EIGENMODE_MAX).contains(&mode));
        }
        assert!(
            (PIRIFORM_ASYM_MIN..=PIRIFORM_ASYM_MAX).contains(&anat.piriform_asymmetry_cm),
            "piriform_asymmetry_cm out of bounds: {}",
            anat.piriform_asymmetry_cm
        );
        assert!(
            (VALLECULA_DEPTH_MIN..=VALLECULA_DEPTH_MAX).contains(&anat.vallecula_depth_cm),
            "vallecula_depth_cm out of bounds: {}",
            anat.vallecula_depth_cm
        );
        assert!(
            (EPILARYNX_TWANG_MIN..=EPILARYNX_TWANG_MAX).contains(&anat.epilarynx_twang),
            "epilarynx_twang out of bounds: {}",
            anat.epilarynx_twang
        );
        assert!(
            (GLOTTAL_RD_MIN..=GLOTTAL_RD_MAX).contains(&fitted.habits.glottal_rd),
            "glottal_rd out of bounds: {}",
            fitted.habits.glottal_rd
        );

        let extra_dna_delta =
            (anat.piriform_asymmetry_cm - init_cand.anatomy.piriform_asymmetry_cm).abs()
                + (anat.vallecula_depth_cm - init_cand.anatomy.vallecula_depth_cm).abs()
                + (anat.epilarynx_twang - init_cand.anatomy.epilarynx_twang).abs()
                + (fitted.habits.glottal_rd - init_cand.glottal_rd).abs();
        assert!(
            extra_dna_delta > 1e-3,
            "expected 12D Voice DNA fitter to evolve piriform/vallecula/twang/Rd dimensions"
        );
        assert!(
            fitted_loss < initial_loss,
            "expected 12D Voice DNA fitter to reduce joint formant+LTAS loss ({fitted_loss} vs {initial_loss})"
        );
    }

    #[test]
    fn fit_voice_dna_gpu_handles_large_population_batches() {
        let _gpu_guard = crate::acquire_gpu_test_lock();
        let initial = CloneReport {
            profile: SpeakerProfile::neutral_male(),
            voiced_frames: 60,
            median_f0_hz: 140.0,
            f0_range_semitones: 6.5,
            formants_hz: [540.0, 1650.0, 2720.0],
            harmonicity: 0.82,
            speaking_rate: 1.0,
            glottal_wavetable: None,
            effort_wavetables: [None, None, None],
            glottal_manifold: None,
        };

        // Verify large population batch (`population_size = 128`) with empty reference fallback.
        let fitted = fit_voice_dna_gpu(
            &initial,
            &[],
            44_100.0,
            BatchFitConfig {
                population_size: 128,
                generations: 3,
                seed: 9001,
            },
        );
        assert!(fitted.anatomy.tract_length_cm.is_finite());
        assert!(
            (PIRIFORM_ASYM_MIN..=PIRIFORM_ASYM_MAX).contains(&fitted.anatomy.piriform_asymmetry_cm)
        );
        assert!(
            (VALLECULA_DEPTH_MIN..=VALLECULA_DEPTH_MAX)
                .contains(&fitted.anatomy.vallecula_depth_cm)
        );
        assert!(
            (EPILARYNX_TWANG_MIN..=EPILARYNX_TWANG_MAX).contains(&fitted.anatomy.epilarynx_twang)
        );
        assert!((GLOTTAL_RD_MIN..=GLOTTAL_RD_MAX).contains(&fitted.habits.glottal_rd));

        // Verify multi-chunk dispatch + partial final chunk padding matches unchunked evaluation.
        let mut rng = Rng::new(31_415);
        let pop: Vec<Anatomy> = (0..130)
            .map(|_| mutate_anatomy(initial.profile.anatomy, 0.8, &mut rng))
            .collect();
        let mut chunked_eval = BatchEvaluator::with_chunk_size(pop.len(), 48);
        let mut full_eval = BatchEvaluator::with_chunk_size(pop.len(), 256);
        let chunked_ir = chunked_eval.evaluate_population_inner(&pop, true);
        let full_ir = full_eval.evaluate_population_inner(&pop, true);
        assert_eq!(chunked_ir.len(), pop.len());
        assert_eq!(full_ir.len(), pop.len());
        for (a, b) in chunked_ir.iter().zip(&full_ir) {
            assert_eq!(a.len(), IMPULSE_STEPS);
            assert_eq!(b.len(), IMPULSE_STEPS);
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite() && (x - y).abs() < 1e-4);
            }
        }
    }
}
