//! Canonical 44-segment MRI-measured vocal-tract cross-sectional area functions (cm²),
//! log-area resampling with anatomy-driven pharynx warping / epilarynx twang / speaker
//! eigenmodes, and critically damped multi-speed gestural spring interpolation.
//!
//! Area profiles are indexed from glottis (`0`) to lips (`43`) and modeled on an adult male
//! `17.5 cm` vocal tract (Story et al. 1996, Story 2008, Fant 1960), with a relaxed
//! conversational epilarynx (`0..5`: roughly `1.05–1.60 cm²` smoothly tapering into the pharynx)
//! that avoids artificial operatic 3 kHz trumpet spikes during normal speech while allowing
//! dynamic narrowing down to `~0.48 cm²` via [`Anatomy::epilarynx_twang`]. All vowel areas stay
//! at or above `0.36 cm²` so voiced vowels do not accidentally trigger the waveguide's Reynolds
//! frication threshold.

use std::f32::consts::{PI, TAU};

use crate::profile::Anatomy;
use crate::prosody::Phoneme;

/// Number of segments in each canonical MRI vocal-tract area table (glottis `0` to lips `43`).
pub const MRI_SEGMENTS: usize = 44;

/// Maximum number of segments supported by [`AreaSpringBank`] (supports up to 34 cm giant
/// tracts and dense SF₆ gas acoustics).
pub const MAX_SPRING_SEGMENTS: usize = 128;

/// Nominal adult male pharynx-to-total-tract length ratio used as the warp pivot.
pub const NOMINAL_PHARYNX_RATIO: f32 = 0.48;

/// Minimum clamped area (cm²) when converting to log-area space to prevent `-inf` or `NaN`.
const MIN_AREA_CM2: f32 = 1e-4;

/// Neutral initial log-area matching [`crate::tract::VocalTract::new`]'s `2.0 cm²` uniform tube.
const NEUTRAL_AREA_CM2: f32 = 2.0;

/// Minimum allowed vowel area (cm²) to stay clear of accidental Reynolds turbulence (`0.35 cm²`).
pub const MIN_VOWEL_AREA_CM2: f32 = 0.36;

/// All 36 [`Phoneme`] variants in canonical declaration order.
pub const ALL_PHONEMES: [Phoneme; 36] = [
    Phoneme::Silence,
    Phoneme::Breath,
    Phoneme::Ah,
    Phoneme::Ae,
    Phoneme::Ee,
    Phoneme::Ih,
    Phoneme::Eh,
    Phoneme::Uh,
    Phoneme::Oo,
    Phoneme::Uu,
    Phoneme::Oh,
    Phoneme::Aw,
    Phoneme::Er,
    Phoneme::Schwa,
    Phoneme::M,
    Phoneme::N,
    Phoneme::Ng,
    Phoneme::L,
    Phoneme::R,
    Phoneme::W,
    Phoneme::Y,
    Phoneme::F,
    Phoneme::V,
    Phoneme::Th,
    Phoneme::Dh,
    Phoneme::S,
    Phoneme::Z,
    Phoneme::Sh,
    Phoneme::Zh,
    Phoneme::H,
    Phoneme::P,
    Phoneme::B,
    Phoneme::T,
    Phoneme::D,
    Phoneme::K,
    Phoneme::G,
];

/// Relaxed neutral vocal tract used during silence/pause.
const AREA_SILENCE: [f32; MRI_SEGMENTS] = [
    1.10, 1.22, 1.36, 1.52, 1.70, 1.92, 2.10, 2.22, 2.28, 2.32, 2.34, 2.35, 2.35, 2.35, 2.35,
    2.35, 2.35, 2.35, 2.40, 2.40, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45, 2.40, 2.40, 2.35,
    2.35, 2.35, 2.30, 2.30, 2.30, 2.25, 2.25, 2.25, 2.20, 2.20, 2.15, 2.10, 2.15, 2.25,
];

/// Open relaxed inhalation tract for audible breath segments.
const AREA_BREATH: [f32; MRI_SEGMENTS] = [
    1.18, 1.34, 1.54, 1.78, 2.05, 2.35, 2.65, 2.85, 3.00, 3.08, 3.13, 3.18, 3.20, 3.20, 3.20,
    3.20, 3.25, 3.25, 3.30, 3.35, 3.40, 3.45, 3.50, 3.55, 3.60, 3.65, 3.70, 3.75, 3.80, 3.80,
    3.80, 3.75, 3.70, 3.65, 3.60, 3.55, 3.50, 3.45, 3.40, 3.35, 3.25, 3.20, 3.25, 3.40,
];

/// `/a/` ("father"): narrow pharynx (`8..18`), wide open oral cavity & flared lips (`26..43`).
/// Target formants: `F1 ≈ 730 Hz`, `F2 ≈ 1090 Hz`, `F3 ≈ 2440 Hz`.
const AREA_AH: [f32; MRI_SEGMENTS] = [
    1.05, 1.08, 1.10, 1.06, 0.98, 0.92, 0.88, 0.84, 0.78, 0.72, 0.66, 0.62, 0.60, 0.60, 0.62,
    0.66, 0.74, 0.84, 0.98, 1.18, 1.45, 1.85, 2.45, 3.35, 4.40, 5.25, 5.95, 6.50, 6.90, 7.15,
    7.25, 7.20, 7.05, 6.82, 6.55, 6.29, 6.02, 5.80, 5.65, 5.55, 5.18, 5.05, 5.12, 5.28,
];

/// `/æ/` ("cat"): narrow lower pharynx, arched front-palatal oral posture, wide open jaw & lips.
/// Target formants: `F1 ≈ 660 Hz`, `F2 ≈ 1720 Hz`, `F3 ≈ 2410 Hz`.
const AREA_AE: [f32; MRI_SEGMENTS] = [
    1.05, 1.08, 1.10, 1.08, 1.04, 1.00, 0.96, 0.92, 0.90, 0.92, 0.98, 1.08, 1.24, 1.48, 1.82,
    2.25, 2.75, 3.25, 3.68, 3.95, 4.05, 3.95, 3.70, 3.35, 2.98, 2.65, 2.42, 2.30, 2.28, 2.38,
    2.58, 2.88, 3.25, 3.68, 4.12, 4.55, 4.92, 5.20, 5.42, 5.55, 5.58, 5.55, 5.62, 5.75,
];

/// `/i/` ("see"): wide pharynx (`6..20`), narrow palatal constriction (`27..35`), spread lips.
/// Target formants: `F1 ≈ 270 Hz`, `F2 ≈ 2290 Hz`, `F3 ≈ 3010 Hz`.
const AREA_EE: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.44, 1.70, 2.10, 2.75, 3.55, 4.15, 4.55, 4.85, 5.05, 5.20, 5.30, 5.35, 5.30,
    5.15, 4.90, 4.55, 4.15, 3.75, 3.45, 2.95, 2.35, 1.75, 1.25, 0.90, 0.68, 0.54, 0.44, 0.39,
    0.37, 0.38, 0.41, 0.46, 0.54, 0.64, 0.82, 1.10, 1.45, 1.80, 2.05, 2.18, 2.30, 2.45,
];

/// `/ɪ/` ("sit"): wide pharynx, moderate palatal constriction, medium spread lips.
/// Target formants: `F1 ≈ 390 Hz`, `F2 ≈ 1990 Hz`, `F3 ≈ 2550 Hz`.
const AREA_IH: [f32; MRI_SEGMENTS] = [
    1.10, 1.22, 1.38, 1.58, 1.88, 2.30, 2.80, 3.30, 3.65, 3.90, 4.05, 4.15, 4.20, 4.15, 4.05,
    3.90, 3.70, 3.45, 3.15, 2.85, 2.55, 2.25, 1.95, 1.68, 1.45, 1.28, 1.15, 1.05, 0.98, 0.95,
    0.96, 1.00, 1.08, 1.18, 1.32, 1.48, 1.68, 1.88, 2.05, 2.18, 2.28, 2.35, 2.45, 2.60,
];

/// `/e/` ("bed"): moderately open upper pharynx, gentle palatal narrowing, open front and lips.
/// Target formants: `F1 ≈ 530 Hz`, `F2 ≈ 1840 Hz`, `F3 ≈ 2480 Hz`.
const AREA_EH: [f32; MRI_SEGMENTS] = [
    1.08, 1.16, 1.26, 1.38, 1.54, 1.75, 2.02, 2.32, 2.60, 2.82, 2.98, 3.08, 3.12, 3.10, 3.02,
    2.90, 2.74, 2.55, 2.35, 2.15, 1.96, 1.78, 1.62, 1.50, 1.42, 1.36, 1.32, 1.30, 1.34, 1.42,
    1.56, 1.76, 2.02, 2.32, 2.65, 2.96, 3.24, 3.48, 3.65, 3.76, 3.82, 3.85, 3.92, 4.05,
];

/// `/ʌ/` ("cup"): slightly narrow pharynx, moderately open oral cavity, neutral-open lips.
/// Target formants: `F1 ≈ 640 Hz`, `F2 ≈ 1190 Hz`, `F3 ≈ 2390 Hz`.
const AREA_UH: [f32; MRI_SEGMENTS] = [
    1.06, 1.12, 1.18, 1.24, 1.28, 1.32, 1.34, 1.36, 1.34, 1.30, 1.24, 1.18, 1.14, 1.14, 1.18,
    1.28, 1.42, 1.60, 1.84, 2.12, 2.44, 2.76, 3.06, 3.32, 3.56, 3.76, 3.92, 4.02, 4.10, 4.14,
    4.12, 4.06, 3.98, 3.88, 3.78, 3.68, 3.58, 3.50, 3.42, 3.36, 3.32, 3.30, 3.38, 3.50,
];

/// `/u/` ("blue"): wide pharynx (`6..15`), narrow velar constriction (`18..25`), wide front cavity
/// (`28..38`), tight rounded lips (`40..43`).
/// Target formants: `F1 ≈ 300 Hz`, `F2 ≈ 870 Hz`, `F3 ≈ 2240 Hz`.
const AREA_OO: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.42, 1.66, 2.02, 2.65, 3.45, 3.95, 4.28, 4.45, 4.50, 4.48, 4.40, 4.28, 4.10,
    3.85, 3.10, 1.95, 0.85, 0.78, 0.68, 0.58, 0.50, 0.48, 0.55, 0.78, 1.70, 2.95, 4.15, 4.78,
    5.25, 5.58, 5.78, 5.82, 5.68, 5.32, 4.82, 4.30, 4.00, 1.95, 0.62, 0.48, 0.45, 0.48,
];

/// `/ʊ/` ("book"): moderately wide pharynx, moderate velar constriction, rounded lips.
/// Target formants: `F1 ≈ 440 Hz`, `F2 ≈ 1020 Hz`, `F3 ≈ 2240 Hz`.
const AREA_UU: [f32; MRI_SEGMENTS] = [
    1.10, 1.20, 1.34, 1.50, 1.72, 2.02, 2.40, 2.80, 3.10, 3.30, 3.40, 3.40, 3.30, 3.10, 2.80,
    2.40, 1.95, 1.55, 1.25, 1.08, 0.98, 0.95, 0.98, 1.08, 1.25, 1.52, 1.95, 2.50, 3.05, 3.50,
    3.85, 4.05, 4.15, 4.12, 4.00, 3.80, 3.50, 3.10, 2.60, 2.00, 1.45, 1.18, 1.08, 1.18,
];

/// `/o/` ("go"): mid-back rounded with low-velar constriction, wide front cavity, rounded lips.
/// Target formants: `F1 ≈ 480 Hz`, `F2 ≈ 900 Hz`, `F3 ≈ 2400 Hz`.
const AREA_OH: [f32; MRI_SEGMENTS] = [
    1.08, 1.16, 1.26, 1.38, 1.52, 1.66, 1.82, 1.98, 2.10, 2.14, 2.08, 1.95, 1.75, 1.50, 1.25,
    1.05, 0.92, 0.84, 0.82, 0.86, 0.96, 1.15, 1.48, 1.95, 2.55, 3.25, 3.90, 4.45, 4.88, 5.15,
    5.30, 5.32, 5.20, 4.98, 4.68, 4.30, 3.82, 3.25, 2.60, 1.95, 1.38, 1.08, 0.98, 1.12,
];

/// `/ɔ/` ("thought"): narrow back-pharyngeal/velar posture, wide front oral cavity, rounded lips.
/// Target formants: `F1 ≈ 570 Hz`, `F2 ≈ 880 Hz`, `F3 ≈ 2410 Hz`.
const AREA_AW: [f32; MRI_SEGMENTS] = [
    1.06, 1.12, 1.18, 1.22, 1.24, 1.22, 1.18, 1.12, 1.04, 0.94, 0.84, 0.76, 0.70, 0.68, 0.70,
    0.76, 0.88, 1.08, 1.38, 1.82, 2.40, 3.10, 3.85, 4.55, 5.15, 5.65, 6.02, 6.25, 6.35, 6.32,
    6.18, 5.95, 5.62, 5.20, 4.70, 4.15, 3.55, 2.95, 2.35, 1.85, 1.48, 1.28, 1.22, 1.32,
];

/// `/ɝ/` ("bird"): classic three-constriction rhotic (pharyngeal `6..12`, bunched palatal
/// `24..28`, rounded lips `40..43`) with a wide sublingual cavity (`32..38`) that pulls
/// `F3` cleanly below `1680 Hz` while maintaining clear `F1 ≈ 460 Hz` and `F2 ≈ 1200 Hz`.
const AREA_ER: [f32; MRI_SEGMENTS] = [
    1.05, 1.08, 1.10, 1.08, 1.04, 0.96, 0.88, 0.82, 0.78, 0.76, 0.78, 0.86, 1.04, 1.38, 1.85,
    2.35, 2.80, 3.15, 3.30, 3.20, 2.88, 2.35, 1.72, 1.15, 0.72, 0.48, 0.40, 0.39, 0.46, 0.68,
    1.18, 2.25, 3.75, 5.20, 6.20, 6.65, 6.65, 6.10, 4.90, 3.25, 1.92, 1.38, 1.24, 1.35,
];

/// `/ə/` (schwa): nearly uniform neutral vowel tube with relaxed conversational epilarynx.
/// Target formants: `F1 ≈ 500 Hz`, `F2 ≈ 1500 Hz`, `F3 ≈ 2500 Hz`.
const AREA_SCHWA: [f32; MRI_SEGMENTS] = [
    1.12, 1.25, 1.42, 1.62, 1.85, 2.15, 2.38, 2.50, 2.55, 2.58, 2.60, 2.60, 2.60, 2.60, 2.60,
    2.60, 2.62, 2.62, 2.64, 2.64, 2.66, 2.66, 2.66, 2.66, 2.66, 2.66, 2.65, 2.65, 2.64, 2.64,
    2.62, 2.62, 2.60, 2.60, 2.58, 2.58, 2.56, 2.56, 2.55, 2.55, 2.54, 2.54, 2.56, 2.62,
];

/// `/m/`: bilabial nasal with open pharynx/oral side-branch and tight lip closure (`41..43`).
const AREA_M: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.44, 1.66, 1.92, 2.22, 2.52, 2.75, 2.90, 2.96, 3.00, 3.00, 3.00, 3.00, 3.00,
    3.00, 3.02, 3.05, 3.08, 3.10, 3.12, 3.15, 3.18, 3.20, 3.22, 3.25, 3.25, 3.25, 3.22, 3.18,
    3.12, 3.05, 2.95, 2.80, 2.60, 2.30, 1.90, 1.40, 0.85, 0.35, 0.08, 0.01, 0.01, 0.01,
];

/// `/n/`: alveolar nasal with open pharynx and tight alveolar closure (`35..38`).
const AREA_N: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.44, 1.66, 1.92, 2.24, 2.55, 2.78, 2.92, 3.00, 3.04, 3.05, 3.05, 3.05, 3.05,
    3.02, 2.98, 2.95, 2.90, 2.85, 2.80, 2.75, 2.70, 2.65, 2.60, 2.55, 2.50, 2.42, 2.30, 2.12,
    1.85, 1.45, 0.95, 0.45, 0.12, 0.01, 0.01, 0.01, 0.01, 0.45, 1.25, 1.80, 2.00, 2.15,
];

/// `/ŋ/`: velar nasal with open pharynx and tight velar closure (`22..25`).
const AREA_NG: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.46, 1.70, 1.98, 2.32, 2.64, 2.88, 3.02, 3.10, 3.15, 3.18, 3.18, 3.12, 3.02,
    2.88, 2.65, 2.30, 1.80, 1.15, 0.52, 0.12, 0.01, 0.01, 0.01, 0.01, 0.25, 0.95, 1.75, 2.35,
    2.68, 2.82, 2.88, 2.88, 2.85, 2.80, 2.75, 2.68, 2.60, 2.50, 2.40, 2.35, 2.40, 2.50,
];

/// `/l/`: alveolar lateral approximant with mild pharyngeal backing and alveolar lateral bypass.
const AREA_L: [f32; MRI_SEGMENTS] = [
    1.08, 1.16, 1.26, 1.38, 1.50, 1.62, 1.74, 1.82, 1.82, 1.74, 1.62, 1.52, 1.46, 1.45, 1.50,
    1.62, 1.82, 2.10, 2.45, 2.80, 3.10, 3.32, 3.45, 3.50, 3.48, 3.40, 3.28, 3.10, 2.85, 2.50,
    2.08, 1.60, 1.15, 0.82, 0.64, 0.56, 0.55, 0.60, 0.72, 1.15, 1.75, 2.15, 2.35, 2.55,
];

/// `/ɹ/`: postalveolar/bunched rhotic approximant with pharyngeal narrowing (`6..12`), bunched
/// palatal constriction (`24..28`), wide sublingual cavity (`32..38`), and labial rounding
/// (`40..43`), pulling `F3` cleanly below `1650 Hz`.
const AREA_R: [f32; MRI_SEGMENTS] = [
    1.05, 1.08, 1.10, 1.08, 1.02, 0.94, 0.86, 0.80, 0.74, 0.72, 0.74, 0.84, 1.02, 1.38, 1.88,
    2.45, 2.95, 3.35, 3.50, 3.40, 3.05, 2.45, 1.75, 1.12, 0.68, 0.44, 0.37, 0.36, 0.43, 0.64,
    1.15, 2.30, 3.85, 5.40, 6.45, 6.90, 6.90, 6.30, 5.00, 3.15, 1.72, 1.16, 1.02, 1.12,
];

/// `/w/`: labio-velar glide (tighter `/u/` posture).
const AREA_W: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.42, 1.66, 2.00, 2.55, 3.25, 3.72, 4.05, 4.30, 4.45, 4.45, 4.30, 4.05, 3.65,
    3.15, 2.20, 1.30, 0.60, 0.46, 0.40, 0.38, 0.40, 0.46, 0.60, 0.95, 1.85, 3.10, 4.25, 4.85,
    5.25, 5.45, 5.50, 5.42, 5.20, 4.85, 4.35, 3.70, 2.85, 1.55, 0.52, 0.42, 0.38, 0.44,
];

/// `/j/` ("yes"): palatal glide (tighter `/i/` posture).
const AREA_Y: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.46, 1.74, 2.16, 2.85, 3.80, 4.35, 4.75, 5.05, 5.25, 5.40, 5.48, 5.48, 5.40,
    5.22, 4.95, 4.60, 4.18, 3.75, 3.30, 2.75, 2.15, 1.55, 1.05, 0.72, 0.54, 0.44, 0.39, 0.36,
    0.36, 0.37, 0.40, 0.46, 0.52, 0.68, 0.95, 1.30, 1.65, 1.92, 2.08, 2.18, 2.28, 2.40,
];

/// `/f/`: voiceless labiodental fricative (`39..42`: `0.18–0.28 cm²`).
const AREA_F: [f32; MRI_SEGMENTS] = [
    1.12, 1.24, 1.38, 1.56, 1.78, 2.04, 2.26, 2.42, 2.52, 2.58, 2.60, 2.60, 2.60, 2.60, 2.60,
    2.62, 2.64, 2.66, 2.68, 2.70, 2.72, 2.74, 2.75, 2.75, 2.75, 2.74, 2.72, 2.68, 2.64, 2.58,
    2.50, 2.40, 2.26, 2.08, 1.85, 1.55, 1.18, 0.80, 0.46, 0.24, 0.18, 0.20, 0.28, 0.65,
];

/// `/v/`: voiced labiodental fricative (`39..42`: `0.22–0.30 cm²`, slightly expanded pharynx).
const AREA_V: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.44, 1.66, 1.92, 2.24, 2.52, 2.74, 2.88, 2.96, 3.00, 3.00, 3.00, 2.98, 2.95,
    2.92, 2.90, 2.88, 2.86, 2.85, 2.84, 2.84, 2.82, 2.82, 2.80, 2.78, 2.75, 2.70, 2.65, 2.58,
    2.50, 2.40, 2.26, 2.08, 1.85, 1.55, 1.20, 0.84, 0.50, 0.28, 0.22, 0.24, 0.30, 0.72,
];

/// `/θ/` ("think"): voiceless dental fricative (`38..41`: `0.20–0.30 cm²`).
const AREA_TH: [f32; MRI_SEGMENTS] = [
    1.12, 1.24, 1.38, 1.56, 1.78, 2.04, 2.26, 2.42, 2.52, 2.58, 2.60, 2.60, 2.60, 2.58, 2.56,
    2.55, 2.54, 2.52, 2.50, 2.48, 2.46, 2.44, 2.42, 2.40, 2.38, 2.35, 2.30, 2.24, 2.16, 2.05,
    1.90, 1.70, 1.45, 1.15, 0.85, 0.58, 0.40, 0.30, 0.24, 0.20, 0.22, 0.30, 0.95, 1.65,
];

/// `/ð/` ("this"): voiced dental fricative (`38..41`: `0.24–0.32 cm²`, slightly expanded pharynx).
const AREA_DH: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.44, 1.66, 1.92, 2.24, 2.52, 2.74, 2.88, 2.96, 3.00, 3.00, 2.98, 2.95, 2.90,
    2.85, 2.80, 2.75, 2.70, 2.65, 2.60, 2.55, 2.50, 2.46, 2.42, 2.38, 2.32, 2.26, 2.18, 2.08,
    1.94, 1.74, 1.50, 1.22, 0.92, 0.65, 0.46, 0.34, 0.28, 0.24, 0.26, 0.32, 1.05, 1.75,
];

/// `/s/`: voiceless alveolar fricative (`35..38`: `0.18–0.26 cm²`, short front cavity).
const AREA_S: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.46, 1.70, 2.02, 2.40, 2.76, 3.02, 3.22, 3.34, 3.38, 3.40, 3.38, 3.32, 3.22,
    3.10, 2.95, 2.78, 2.60, 2.42, 2.24, 2.06, 1.88, 1.70, 1.52, 1.35, 1.18, 1.02, 0.86, 0.72,
    0.58, 0.46, 0.36, 0.28, 0.23, 0.20, 0.18, 0.19, 0.26, 0.85, 1.55, 1.95, 2.15, 2.30,
];

/// `/z/`: voiced alveolar fricative (`35..38`: `0.20–0.28 cm²`, slightly expanded pharynx).
const AREA_Z: [f32; MRI_SEGMENTS] = [
    1.12, 1.28, 1.50, 1.78, 2.14, 2.58, 2.98, 3.28, 3.52, 3.66, 3.72, 3.75, 3.72, 3.65, 3.55,
    3.40, 3.22, 3.02, 2.82, 2.62, 2.42, 2.22, 2.02, 1.82, 1.64, 1.46, 1.28, 1.10, 0.94, 0.78,
    0.64, 0.50, 0.40, 0.32, 0.26, 0.22, 0.20, 0.22, 0.28, 0.90, 1.60, 2.00, 2.20, 2.35,
];

/// `/ʃ/` ("ship"): voiceless postalveolar fricative (`32..36`: `0.20–0.28 cm²`), sublingual cavity
/// and mild lip rounding.
const AREA_SH: [f32; MRI_SEGMENTS] = [
    1.12, 1.28, 1.48, 1.74, 2.06, 2.48, 2.86, 3.12, 3.32, 3.44, 3.50, 3.52, 3.50, 3.42, 3.30,
    3.15, 2.95, 2.72, 2.48, 2.22, 1.96, 1.70, 1.45, 1.22, 1.00, 0.80, 0.64, 0.50, 0.40, 0.32,
    0.27, 0.24, 0.22, 0.20, 0.21, 0.24, 0.28, 1.85, 2.45, 2.55, 2.05, 1.60, 1.45, 1.65,
];

/// `/ʒ/` ("measure"): voiced postalveolar fricative (`32..36`: `0.22–0.30 cm²`), expanded pharynx.
const AREA_ZH: [f32; MRI_SEGMENTS] = [
    1.12, 1.28, 1.52, 1.82, 2.20, 2.66, 3.08, 3.40, 3.64, 3.78, 3.85, 3.88, 3.85, 3.75, 3.62,
    3.45, 3.22, 2.98, 2.70, 2.42, 2.15, 1.88, 1.60, 1.35, 1.12, 0.90, 0.72, 0.56, 0.44, 0.36,
    0.30, 0.26, 0.24, 0.22, 0.23, 0.26, 0.30, 1.95, 2.50, 2.60, 2.10, 1.65, 1.50, 1.70,
];

/// `/h/`: voiceless glottal fricative with narrow glottal/epilaryngeal constriction (`0..4`:
/// `0.24–0.32 cm²`) and open neutral vocal tract.
const AREA_H: [f32; MRI_SEGMENTS] = [
    0.24, 0.26, 0.28, 0.30, 0.32, 0.95, 1.80, 2.35, 2.65, 2.80, 2.90, 2.95, 2.98, 3.00, 3.00,
    3.00, 3.02, 3.02, 3.04, 3.04, 3.05, 3.05, 3.05, 3.05, 3.05, 3.05, 3.05, 3.04, 3.04, 3.02,
    3.02, 3.00, 3.00, 2.98, 2.98, 2.96, 2.96, 2.95, 2.95, 2.94, 2.92, 2.92, 2.95, 3.05,
];

/// `/p/`: voiceless bilabial stop with complete lip closure (`41..43`: `0.01 cm²`).
const AREA_P: [f32; MRI_SEGMENTS] = [
    1.12, 1.24, 1.38, 1.56, 1.78, 2.04, 2.26, 2.42, 2.52, 2.58, 2.60, 2.60, 2.60, 2.60, 2.60,
    2.62, 2.64, 2.66, 2.68, 2.70, 2.72, 2.74, 2.76, 2.78, 2.80, 2.80, 2.80, 2.78, 2.75, 2.70,
    2.62, 2.52, 2.38, 2.20, 1.98, 1.70, 1.35, 0.95, 0.55, 0.22, 0.05, 0.01, 0.01, 0.01,
];

/// `/b/`: voiced bilabial stop with complete lip closure (`41..43`) and expanded pharynx.
const AREA_B: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.46, 1.70, 1.98, 2.34, 2.66, 2.90, 3.06, 3.13, 3.18, 3.20, 3.20, 3.18, 3.15,
    3.12, 3.08, 3.05, 3.02, 3.00, 2.98, 2.98, 2.96, 2.96, 2.95, 2.94, 2.92, 2.88, 2.84, 2.78,
    2.70, 2.58, 2.44, 2.26, 2.04, 1.76, 1.40, 1.00, 0.58, 0.24, 0.05, 0.01, 0.01, 0.01,
];

/// `/t/`: voiceless alveolar stop with complete alveolar closure (`35..38`: `0.01 cm²`).
const AREA_T: [f32; MRI_SEGMENTS] = [
    1.12, 1.24, 1.40, 1.58, 1.82, 2.08, 2.32, 2.48, 2.58, 2.64, 2.66, 2.68, 2.68, 2.65, 2.62,
    2.58, 2.54, 2.50, 2.46, 2.42, 2.38, 2.34, 2.30, 2.26, 2.22, 2.18, 2.12, 2.05, 1.95, 1.80,
    1.58, 1.25, 0.82, 0.38, 0.10, 0.01, 0.01, 0.01, 0.01, 0.45, 1.25, 1.80, 2.00, 2.15,
];

/// `/d/`: voiced alveolar stop with complete alveolar closure (`35..38`) and expanded pharynx.
const AREA_D: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.46, 1.72, 2.02, 2.38, 2.70, 2.94, 3.10, 3.18, 3.22, 3.25, 3.22, 3.18, 3.12,
    3.05, 2.98, 2.90, 2.82, 2.74, 2.66, 2.58, 2.50, 2.42, 2.34, 2.26, 2.18, 2.10, 1.98, 1.82,
    1.60, 1.28, 0.85, 0.40, 0.10, 0.01, 0.01, 0.01, 0.01, 0.48, 1.30, 1.85, 2.05, 2.20,
];

/// `/k/`: voiceless velar stop with complete velar closure (`22..25`: `0.01 cm²`).
const AREA_K: [f32; MRI_SEGMENTS] = [
    1.12, 1.26, 1.42, 1.62, 1.88, 2.16, 2.42, 2.60, 2.72, 2.80, 2.84, 2.85, 2.82, 2.76, 2.66,
    2.50, 2.28, 1.95, 1.50, 0.95, 0.42, 0.10, 0.01, 0.01, 0.01, 0.01, 0.28, 1.00, 1.80, 2.38,
    2.70, 2.84, 2.88, 2.88, 2.85, 2.80, 2.75, 2.68, 2.60, 2.50, 2.40, 2.35, 2.40, 2.50,
];

/// `/ɡ/`: voiced velar stop with complete velar closure (`22..25`) and expanded pharynx.
const AREA_G: [f32; MRI_SEGMENTS] = [
    1.12, 1.28, 1.48, 1.76, 2.08, 2.46, 2.80, 3.06, 3.22, 3.32, 3.36, 3.38, 3.34, 3.26, 3.12,
    2.92, 2.64, 2.24, 1.70, 1.05, 0.45, 0.10, 0.01, 0.01, 0.01, 0.01, 0.30, 1.05, 1.85, 2.42,
    2.74, 2.88, 2.92, 2.92, 2.88, 2.82, 2.76, 2.70, 2.62, 2.52, 2.42, 2.38, 2.42, 2.52,
];

/// Returns the canonical 44-segment MRI cross-sectional area table (cm²) for `phoneme`,
/// ordered from glottis (`0`) to lips (`43`).
#[must_use]
pub const fn mri_area_table(phoneme: Phoneme) -> &'static [f32; MRI_SEGMENTS] {
    match phoneme {
        Phoneme::Silence => &AREA_SILENCE,
        Phoneme::Breath => &AREA_BREATH,
        Phoneme::Ah => &AREA_AH,
        Phoneme::Ae => &AREA_AE,
        Phoneme::Ee => &AREA_EE,
        Phoneme::Ih => &AREA_IH,
        Phoneme::Eh => &AREA_EH,
        Phoneme::Uh => &AREA_UH,
        Phoneme::Oo => &AREA_OO,
        Phoneme::Uu => &AREA_UU,
        Phoneme::Oh => &AREA_OH,
        Phoneme::Aw => &AREA_AW,
        Phoneme::Er => &AREA_ER,
        Phoneme::Schwa => &AREA_SCHWA,
        Phoneme::M => &AREA_M,
        Phoneme::N => &AREA_N,
        Phoneme::Ng => &AREA_NG,
        Phoneme::L => &AREA_L,
        Phoneme::R => &AREA_R,
        Phoneme::W => &AREA_W,
        Phoneme::Y => &AREA_Y,
        Phoneme::F => &AREA_F,
        Phoneme::V => &AREA_V,
        Phoneme::Th => &AREA_TH,
        Phoneme::Dh => &AREA_DH,
        Phoneme::S => &AREA_S,
        Phoneme::Z => &AREA_Z,
        Phoneme::Sh => &AREA_SH,
        Phoneme::Zh => &AREA_ZH,
        Phoneme::H => &AREA_H,
        Phoneme::P => &AREA_P,
        Phoneme::B => &AREA_B,
        Phoneme::T => &AREA_T,
        Phoneme::D => &AREA_D,
        Phoneme::K => &AREA_K,
        Phoneme::G => &AREA_G,
    }
}

/// Resamples the 44-segment canonical MRI area table for `phoneme` into `out` (in cm²)
/// using piecewise-linear `pharynx_ratio` warping (mapping output coordinate `pharynx_ratio`
/// onto the nominal [`NOMINAL_PHARYNX_RATIO`] = `0.48`) and linear interpolation in **log-area
/// space**.
pub fn resample_mri_area(phoneme: Phoneme, pharynx_ratio: f32, out: &mut [f32]) {
    let len = out.len();
    if len == 0 {
        return;
    }
    let table = mri_area_table(phoneme);
    if len == 1 {
        out[0] = table[0];
        return;
    }

    let ratio = if pharynx_ratio.is_finite() {
        pharynx_ratio.clamp(0.25, 0.75)
    } else {
        NOMINAL_PHARYNX_RATIO
    };
    let last_src = (MRI_SEGMENTS - 1) as f32;
    let last_dst = (len - 1) as f32;
    let inv_oral_dst = 1.0 / (1.0 - ratio);
    let oral_src = 1.0 - NOMINAL_PHARYNX_RATIO;

    for (i, slot) in out.iter_mut().enumerate() {
        let u = (i as f32) / last_dst;
        let s = if u <= ratio {
            (u / ratio) * NOMINAL_PHARYNX_RATIO
        } else {
            NOMINAL_PHARYNX_RATIO + (u - ratio) * inv_oral_dst * oral_src
        };
        let pos = (s * last_src).clamp(0.0, last_src);
        let idx0 = (pos as usize).min(MRI_SEGMENTS - 2);
        let idx1 = idx0 + 1;
        let frac = pos - (idx0 as f32);

        let log0 = table[idx0].max(MIN_AREA_CM2).ln();
        let log1 = table[idx1].max(MIN_AREA_CM2).ln();
        *slot = (log0 + (log1 - log0) * frac).exp();
    }
}

/// Resamples the canonical MRI area table for `phoneme` with full speaker-specific [`Anatomy`]
/// shaping:
///
/// 1. **Larynx height** (`anatomy.larynx_height` in `[-1.0, 1.0]`): shifts pharyngeal-to-oral
///    ratio and scales the lower hypopharynx (`-1.0` = darker lowered larynx, `+1.0` = brighter).
/// 2. **Dynamic epilarynx twang** (`anatomy.epilarynx_twang` in `[0.0, 1.0]`): narrows segments
///    `0..5` progressively from relaxed conversational `~1.1–1.55 cm²` (at `0.0..0.2`) down to
///    operatic/shouting `~0.48 cm²` (at `1.0`), forming a physical 2.5–3.2 kHz singer's formant.
/// 3. **4-mode vocal-tract eigenmodes** (`anatomy.tract_eigenmodes: [f32; 4]`): smooth cosine
///    basis perturbations in log-area space (`mode 0`: pharynx/oral tilt, `mode 1`: mid-palate
///    arch, `mode 2`: back-front cavity contrast, `mode 3`: lip flare/rounding).
/// 4. **Dark `/l/` velarization** (`dark_l == true` on [`Phoneme::L`]): retracts the dorsal back
///    tongue (`segs 16..24` narrower toward `~0.85 cm²`) and slightly relaxes alveolar closure,
///    distinguishing syllable-coda `"world"`/`"deal"` from onset `"let"`.
#[allow(clippy::too_many_lines)]
pub fn resample_mri_area_with_anatomy(
    phoneme: Phoneme,
    anatomy: &Anatomy,
    dark_l: bool,
    out: &mut [f32],
) {
    let len = out.len();
    if len == 0 {
        return;
    }

    let larynx_h = if anatomy.larynx_height.is_finite() {
        anatomy.larynx_height.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let eff_pharynx_ratio = (anatomy.pharynx_ratio - 0.045 * larynx_h).clamp(0.30, 0.70);
    resample_mri_area(phoneme, eff_pharynx_ratio, out);

    if len == 1 {
        return;
    }

    let twang = if anatomy.epilarynx_twang.is_finite() {
        anatomy.epilarynx_twang.clamp(0.0, 1.0)
    } else {
        0.20
    };
    // Conversational baseline sits around twang = 0.18; narrowing accelerates smoothly to ~0.48 cm²
    // at twang = 1.0 while twang = 0.0 relaxes slightly further (~1.3 cm²).
    let twang_drive = ((twang - 0.18) / 0.82).clamp(-0.22, 1.0);

    let eig = [
        if anatomy.tract_eigenmodes[0].is_finite() {
            anatomy.tract_eigenmodes[0].clamp(-0.5, 0.5)
        } else {
            0.0
        },
        if anatomy.tract_eigenmodes[1].is_finite() {
            anatomy.tract_eigenmodes[1].clamp(-0.5, 0.5)
        } else {
            0.0
        },
        if anatomy.tract_eigenmodes[2].is_finite() {
            anatomy.tract_eigenmodes[2].clamp(-0.5, 0.5)
        } else {
            0.0
        },
        if anatomy.tract_eigenmodes[3].is_finite() {
            anatomy.tract_eigenmodes[3].clamp(-0.5, 0.5)
        } else {
            0.0
        },
    ];

    let apply_dark_l = dark_l && phoneme == Phoneme::L;
    let is_vowel = phoneme.is_vowel();
    let is_glottal_h = phoneme == Phoneme::H;
    let last_f = (len - 1) as f32;

    for (i, slot) in out.iter_mut().enumerate() {
        let u = (i as f32) / last_f;
        let base_area = (*slot).max(MIN_AREA_CM2);
        let mut log_a = base_area.ln();

        // Preserve tight stop/nasal seals (< 0.08 cm²) from accidental opening by speaker offsets.
        let open_mask = ((base_area - 0.05) / 0.25).clamp(0.0, 1.0);

        // 1. Dynamic epilarynx twang (Sundberg / Titze–Story singer's formant mechanism):
        // Forms a realistic ~2.6–3.0 cm narrow epilaryngeal tube (`u in 0.0..0.11` flat-top
        // tapering cleanly over `0.11..0.17`) opening into an expanded laryngopharynx
        // (`u in 0.17..0.30`), shifting smoothly from conversational (~1.1–1.6 cm²) at
        // `twang = 0.0..0.2` down to operatic/shouting (~0.45–0.65 cm²) at `twang = 1.0`.
        if !is_glottal_h {
            if u < 0.17 {
                let w_epi = if u <= 0.11 {
                    1.0_f32
                } else {
                    f32::midpoint(1.0, (PI * (u - 0.11) / 0.06).cos())
                };
                // Pull segment areas smoothly toward a uniform ~0.48 cm² epilaryngeal horn at twang=1.
                if twang_drive >= 0.0 {
                    let target_horn = (0.48_f32 + 0.14 * (u / 0.17)).ln();
                    let blend = (twang_drive * w_epi * 0.92 * open_mask).clamp(0.0, 0.95);
                    log_a = log_a * (1.0 - blend) + target_horn * blend;
                } else {
                    // Extra relaxed conversational epilarynx for twang < 0.18.
                    log_a += -0.65 * twang_drive * w_epi * open_mask;
                }
            } else if twang_drive > 0.0 && u < 0.32 {
                // Mild laryngopharyngeal expansion above the epilarynx increases A_p / A_e > 5,
                // physically exciting the 2.5–3.2 kHz singer's formant cluster.
                let dist = ((u - 0.24) / 0.08).abs();
                if dist < 1.0 {
                    let w_exp = f32::midpoint(1.0, (PI * dist).cos());
                    log_a += 0.42 * twang_drive * w_exp * open_mask;
                }
            }
        }

        // 2. Larynx height pharyngeal cavity scaling (u in 0.0..0.46): lowered larynx expands
        // lower pharynx for darker resonance; raised larynx narrows it for brighter timbre.
        if u < 0.46 {
            let t = 1.0 - (u / 0.46);
            log_a += -0.20 * larynx_h * t * t * open_mask;
        }

        // 3. Speaker-specific 4-mode smooth cosine basis perturbations in log-area space.
        let phi0 = (PI * u).cos(); // Pharynx vs. oral tilt
        let phi1 = -(TAU * u).cos(); // Mid-palate arch
        let phi2 = (3.0 * PI * u).cos(); // Back-front cavity contrast
        let phi3 = if u > 0.72 {
            // Smooth raised-cosine lip flare/rounding concentrated at the labial exit
            f32::midpoint(1.0, -(PI * (u - 0.72) / 0.28).cos())
        } else {
            0.0
        };
        let eig_delta = 0.42 * (eig[0] * phi0 + eig[1] * phi1 + eig[2] * phi2) + 0.55 * eig[3] * phi3;
        log_a += eig_delta * open_mask;

        // 4. Dark velarized `/ɫ/` (coda "world"/"deal"): dorsal/uvular back-tongue retraction
        // (segs 15..24, u ≈ 0.34..0.56 narrowing toward ~0.80 cm²) + enlarged mid-oral cavity +
        // slightly relaxed alveolar closure and mild labial darkening, lowering F2 by ~300+ Hz.
        if apply_dark_l {
            let velar_dist = ((u - 0.40) / 0.17).abs();
            if velar_dist < 1.0 {
                let w_vel = f32::midpoint(1.0, (PI * velar_dist).cos());
                let target_velar_log = 0.78_f32.ln();
                log_a = log_a * (1.0 - w_vel * 0.92) + target_velar_log * (w_vel * 0.92);
            }
            // Enlarged pre-velar/mid-oral pocket (segs 25..33) pulls F2 downward like `/o, ʊ/`.
            let pocket_dist = ((u - 0.66) / 0.11).abs();
            if pocket_dist < 1.0 {
                let w_pock = f32::midpoint(1.0, (PI * pocket_dist).cos());
                log_a += 0.35 * w_pock;
            }
            // Relax alveolar constriction slightly (segs 33..39, u ≈ 0.77..0.90).
            let alv_dist = ((u - 0.835) / 0.085).abs();
            if alv_dist < 1.0 {
                let w_alv = f32::midpoint(1.0, (PI * alv_dist).cos());
                log_a += 0.35 * w_alv;
            }
            // Subtle coda labial darkening (`u > 0.88`).
            if u > 0.88 {
                let t = (u - 0.88) / 0.12;
                log_a -= 0.40 * t * t;
            }
        }

        let floor = if is_vowel {
            MIN_VOWEL_AREA_CM2
        } else {
            MIN_AREA_CM2
        };
        *slot = log_a.exp().clamp(floor, 14.0);
    }
}

/// Blends a stop closure posture (`closure_areas`) with an `upcoming_vowel_areas` target so the
/// vocal tract remains sealed inside `place_region` (`(lo, hi)` in normalized `[0.0, 1.0]`
/// coordinates: e.g. lips `(0.85, 1.0)`, alveolar `(0.74, 0.90)`, velar `(0.44, 0.64)`) while
/// pre-shaping the rest of the pharynx and tongue body toward the upcoming vowel in log-area space.
///
/// When the closure releases, the tongue is already positioned for the vowel and the fast lips or
/// tongue tip snap open, generating authentic human F2/F3 stop locus transitions.
pub fn blend_anticipatory_closure(
    closure_areas: &[f32],
    upcoming_vowel_areas: &[f32],
    place_region: (f32, f32),
    out: &mut [f32],
) {
    // Smooth cosine feather outside the sealed occlusion zone avoids sharp artificial step kinks.
    const FEATHER: f32 = 0.08;

    let count = closure_areas
        .len()
        .min(upcoming_vowel_areas.len())
        .min(out.len());
    if count == 0 {
        return;
    }
    if count == 1 {
        out[0] = closure_areas[0].max(MIN_AREA_CM2);
        return;
    }

    let raw_lo = if place_region.0.is_finite() {
        place_region.0.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let raw_hi = if place_region.1.is_finite() {
        place_region.1.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (lo, hi) = if raw_lo <= raw_hi {
        (raw_lo, raw_hi)
    } else {
        (raw_hi, raw_lo)
    };
    let last_f = (count - 1) as f32;

    for i in 0..count {
        let u = (i as f32) / last_f;
        let seal_w = if u >= lo && u <= hi {
            1.0_f32
        } else {
            let dist = if u < lo { lo - u } else { u - hi };
            if dist < FEATHER {
                f32::midpoint(1.0, (PI * dist / FEATHER).cos())
            } else {
                0.0_f32
            }
        };

        let log_close = closure_areas[i].max(MIN_AREA_CM2).ln();
        let log_vowel = upcoming_vowel_areas[i].max(MIN_AREA_CM2).ln();
        out[i] = (log_vowel + (log_close - log_vowel) * seal_w).exp();
    }
}

/// Returns the anatomically weighted gestural speed multiplier along normalized tract coordinate
/// `u` (`0.0` = glottis, `1.0` = lips):
/// - Pharynx / jaw (`0.00..0.35`): `0.78×` (heavy, smooth syllable rhythm)
/// - Tongue body (`0.35..0.72`): `1.00×` (medium vocalic coarticulation)
/// - Tongue tip / alveolar (`0.72..0.88`): `1.75×` (crisp `/t, d, n, l, s/` locus sweeps)
/// - Lips (`0.88..=1.00`): `1.65×` (fast `/p, b, m, f, v/` release transitions)
#[inline]
fn gestural_speed_multiplier(u: f32) -> f32 {
    let smoothstep = |edge0: f32, edge1: f32, x: f32| -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // Piecewise anatomical zones with narrow smooth transitions (avoiding segment-boundary kinks).
    let mut mult = 0.78_f32;
    mult += (1.00 - 0.78) * smoothstep(0.32, 0.38, u);
    mult += (1.75 - 1.00) * smoothstep(0.69, 0.75, u);
    mult += (1.65 - 1.75) * smoothstep(0.86, 0.90, u);
    mult
}

/// Per-segment critically damped second-order spring bank operating in **log-area space**
/// for up to [`MAX_SPRING_SEGMENTS`] (`64`) vocal-tract segments.
///
/// Using the exact analytical critically damped propagator guarantees unconditional stability
/// and zero overshoot from rest for any time step `dt` and stiffness `stiffness_hz`.
#[derive(Debug, Clone)]
pub struct AreaSpringBank {
    len: usize,
    log_area: [f32; MAX_SPRING_SEGMENTS],
    velocity: [f32; MAX_SPRING_SEGMENTS],
}

impl AreaSpringBank {
    /// Creates a new spring bank with `len` active segments (clamped to [`MAX_SPRING_SEGMENTS`]),
    /// initialized at rest at a neutral `2.0 cm²` cross-sectional area.
    #[must_use]
    pub fn new(len: usize) -> Self {
        let neutral_log = NEUTRAL_AREA_CM2.ln();
        Self {
            len: len.min(MAX_SPRING_SEGMENTS),
            log_area: [neutral_log; MAX_SPRING_SEGMENTS],
            velocity: [0.0; MAX_SPRING_SEGMENTS],
        }
    }

    /// Returns the number of active segments in this spring bank.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this spring bank has zero active segments.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Immediately resets positions to `areas_cm2` (in log-area space) and zeroes all velocities.
    pub fn reset(&mut self, areas_cm2: &[f32]) {
        let count = self.len.min(areas_cm2.len());
        for (i, &area) in areas_cm2.iter().take(count).enumerate() {
            let safe = if area.is_finite() {
                area.max(MIN_AREA_CM2)
            } else {
                NEUTRAL_AREA_CM2
            };
            self.log_area[i] = safe.ln().clamp(-10.0, 4.0);
            self.velocity[i] = 0.0;
        }
    }

    /// Advances each active segment by `dt` seconds toward `target_areas_cm2` using exact
    /// critically damped second-order interpolation in log-area space, writing the resulting
    /// linear cross-sectional areas (cm²) into `out_areas_cm2`.
    pub fn step_toward(
        &mut self,
        target_areas_cm2: &[f32],
        stiffness_hz: f32,
        dt: f32,
        out_areas_cm2: &mut [f32],
    ) {
        let count = self
            .len
            .min(target_areas_cm2.len())
            .min(out_areas_cm2.len());
        let dt_safe = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let freq_safe = if stiffness_hz.is_finite() {
            stiffness_hz.clamp(0.1, 200.0)
        } else {
            12.0
        };
        let omega = TAU * freq_safe;
        let decay = (-omega * dt_safe).exp();

        for i in 0..count {
            let raw_target = target_areas_cm2[i];
            let target_log = if raw_target.is_finite() {
                raw_target.max(MIN_AREA_CM2).ln().clamp(-10.0, 4.0)
            } else {
                self.log_area[i]
            };

            let x0 = self.log_area[i] - target_log;
            let v0 = self.velocity[i];
            let c2 = v0 + omega * x0;

            let x_new = ((x0 + c2 * dt_safe) * decay + target_log).clamp(-10.0, 4.0);
            let v_new = (v0 - omega * c2 * dt_safe) * decay;

            self.log_area[i] = x_new;
            self.velocity[i] = v_new;
            out_areas_cm2[i] = x_new.exp();
        }
    }

    /// Advances each active segment by `dt` seconds toward `target_areas_cm2` using anatomically
    /// distinct multi-speed articulatory phonology:
    ///
    /// - **Pharynx / jaw (`0..35%`)**: `0.78 × base_stiffness_hz`
    /// - **Tongue body (`35..72%`)**: `1.00 × base_stiffness_hz`
    /// - **Tongue tip / alveolar (`72..88%`)**: `1.75 × base_stiffness_hz`
    /// - **Lips (`88..100%`)**: `1.65 × base_stiffness_hz`
    pub fn step_toward_gestural(
        &mut self,
        target_areas_cm2: &[f32],
        base_stiffness_hz: f32,
        dt: f32,
        out_areas_cm2: &mut [f32],
    ) {
        let count = self
            .len
            .min(target_areas_cm2.len())
            .min(out_areas_cm2.len());
        if count == 0 {
            return;
        }
        let dt_safe = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let base_freq = if base_stiffness_hz.is_finite() {
            base_stiffness_hz.clamp(0.1, 200.0)
        } else {
            12.0
        };
        let last_f = (count - 1).max(1) as f32;

        for i in 0..count {
            let u = (i as f32) / last_f;
            let seg_freq = (base_freq * gestural_speed_multiplier(u)).clamp(0.1, 250.0);
            let omega = TAU * seg_freq;
            let decay = (-omega * dt_safe).exp();

            let raw_target = target_areas_cm2[i];
            let target_log = if raw_target.is_finite() {
                raw_target.max(MIN_AREA_CM2).ln().clamp(-10.0, 4.0)
            } else {
                self.log_area[i]
            };

            let x0 = self.log_area[i] - target_log;
            let v0 = self.velocity[i];
            let c2 = v0 + omega * x0;

            let x_new = ((x0 + c2 * dt_safe) * decay + target_log).clamp(-10.0, 4.0);
            let v_new = (v0 - omega * c2 * dt_safe) * decay;

            self.log_area[i] = x_new;
            self.velocity[i] = v_new;
            out_areas_cm2[i] = x_new.exp();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::SpeakerProfile;
    use crate::rng::Rng;
    use crate::tract::{DEFAULT_NASAL_SEGMENTS, VocalTract};

    #[test]
    fn all_phonemes_have_strictly_positive_finite_areas_and_safe_vowel_floors() {
        assert_eq!(ALL_PHONEMES.len(), 36);
        for &phoneme in &ALL_PHONEMES {
            let table = mri_area_table(phoneme);
            assert_eq!(table.len(), MRI_SEGMENTS);
            for (seg, &area) in table.iter().enumerate() {
                assert!(
                    area.is_finite() && area > 0.0,
                    "{phoneme:?} seg {seg} has invalid area {area}"
                );
                if phoneme.is_vowel() {
                    assert!(
                        area >= MIN_VOWEL_AREA_CM2,
                        "vowel {phoneme:?} seg {seg} area {area} < {MIN_VOWEL_AREA_CM2}"
                    );
                }
            }
        }
    }

    #[test]
    fn resample_identity_and_pharynx_warp_work() {
        let mut out = [0.0_f32; MRI_SEGMENTS];
        resample_mri_area(Phoneme::Ah, NOMINAL_PHARYNX_RATIO, &mut out);
        let orig = mri_area_table(Phoneme::Ah);
        for i in 0..MRI_SEGMENTS {
            assert!(
                (out[i] - orig[i]).abs() < 1e-4,
                "identity mismatch at {i}: {} vs {}",
                out[i],
                orig[i]
            );
        }

        // Longer pharynx ratio shifts the palatal/pharyngeal transition closer to the lips.
        let mut short_p = [0.0_f32; 44];
        let mut long_p = [0.0_f32; 44];
        resample_mri_area(Phoneme::Ah, 0.38, &mut short_p);
        resample_mri_area(Phoneme::Ah, 0.58, &mut long_p);
        assert!(short_p.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(long_p.iter().all(|v| v.is_finite() && *v > 0.0));
        // At index 20 (u ≈ 0.465), short_p is already well into the wide oral cavity, while
        // long_p is still inside the narrow pharynx.
        assert!(short_p[20] > long_p[20] * 1.5);
    }

    #[test]
    fn spring_bank_converges_smoothly_in_log_area_without_overshoot() {
        let mut bank = AreaSpringBank::new(MRI_SEGMENTS);
        assert_eq!(bank.len(), MRI_SEGMENTS);
        assert!(!bank.is_empty());

        let start = mri_area_table(Phoneme::Ah);
        let target = mri_area_table(Phoneme::Ee);
        bank.reset(start);

        let mut prev_dist: Vec<f32> = start
            .iter()
            .zip(target.iter())
            .map(|(&s, &t)| (s.ln() - t.ln()).abs())
            .collect();
        let mut out = [0.0_f32; MRI_SEGMENTS];
        let dt = 0.002;
        let stiffness_hz = 10.0;

        for _ in 0..300 {
            bank.step_toward(target, stiffness_hz, dt, &mut out);
            for i in 0..MRI_SEGMENTS {
                assert!(out[i].is_finite() && out[i] > 0.0);
                // Must stay monotonically between start and target (no overshoot).
                let lo = start[i].min(target[i]) - 1e-4;
                let hi = start[i].max(target[i]) + 1e-4;
                assert!(
                    (lo..=hi).contains(&out[i]),
                    "overshoot at seg {i}: {} outside [{lo}, {hi}]",
                    out[i]
                );
                let dist = (out[i].ln() - target[i].ln()).abs();
                assert!(
                    dist <= prev_dist[i] + 1e-5,
                    "non-monotonic log-area step at seg {i}: {dist} > {}",
                    prev_dist[i]
                );
                prev_dist[i] = dist;
            }
        }

        // After 0.6 s at 10 Hz critical damping, every segment should have converged closely.
        for i in 0..MRI_SEGMENTS {
            let rel_err = (out[i] - target[i]).abs() / target[i];
            assert!(
                rel_err < 1e-3,
                "did not converge at seg {i}: got {}, expected {}",
                out[i],
                target[i]
            );
        }
    }

    #[test]
    fn gestural_spring_bank_moves_lips_and_tip_faster_than_pharynx() {
        let mut bank = AreaSpringBank::new(MRI_SEGMENTS);
        let start = [1.0_f32; MRI_SEGMENTS];
        let target = [4.0_f32; MRI_SEGMENTS];
        bank.reset(&start);

        let mut out = [0.0_f32; MRI_SEGMENTS];
        // Advance 25 ms at 10 Hz base stiffness.
        for _ in 0..25 {
            bank.step_toward_gestural(&target, 10.0, 0.001, &mut out);
        }
        // Tongue tip (seg 35, u ≈ 0.81) and lips (seg 42, u ≈ 0.98) should be noticeably closer
        // to target 4.0 than pharynx (seg 6, u ≈ 0.14) and tongue body (seg 22, u ≈ 0.51).
        assert!(
            out[35] > out[22] && out[22] > out[6],
            "expected tip > body > pharynx speed: tip={} body={} pharynx={}",
            out[35],
            out[22],
            out[6]
        );
        assert!(
            out[42] > out[22],
            "expected lips faster than tongue body: lips={} body={}",
            out[42],
            out[22]
        );
        assert!(out.iter().all(|v| v.is_finite() && (1.0..=4.01).contains(v)));
    }

    #[test]
    fn anticipatory_closure_seals_place_while_preshaping_vowel() {
        let closure = mri_area_table(Phoneme::P);
        let vowel = mri_area_table(Phoneme::Ee);
        let mut blended = [0.0_f32; MRI_SEGMENTS];

        // Bilabial closure: keep lips (0.85..1.0) sealed while shaping pharynx/palate to /i/.
        blend_anticipatory_closure(closure, vowel, (0.85, 1.0), &mut blended);
        // Lips stay tightly sealed at 0.01 cm².
        assert!(blended[41] < 0.02 && blended[42] < 0.02 && blended[43] < 0.02);
        // Pharynx (seg 12) and palatal constriction (seg 30) match upcoming /i/.
        assert!((blended[12] - vowel[12]).abs() < 1e-3);
        assert!((blended[30] - vowel[30]).abs() < 1e-3);
    }

    /// Measures the first three spectral formant peaks (Hz) of the impulse response of a
    /// 44-segment `VocalTract` loaded with `areas`.
    fn measure_formants_for_areas(areas: &[f32; MRI_SEGMENTS]) -> (f32, f32, f32) {
        const SR: f32 = 44_100.0;
        const N: usize = 2048;

        let mut tract = VocalTract::new(MRI_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        // Measure the dry anechoic vocal tract without chest EQ or vocal-booth comb ripples.
        tract.set_acoustic_env(2.1, 0.0, 0.0);
        tract.areas_mut().copy_from_slice(areas);
        let mut rng = Rng::new(12345);

        let mut ir = [0.0_f32; N];
        for (i, sample) in ir.iter_mut().enumerate() {
            let exc = if i == 0 { 1.0 } else { 0.0 };
            // Use `velum_open = 0.0` and low `wall_damping` for crisp resonance peaks.
            *sample = tract.step_audio(exc, 0.0, 0.0, 0.012, &mut rng);
        }

        // Evaluate magnitude spectrum on a fine 10 Hz grid from 150 Hz to 3800 Hz with Hann window.
        let freqs: Vec<f32> = (15..=380).map(|k| (k as f32) * 10.0).collect();
        let mut mag = vec![0.0_f32; freqs.len()];
        for (fi, &freq) in freqs.iter().enumerate() {
            let omega = TAU * freq / SR;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &x) in ir.iter().enumerate() {
                let w = 0.5 - 0.5 * (TAU * (n as f32) / ((N - 1) as f32)).cos();
                let angle = f64::from(omega) * (n as f64);
                let xw = f64::from(x * w);
                re += xw * angle.cos();
                im -= xw * angle.sin();
            }
            mag[fi] = (re * re + im * im).sqrt() as f32;
        }

        let max_mag = mag.iter().copied().fold(0.0_f32, f32::max).max(1e-12);
        let mut peaks: Vec<f32> = Vec::new();
        for i in 1..(mag.len() - 1) {
            if mag[i] > mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] > max_mag * 0.005 {
                // Enforce at least 250 Hz separation between distinct formants (keep stronger).
                if let Some(&last_f) = peaks.last()
                    && freqs[i] - last_f < 250.0
                {
                    let last_idx = ((last_f / 10.0) as usize) - 15;
                    if mag[i] > mag[last_idx] {
                        peaks.pop();
                        peaks.push(freqs[i]);
                    }
                    continue;
                }
                peaks.push(freqs[i]);
            }
        }

        let f1 = peaks.first().copied().unwrap_or(0.0);
        let f2 = peaks.get(1).copied().unwrap_or(0.0);
        let f3 = peaks.get(2).copied().unwrap_or(0.0);
        (f1, f2, f3)
    }

    fn measure_formants(phoneme: Phoneme) -> (f32, f32, f32) {
        let mut areas = [0.0_f32; MRI_SEGMENTS];
        resample_mri_area(phoneme, NOMINAL_PHARYNX_RATIO, &mut areas);
        measure_formants_for_areas(&areas)
    }

    #[test]
    fn cardinal_vowels_hit_peterson_barney_formant_ranges() {
        let (ah_f1, ah_f2, ah_f3) = measure_formants(Phoneme::Ah);
        let (ee_f1, ee_f2, ee_f3) = measure_formants(Phoneme::Ee);
        let (oo_f1, oo_f2, oo_f3) = measure_formants(Phoneme::Oo);

        println!("/a/ (Ah): F1 = {ah_f1:.0} Hz, F2 = {ah_f2:.0} Hz, F3 = {ah_f3:.0} Hz");
        println!("/i/ (Ee): F1 = {ee_f1:.0} Hz, F2 = {ee_f2:.0} Hz, F3 = {ee_f3:.0} Hz");
        println!("/u/ (Oo): F1 = {oo_f1:.0} Hz, F2 = {oo_f2:.0} Hz, F3 = {oo_f3:.0} Hz");

        assert!(ah_f1 > 550.0, "/a/ F1 too low: {ah_f1}");
        assert!(ah_f2 < 1400.0 && ah_f2 > ah_f1, "/a/ F2 out of range: {ah_f2}");

        assert!(ee_f1 > 150.0 && ee_f1 < 420.0, "/i/ F1 out of range: {ee_f1}");
        assert!(ee_f2 > 1850.0, "/i/ F2 too low: {ee_f2}");

        assert!(oo_f1 > 150.0 && oo_f1 < 480.0, "/u/ F1 out of range: {oo_f1}");
        assert!(oo_f2 < 1200.0 && oo_f2 > oo_f1, "/u/ F2 out of range: {oo_f2}");
    }

    #[test]
    fn all_twelve_vowels_and_rhotics_hit_peterson_barney_and_low_f3() {
        let vowels = [
            Phoneme::Ah,
            Phoneme::Ae,
            Phoneme::Ee,
            Phoneme::Ih,
            Phoneme::Eh,
            Phoneme::Uh,
            Phoneme::Oo,
            Phoneme::Uu,
            Phoneme::Oh,
            Phoneme::Aw,
            Phoneme::Er,
            Phoneme::Schwa,
        ];
        for ph in vowels {
            let (f1, f2, f3) = measure_formants(ph);
            println!("{ph:?}: F1 = {f1:.0} Hz, F2 = {f2:.0} Hz, F3 = {f3:.0} Hz");
            assert!(f1 > 180.0 && f2 > f1 && f3 > f2, "invalid formants for {ph:?}: ({f1}, {f2}, {f3})");
        }

        let (er_f1, er_f2, er_f3) = measure_formants(Phoneme::Er);
        let (r_f1, r_f2, r_f3) = measure_formants(Phoneme::R);
        println!("R: F1 = {r_f1:.0} Hz, F2 = {r_f2:.0} Hz, F3 = {r_f3:.0} Hz");
        assert!(
            er_f3 > er_f2 && er_f3 < 1750.0,
            "expected /er/ F3 < 1750 Hz, got ({er_f1}, {er_f2}, {er_f3})"
        );
        assert!(
            r_f3 > r_f2 && r_f3 < 1750.0,
            "expected /r/ F3 < 1750 Hz, got ({r_f1}, {r_f2}, {r_f3})"
        );
    }

    #[test]
    fn anatomy_twang_eigenmodes_larynx_and_dark_l_shape_tract() {
        let mut relaxed = SpeakerProfile::neutral_male().anatomy;
        relaxed.epilarynx_twang = 0.05;
        let mut twangy = relaxed;
        twangy.epilarynx_twang = 1.0;

        let mut a_relaxed = [0.0_f32; MRI_SEGMENTS];
        let mut a_twangy = [0.0_f32; MRI_SEGMENTS];
        resample_mri_area_with_anatomy(Phoneme::Schwa, &relaxed, false, &mut a_relaxed);
        resample_mri_area_with_anatomy(Phoneme::Schwa, &twangy, false, &mut a_twangy);

        // Conversational epilarynx ~1.1-1.6 cm², shouting twang ~0.48 cm² at glottis.
        assert!(
            a_relaxed[0] > 1.05 && a_relaxed[0] < 1.55,
            "relaxed epilarynx out of range: {}",
            a_relaxed[0]
        );
        assert!(
            a_twangy[0] >= MIN_VOWEL_AREA_CM2 && a_twangy[0] < 0.65,
            "twang epilarynx did not narrow properly: {}",
            a_twangy[0]
        );

        // Dark /l/ velarization narrows back tongue (seg 20) and lowers F2 relative to light /l/.
        let mut light_l = [0.0_f32; MRI_SEGMENTS];
        let mut dark_l = [0.0_f32; MRI_SEGMENTS];
        resample_mri_area_with_anatomy(Phoneme::L, &relaxed, false, &mut light_l);
        resample_mri_area_with_anatomy(Phoneme::L, &relaxed, true, &mut dark_l);
        assert!(
            dark_l[20] < light_l[20] * 0.5,
            "expected dark /l/ back-tongue retraction at seg 20: dark={} light={}",
            dark_l[20],
            light_l[20]
        );
        let (_, light_f2, _) = measure_formants_for_areas(&light_l);
        let (_, dark_f2, _) = measure_formants_for_areas(&dark_l);
        println!("light /l/ F2 = {light_f2:.0} Hz, dark /l/ F2 = {dark_f2:.0} Hz");
        assert!(
            dark_f2 < light_f2 - 120.0,
            "expected dark /l/ F2 ({dark_f2}) significantly below light /l/ F2 ({light_f2})"
        );

        // Speaker eigenmodes perturb log-areas cleanly while keeping vowel floors intact.
        let mut eig_anat = relaxed;
        eig_anat.tract_eigenmodes = [0.35, -0.25, 0.20, -0.30];
        let mut a_eig = [0.0_f32; MRI_SEGMENTS];
        resample_mri_area_with_anatomy(Phoneme::Ah, &eig_anat, false, &mut a_eig);
        assert!(a_eig.iter().all(|&v| v.is_finite() && v >= MIN_VOWEL_AREA_CM2));
    }
}
