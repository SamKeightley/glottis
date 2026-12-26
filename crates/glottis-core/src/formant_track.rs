//! Symbolic acoustic-phonetic formant targets, Delattre/Klatt locus equations,
//! Sussman hyperbolic CV/VC transitions, and Holmes-Mattingly-Shearme `FormantTrack` planning.

use std::f32::consts::PI;

use crate::lungs::NonSpeechFrame;
use crate::prosody::{
    Allophone, ArticulationPhase, DiphthongKind, DiscourseMelody, Phoneme, ScheduledPhoneme,
    VocalEventKind,
};

/// Clamps a finite value into `[min, max]`, returning `fallback` on `NaN`/`Inf`.
#[inline]
fn sanitize(val: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        fallback
    }
}

/// Raised-cosine S-curve mapping `u` in `[0, 1]` smoothly from `0.0` to `1.0` with zero slope at
/// both endpoints.
#[inline]
fn smooth_cos(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * x).cos()
}

/// Sussman, `McCaffrey` & Matthews (1991) asymmetric hyperbolic locus transition curve
/// `u / (u + k * (1 - u))` mapping `u` in `[0, 1]` to `[0, 1]`.
///
/// Values `k < 1` (`0.35..=0.45`) sweep rapidly out of a CV stop-release locus and settle smoothly
/// into the vowel nucleus; values `k > 1` (`1.4..=1.8`) hold the vowel nucleus steady before
/// snapping steeply into a VC stop closure.
#[inline]
fn hyperbolic_locus(u: f32, k: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    let kk = k.max(1e-3);
    (x / (x + kk * (1.0 - x))).clamp(0.0, 1.0)
}

/// Linear interpolation between `a` and `b` by `t`.
#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Instantaneous high-resolution Klatt (1980 / KLSYN88) physical vocal-tract control frame in
/// canonical adult male (`17.5 cm`, terrestrial air) coordinates before anatomical, gas,
/// biometric, and accent transformations are applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FormantFrame {
    /// Cascade formant pole frequencies `[F1..F8]` in Hz (`F1..F4` dynamic, `F5..F8` upper air).
    pub f: [f32; 8],
    /// Cascade formant pole bandwidths `[B1..B8]` in Hz.
    pub b: [f32; 8],
    /// Nasal anti-resonance zero frequency `FNZ` (Hz; equals `fnp` when oral).
    pub fnz: f32,
    /// Nasal anti-resonance zero bandwidth `BNZ` (Hz; equals `bnp` when oral).
    pub bnz: f32,
    /// Nasal cavity pole frequency `FNP` (Hz).
    pub fnp: f32,
    /// Nasal cavity pole bandwidth `BNP` (Hz).
    pub bnp: f32,
    /// Lateral `/l/` side-branch anti-resonance depth (`0.0..=1.0`).
    pub lateral_mix: f32,
    /// Cascade voiced glottal flow-derivative excitation gain (`0.0..=1.5`).
    pub av: f32,
    /// Cascade glottal aspiration noise gain (`0.0..=1.0`; `/h/`, VOT, whisper, sigh, breath).
    pub ah: f32,
    /// Parallel oral frication / stop-burst noise drive (`0.0..=1.5`).
    pub af: f32,
    /// Parallel resonator center frequencies `[F2P, F3P, F4P, F5P, F6P]` in Hz.
    pub parallel_f: [f32; 5],
    /// Parallel resonator bandwidths `[B2P, B3P, B4P, B5P, B6P]` in Hz.
    pub parallel_b: [f32; 5],
    /// Parallel branch gains `[A2F, A3F, A4F, A5F, A6F, AB]`.
    pub parallel_gains: [f32; 6],
    /// Front-cavity fricative anti-resonance zero frequency in Hz (`0.0` = disabled).
    pub fric_zero_hz: f32,
    /// Effective velopharyngeal opening (`0.0..=1.0`) controlling nostril radiator share.
    pub velum_open: f32,
    /// Pitch-synchronous frication modulation depth (`0.0..=1.0` for voiced `/z, v, ð, ʒ/`).
    pub voice_mod_fric: f32,
    /// Active phoneme identity (used for rhotic/accent/nasal biophysical rules).
    pub phoneme: Phoneme,
    /// Active syllable stress weight (`0.0..=1.0`).
    pub stress: f32,
}

impl Default for FormantFrame {
    fn default() -> Self {
        Self::neutral_schwa()
    }
}

impl FormantFrame {
    /// Returns a neutral modal schwa frame (`500 / 1500 / 2500 / 3500 / 4500 / 5500 / 6500 / 7550 Hz`).
    #[must_use]
    pub const fn neutral_schwa() -> Self {
        Self {
            f: [
                500.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0, 6500.0, 7550.0,
            ],
            b: [75.0, 110.0, 145.0, 195.0, 310.0, 430.0, 440.0, 540.0],
            fnz: 270.0,
            bnz: 100.0,
            fnp: 270.0,
            bnp: 100.0,
            lateral_mix: 0.0,
            av: 1.0,
            ah: 0.0,
            af: 0.0,
            parallel_f: [1500.0, 2550.0, 3400.0, 4600.0, 6000.0],
            parallel_b: [180.0, 260.0, 350.0, 520.0, 900.0],
            parallel_gains: [0.0; 6],
            fric_zero_hz: 0.0,
            velum_open: 0.0,
            voice_mod_fric: 0.0,
            phoneme: Phoneme::Schwa,
            stress: 0.5,
        }
    }

    /// Returns a canonical steady-state [`FormantFrame`] for a single isolated phoneme (used by
    /// streaming mode, impulse-response benchmarks, and unit tests).
    #[must_use]
    pub fn canonical_for_phoneme(phoneme: Phoneme, dark_l: bool) -> Self {
        let schwa = [500.0, 1500.0, 2500.0, 3500.0];
        let mut frame = target_for_event(
            phoneme,
            ArticulationPhase::Normal,
            if dark_l && phoneme == Phoneme::L {
                Allophone::DarkL
            } else {
                Allophone::Default
            },
            0.7,
            false,
            0.0,
            schwa,
            schwa,
            0.75,
            DiscourseMelody::Normal,
        );
        if phoneme == Phoneme::Silence {
            frame.av = 0.0;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        frame
    }
}

/// Canonical Peterson–Barney (1952) / Klatt (1980) steady-state `[F1, F2, F3, F4]` and
/// `[B1, B2, B3, B4]` for vowels, liquids, glides, and neutral postures (17.5 cm adult male).
#[must_use]
const fn base_vowel_formants(phoneme: Phoneme, dark_l: bool) -> ([f32; 4], [f32; 4]) {
    // Hawks & Miller (1995) living-mucosa vocal-tract bandwidths (`B1 ≈ 80–92 Hz`, `B2 ≈ 105–122 Hz`,
    // `B3 ≈ 140–162 Hz`, `B4 ≈ 215 Hz`): avoids overly narrow reed-like formant ringing while
    // preserving crisp, unmistakable vowel identities and warm H1 chest body.
    match phoneme {
        Phoneme::Ah => ([730.0, 1090.0, 2440.0, 3400.0], [88.0, 110.0, 148.0, 215.0]),
        Phoneme::Ae => ([660.0, 1720.0, 2410.0, 3400.0], [86.0, 118.0, 152.0, 215.0]),
        Phoneme::Ee => ([270.0, 2290.0, 3010.0, 3600.0], [82.0, 108.0, 150.0, 225.0]),
        Phoneme::Ih => ([390.0, 1990.0, 2550.0, 3500.0], [80.0, 110.0, 150.0, 215.0]),
        Phoneme::Eh => ([530.0, 1840.0, 2480.0, 3500.0], [84.0, 114.0, 152.0, 215.0]),
        Phoneme::Uh => ([640.0, 1190.0, 2390.0, 3400.0], [86.0, 110.0, 148.0, 215.0]),
        Phoneme::Oo => ([300.0, 870.0, 2240.0, 3300.0], [82.0, 102.0, 145.0, 215.0]),
        Phoneme::Uu => ([440.0, 1020.0, 2240.0, 3300.0], [78.0, 105.0, 145.0, 215.0]),
        Phoneme::Oh => ([480.0, 900.0, 2400.0, 3350.0], [80.0, 102.0, 148.0, 215.0]),
        Phoneme::Aw => ([570.0, 840.0, 2410.0, 3400.0], [84.0, 104.0, 148.0, 215.0]),
        Phoneme::Er => ([490.0, 1350.0, 1690.0, 3200.0], [78.0, 110.0, 132.0, 215.0]),
        Phoneme::R => ([420.0, 1180.0, 1600.0, 3100.0], [82.0, 110.0, 132.0, 215.0]),
        Phoneme::L if dark_l => ([440.0, 820.0, 2620.0, 3450.0], [86.0, 124.0, 175.0, 225.0]),
        Phoneme::L => ([350.0, 1120.0, 2650.0, 3500.0], [86.0, 126.0, 175.0, 225.0]),
        Phoneme::W => ([290.0, 660.0, 2220.0, 3300.0], [80.0, 105.0, 155.0, 220.0]),
        Phoneme::Y => ([270.0, 2280.0, 3020.0, 3600.0], [78.0, 112.0, 155.0, 225.0]),
        _ => ([500.0, 1500.0, 2500.0, 3500.0], [88.0, 122.0, 162.0, 220.0]),
    }
}

/// Computes Delattre–Liberman–Cooper / Klatt (1980 Table III) place-of-articulation consonant
/// locus `[F1, F2, F3, F4]` as a function of the adjacent vowel's `[F1, F2, F3, F4]`.
#[must_use]
pub(super) fn consonant_locus(phoneme: Phoneme, vowel_f: [f32; 4]) -> [f32; 4] {
    let vf2 = vowel_f[1];
    let vf3 = vowel_f[2];
    match phoneme {
        // Bilabials: steep F2 & F3 lowering caused by lip closure.
        Phoneme::P | Phoneme::B | Phoneme::M => [
            200.0,
            (0.64 * 700.0 + 0.36 * vf2).clamp(660.0, 1680.0),
            (vf3 - 320.0).clamp(1700.0, 2700.0),
            3300.0,
        ],
        // Labiodentals: moderate labial lowering.
        Phoneme::F | Phoneme::V => [
            250.0,
            (0.55 * 1020.0 + 0.45 * vf2).clamp(840.0, 1920.0),
            (vf3 - 200.0).clamp(1820.0, 2780.0),
            3350.0,
        ],
        // Dentals: intermediate coronal locus (~1480 Hz).
        Phoneme::Th | Phoneme::Dh => [
            260.0,
            (0.58 * 1480.0 + 0.42 * vf2).clamp(1080.0, 2120.0),
            2540.0,
            3450.0,
        ],
        // Alveolars: classic 1800 Hz locus (`da` falls steeply, `di` rises, `do` falls steeply!).
        Phoneme::T | Phoneme::D | Phoneme::N | Phoneme::S | Phoneme::Z => [
            220.0,
            (0.68 * 1820.0 + 0.32 * vf2).clamp(1380.0, 2340.0),
            2720.0,
            3520.0,
        ],
        // Postalveolars: palatal-alveolar dome locus (~1980 Hz).
        Phoneme::Sh | Phoneme::Zh => [
            260.0,
            (0.66 * 1980.0 + 0.34 * vf2).clamp(1460.0, 2400.0),
            2420.0,
            3420.0,
        ],
        // Velars: unmistakable F2–F3 "velar pinch" coarticulated tightly with vowel frontness!
        Phoneme::K | Phoneme::G | Phoneme::Ng => {
            let f2_vel = (0.88 * vf2 + 380.0).clamp(1120.0, 2480.0);
            let f3_vel = (f2_vel + 320.0).clamp(1820.0, 2820.0);
            [210.0, f2_vel, f3_vel, 3400.0]
        }
        _ => vowel_f,
    }
}

/// Computes physical diphthong offglide completion `reach` in `0.78..=1.0` from duration,
/// syllable stress, and linguistic prominence (short unstressed diphthongs lightly undershoot
/// toward `0.78`; full stressed or phrase-final diphthongs glide cleanly to `1.0`).
#[inline]
#[must_use]
fn diphthong_glide_reach(dur_s: f32, stress: f32, prominence: f32) -> f32 {
    let dur_w = ((dur_s - 0.075) / 0.115).clamp(0.0, 1.0);
    let stress_w = stress.clamp(0.0, 1.0);
    let prom_w = ((sanitize(prominence, 0.0, 1.5, 0.75) - 0.25) / 0.85).clamp(0.0, 1.0);
    let drive = (0.45 * dur_w + 0.35 * stress_w + 0.20 * prom_w).clamp(0.0, 1.0);
    lerp(0.78, 1.0, drive)
}

/// Returns target offglide bandwidths `[B1..B4]` in Hz for closed diphthong offglides (`/ɪ, ʊ/`),
/// giving slightly tighter low-`F1` damping without reed-like ringing.
#[inline]
#[must_use]
const fn diphthong_offglide_bandwidths(diphthong: DiphthongKind, fallback_b: [f32; 4]) -> [f32; 4] {
    match diphthong {
        DiphthongKind::None => fallback_b,
        DiphthongKind::Ai | DiphthongKind::Ei | DiphthongKind::Oi => [76.0, 106.0, 146.0, 220.0],
        DiphthongKind::Ou | DiphthongKind::Au => [74.0, 100.0, 142.0, 215.0],
    }
}

/// Computes prominence-coupled dynamic amplitude gain anchored at exact `1.0` when
/// `prominence == 0.75 && discourse_melody == DiscourseMelody::Normal`.
///
/// Prominent focal nuclei rise up to `1.24×` (`+1.9 dB`), reduced unstressed function words relax
/// down to `0.62×` (`-4.2 dB`), and [`DiscourseMelody::Parenthetical`] adds an intimate `-1.8 dB`
/// (`×0.81`) aside drop.
#[inline]
#[must_use]
pub(super) fn prominence_gain(prominence: f32, discourse_melody: DiscourseMelody) -> f32 {
    let prom = sanitize(prominence, 0.0, 1.5, 0.75);
    let base = if (prom - 0.75).abs() <= 1e-6 {
        1.0
    } else if prom > 0.75 {
        let hi = ((prom - 0.75) / 0.70).clamp(0.0, 1.0);
        1.0 + 0.24 * hi
    } else {
        let lo = ((0.75 - prom) / 0.57).clamp(0.0, 1.0);
        1.0 - 0.38 * lo
    };
    let melody_scale = if discourse_melody == DiscourseMelody::Parenthetical {
        0.81
    } else {
        1.0
    };
    base * melody_scale
}

/// Acoustic dominance rank used by Holmes–Mattingly–Shearme (1964) boundary coarticulation:
/// higher-rank obstruents dictate the exact locus frequency at CV/VC boundaries.
#[must_use]
const fn dominance_rank(phoneme: Phoneme, phase: ArticulationPhase, allophone: Allophone) -> u8 {
    if matches!(allophone, Allophone::Syllabic) {
        return 3;
    }
    if matches!(allophone, Allophone::Flapped | Allophone::Lenited) {
        return 5;
    }
    match phoneme {
        Phoneme::Silence | Phoneme::Breath => 0,
        Phoneme::H => 1,
        p if p.is_vowel() => 2,
        Phoneme::W | Phoneme::Y | Phoneme::L | Phoneme::R => 4,
        Phoneme::M | Phoneme::N | Phoneme::Ng => 5,
        Phoneme::F
        | Phoneme::V
        | Phoneme::Th
        | Phoneme::Dh
        | Phoneme::S
        | Phoneme::Z
        | Phoneme::Sh
        | Phoneme::Zh => 6,
        Phoneme::P | Phoneme::B | Phoneme::T | Phoneme::D | Phoneme::K | Phoneme::G => {
            match phase {
                ArticulationPhase::Aspiration => 3,
                ArticulationPhase::Closure
                | ArticulationPhase::Burst
                | ArticulationPhase::Normal => 7,
            }
        }
        _ => 2,
    }
}

/// Builds the canonical steady-state [`FormantFrame`] target for a single scheduled phoneme
/// given its neighboring previous/next vowel `[F1..F4]` contexts, linguistic prominence, and
/// discourse melody tag.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn target_for_event(
    phoneme: Phoneme,
    phase: ArticulationPhase,
    allophone: Allophone,
    stress: f32,
    whisper: bool,
    nasal_anticipate: f32,
    prev_vowel_f: [f32; 4],
    next_vowel_f: [f32; 4],
    prominence: f32,
    discourse_melody: DiscourseMelody,
) -> FormantFrame {
    let mut frame = FormantFrame::neutral_schwa();
    frame.phoneme = phoneme;
    frame.stress = stress.clamp(0.0, 1.0);

    let prom_val = sanitize(prominence, 0.0, 1.5, 0.75);
    let prom_gain = prominence_gain(prom_val, discourse_melody);
    let fric_prom_gain = prom_gain.sqrt().clamp(0.82, 1.18);

    let dark_l = allophone == Allophone::DarkL;
    let is_nasal = matches!(phoneme, Phoneme::M | Phoneme::N | Phoneme::Ng);
    let is_syllabic_n = allophone == Allophone::Syllabic && phoneme == Phoneme::N;

    // Choose the vowel context that governs consonant coarticulation (upcoming vowel for onsets
    // and bursts; preceding vowel for unreleased and glottalized codas).
    let coart_vowel_f = if matches!(allophone, Allophone::Unreleased | Allophone::Glottalized) {
        prev_vowel_f
    } else {
        next_vowel_f
    };

    // 1. Determine cascade [F1..F4] and [B1..B4].
    let (mut f4, b4) = if allophone == Allophone::Syllabic
        && matches!(phoneme, Phoneme::L | Phoneme::N | Phoneme::R)
    {
        match phoneme {
            Phoneme::L => ([460.0, 910.0, 2580.0, 3420.0], [84.0, 120.0, 168.0, 220.0]),
            Phoneme::N => (
                [280.0, 1450.0, 2450.0, 3400.0],
                [100.0, 155.0, 200.0, 250.0],
            ),
            _ => ([485.0, 1340.0, 1660.0, 3250.0], [78.0, 110.0, 132.0, 215.0]),
        }
    } else if phoneme.is_vowel()
        || matches!(phoneme, Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y)
    {
        base_vowel_formants(phoneme, dark_l)
    } else if phoneme == Phoneme::H {
        // Glottal `/h/` shapes aspiration directly through the upcoming vowel's vocal tract!
        (next_vowel_f, [180.0, 150.0, 180.0, 260.0])
    } else if phoneme == Phoneme::Silence || phoneme == Phoneme::Breath {
        (next_vowel_f, [130.0, 150.0, 190.0, 260.0])
    } else if allophone == Allophone::Flapped {
        (
            [
                260.0,
                (0.50 * 1800.0 + 0.50 * next_vowel_f[1]),
                2650.0,
                3500.0,
            ],
            [95.0, 120.0, 160.0, 240.0],
        )
    } else {
        let mut locus = consonant_locus(phoneme, coart_vowel_f);
        let bw = if is_nasal {
            [110.0, 165.0, 210.0, 260.0]
        } else if phase == ArticulationPhase::Closure {
            if phoneme.is_plosive() && !phoneme.is_voiceless() {
                if allophone == Allophone::Lenited {
                    // Softened intervocalic voiced stop partial constriction (`F1 ≈ 265 Hz`)
                    // keeping smooth vocalic airflow continuity instead of hard occlusion.
                    locus[0] = 265.0;
                    [95.0, 155.0, 200.0, 265.0]
                } else {
                    // Voiced stop occlusion voice bar: low-frequency F1 ≈ 195 Hz wall compliance
                    // resonance with wide damped upper formants behind the sealed oral constriction.
                    locus[0] = 195.0;
                    [95.0, 220.0, 280.0, 340.0]
                }
            } else {
                [120.0, 160.0, 210.0, 260.0]
            }
        } else if phase == ArticulationPhase::Aspiration {
            [170.0, 130.0, 165.0, 250.0]
        } else {
            [100.0, 135.0, 175.0, 250.0]
        };
        (locus, bw)
    };

    // Prominent/focused vowels (`prominence > 0.75`) gently expand F1/F2 away from neutral
    // schwa `[500, 1500]` (exact zero shift at canonical default `prominence == 0.75`).
    if phoneme.is_vowel() && prom_val > 0.75 + 1e-6 {
        let hyper = ((prom_val - 0.75) / 0.70).clamp(0.0, 1.0) * 0.045;
        f4[0] = (f4[0] + hyper * (f4[0] - 500.0)).clamp(210.0, 920.0);
        f4[1] = (f4[1] + hyper * (f4[1] - 1500.0)).clamp(620.0, 2650.0);
    }

    frame.f = [f4[0], f4[1], f4[2], f4[3], 4500.0, 5500.0, 6500.0, 7550.0];
    frame.b = [b4[0], b4[1], b4[2], b4[3], 310.0, 430.0, 440.0, 540.0];

    // 2. Nasal pole–zero coupling (cancels identically when oral!).
    if is_nasal {
        if is_syllabic_n {
            frame.velum_open = 0.90;
            frame.f[0] = 280.0;
            frame.fnp = 285.0;
            frame.bnp = 95.0;
        } else {
            frame.velum_open = 0.92;
            frame.f[0] = 265.0;
            frame.fnp = 275.0;
            frame.bnp = 95.0;
        }
        // Realistic broader nasal anti-resonance bandwidths preserve audible 1–2.5 kHz nasal
        // formants (`N2/N3`) so `/m, n, ŋ/` stay distinct instead of collapsing into a sine hum.
        let (fnz, bnz) = match phoneme {
            Phoneme::M => (1050.0, 260.0),
            Phoneme::N => (1750.0, 290.0),
            _ => (2650.0, 340.0),
        };
        frame.fnz = fnz;
        frame.bnz = bnz;
    } else if nasal_anticipate > 0.05 && phoneme.is_vowel() {
        let n_amt = nasal_anticipate.clamp(0.0, 0.70);
        frame.velum_open = n_amt * 0.55;
        frame.fnp = 285.0;
        frame.bnp = 95.0;
        // Smoothly pull nasal zero upward from `fnp` proportional to nasalization!
        frame.fnz = lerp(frame.fnp, 620.0, n_amt);
        frame.bnz = lerp(frame.bnp, 155.0, n_amt);
    }

    // 3. Lateral `/l/` side-branch anti-resonance.
    if phoneme == Phoneme::L {
        frame.lateral_mix = if allophone == Allophone::Syllabic {
            0.68
        } else if dark_l {
            0.65
        } else {
            0.80
        };
    }

    // 4. Voicing (`av`), cascade aspiration (`ah`), and parallel frication/burst (`af` + bands).
    let stress_amp = 0.78 + 0.36 * frame.stress;
    match phoneme {
        Phoneme::Silence => {
            frame.av = 0.0;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::Breath => {
            frame.av = 0.0;
            frame.ah = 0.075;
            frame.af = 0.0;
        }
        p if p.is_vowel() => {
            frame.av = stress_amp * prom_gain;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y => {
            // Syllabic `/l̩, r̩/` act as full resonant nuclei; non-syllabic liquids/glides dip slightly.
            let base_son_av = if allophone == Allophone::Syllabic {
                0.74
            } else {
                0.72
            };
            frame.av = base_son_av * stress_amp * prom_gain;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::M | Phoneme::N | Phoneme::Ng => {
            // Syllabic `/n̩/` sustains full resonant nucleus energy; ordinary nasals sit ~6 dB softer.
            let base_nasal_av = if allophone == Allophone::Syllabic {
                0.74
            } else {
                0.56
            };
            frame.av = base_nasal_av * stress_amp * prom_gain;
            frame.ah = 0.0;
            frame.af = 0.0;
        }
        Phoneme::H => {
            frame.av = 0.0;
            frame.ah = 0.46 * (0.85 + 0.25 * frame.stress) * fric_prom_gain;
            frame.af = 0.0;
        }
        Phoneme::S | Phoneme::Z => {
            let voiced = phoneme == Phoneme::Z;
            frame.av = if voiced { 0.52 * prom_gain } else { 0.0 };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.30 } else { 0.43 }) * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.60 } else { 0.0 };
            // Rounded upcoming vowels slightly lower sibilant peak frequency (coarticulation).
            let round_shift = if next_vowel_f[1] < 1050.0 { 0.90 } else { 1.0 };
            frame.parallel_f = [
                1750.0,
                2650.0,
                3550.0,
                4650.0 * round_shift,
                5750.0 * round_shift,
            ];
            frame.parallel_b = [200.0, 280.0, 420.0, 680.0, 1150.0];
            frame.parallel_gains = [0.0, 0.0, 0.24, 0.52, 0.54, 0.05];
            frame.fric_zero_hz = 2_850.0 * round_shift;
        }
        Phoneme::Sh | Phoneme::Zh => {
            let voiced = phoneme == Phoneme::Zh;
            let affric_boost = if allophone == Allophone::AffricateFric {
                1.08
            } else {
                1.0
            };
            frame.av = if voiced { 0.56 * prom_gain } else { 0.0 };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.27 } else { 0.45 }) * affric_boost * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.60 } else { 0.0 };
            let round_shift = if next_vowel_f[1] < 1050.0 { 0.92 } else { 1.0 };
            frame.parallel_f = [
                1700.0,
                2520.0 * round_shift,
                3320.0 * round_shift,
                4450.0,
                5500.0,
            ];
            frame.parallel_b = [200.0, 320.0, 420.0, 560.0, 880.0];
            frame.parallel_gains = [0.0, 0.78, 0.60, 0.22, 0.08, 0.05];
            frame.fric_zero_hz = 1_450.0 * round_shift;
        }
        Phoneme::F | Phoneme::V => {
            let voiced = phoneme == Phoneme::V;
            let lenited = voiced && allophone == Allophone::Lenited;
            frame.av = if lenited {
                0.68 * prom_gain
            } else if voiced {
                0.56 * prom_gain
            } else {
                0.0
            };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.28 } else { 0.34 })
                * (if lenited { 0.62 } else { 1.0 })
                * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.55 } else { 0.0 };
            frame.parallel_f = [1400.0, 2500.0, 3600.0, 4700.0, 5900.0];
            frame.parallel_b = [240.0, 340.0, 480.0, 720.0, 1200.0];
            frame.parallel_gains = [0.06, 0.14, 0.20, 0.26, 0.26, 0.42];
            frame.fric_zero_hz = 2_100.0;
        }
        Phoneme::Th | Phoneme::Dh => {
            let voiced = phoneme == Phoneme::Dh;
            let lenited = voiced && allophone == Allophone::Lenited;
            frame.av = if lenited {
                0.68 * prom_gain
            } else if voiced {
                0.58 * prom_gain
            } else {
                0.0
            };
            frame.ah = 0.0;
            frame.af = (if voiced { 0.16 } else { 0.28 })
                * (if lenited { 0.50 } else { 1.0 })
                * fric_prom_gain;
            frame.voice_mod_fric = if voiced { 0.55 } else { 0.0 };
            // Authentic diffuse broadband interdental spectrum (1.5–4.5 kHz, no sibilant whistle).
            frame.parallel_f = [1450.0, 2350.0, 3350.0, 4400.0, 5400.0];
            frame.parallel_b = [320.0, 420.0, 560.0, 820.0, 1300.0];
            frame.parallel_gains = [0.10, 0.20, 0.24, 0.18, 0.10, 0.44];
        }
        Phoneme::P | Phoneme::B | Phoneme::T | Phoneme::D | Phoneme::K | Phoneme::G => {
            let voiceless = phoneme.is_voiceless();
            let lenited_voiced = !voiceless && allophone == Allophone::Lenited;
            if allophone == Allophone::Flapped {
                frame.av = 0.38 * prom_gain;
                frame.ah = 0.0;
                frame.af = 0.0;
            } else if allophone == Allophone::Unreleased {
                frame.av = if voiceless { 0.0 } else { 0.16 * prom_gain };
                frame.ah = 0.0;
                frame.af = 0.0;
            } else if allophone == Allophone::Glottalized {
                // Glottally reinforced coda stop `[ʔt̚]`: unreleased formant locus, zero noisy
                // release burst, brief suppressed voicing dip during glottal closure.
                frame.av = if voiceless { 0.04 } else { 0.10 } * prom_gain;
                frame.ah = 0.0;
                frame.af = 0.0;
            } else {
                match phase {
                    ArticulationPhase::Closure => {
                        // True clean silent stop gap for voiceless stops; softened continuous
                        // voicing (`0.44`) for lenited `/b, d, g/`, or physical occlusion voice
                        // bar (`0.24`, `F1 ≈ 195 Hz`) for canonical `/b, d, g/`.
                        frame.av = if voiceless {
                            0.0
                        } else if lenited_voiced {
                            0.44 * prom_gain
                        } else {
                            0.24 * prom_gain
                        };
                        frame.ah = 0.0;
                        frame.af = 0.0;
                    }
                    ArticulationPhase::Burst => {
                        frame.av = if voiceless {
                            0.0
                        } else if lenited_voiced {
                            0.44 * prom_gain
                        } else {
                            0.24 * prom_gain
                        };
                        frame.ah = (if voiceless {
                            0.16
                        } else if lenited_voiced {
                            0.03
                        } else {
                            0.06
                        }) * fric_prom_gain;
                        frame.af = (if voiceless {
                            0.64
                        } else if lenited_voiced {
                            0.36 * 0.50
                        } else {
                            0.36
                        }) * fric_prom_gain;
                        match phoneme {
                            Phoneme::P | Phoneme::B => {
                                // Low diffuse labial pop (~850 Hz sweeping up ~250 Hz as lips part).
                                frame.parallel_f = [850.0, 1580.0, 2600.0, 3750.0, 5150.0];
                                frame.parallel_b = [260.0, 320.0, 420.0, 600.0, 900.0];
                                frame.parallel_gains = [0.78, 0.48, 0.14, 0.08, 0.06, 0.38];
                            }
                            Phoneme::T | Phoneme::D => {
                                // Crisp alveolar burst with rich 2.5–4.8 kHz mid-body clarity.
                                frame.parallel_f = [1800.0, 2750.0, 3600.0, 4650.0, 5800.0];
                                frame.parallel_b = [220.0, 280.0, 360.0, 520.0, 820.0];
                                frame.parallel_gains = [0.06, 0.28, 0.62, 0.62, 0.48, 0.22];
                            }
                            _ => {
                                // Coarticulated velar burst tracking the exact F2–F3 pinch!
                                let vel_center = (frame.f[1] + 220.0).clamp(1250.0, 2950.0);
                                let vel_hi = (vel_center + 700.0).clamp(2100.0, 3900.0);
                                frame.parallel_f = [vel_center, vel_hi, 3400.0, 4400.0, 5400.0];
                                frame.parallel_b = [220.0, 280.0, 380.0, 540.0, 800.0];
                                frame.parallel_gains = [0.90, 0.56, 0.24, 0.08, 0.04, 0.14];
                            }
                        }
                    }
                    ArticulationPhase::Aspiration => {
                        // English VOT aspiration shaped through the transitioning cascade formants!
                        frame.av = if voiceless { 0.0 } else { 0.68 * prom_gain };
                        frame.ah = (if voiceless { 0.52 } else { 0.08 }) * fric_prom_gain;
                        frame.af = 0.0;
                    }
                    ArticulationPhase::Normal => {
                        frame.av = if voiceless {
                            0.0
                        } else if lenited_voiced {
                            0.52 * prom_gain
                        } else {
                            0.25 * prom_gain
                        };
                        frame.ah = 0.0;
                        frame.af = 0.0;
                    }
                }
            }
        }
        _ => {}
    }

    // Whisper converts all voiced phonemes cleanly into cascade glottal aspiration!
    if whisper && phoneme != Phoneme::Silence {
        if frame.av > 0.0 {
            frame.ah = frame.ah.max(0.75 * frame.av.clamp(0.4, 1.15));
            frame.av = 0.0;
        }
        frame.voice_mod_fric = 0.0;
    }

    frame
}

/// Precomputed per-event coarticulation endpoints for fast sample-exact evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannedKind {
    Normal,
    VoicedClosure,
    LenitedClosure,
    Glottalized,
    Burst,
    VelarBurst,
    LenitedBurst,
    Breath,
    Flap,
}

/// Formant transition curve shape at a phoneme boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
enum TransitionCurve {
    /// Smooth `C¹` raised-cosine S-curve for vowel-to-vowel, liquid, and glide transitions.
    RaisedCosine,
    /// Sussman, `McCaffrey` & Matthews (1991) asymmetric hyperbolic locus transition curve
    /// `u / (u + k * (1 - u))` (`k < 1` fast CV stop release, `k > 1` rapid late VC closure).
    Hyperbolic(f32),
}

#[derive(Debug, Clone, Copy)]
struct PlannedEvent {
    core: FormantFrame,
    left_f: [f32; 4],
    right_f: [f32; 4],
    left_b: [f32; 4],
    right_b: [f32; 4],
    diphthong: DiphthongKind,
    offglide_f: [f32; 4],
    offglide_b: [f32; 4],
    prominence: f32,
    burst_next_f2: f32,
    trans_in_s: f32,
    trans_out_s: f32,
    in_curve: TransitionCurve,
    out_curve: TransitionCurve,
    left_av: f32,
    right_av: f32,
    left_ah: f32,
    right_ah: f32,
    left_af: f32,
    right_af: f32,
    left_velum: f32,
    right_velum: f32,
    left_fnz: f32,
    right_fnz: f32,
    kind: PlannedKind,
}

/// Evaluates the physical 3-stage aerodynamic plosive release burst (Stage 1: `0..2.2 ms`
/// dry `sin²` separation click with `+55%` `af` boost + broadband `AB` cue, skipped for lenited
/// bursts; Stage 2: `u^0.4 * exp(-2.2 * u)` fast-attack crisp aerodynamic decay with tight
/// `3.6 ms` velar secondary click and dynamic front-cavity `parallel_f[0..5]` sweeps toward the
/// upcoming vowel cavity).
fn apply_burst_dynamics(
    frame: &mut FormantFrame,
    plan: &PlannedEvent,
    phoneme: Phoneme,
    since_start: f32,
    until_end: f32,
    u: f32,
) {
    let is_lenited_burst = plan.kind == PlannedKind::LenitedBurst;

    // Stage 1 (`0..2.2 ms`, skipped for Unreleased, Flapped, Glottalized, and Lenited):
    // dry, crisp smooth `sin²(π * t / 0.0022)` aerodynamic separation click (+55% `af` boost
    // + broadband `AB` separation cue, zero single-sample discontinuity).
    let stage1_env = if is_lenited_burst || since_start >= 0.0022 {
        0.0
    } else {
        let s = (PI * (since_start / 0.0022)).sin();
        s * s
    };

    // Stage 2: dry fast-attack / crisp aerodynamic-decay contour `u^0.4 * exp(-2.2 * u)`
    // normalized by its exact peak (`(2/11)^0.4 * exp(-0.4) ≈ 0.3390`), with gentle 1.5 ms tail
    // taper into aspiration/vowel onset and tight `3.6 ms` velar secondary burst click.
    let aero_contour = (u.powf(0.4) * (-2.2 * u).exp()) / 0.3390;
    let tail_taper = if until_end < 0.0015 {
        smooth_cos(until_end / 0.0015)
    } else {
        1.0
    };
    let base_fric = 0.52 * aero_contour * tail_taper;
    let velar_spike2 = if plan.kind == PlannedKind::VelarBurst {
        let onset_gate = smooth_cos((since_start / 0.0018).clamp(0.0, 1.0));
        let d2 = (since_start - 0.0038) / 0.0012;
        0.13 * (-0.5 * d2 * d2).exp() * onset_gate * tail_taper
    } else {
        0.0
    };
    let env = (base_fric * (1.0 + 0.28 * stage1_env) + velar_spike2).min(0.84);
    frame.af = plan.core.af * env;
    if stage1_env > 0.0 {
        frame.parallel_gains[5] = (plan.core.parallel_gains[5] + 0.17 * stage1_env).min(0.62);
    }

    // Dynamic Stage 2 front-cavity parallel frequency sweep across `u in [0, 1]` toward the
    // upcoming vowel cavity as the lips or tongue blade/dorsum separate.
    let sweep = smooth_cos(u);
    let next_f2 = plan.burst_next_f2;
    match phoneme {
        Phoneme::P | Phoneme::B => {
            // Bilabial lips part: low front-cavity pop opens upward ~250 Hz from ~850 Hz.
            let lip_lift = lerp(210.0, 280.0, ((next_f2 - 900.0) / 1400.0).clamp(0.0, 1.0));
            frame.parallel_f[0] = plan.core.parallel_f[0] + lip_lift * sweep;
            frame.parallel_f[1] = plan.core.parallel_f[1] * (1.0 + 0.08 * sweep);
            frame.parallel_f[2] = plan.core.parallel_f[2] * (1.0 + 0.06 * sweep);
            frame.parallel_f[3] = plan.core.parallel_f[3] * (1.0 + 0.05 * sweep);
            frame.parallel_f[4] = plan.core.parallel_f[4] * (1.0 + 0.04 * sweep);
        }
        Phoneme::T | Phoneme::D => {
            // Alveolar tongue blade lowers: sharp 4.6–5.8 kHz front cavity drops ~350 Hz.
            frame.parallel_f[0] = plan.core.parallel_f[0] * (1.0 - 0.04 * sweep);
            frame.parallel_f[1] = plan.core.parallel_f[1] * (1.0 - 0.05 * sweep);
            frame.parallel_f[2] = plan.core.parallel_f[2] * (1.0 - 0.06 * sweep);
            frame.parallel_f[3] = plan.core.parallel_f[3] * (1.0 - 0.072 * sweep);
            frame.parallel_f[4] = plan.core.parallel_f[4] * (1.0 - 0.064 * sweep);
        }
        Phoneme::K | Phoneme::G => {
            // Velar dorsum separates: burst resonance tracks the upcoming vowel F2 front/back pinch.
            let velar_base = plan.core.parallel_f[0];
            let velar_target = lerp(velar_base, next_f2.clamp(950.0, 2750.0), 0.36)
                .clamp(velar_base * 0.92, velar_base * 1.10);
            let velar_cur = lerp(velar_base, velar_target, sweep);
            let velar_ratio = (velar_cur / velar_base.max(200.0)).clamp(0.92, 1.10);
            frame.parallel_f[0] = velar_cur;
            frame.parallel_f[1] = plan.core.parallel_f[1] * lerp(1.0, velar_ratio, 0.85);
            frame.parallel_f[2] = plan.core.parallel_f[2] * (1.0 - 0.04 * sweep);
            frame.parallel_f[3] = plan.core.parallel_f[3] * (1.0 - 0.04 * sweep);
            frame.parallel_f[4] = plan.core.parallel_f[4] * (1.0 - 0.03 * sweep);
        }
        _ => {}
    }

    frame.ah = plan.core.ah * smooth_cos((since_start - 0.0015) / 0.0040);
    frame.av = lerp(plan.left_av, plan.core.av, smooth_cos(u));
}

/// Evaluates a non-speech respiratory vocalization (`sigh`, `laugh`, `grunt`, `throat-clear`,
/// `gasp`) into a canonical [`FormantFrame`].
fn evaluate_non_speech_frame(active: &ScheduledPhoneme, ns: NonSpeechFrame) -> FormantFrame {
    let mut frame = FormantFrame::neutral_schwa();
    frame.phoneme = active.phoneme;
    let open = ns.jaw_open.clamp(0.0, 1.0);
    frame.f = [
        lerp(460.0, 740.0, open),
        lerp(1480.0, 1140.0, open),
        2450.0,
        3450.0,
        4500.0,
        5500.0,
        6500.0,
        7550.0,
    ];
    frame.b = [95.0, 125.0, 165.0, 220.0, 310.0, 430.0, 440.0, 540.0];
    let p_scale = (ns.lung_pressure_pa / 850.0).clamp(0.0, 1.4);
    frame.av = (ns.voicing * p_scale).clamp(0.0, 1.2);
    frame.ah = if active.director.vocal_kind == VocalEventKind::Gasp
        || active.director.vocal_kind == VocalEventKind::Sigh
    {
        (0.55 * (1.0 - ns.voicing * 0.6) * p_scale.max(0.35)).clamp(0.0, 0.85)
    } else {
        (ns.breathiness_boost * 0.75 * p_scale).clamp(0.0, 0.65)
    };
    frame
}

/// Precomputed Holmes–Mattingly–Shearme (1964) continuous formant & excitation trajectory over an
/// entire scheduled utterance.
#[derive(Debug, Clone)]
pub struct FormantTrack {
    events: Vec<PlannedEvent>,
}

impl FormantTrack {
    /// Builds a smooth coarticulated [`FormantTrack`] from a [`ScheduledPhoneme`] timeline.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn from_scheduled(scheduled: &[ScheduledPhoneme]) -> Self {
        let n = scheduled.len();
        if n == 0 {
            return Self { events: Vec::new() };
        }

        let neutral_v = [500.0, 1500.0, 2500.0, 3500.0];

        // Locate nearest preceding and following vowel [F1..F4] for exact locus coarticulation.
        // Native diphthongs expose their onset nucleus to preceding consonants and their reached
        // offglide target to following consonants so exit boundaries stay smoothly anchored.
        let mut prev_vowel = vec![neutral_v; n];
        let mut has_prev_vowel = vec![false; n];
        let mut last_v = neutral_v;
        let mut seen_prev = false;
        for i in 0..n {
            if matches!(scheduled[i].phoneme, Phoneme::Silence | Phoneme::Breath) {
                seen_prev = false;
            }
            prev_vowel[i] = last_v;
            has_prev_vowel[i] = seen_prev;
            if scheduled[i].phoneme.is_vowel() {
                let onset_v = base_vowel_formants(scheduled[i].phoneme, false).0;
                last_v = if scheduled[i].director.diphthong.is_diphthong() {
                    let dur_i = (scheduled[i].end_s - scheduled[i].start_s).max(1e-4);
                    let reach_i = diphthong_glide_reach(
                        dur_i,
                        scheduled[i].stress,
                        scheduled[i].director.prominence,
                    );
                    let off_v = scheduled[i].director.diphthong.offglide_formants();
                    std::array::from_fn(|k| lerp(onset_v[k], off_v[k], reach_i))
                } else {
                    onset_v
                };
                seen_prev = true;
            }
        }
        let mut next_vowel = vec![neutral_v; n];
        let mut upcoming_v = neutral_v;
        let mut seen_next = false;
        for i in (0..n).rev() {
            if matches!(scheduled[i].phoneme, Phoneme::Silence | Phoneme::Breath) {
                seen_next = false;
            }
            next_vowel[i] = if seen_next {
                upcoming_v
            } else if has_prev_vowel[i] {
                prev_vowel[i]
            } else {
                neutral_v
            };
            if scheduled[i].phoneme.is_vowel() {
                upcoming_v = base_vowel_formants(scheduled[i].phoneme, false).0;
                seen_next = true;
            }
        }

        let eff_allophone = |ev: &ScheduledPhoneme| -> Allophone {
            if ev.allophone == Allophone::Default
                && ev.director.is_syllabic
                && matches!(ev.phoneme, Phoneme::L | Phoneme::N | Phoneme::R)
            {
                Allophone::Syllabic
            } else {
                ev.allophone
            }
        };

        // First pass: canonical targets plus diphthong offglide/exit anchors per scheduled event.
        let mut cores = Vec::with_capacity(n);
        let mut offglides_f = Vec::with_capacity(n);
        let mut offglides_bw = Vec::with_capacity(n);
        let mut exit_formants = Vec::with_capacity(n);
        let mut exit_bws = Vec::with_capacity(n);
        for i in 0..n {
            let ev = &scheduled[i];
            let allophone = eff_allophone(ev);
            let mut core = target_for_event(
                ev.phoneme,
                ev.phase,
                allophone,
                ev.stress,
                ev.whisper,
                ev.nasal_anticipate,
                prev_vowel[i],
                next_vowel[i],
                ev.director.prominence,
                ev.director.discourse_melody,
            );
            // During stop Aspiration (VOT), hold close to the stop locus on voiced stops (8 ms)
            // so the full CV formant sweep plays audibly at the start of the vowel, and sweep
            // progressively through the longer 42 ms voiceless VOT aspiration!
            if ev.phase == ArticulationPhase::Aspiration {
                let locus = consonant_locus(ev.phoneme, next_vowel[i]);
                let sweep = if ev.phoneme.is_voiceless() {
                    0.35
                } else {
                    0.14
                };
                for k in 0..4 {
                    core.f[k] = lerp(locus[k], next_vowel[i][k], sweep);
                }
            }

            let diph = if ev.phoneme.is_vowel() {
                ev.director.diphthong
            } else {
                DiphthongKind::None
            };
            let onset_f4 = [core.f[0], core.f[1], core.f[2], core.f[3]];
            let onset_bw4 = [core.b[0], core.b[1], core.b[2], core.b[3]];
            let (glide_target_f, glide_target_bw, tail_f, tail_bw) = if diph.is_diphthong() {
                let dur_i = (ev.end_s - ev.start_s).max(1e-4);
                let reach_i = diphthong_glide_reach(dur_i, ev.stress, ev.director.prominence);
                let target_f = diph.offglide_formants();
                let target_bw = diphthong_offglide_bandwidths(diph, onset_bw4);
                let end_f = std::array::from_fn(|k| lerp(onset_f4[k], target_f[k], reach_i));
                let end_bw = std::array::from_fn(|k| lerp(onset_bw4[k], target_bw[k], reach_i));
                (target_f, target_bw, end_f, end_bw)
            } else {
                (onset_f4, onset_bw4, onset_f4, onset_bw4)
            };

            cores.push(core);
            offglides_f.push(glide_target_f);
            offglides_bw.push(glide_target_bw);
            exit_formants.push(tail_f);
            exit_bws.push(tail_bw);
        }

        // Second pass: dominance-weighted boundary frequencies & amplitude endpoints.
        let mut events = Vec::with_capacity(n);
        for i in 0..n {
            let ev = &scheduled[i];
            let allophone = eff_allophone(ev);
            let dur = (ev.end_s - ev.start_s).max(1e-4);
            let core = cores[i];
            let rank = dominance_rank(ev.phoneme, ev.phase, allophone);

            let compute_boundary_f = |a_idx: usize, b_idx: usize| -> [f32; 4] {
                let fa = exit_formants[a_idx];
                let cb = &cores[b_idx];
                let ea = &scheduled[a_idx];
                let eb = &scheduled[b_idx];
                let ra = dominance_rank(ea.phoneme, ea.phase, eff_allophone(ea));
                let rb = dominance_rank(eb.phoneme, eb.phase, eff_allophone(eb));

                let w_b = if ra == 0 && rb > 0 {
                    1.0
                } else if rb == 0 && ra > 0 {
                    0.0
                } else if ra > rb {
                    0.18
                } else if rb > ra {
                    0.82
                } else {
                    0.50
                };
                std::array::from_fn(|k| lerp(fa[k], cb.f[k], w_b))
            };

            let left_f = if i > 0 {
                compute_boundary_f(i - 1, i)
            } else {
                [core.f[0], core.f[1], core.f[2], core.f[3]]
            };
            let right_f = if i + 1 < n {
                compute_boundary_f(i, i + 1)
            } else {
                exit_formants[i]
            };
            let left_b = if i > 0 {
                std::array::from_fn(|k| f32::midpoint(exit_bws[i - 1][k], core.b[k]))
            } else {
                [core.b[0], core.b[1], core.b[2], core.b[3]]
            };
            let right_b = if i + 1 < n {
                std::array::from_fn(|k| f32::midpoint(exit_bws[i][k], cores[i + 1].b[k]))
            } else {
                exit_bws[i]
            };

            // Transition durations & Sussman, McCaffrey & Matthews (1991) asymmetric hyperbolic
            // CV stop-release / VC closure curves: fast ballistic 38–46 ms sweep out of stop
            // releases (`k ≈ 0.38..0.42`) and late snap into stop closures (`k ≈ 1.60`), while
            // keeping vowel-to-vowel, glide, and liquid transitions smooth raised-cosine.
            let prev_is_vowel = i > 0 && scheduled[i - 1].phoneme.is_vowel();
            let next_is_vowel = i + 1 < n && scheduled[i + 1].phoneme.is_vowel();
            let prev_is_sil =
                i == 0 || matches!(scheduled[i - 1].phoneme, Phoneme::Silence | Phoneme::Breath);
            let next_is_sil = i + 1 >= n
                || matches!(scheduled[i + 1].phoneme, Phoneme::Silence | Phoneme::Breath);
            let prev_is_stop_release = i > 0
                && scheduled[i - 1].phoneme.is_plosive()
                && matches!(
                    scheduled[i - 1].phase,
                    ArticulationPhase::Burst
                        | ArticulationPhase::Aspiration
                        | ArticulationPhase::Normal
                )
                && scheduled[i - 1].allophone != Allophone::Flapped;
            let next_is_stop_closure = i + 1 < n
                && scheduled[i + 1].phoneme.is_plosive()
                && matches!(
                    scheduled[i + 1].phase,
                    ArticulationPhase::Closure | ArticulationPhase::Normal
                )
                && scheduled[i + 1].allophone != Allophone::Flapped;

            let (raw_in, raw_out, in_curve, out_curve) = if ev.phoneme.is_vowel() {
                let (in_dur, in_shape) = if prev_is_sil {
                    (0.012, TransitionCurve::RaisedCosine)
                } else if prev_is_vowel {
                    (dur * 0.36, TransitionCurve::RaisedCosine)
                } else if prev_is_stop_release {
                    if scheduled[i - 1].phoneme.is_voiceless() {
                        (0.038, TransitionCurve::Hyperbolic(0.42))
                    } else {
                        (0.046, TransitionCurve::Hyperbolic(0.38))
                    }
                } else {
                    (0.022, TransitionCurve::RaisedCosine)
                };
                let (out_dur, out_shape) = if next_is_sil {
                    (0.014, TransitionCurve::RaisedCosine)
                } else if next_is_vowel {
                    (dur * 0.36, TransitionCurve::RaisedCosine)
                } else if next_is_stop_closure {
                    (0.036, TransitionCurve::Hyperbolic(1.60))
                } else {
                    (0.020, TransitionCurve::RaisedCosine)
                };
                (in_dur, out_dur, in_shape, out_shape)
            } else if ev.phase == ArticulationPhase::Aspiration {
                (
                    dur * 0.45,
                    dur * 0.45,
                    TransitionCurve::Hyperbolic(0.42),
                    TransitionCurve::RaisedCosine,
                )
            } else if rank >= 5 {
                // Obstruents & nasals hold their locus firmly through the middle.
                (
                    0.010,
                    0.010,
                    TransitionCurve::RaisedCosine,
                    TransitionCurve::RaisedCosine,
                )
            } else {
                // Liquids/glides (/l, r, w, y/) sweep smoothly into & out of their target core.
                (
                    0.018,
                    0.018,
                    TransitionCurve::RaisedCosine,
                    TransitionCurve::RaisedCosine,
                )
            };

            // Keep inward + outward transitions well clear of vowel midpoints so every stressed
            // and unstressed vowel cleanly reaches and holds its true Peterson–Barney core!
            let is_diphthong = ev.phoneme.is_vowel() && ev.director.diphthong.is_diphthong();
            let max_in = if ev.phoneme.is_vowel() && prev_is_stop_release {
                dur * 0.38
            } else if ev.phoneme.is_vowel() {
                dur * 0.29
            } else {
                dur * 0.40
            };
            let max_out = if is_diphthong {
                dur * 0.22
            } else if ev.phoneme.is_vowel() && next_is_stop_closure {
                dur * 0.32
            } else if ev.phoneme.is_vowel() {
                dur * 0.29
            } else {
                dur * 0.40
            };
            let trans_in_s = raw_in.min(max_in);
            let trans_out_s = raw_out.min(max_out);

            let left_voice = if i > 0 {
                f32::midpoint(cores[i - 1].av, core.av)
            } else {
                0.0
            };
            let right_voice = if i + 1 < n {
                f32::midpoint(core.av, cores[i + 1].av)
            } else {
                0.0
            };
            let left_asp = if i > 0 {
                f32::midpoint(cores[i - 1].ah, core.ah)
            } else {
                0.0
            };
            let right_asp = if i + 1 < n {
                f32::midpoint(core.ah, cores[i + 1].ah)
            } else {
                0.0
            };
            let left_fric = if i > 0
                && core.af > 0.0
                && cores[i - 1].af > 0.0
                && scheduled[i - 1].phase != ArticulationPhase::Burst
            {
                f32::midpoint(cores[i - 1].af, core.af)
            } else {
                0.0
            };
            let right_fric = if i + 1 < n
                && core.af > 0.0
                && cores[i + 1].af > 0.0
                && scheduled[i + 1].phase != ArticulationPhase::Burst
            {
                f32::midpoint(core.af, cores[i + 1].af)
            } else {
                0.0
            };
            let left_velum = if i > 0 {
                f32::midpoint(cores[i - 1].velum_open, core.velum_open)
            } else {
                core.velum_open
            };
            let right_velum = if i + 1 < n {
                f32::midpoint(core.velum_open, cores[i + 1].velum_open)
            } else {
                core.velum_open
            };
            let left_fnz = if i > 0 {
                f32::midpoint(cores[i - 1].fnz, core.fnz)
            } else {
                core.fnz
            };
            let right_fnz = if i + 1 < n {
                f32::midpoint(core.fnz, cores[i + 1].fnz)
            } else {
                core.fnz
            };

            let kind = if allophone == Allophone::Glottalized {
                PlannedKind::Glottalized
            } else if ev.phase == ArticulationPhase::Closure
                && ev.phoneme.is_plosive()
                && !ev.phoneme.is_voiceless()
                && allophone == Allophone::Lenited
            {
                PlannedKind::LenitedClosure
            } else if ev.phase == ArticulationPhase::Closure
                && ev.phoneme.is_plosive()
                && !ev.phoneme.is_voiceless()
                && !matches!(allophone, Allophone::Unreleased | Allophone::Flapped)
            {
                PlannedKind::VoicedClosure
            } else if ev.phase == ArticulationPhase::Burst
                && !matches!(
                    allophone,
                    Allophone::Unreleased | Allophone::Flapped | Allophone::Glottalized
                )
            {
                if allophone == Allophone::Lenited {
                    PlannedKind::LenitedBurst
                } else if matches!(ev.phoneme, Phoneme::K | Phoneme::G) {
                    PlannedKind::VelarBurst
                } else {
                    PlannedKind::Burst
                }
            } else if ev.phoneme == Phoneme::Breath {
                PlannedKind::Breath
            } else if allophone == Allophone::Flapped {
                PlannedKind::Flap
            } else {
                PlannedKind::Normal
            };
            let diphthong = if is_diphthong {
                ev.director.diphthong
            } else {
                DiphthongKind::None
            };
            events.push(PlannedEvent {
                core,
                left_f,
                right_f,
                left_b,
                right_b,
                diphthong,
                offglide_f: offglides_f[i],
                offglide_b: offglides_bw[i],
                prominence: sanitize(ev.director.prominence, 0.0, 1.5, 0.75),
                burst_next_f2: next_vowel[i][1],
                trans_in_s,
                trans_out_s,
                in_curve,
                out_curve,
                left_av: left_voice,
                right_av: right_voice,
                left_ah: left_asp,
                right_ah: right_asp,
                left_af: left_fric,
                right_af: right_fric,
                left_velum,
                right_velum,
                left_fnz,
                right_fnz,
                kind,
            });
        }

        Self { events }
    }

    /// Evaluates the smooth continuous [`FormantFrame`] at time `t_s` for `scheduled[event_idx]`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn evaluate(
        &self,
        event_idx: usize,
        t_s: f32,
        active: &ScheduledPhoneme,
        non_speech: Option<NonSpeechFrame>,
    ) -> FormantFrame {
        let Some(plan) = self.events.get(event_idx) else {
            return FormantFrame::neutral_schwa();
        };
        let dur = (active.end_s - active.start_s).max(1e-4);
        let since_start = (t_s - active.start_s).max(0.0);
        let until_end = (active.end_s - t_s).max(0.0);
        let u = (since_start / dur).clamp(0.0, 1.0);

        // Non-speech respiratory vocalization override (sigh, laugh, grunt, throat clear, gasp).
        if let Some(ns) = non_speech {
            return evaluate_non_speech_frame(active, ns);
        }

        let mut frame = plan.core;

        // 1. Native continuous curved diphthong sweep (`u in 0.0..0.32` steady nucleus onset,
        //    `u in 0.32..0.90` accelerating S-glide toward `offglide_f`/`offglide_b` scaled by
        //    duration & prominence `reach`), plus piecewise CV/VC boundary transitions.
        let (traj_f, traj_bw) = if plan.diphthong.is_diphthong() {
            let reach = diphthong_glide_reach(dur, active.stress, plan.prominence);
            let glide_phase = ((u - 0.32) / 0.58).clamp(0.0, 1.0);
            let glide_blend = smooth_cos(glide_phase).powf(0.88) * reach;
            (
                std::array::from_fn(|k| lerp(plan.core.f[k], plan.offglide_f[k], glide_blend)),
                std::array::from_fn(|k| lerp(plan.core.b[k], plan.offglide_b[k], glide_blend)),
            )
        } else {
            (
                [
                    plan.core.f[0],
                    plan.core.f[1],
                    plan.core.f[2],
                    plan.core.f[3],
                ],
                [
                    plan.core.b[0],
                    plan.core.b[1],
                    plan.core.b[2],
                    plan.core.b[3],
                ],
            )
        };
        frame.f[..4].copy_from_slice(&traj_f);
        frame.b[..4].copy_from_slice(&traj_bw);
        if since_start < plan.trans_in_s && plan.trans_in_s > 1e-5 {
            let u_in = (since_start / plan.trans_in_s).clamp(0.0, 1.0);
            let w = match plan.in_curve {
                TransitionCurve::RaisedCosine => smooth_cos(u_in),
                TransitionCurve::Hyperbolic(k) => hyperbolic_locus(u_in, k),
            };
            for idx in 0..4 {
                frame.f[idx] = lerp(plan.left_f[idx], traj_f[idx], w);
                frame.b[idx] = lerp(plan.left_b[idx], traj_bw[idx], w);
            }
        } else if until_end < plan.trans_out_s && plan.trans_out_s > 1e-5 {
            let u_rev = (until_end / plan.trans_out_s).clamp(0.0, 1.0);
            let w = match plan.out_curve {
                TransitionCurve::RaisedCosine => smooth_cos(u_rev),
                TransitionCurve::Hyperbolic(k) => 1.0 - hyperbolic_locus(1.0 - u_rev, k),
            };
            for idx in 0..4 {
                frame.f[idx] = lerp(plan.right_f[idx], traj_f[idx], w);
                frame.b[idx] = lerp(plan.right_b[idx], traj_bw[idx], w);
            }
        }

        // 2. Smooth excitation & velum ramps at segment boundaries (20 ms smooth aerodynamic onset
        //    from silence/breath into vowels prevents phrase-start booms/pops; 8 ms elsewhere).
        let is_voiced_onset_from_quiet = plan.left_av < 0.06 && plan.core.av > 0.35;
        let amp_ramp_in = if is_voiced_onset_from_quiet {
            (dur * 0.40).min(0.022)
        } else {
            (dur * 0.35).min(0.008)
        };
        let amp_ramp = (dur * 0.35).min(0.008);
        if matches!(
            plan.kind,
            PlannedKind::Burst | PlannedKind::VelarBurst | PlannedKind::LenitedBurst
        ) {
            apply_burst_dynamics(&mut frame, plan, active.phoneme, since_start, until_end, u);
        } else if plan.kind == PlannedKind::LenitedClosure {
            // Intervocalic lenited voiced stop (`/b, d, g/`): partial constriction with warm
            // continuous voicing (`av ≈ 0.44`) and soft `F1 ≈ 265 Hz` dip (no hard occlusion).
            let dip = (PI * u).sin();
            let dip_sq = dip * dip;
            let edge_av = lerp(plan.left_av, plan.right_av, u).max(plan.core.av * 0.85);
            frame.av = lerp(edge_av, plan.core.av, dip_sq);
            let edge_f1 = lerp(plan.left_f[0], plan.right_f[0], u);
            frame.f[0] = lerp(edge_f1, 265.0, dip_sq);
            frame.ah = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::VoicedClosure {
            // Physical supraglottal cavity pressure buildup during voiced stop occlusion (/b, d, g/):
            // smoothly damps transglottal voicing over closure (`exp(-since_start / 0.042)`) while
            // holding low-frequency `F1 ≈ 195 Hz` occlusion resonance.
            let onset_w = if since_start < 0.006 {
                smooth_cos(since_start / 0.006)
            } else {
                1.0
            };
            let buildup_decay = (-since_start / 0.042).exp();
            let base_av = lerp(plan.left_av, plan.core.av, onset_w);
            frame.av = (base_av * buildup_decay).max(0.025);
            frame.f[0] = lerp(plan.left_f[0], 195.0, onset_w);
            frame.ah = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::Glottalized {
            // Glottally reinforced coda stop `[ʔt̚]`: brief suppressed `av` dip during glottal
            // closure with clean unreleased formant locus and zero noisy burst/aspiration.
            let dip = (PI * u).sin();
            let glot_env = (1.0 - 0.92 * dip * dip).clamp(0.0, 1.0);
            let edge_av = lerp(plan.left_av, plan.right_av, u).max(plan.core.av);
            frame.av = edge_av * glot_env * 0.45;
            frame.ah = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::Breath {
            // Soft raised-sine inhalation swell so pre-phrase breath is gentle and natural.
            let env = (PI * u).sin();
            frame.ah = plan.core.ah * env * env;
            frame.av = 0.0;
            frame.af = 0.0;
        } else if plan.kind == PlannedKind::Flap {
            // Rapid alveolar tap [ɾ]: smooth cosine dip to 35% in the middle, back to 100% at edges.
            let dip = (PI * u).sin();
            frame.av = lerp(0.95, 0.32, dip * dip);
            frame.f[0] = lerp(plan.left_f[0], 250.0, dip * dip);
        } else if amp_ramp > 1e-5 {
            if since_start < amp_ramp_in {
                let w = smooth_cos(since_start / amp_ramp_in);
                frame.av = lerp(plan.left_av, plan.core.av, w);
                frame.ah = lerp(plan.left_ah, plan.core.ah, w);
                frame.af = lerp(plan.left_af, plan.core.af, w);
                frame.velum_open = lerp(plan.left_velum, plan.core.velum_open, w);
                frame.fnz = lerp(plan.left_fnz, plan.core.fnz, w);
            } else if until_end < amp_ramp {
                let w = smooth_cos(until_end / amp_ramp);
                frame.av = lerp(plan.right_av, plan.core.av, w);
                frame.ah = lerp(plan.right_ah, plan.core.ah, w);
                frame.af = lerp(plan.right_af, plan.core.af, w);
                frame.velum_open = lerp(plan.right_velum, plan.core.velum_open, w);
                frame.fnz = lerp(plan.right_fnz, plan.core.fnz, w);
            }
        }

        // Subtle natural vocal intensity arc across vowels and syllabic sonorant nuclei
        // (peaks near 35% then tapers gently).
        if (active.phoneme.is_vowel()
            || active.allophone == Allophone::Syllabic
            || active.director.is_syllabic)
            && frame.av > 0.0
        {
            let arc = 0.94 + 0.09 * (PI * u.powf(0.85)).sin();
            frame.av *= arc;
        }

        // Badin (1989) oral-pressure relief on unstressed & long sibilant tails: gently tapers
        // late/unstressed coda turbulence by ~1.5..2.5 dB while preserving stressed sibilant
        // clarity and intelligible CVR.
        if matches!(
            active.phoneme,
            Phoneme::S | Phoneme::Z | Phoneme::Sh | Phoneme::Zh
        ) && frame.af > 0.0
        {
            let unstress_w = ((0.45 - frame.stress) / 0.45).clamp(0.0, 1.0);
            let tail_w = ((u - 0.45) / 0.55).clamp(0.0, 1.0);
            let long_w = ((dur - 0.065) / 0.070).clamp(0.0, 1.0);
            let relief = (1.0 - 0.12 * unstress_w) * (1.0 - 0.15 * tail_w * long_w);
            frame.af *= relief.clamp(0.74, 1.0);
        }

        frame
    }
}
