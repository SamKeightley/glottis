//! High-resolution dense 2 ms (`500 Hz`) acoustic parameter trajectory (`GlottisTrack` / `.gtrack`)
//! with sub-phonemic Vowel-Inherent Spectral Change (VISC), coronal `/u/` fronting, multi-phoneme
//! anticipatory lip rounding, consonant-cluster liquid devoicing, unstressed function-word vowel
//! reduction, word-initial vowel glottalization, and human-editable export/import.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::director::DirectorTrack;
use crate::formant::{FormantFrame, FormantTrack};
use crate::lungs::{NonSpeechKind, evaluate_non_speech};
use crate::profile::SpeakerProfile;
use crate::prosody::{Allophone, ArticulationPhase, Phoneme, ScheduledPhoneme, VocalEventKind};
use crate::qta::QtaContour;

/// Default frame hop of [`GlottisTrack`] in seconds (`2 ms` = `500 Hz` control resolution).
pub const DEFAULT_TRACK_HOP_S: f32 = 0.002;

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn sanitize(val: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        fallback
    }
}

/// Converts a [`Phoneme`] to its compact canonical mnemonic label for `.gtrack` files.
#[must_use]
pub const fn phoneme_to_code(phoneme: Phoneme) -> &'static str {
    match phoneme {
        Phoneme::Silence => "SIL",
        Phoneme::Breath => "BR",
        Phoneme::Ah => "AA",
        Phoneme::Ae => "AE",
        Phoneme::Ee => "IY",
        Phoneme::Ih => "IH",
        Phoneme::Eh => "EH",
        Phoneme::Uh => "AH",
        Phoneme::Oo => "UW",
        Phoneme::Uu => "UH",
        Phoneme::Oh => "OW",
        Phoneme::Aw => "AO",
        Phoneme::Er => "ER",
        Phoneme::Schwa => "AX",
        Phoneme::M => "M",
        Phoneme::N => "N",
        Phoneme::Ng => "NG",
        Phoneme::L => "L",
        Phoneme::R => "R",
        Phoneme::W => "W",
        Phoneme::Y => "Y",
        Phoneme::F => "F",
        Phoneme::V => "V",
        Phoneme::Th => "TH",
        Phoneme::Dh => "DH",
        Phoneme::S => "S",
        Phoneme::Z => "Z",
        Phoneme::Sh => "SH",
        Phoneme::Zh => "ZH",
        Phoneme::H => "HH",
        Phoneme::P => "P",
        Phoneme::B => "B",
        Phoneme::T => "T",
        Phoneme::D => "D",
        Phoneme::K => "K",
        Phoneme::G => "G",
    }
}

/// Parses a `.gtrack` phoneme mnemonic back into a [`Phoneme`].
#[must_use]
pub fn phoneme_from_code(code: &str) -> Option<Phoneme> {
    match code.trim().to_ascii_uppercase().as_str() {
        "SIL" => Some(Phoneme::Silence),
        "BR" => Some(Phoneme::Breath),
        "AA" | "AH0" => Some(Phoneme::Ah),
        "AE" => Some(Phoneme::Ae),
        "IY" | "EE" => Some(Phoneme::Ee),
        "IH" => Some(Phoneme::Ih),
        "EH" => Some(Phoneme::Eh),
        "AH" | "UH1" => Some(Phoneme::Uh),
        "UW" | "OO" => Some(Phoneme::Oo),
        "UH" | "UU" => Some(Phoneme::Uu),
        "OW" | "OH" => Some(Phoneme::Oh),
        "AO" | "AW" => Some(Phoneme::Aw),
        "ER" => Some(Phoneme::Er),
        "AX" | "SCHWA" => Some(Phoneme::Schwa),
        "M" => Some(Phoneme::M),
        "N" => Some(Phoneme::N),
        "NG" => Some(Phoneme::Ng),
        "L" => Some(Phoneme::L),
        "R" => Some(Phoneme::R),
        "W" => Some(Phoneme::W),
        "Y" => Some(Phoneme::Y),
        "F" => Some(Phoneme::F),
        "V" => Some(Phoneme::V),
        "TH" => Some(Phoneme::Th),
        "DH" => Some(Phoneme::Dh),
        "S" => Some(Phoneme::S),
        "Z" => Some(Phoneme::Z),
        "SH" => Some(Phoneme::Sh),
        "ZH" => Some(Phoneme::Zh),
        "HH" | "H" => Some(Phoneme::H),
        "P" => Some(Phoneme::P),
        "B" => Some(Phoneme::B),
        "T" => Some(Phoneme::T),
        "D" => Some(Phoneme::D),
        "K" => Some(Phoneme::K),
        "G" => Some(Phoneme::G),
        _ => None,
    }
}

/// Single high-resolution control frame at a discrete `2 ms` timestamp inside [`GlottisTrack`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackFrame {
    /// Timestamp in seconds from the start of the utterance.
    pub time_s: f32,
    /// Instantaneous target fundamental frequency `F0` in Hz.
    pub f0_hz: f32,
    /// Complete 8-formant cascade + parallel vocal-tract frame.
    pub formant: FormantFrame,
    /// Optional explicit Klatt open quotient `OQ` in `0.25..=0.88` (`0.0` = derive from `Rd`).
    pub oq: f32,
    /// Optional explicit Klatt speed quotient `SQ` in `1.0..=5.0` (`0.0` = derive from `Rd`).
    pub sq: f32,
    /// Independent Klatt & Klatt (1990) glottal spectral tilt in dB at `3 kHz` (`0.0..=28.0`).
    pub tilt_db: f32,
    /// Irregular glottal-fry / creaky-onset double-pulsing intensity (`0.0..=1.0`).
    pub glottalization: f32,
    /// Additive dynamic larynx height offset (`-1.0..=1.0`).
    pub larynx_offset: f32,
    /// Additive epilarynx twang offset (`-0.5..=1.0`).
    pub twang_offset: f32,
    /// Additive vocal-fold gravel / false-fold boost (`0.0..=1.0`).
    pub gravel_boost: f32,
    /// Target subglottal lung pressure in Pascals (`0.0..=2400.0`).
    pub lung_pressure_pa: f32,
    /// Phrase-end factor in `[0.0, 1.0]` for natural final tapering.
    pub phrase_end_factor: f32,
    /// True if this frame sits on a sharp stop closure/burst boundary (disables formant blurring).
    pub sharp_boundary: bool,
}

impl Default for TrackFrame {
    fn default() -> Self {
        Self {
            time_s: 0.0,
            f0_hz: 120.0,
            formant: FormantFrame::neutral_schwa(),
            oq: 0.0,
            sq: 0.0,
            tilt_db: 0.0,
            glottalization: 0.0,
            larynx_offset: 0.0,
            twang_offset: 0.0,
            gravel_boost: 0.0,
            lung_pressure_pa: 800.0,
            phrase_end_factor: 0.0,
            sharp_boundary: false,
        }
    }
}

/// High-resolution (`2 ms` hop) editable acoustic parameter trajectory compiled from an utterance
/// or loaded from a `.gtrack` file.
#[derive(Debug, Clone)]
pub struct GlottisTrack {
    /// Time step between consecutive frames in seconds (default `0.002` s = 2 ms).
    pub hop_s: f32,
    /// Total duration in seconds.
    pub duration_s: f32,
    /// Ordered sequence of high-resolution control frames.
    pub frames: Vec<TrackFrame>,
}

const fn is_rounded_segment(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw | Phoneme::W
    )
}

const fn is_coronal(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::T
            | Phoneme::D
            | Phoneme::N
            | Phoneme::S
            | Phoneme::Z
            | Phoneme::L
            | Phoneme::Y
            | Phoneme::Sh
            | Phoneme::Zh
    )
}

const fn is_voiced_obstruent(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::B | Phoneme::D | Phoneme::G | Phoneme::V | Phoneme::Dh | Phoneme::Z | Phoneme::Zh
    )
}

/// Computes Vowel-Inherent Spectral Change (VISC, Nearey & Assmann 1986) offsets `(df1, df2, df3)`
/// in Hz across normalized vowel progression `u` in `[0.0, 1.0]`, replacing static "box" vowels
/// with authentic subtle internal human vowel movement.
#[must_use]
fn visc_offsets_hz(phoneme: Phoneme, u: f32, stress: f32) -> (f32, f32, f32) {
    let s = (0.45 + 0.55 * stress.clamp(0.0, 1.0)).clamp(0.35, 1.0);
    // Centered progression in `[-1.0, +1.0]` and bell peaking at vowel core (`u = 0.5`).
    let ramp = (u.clamp(0.0, 1.0) - 0.5) * 2.0;
    let bell = (std::f32::consts::PI * u.clamp(0.0, 1.0)).sin();
    match phoneme {
        Phoneme::Ae => (22.0 * ramp * s, -55.0 * ramp * s, 0.0),
        Phoneme::Eh => (18.0 * ramp * s, -42.0 * ramp * s, 0.0),
        Phoneme::Ih => (20.0 * ramp * s, -40.0 * ramp * s, 0.0),
        Phoneme::Ee => (-14.0 * ramp * s, 50.0 * ramp * s, 30.0 * ramp * s),
        Phoneme::Oh => (-34.0 * ramp * s, -70.0 * ramp * s, -20.0 * ramp * s),
        Phoneme::Oo => (-16.0 * ramp * s, -55.0 * ramp * s, -20.0 * ramp * s),
        Phoneme::Aw => (-20.0 * ramp * s, -35.0 * ramp * s, 0.0),
        Phoneme::Ah => (14.0 * bell * s, -28.0 * ramp * s, 0.0),
        Phoneme::Er => (0.0, -20.0 * bell * s, -65.0 * bell * s),
        _ => (0.0, 0.0, 0.0),
    }
}

impl GlottisTrack {
    /// Compiles a dense `2 ms` [`GlottisTrack`] from a scheduled utterance, exact `C²` QTA pitch
    /// contour, speaker profile, and optional continuous [`DirectorTrack`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compile(
        scheduled: &[ScheduledPhoneme],
        qta: &QtaContour,
        profile: &SpeakerProfile,
        director: Option<&DirectorTrack>,
        hop_s: f32,
    ) -> Self {
        let hop = sanitize(hop_s, 0.0005, 0.020, DEFAULT_TRACK_HOP_S);
        let Some(last) = scheduled.last() else {
            return Self {
                hop_s: hop,
                duration_s: 0.0,
                frames: Vec::new(),
            };
        };

        let duration_s = last.end_s.max(hop);
        let num_frames = ((duration_s / hop).ceil() as usize).max(1) + 1;
        let formant_plan = FormantTrack::from_scheduled(scheduled);

        // Precompute multi-phoneme contextual cues across the scheduled timeline:
        // 1. Anticipatory lip rounding spreading up to 3 segments ahead of /Oo, Uu, Oh, Aw, W/.
        // 2. Coronal /u/ fronting ("you", "too", "new", "do") unless blocked by dark coda /l/.
        // 3. Voiceless stop + liquid cluster devoicing (/pl, kl, pr, tr, kr/).
        // 4. /tr, dr/ postalveolar burst affrication.
        let n_ev = scheduled.len();
        let mut round_anticipation = vec![0.0_f32; n_ev];
        let mut coronal_u_front = vec![0.0_f32; n_ev];
        let mut cluster_liquid_devoice = vec![false; n_ev];
        let mut tr_dr_affric = vec![false; n_ev];

        for i in 0..n_ev {
            let ev = &scheduled[i];
            if !ev.phoneme.is_vowel() && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath) {
                for look in 1..=3 {
                    if let Some(ahead) = scheduled.get(i + look) {
                        if matches!(ahead.phoneme, Phoneme::Silence | Phoneme::Breath) {
                            break;
                        }
                        if is_rounded_segment(ahead.phoneme) {
                            round_anticipation[i] = match look {
                                1 => 0.85,
                                2 => 0.55,
                                _ => 0.30,
                            };
                            break;
                        }
                        if ahead.phoneme.is_vowel() {
                            break;
                        }
                    }
                }
            }
            if matches!(ev.phoneme, Phoneme::Oo | Phoneme::Uu) {
                let prev_coronal = i > 0 && is_coronal(scheduled[i - 1].phoneme);
                let next_dark_l = scheduled
                    .get(i + 1)
                    .is_some_and(|n| n.phoneme == Phoneme::L && n.allophone == Allophone::DarkL);
                if prev_coronal && !next_dark_l {
                    coronal_u_front[i] = 1.0;
                }
            }
            if matches!(ev.phoneme, Phoneme::L | Phoneme::R)
                && i > 0
                && scheduled[i - 1].phoneme.is_plosive()
                && scheduled[i - 1].phoneme.is_voiceless()
                && scheduled[i - 1].phase == ArticulationPhase::Aspiration
            {
                cluster_liquid_devoice[i] = true;
            }
            if matches!(ev.phoneme, Phoneme::T | Phoneme::D)
                && ev.phase == ArticulationPhase::Burst
                && scheduled
                    .get(i + 2)
                    .or_else(|| scheduled.get(i + 1))
                    .is_some_and(|n| n.phoneme == Phoneme::R)
            {
                tr_dr_affric[i] = true;
            }
        }

        let mut frames = Vec::with_capacity(num_frames);
        let mut ev_idx = 0usize;

        for fi in 0..num_frames {
            let t_s = ((fi as f32) * hop).min(duration_s);
            while ev_idx + 1 < n_ev && t_s >= scheduled[ev_idx].end_s {
                ev_idx += 1;
            }
            let active = &scheduled[ev_idx];
            let dur = (active.end_s - active.start_s).max(1e-4);
            let since_start = (t_s - active.start_s).max(0.0);
            let u = (since_start / dur).clamp(0.0, 1.0);

            let non_speech = match active.director.vocal_kind {
                VocalEventKind::Speech => None,
                VocalEventKind::Sigh => Some(evaluate_non_speech(
                    NonSpeechKind::Sigh,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::Laugh => Some(evaluate_non_speech(
                    NonSpeechKind::Laugh,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::Grunt => Some(evaluate_non_speech(
                    NonSpeechKind::Grunt,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::ThroatClear => Some(evaluate_non_speech(
                    NonSpeechKind::ThroatClear,
                    u,
                    profile.habits.base_f0_hz,
                )),
                VocalEventKind::Gasp => Some(evaluate_non_speech(
                    NonSpeechKind::Gasp,
                    u,
                    profile.habits.base_f0_hz,
                )),
            };

            let mut formant = formant_plan.evaluate(ev_idx, t_s, active, non_speech);

            // 1. Sub-phonemic Vowel-Inherent Spectral Change (VISC) + coronal /u/ fronting +
            //    unstressed function-word reduction toward schwa.
            if non_speech.is_none() && active.phoneme.is_vowel() {
                let (df1, df2, df3) = visc_offsets_hz(active.phoneme, u, active.stress);
                formant.f[0] = (formant.f[0] + df1).clamp(210.0, 920.0);
                formant.f[1] = (formant.f[1] + df2).clamp(620.0, 2650.0);
                formant.f[2] = (formant.f[2] + df3).clamp(1380.0, 3400.0);

                if coronal_u_front[ev_idx] > 0.01 {
                    let front_env = (1.0 - 0.65 * u).clamp(0.25, 1.0);
                    formant.f[1] = (formant.f[1] + 280.0 * front_env).clamp(720.0, 2200.0);
                }

                if active.director.is_function_word && active.stress < 0.35 {
                    let reduce = 0.28_f32;
                    formant.f[0] = lerp(formant.f[0], 500.0, reduce);
                    formant.f[1] = lerp(formant.f[1], 1500.0, reduce);
                    formant.f[2] = lerp(formant.f[2], 2500.0, reduce * 0.6);
                    formant.b[0] += 12.0;
                    formant.b[1] += 18.0;
                    formant.av *= 0.90;
                }
            }

            // 2. Multi-phoneme anticipatory lip rounding across consonant clusters.
            let round_amt = round_anticipation[ev_idx];
            if non_speech.is_none() && round_amt > 0.01 {
                formant.f[1] *= 1.0 - 0.08 * round_amt;
                formant.f[2] *= 1.0 - 0.06 * round_amt;
                for pf in &mut formant.parallel_f {
                    *pf *= 1.0 - 0.07 * round_amt;
                }
            }

            // 3. Consonant-cluster physics: /pl, kl, pr, tr, kr/ initial liquid devoicing &
            //    /tr, dr/ postalveolar burst affrication.
            if non_speech.is_none() && cluster_liquid_devoice[ev_idx] && u < 0.44 {
                let voice_ramp = (u / 0.44).clamp(0.0, 1.0);
                let breath_part = 1.0 - voice_ramp;
                formant.av *= 0.15 + 0.85 * voice_ramp * voice_ramp;
                formant.ah = formant.ah.max(0.36 * breath_part);
                formant.b[0] += 45.0 * breath_part;
            }
            if non_speech.is_none() && tr_dr_affric[ev_idx] {
                formant.parallel_f[1] = 2_600.0;
                formant.parallel_f[2] = 3_350.0;
                formant.parallel_gains[1] = 0.58;
                formant.parallel_gains[2] = 0.65;
            }

            // 4. Pitch contour (C² QTA + consonantal micro-prosody + non-speech / singing).
            let mut f0_hz = if let Some(ns) = non_speech {
                profile.habits.base_f0_hz * ns.f0_scale
            } else if let Some(sing_hz) = active.director.sing_f0_hz {
                sing_hz.clamp(30.0, 1100.0)
            } else {
                qta.f0_hz_at(t_s, profile.habits.base_f0_hz)
            };
            if non_speech.is_none()
                && active.director.sing_f0_hz.is_none()
                && active.phoneme.is_vowel()
                && ev_idx > 0
                && since_start < 0.045
            {
                let prev_ph = scheduled[ev_idx - 1].phoneme;
                let decay = 1.0 - since_start / 0.045;
                if prev_ph.is_voiceless() {
                    f0_hz *= 2.0_f32.powf((1.15 * decay) / 12.0);
                } else if is_voiced_obstruent(prev_ph) {
                    f0_hz *= 2.0_f32.powf((-0.70 * decay) / 12.0);
                }
            }
            f0_hz = f0_hz.clamp(28.0, 1100.0);

            // 5. Fine-grained Klatt voice quality (`OQ`, `SQ`, `TL` spectral tilt) & glottalization.
            let clause_span = (active.clause_end_s - active.clause_start_s).max(1e-4);
            let clause_progress = ((t_s - active.clause_start_s) / clause_span).clamp(0.0, 1.0);
            let phrase_end_factor = (clause_progress - 0.78).clamp(0.0, 0.22) / 0.22;

            // Natural word-initial stressed vowel glottal onset (`"I'd"`, `"actually"`, `"in"`).
            let prev_is_pause_or_vowel = ev_idx == 0
                || matches!(scheduled[ev_idx - 1].phoneme, Phoneme::Silence | Phoneme::Breath)
                || scheduled[ev_idx - 1].phoneme.is_vowel();
            let onset_glot = if non_speech.is_none()
                && active.director.word_initial
                && active.phoneme.is_vowel()
                && active.stress >= 0.45
                && prev_is_pause_or_vowel
                && since_start < 0.022
            {
                0.48 * (1.0 - since_start / 0.022)
            } else {
                0.0
            };
            let end_glot = if active.phoneme.is_vowel() {
                phrase_end_factor * profile.habits.fry_tendency.clamp(0.0, 0.85) * 0.75
            } else {
                0.0
            };
            let glottalization = onset_glot.max(end_glot).clamp(0.0, 1.0);

            // Default subtle natural spectral tilt: stressed modal vowels stay crisp (`0 dB`
            // extra beyond Fant LF `Ra`), while unstressed, phrase-final, and extra-breathy
            // syllables soften gracefully; overridden directly by inline `[tl:...]` or `--tilt`.
            let auto_tilt_db = ((1.0 - active.stress) * 2.2
                + phrase_end_factor * 2.8
                + (profile.habits.breathiness - 0.08).max(0.0) * 14.0)
                .clamp(0.0, 12.0);
            let tilt_db = active
                .director
                .tilt_db
                .map_or(auto_tilt_db, |v| sanitize(v, 0.0, 28.0, auto_tilt_db));
            let oq = active
                .director
                .oq
                .map_or(0.0, |v| sanitize(v, 0.25, 0.88, 0.56));
            let sq = active
                .director
                .sq
                .map_or(0.0, |v| sanitize(v, 1.0, 5.0, 2.2));

            let mut larynx_offset = active.director.larynx_height;
            let mut twang_offset = active.director.twang;
            if let Some(track) = director {
                let d_state = track.evaluate(t_s);
                larynx_offset = (larynx_offset + d_state.larynx_height_offset).clamp(-1.0, 1.0);
                twang_offset = (twang_offset + d_state.epilarynx_twang_offset).clamp(-0.5, 1.0);
            }

            let base_p = active.phoneme.target().lung_pressure_pa;
            let lung_pressure_pa = if let Some(ns) = non_speech {
                ns.lung_pressure_pa
            } else if active.phoneme == Phoneme::Silence {
                0.0
            } else {
                let effort_scale = 0.72 + 0.56 * profile.habits.vocal_effort;
                (base_p * (0.76 + 0.42 * active.stress) * effort_scale).clamp(0.0, 2200.0)
            };

            let sharp_boundary = matches!(active.phoneme, Phoneme::Silence | Phoneme::Breath)
                || matches!(
                    active.phase,
                    ArticulationPhase::Closure | ArticulationPhase::Burst
                )
                || formant.af > 0.05;

            frames.push(TrackFrame {
                time_s: t_s,
                f0_hz,
                formant,
                oq,
                sq,
                tilt_db,
                glottalization,
                larynx_offset,
                twang_offset,
                gravel_boost: active.gravel_boost,
                lung_pressure_pa,
                phrase_end_factor,
                sharp_boundary,
            });
        }

        // Gentle 3-point zero-phase smoothing pass on continuous voiced formants & bandwidths
        // (strictly halting at closures, bursts, fricatives, and silences so transients stay crisp).
        if frames.len() >= 3 {
            let orig_f: Vec<[f32; 4]> = frames
                .iter()
                .map(|fr| [fr.formant.f[0], fr.formant.f[1], fr.formant.f[2], fr.formant.f[3]])
                .collect();
            let orig_b: Vec<[f32; 4]> = frames
                .iter()
                .map(|fr| [fr.formant.b[0], fr.formant.b[1], fr.formant.b[2], fr.formant.b[3]])
                .collect();
            for i in 1..(frames.len() - 1) {
                if !frames[i].sharp_boundary
                    && !frames[i - 1].sharp_boundary
                    && !frames[i + 1].sharp_boundary
                {
                    for k in 0..4 {
                        frames[i].formant.f[k] =
                            0.25 * orig_f[i - 1][k] + 0.50 * orig_f[i][k] + 0.25 * orig_f[i + 1][k];
                        frames[i].formant.b[k] =
                            0.25 * orig_b[i - 1][k] + 0.50 * orig_b[i][k] + 0.25 * orig_b[i + 1][k];
                    }
                }
            }
        }

        Self {
            hop_s: hop,
            duration_s,
            frames,
        }
    }

    /// Evaluates the continuously interpolated [`TrackFrame`] at arbitrary time `t_s` (seconds).
    #[must_use]
    pub fn sample_at(&self, t_s: f32) -> TrackFrame {
        if self.frames.is_empty() {
            return TrackFrame::default();
        }
        if self.frames.len() == 1 || t_s <= 0.0 {
            return self.frames[0];
        }
        let pos = (t_s / self.hop_s.max(1e-5)).max(0.0);
        let idx0 = (pos.floor() as usize).min(self.frames.len() - 1);
        let idx1 = (idx0 + 1).min(self.frames.len() - 1);
        if idx0 == idx1 {
            return self.frames[idx0];
        }
        let frac = (pos - (idx0 as f32)).clamp(0.0, 1.0);
        let a = &self.frames[idx0];
        let b = &self.frames[idx1];

        // Choose nearest discrete phoneme / parallel filter bank without blending incompatible
        // stop-burst vs fricative band frequencies.
        let base_discrete = if frac < 0.5 { a } else { b };
        let mut formant = base_discrete.formant;
        for k in 0..8 {
            formant.f[k] = lerp(a.formant.f[k], b.formant.f[k], frac);
            formant.b[k] = lerp(a.formant.b[k], b.formant.b[k], frac);
        }
        formant.fnz = lerp(a.formant.fnz, b.formant.fnz, frac);
        formant.bnz = lerp(a.formant.bnz, b.formant.bnz, frac);
        formant.fnp = lerp(a.formant.fnp, b.formant.fnp, frac);
        formant.bnp = lerp(a.formant.bnp, b.formant.bnp, frac);
        formant.lateral_mix = lerp(a.formant.lateral_mix, b.formant.lateral_mix, frac);
        formant.av = lerp(a.formant.av, b.formant.av, frac);
        formant.ah = lerp(a.formant.ah, b.formant.ah, frac);
        formant.af = lerp(a.formant.af, b.formant.af, frac);
        formant.velum_open = lerp(a.formant.velum_open, b.formant.velum_open, frac);
        formant.voice_mod_fric = lerp(a.formant.voice_mod_fric, b.formant.voice_mod_fric, frac);
        if a.formant.phoneme == b.formant.phoneme {
            for k in 0..5 {
                formant.parallel_f[k] = lerp(a.formant.parallel_f[k], b.formant.parallel_f[k], frac);
                formant.parallel_b[k] = lerp(a.formant.parallel_b[k], b.formant.parallel_b[k], frac);
            }
            for k in 0..6 {
                formant.parallel_gains[k] =
                    lerp(a.formant.parallel_gains[k], b.formant.parallel_gains[k], frac);
            }
            formant.fric_zero_hz = lerp(a.formant.fric_zero_hz, b.formant.fric_zero_hz, frac);
        }

        let oq = if a.oq > 0.0 && b.oq > 0.0 {
            lerp(a.oq, b.oq, frac)
        } else if frac < 0.5 {
            a.oq
        } else {
            b.oq
        };
        let sq = if a.sq > 0.0 && b.sq > 0.0 {
            lerp(a.sq, b.sq, frac)
        } else if frac < 0.5 {
            a.sq
        } else {
            b.sq
        };

        TrackFrame {
            time_s: t_s,
            f0_hz: lerp(a.f0_hz, b.f0_hz, frac),
            formant,
            oq,
            sq,
            tilt_db: lerp(a.tilt_db, b.tilt_db, frac),
            glottalization: lerp(a.glottalization, b.glottalization, frac),
            larynx_offset: lerp(a.larynx_offset, b.larynx_offset, frac),
            twang_offset: lerp(a.twang_offset, b.twang_offset, frac),
            gravel_boost: lerp(a.gravel_boost, b.gravel_boost, frac),
            lung_pressure_pa: lerp(a.lung_pressure_pa, b.lung_pressure_pa, frac),
            phrase_end_factor: lerp(a.phrase_end_factor, b.phrase_end_factor, frac),
            sharp_boundary: base_discrete.sharp_boundary,
        }
    }

    /// Serializes this high-resolution `.gtrack` score to a human-readable, spreadsheet- and
    /// script-editable columnar text format.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::with_capacity(self.frames.len() * 140 + 256);
        let _ = writeln!(
            out,
            "# glottis-track v1 hop_ms={:.3} duration_s={:.4} frames={}",
            self.hop_s * 1000.0,
            self.duration_s,
            self.frames.len()
        );
        let _ = writeln!(
            out,
            "# t_ms f0 f1 f2 f3 f4 b1 b2 b3 av ah af oq sq tilt glot velum fnz larynx twang pressure ph"
        );
        for fr in &self.frames {
            let f = &fr.formant;
            let _ = writeln!(
                out,
                "{:7.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:5.1} {:5.1} {:5.1} {:5.3} {:5.3} {:5.3} {:5.3} {:4.2} {:5.2} {:4.2} {:4.2} {:6.1} {:+5.2} {:+5.2} {:6.1} {}",
                fr.time_s * 1000.0,
                fr.f0_hz,
                f.f[0],
                f.f[1],
                f.f[2],
                f.f[3],
                f.b[0],
                f.b[1],
                f.b[2],
                f.av,
                f.ah,
                f.af,
                fr.oq,
                fr.sq,
                fr.tilt_db,
                fr.glottalization,
                f.velum_open,
                f.fnz,
                fr.larynx_offset,
                fr.twang_offset,
                fr.lung_pressure_pa,
                phoneme_to_code(f.phoneme),
            );
        }
        out
    }

    /// Parses a human-edited `.gtrack` text document back into a playable [`GlottisTrack`].
    ///
    /// # Errors
    /// Returns an error string if the header or any data row is malformed or no frames are found.
    #[allow(clippy::too_many_lines)]
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut hop_s = DEFAULT_TRACK_HOP_S;
        let mut frames = Vec::new();

        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix('#') {
                for tok in comment.split_whitespace() {
                    if let Some(val) = tok.strip_prefix("hop_ms=")
                        && let Ok(ms) = val.parse::<f32>()
                        && ms.is_finite()
                        && ms >= 0.5
                    {
                        hop_s = (ms / 1000.0).clamp(0.0005, 0.020);
                    }
                }
                continue;
            }
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 22 {
                return Err(format!(
                    "gtrack line {}: expected at least 22 columns, found {}",
                    line_no + 1,
                    cols.len()
                ));
            }
            let parse_col = |idx: usize, name: &str| -> Result<f32, String> {
                cols[idx]
                    .parse::<f32>()
                    .map_err(|e| format!("gtrack line {} invalid {name}: {e}", line_no + 1))
                    .and_then(|v| {
                        if v.is_finite() {
                            Ok(v)
                        } else {
                            Err(format!("gtrack line {} non-finite {name}", line_no + 1))
                        }
                    })
            };

            let time_s = (parse_col(0, "t_ms")? / 1000.0).max(0.0);
            let f0_hz = parse_col(1, "f0")?.clamp(28.0, 1100.0);
            let f1 = parse_col(2, "f1")?.clamp(120.0, 1400.0);
            let f2 = parse_col(3, "f2")?.clamp(450.0, 3500.0);
            let f3 = parse_col(4, "f3")?.clamp(1100.0, 4500.0);
            let f4 = parse_col(5, "f4")?.clamp(2200.0, 5500.0);
            let b1 = parse_col(6, "b1")?.clamp(32.0, 500.0);
            let b2 = parse_col(7, "b2")?.clamp(36.0, 600.0);
            let b3 = parse_col(8, "b3")?.clamp(45.0, 800.0);
            let av = parse_col(9, "av")?.clamp(0.0, 1.5);
            let ah = parse_col(10, "ah")?.clamp(0.0, 1.2);
            let af = parse_col(11, "af")?.clamp(0.0, 1.6);
            let oq = parse_col(12, "oq")?.clamp(0.0, 0.88);
            let sq = parse_col(13, "sq")?.clamp(0.0, 5.0);
            let tilt_db = parse_col(14, "tilt")?.clamp(0.0, 28.0);
            let glottalization = parse_col(15, "glot")?.clamp(0.0, 1.0);
            let velum_open = parse_col(16, "velum")?.clamp(0.0, 1.0);
            let fnz = parse_col(17, "fnz")?.clamp(160.0, 3500.0);
            let larynx_offset = parse_col(18, "larynx")?.clamp(-1.0, 1.0);
            let twang_offset = parse_col(19, "twang")?.clamp(-0.5, 1.0);
            let lung_pressure_pa = parse_col(20, "pressure")?.clamp(0.0, 2400.0);
            let phoneme = phoneme_from_code(cols[21]).ok_or_else(|| {
                format!("gtrack line {}: unknown phoneme `{}`", line_no + 1, cols[21])
            })?;

            // Seed parallel fricative/burst filter bank cleanly from phoneme identity so edited
            // `.gtrack` rows keep crisp place-accurate sibilants and bursts automatically.
            let mut formant = FormantFrame::canonical_for_phoneme(phoneme, false);
            if phoneme.is_plosive() && af > 0.05 {
                // Reconstruct place-accurate plosive burst parallel bands.
                match phoneme {
                    Phoneme::P | Phoneme::B => {
                        formant.parallel_f = [920.0, 1650.0, 2650.0, 3800.0, 5200.0];
                        formant.parallel_b = [260.0, 320.0, 420.0, 600.0, 900.0];
                        formant.parallel_gains = [0.68, 0.36, 0.14, 0.08, 0.06, 0.30];
                    }
                    Phoneme::T | Phoneme::D => {
                        formant.parallel_f = [1800.0, 2750.0, 3550.0, 4550.0, 5800.0];
                        formant.parallel_b = [220.0, 280.0, 360.0, 520.0, 820.0];
                        formant.parallel_gains = [0.06, 0.18, 0.56, 0.68, 0.62, 0.22];
                    }
                    _ => {
                        let vc = (f2 + 220.0).clamp(1250.0, 2950.0);
                        formant.parallel_f = [vc, (vc + 700.0).clamp(2100.0, 3900.0), 3400.0, 4400.0, 5400.0];
                        formant.parallel_b = [220.0, 280.0, 380.0, 540.0, 800.0];
                        formant.parallel_gains = [0.82, 0.44, 0.16, 0.08, 0.04, 0.14];
                    }
                }
            }
            formant.f[0] = f1;
            formant.f[1] = f2;
            formant.f[2] = f3;
            formant.f[3] = f4;
            formant.b[0] = b1;
            formant.b[1] = b2;
            formant.b[2] = b3;
            formant.av = av;
            formant.ah = ah;
            formant.af = af;
            formant.velum_open = velum_open;
            formant.fnz = fnz;
            formant.fnp = 275.0;
            formant.bnp = 92.0;
            formant.bnz = if (fnz - 275.0).abs() > 20.0 { 170.0 } else { 92.0 };
            formant.phoneme = phoneme;

            frames.push(TrackFrame {
                time_s,
                f0_hz,
                formant,
                oq,
                sq,
                tilt_db,
                glottalization,
                larynx_offset,
                twang_offset,
                gravel_boost: 0.0,
                lung_pressure_pa,
                phrase_end_factor: 0.0,
                sharp_boundary: af > 0.05 || av < 0.05,
            });
        }

        if frames.is_empty() {
            return Err(String::from("gtrack file contained no frames"));
        }
        let duration_s = frames.last().map_or(0.0, |fr| fr.time_s) + hop_s;
        Ok(Self {
            hop_s,
            duration_s,
            frames,
        })
    }

    /// Saves this `.gtrack` file to disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if writing fails.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        fs::write(path, self.to_text())
    }

    /// Loads and parses a `.gtrack` file from disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if reading or parsing fails.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_text(&text).map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::schedule_utterance;
    use crate::qta::build_qta_targets_from_scheduled;
    use crate::text::text_to_utterance;

    #[test]
    fn compiles_2ms_track_and_roundtrips_editable_text_format() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("Hello world! You can speak cleanly.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        assert!(track.frames.len() > 500, "expected dense 2 ms track (>500 frames)");
        assert!((track.hop_s - 0.002).abs() < 1e-6);

        let text = track.to_text();
        assert!(text.contains("# glottis-track v1"));
        let parsed = GlottisTrack::from_text(&text).expect("parse gtrack text");
        assert_eq!(parsed.frames.len(), track.frames.len());
        for (a, b) in track.frames.iter().zip(&parsed.frames) {
            assert!((a.f0_hz - b.f0_hz).abs() < 0.25);
            assert!((a.formant.f[0] - b.formant.f[0]).abs() < 0.25);
            assert!((a.formant.f[1] - b.formant.f[1]).abs() < 0.25);
            assert!((a.tilt_db - b.tilt_db).abs() < 0.05);
            assert_eq!(a.formant.phoneme, b.formant.phoneme);
        }
    }

    #[test]
    fn visc_and_coronal_fronting_produce_dynamic_natural_vowel_motion() {
        let profile = SpeakerProfile::neutral_male();
        let utt = text_to_utterance("You go cool.");
        let sched = schedule_utterance(&utt, &profile.habits);
        let qta = build_qta_targets_from_scheduled(&sched, &profile.habits);
        let track = GlottisTrack::compile(&sched, &qta, &profile, None, DEFAULT_TRACK_HOP_S);

        // Locate `/Oo/` in "You" vs `/Oo/` in "cool": coronal "You" must have higher F2!
        let oo_events: Vec<&ScheduledPhoneme> = sched
            .iter()
            .filter(|e| e.phoneme == Phoneme::Oo)
            .collect();
        if oo_events.len() >= 2 {
            let you_mid = f32::midpoint(oo_events[0].start_s, oo_events[0].end_s);
            let cool_mid = f32::midpoint(oo_events[1].start_s, oo_events[1].end_s);
            let f2_you = track.sample_at(you_mid).formant.f[1];
            let f2_cool = track.sample_at(cool_mid).formant.f[1];
            assert!(
                f2_you > f2_cool + 100.0,
                "coronal /u/ in 'you' ({f2_you:.0} Hz) should front relative to 'cool' ({f2_cool:.0} Hz)"
            );
        }
    }
}
