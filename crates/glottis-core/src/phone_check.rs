//! Non-neural phone recognizability checks (Goodness of Pronunciation).
//!
//! A voice can have a plausible timbre, pitch and loudness and still be unintelligible because
//! the *phones* are wrong: mislabeled units in a bank, smeared transitions, or a vowel that has
//! drifted toward its neighbour. This module measures that directly, with classic statistical
//! pattern recognition instead of a neural recognizer:
//!
//! - one diagonal Gaussian per [`DiphoneSymbol`] over Bark cepstra `c1..c19`, cepstral deltas
//!   `Δc1..Δc8`, two aperiodicity bands and voicing, trained on a speaker's own unit bank;
//! - per aligned phone, the mean frame log-likelihood of every phone model is ranked, giving
//!   top-1 / top-3 / broad-class accuracy and the Goodness-of-Pronunciation score
//!   `GOP = LL(expected) − max LL(any)` (Witt & Young, *Speech Communication* 30, 2000).
//!
//! Running the same check on a real recording, on WORLD copy-synthesis and on synthesized
//! speech of the same line separates "the vocoder is fine but the units are the wrong sounds"
//! from "everything is fine". [`bank_label_purity`] runs it on a bank itself with a two-fold
//! utterance split, so a badly force-aligned corpus shows up as low self-consistency.

use crate::acoustic_frame::{AcousticFrame, FRAME_HOP_S};
use crate::diphone::{DiphoneBank, DiphoneSymbol, LabSegment, NUM_DIPHONE_SYMBOLS};

/// Number of static Bark-cepstral coefficients used (`c1..c19`).
const CEP_N: usize = 19;
/// Number of cepstral delta coefficients used (`Δc1..Δc8`).
const DELTA_N: usize = 8;
/// Total feature dimensions: cepstra + deltas + `ap_mid` + `ap_hi` + voicing.
const FEAT_DIMS: usize = CEP_N + DELTA_N + 3;
/// Minimum frames for a phone segment to be scored.
const MIN_SEG_FRAMES: usize = 3;
/// Minimum training frames for a phone model to be used.
const MIN_MODEL_FRAMES: u64 = 40;

type Feat = [f32; FEAT_DIMS];

/// Coarse phonetic class used for broad-class accuracy.
#[must_use]
pub const fn broad_class(sym: DiphoneSymbol) -> u8 {
    if matches!(sym, DiphoneSymbol::Pau) {
        0
    } else if sym.is_vowel() {
        1
    } else if sym.is_nasal() {
        2
    } else if sym.is_liquid_glide() {
        3
    } else if matches!(sym, DiphoneSymbol::B | DiphoneSymbol::D | DiphoneSymbol::G) {
        4
    } else if sym.is_plosive() {
        5
    } else if matches!(
        sym,
        DiphoneSymbol::V | DiphoneSymbol::Dh | DiphoneSymbol::Z | DiphoneSymbol::Zh
    ) {
        6
    } else if matches!(sym, DiphoneSymbol::Ch | DiphoneSymbol::Jh) {
        8
    } else {
        7
    }
}

/// Computes per-frame classifier features for a contiguous frame run (deltas stay inside it).
fn slice_features(frames: &[AcousticFrame]) -> Vec<Feat> {
    let n = frames.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let f = &frames[i];
        let mut v = [0.0_f32; FEAT_DIMS];
        v[..CEP_N].copy_from_slice(&f.mcep[1..=CEP_N]);
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let span = (hi - lo).max(1) as f32;
        for d in 0..DELTA_N {
            v[CEP_N + d] = (frames[hi].mcep[d + 1] - frames[lo].mcep[d + 1]) / span * 2.0;
        }
        v[CEP_N + DELTA_N] = f32::midpoint(f.ap[1], f.ap[2]).clamp(0.0, 1.0) * 3.0;
        v[CEP_N + DELTA_N + 1] = f32::midpoint(f.ap[3], f.ap[4]).clamp(0.0, 1.0) * 3.0;
        v[CEP_N + DELTA_N + 2] = if f.voiced { 1.5 } else { 0.0 };
        if v.iter().all(|x| x.is_finite()) {
            out.push(v);
        } else {
            out.push([0.0; FEAT_DIMS]);
        }
    }
    out
}

#[derive(Clone)]
struct GaussAccum {
    sum: [f64; FEAT_DIMS],
    sq: [f64; FEAT_DIMS],
    n: u64,
}

impl GaussAccum {
    const fn new() -> Self {
        Self {
            sum: [0.0; FEAT_DIMS],
            sq: [0.0; FEAT_DIMS],
            n: 0,
        }
    }

    fn push(&mut self, v: &Feat) {
        for (d, &x) in v.iter().enumerate() {
            let x = f64::from(x);
            self.sum[d] += x;
            self.sq[d] += x * x;
        }
        self.n += 1;
    }
}

#[derive(Clone, Copy)]
struct PhoneGauss {
    mean: Feat,
    inv_var: Feat,
    log_norm: f32,
}

impl PhoneGauss {
    fn log_likelihood(&self, v: &Feat) -> f32 {
        let mut acc = 0.0_f32;
        for d in 0..FEAT_DIMS {
            let diff = v[d] - self.mean[d];
            acc += diff * diff * self.inv_var[d];
        }
        -0.5 * acc + self.log_norm
    }
}

/// Speaker-dependent diagonal-Gaussian phone classifier trained on a unit bank.
#[derive(Clone)]
pub struct PhoneClassifier {
    models: Vec<Option<PhoneGauss>>,
}

/// Phone recognizability result for one clip (or one bank).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhoneRecognition {
    /// Number of scored phone segments.
    pub phones: usize,
    /// Percentage of phones whose expected model ranks first.
    pub top1_pct: f32,
    /// Percentage of phones whose expected model ranks in the top three.
    pub top3_pct: f32,
    /// Percentage of phones whose best model is in the expected broad class.
    pub broad_pct: f32,
    /// Mean Goodness of Pronunciation (`≤ 0`; closer to `0` = more recognizable).
    pub mean_gop: f32,
    /// Most frequent `(expected, recognized, count)` confusions.
    pub confusions: Vec<(DiphoneSymbol, DiphoneSymbol, usize)>,
    /// Least recognizable phones as `(time_s, expected, recognized, gop)`, worst first.
    pub worst: Vec<(f32, DiphoneSymbol, DiphoneSymbol, f32)>,
}

impl PhoneRecognition {
    /// One-line summary.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "{} phones: top-1 {:.1}%  top-3 {:.1}%  broad-class {:.1}%  mean GOP {:.2}",
            self.phones, self.top1_pct, self.top3_pct, self.broad_pct, self.mean_gop
        )
    }

    /// Comma-separated list of the most frequent confusions (`expected→recognized ×n`).
    #[must_use]
    pub fn confusion_text(&self, max: usize) -> String {
        self.confusions
            .iter()
            .take(max)
            .map(|&(e, r, n)| format!("{}→{} ×{n}", e.as_str(), r.as_str()))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[derive(Default)]
struct RecogAccum {
    phones: usize,
    top1: usize,
    top3: usize,
    broad: usize,
    gop_sum: f64,
    confusion: Vec<usize>,
    worst: Vec<(f32, DiphoneSymbol, DiphoneSymbol, f32)>,
}

impl RecogAccum {
    fn new() -> Self {
        Self {
            confusion: vec![0; NUM_DIPHONE_SYMBOLS * NUM_DIPHONE_SYMBOLS],
            ..Self::default()
        }
    }

    fn finish(mut self) -> PhoneRecognition {
        let n = self.phones.max(1) as f32;
        let mut confusions: Vec<(DiphoneSymbol, DiphoneSymbol, usize)> = self
            .confusion
            .iter()
            .enumerate()
            .filter(|&(i, &c)| c > 0 && i / NUM_DIPHONE_SYMBOLS != i % NUM_DIPHONE_SYMBOLS)
            .map(|(i, &c)| {
                (
                    DiphoneSymbol::ALL[i / NUM_DIPHONE_SYMBOLS],
                    DiphoneSymbol::ALL[i % NUM_DIPHONE_SYMBOLS],
                    c,
                )
            })
            .collect();
        confusions.sort_by_key(|item| std::cmp::Reverse(item.2));
        confusions.truncate(12);
        self.worst.sort_by(|a, b| a.3.total_cmp(&b.3));
        self.worst.truncate(8);
        PhoneRecognition {
            phones: self.phones,
            top1_pct: self.top1 as f32 / n * 100.0,
            top3_pct: self.top3 as f32 / n * 100.0,
            broad_pct: self.broad as f32 / n * 100.0,
            mean_gop: (self.gop_sum / f64::from(n)) as f32,
            confusions,
            worst: self.worst,
        }
    }
}

impl PhoneClassifier {
    /// Trains phone models from a bank's units whose utterance passes `keep_utt`.
    ///
    /// Only the half of each diphone half furthest from the phone boundary is used (the
    /// steady-state core of each phone), so coarticulated transitions do not blur the models.
    #[must_use]
    pub fn from_bank(bank: &DiphoneBank, keep_utt: impl Fn(u16) -> bool) -> Self {
        let mut acc = vec![GaussAccum::new(); NUM_DIPHONE_SYMBOLS];
        let mut global = GaussAccum::new();
        for unit in &bank.units {
            if !keep_utt(unit.utt_id) {
                continue;
            }
            let frames = bank.frames_for_unit(unit);
            if frames.len() < 2 {
                continue;
            }
            let feats = slice_features(frames);
            let bound = usize::from(unit.boundary_frame).min(feats.len());
            let left_end = (bound * 3) / 5;
            let right_start = bound + ((feats.len() - bound) * 2) / 5;
            for v in &feats[..left_end] {
                acc[unit.left.index()].push(v);
                global.push(v);
            }
            for v in &feats[right_start..] {
                acc[unit.right.index()].push(v);
                global.push(v);
            }
        }
        let gn = global.n.max(1) as f64;
        let mut floor = [0.0_f64; FEAT_DIMS];
        for d in 0..FEAT_DIMS {
            let mu = global.sum[d] / gn;
            floor[d] = ((global.sq[d] / gn - mu * mu).max(1e-4)) * 0.02;
        }
        let models = acc
            .iter()
            .map(|a| {
                if a.n < MIN_MODEL_FRAMES {
                    return None;
                }
                let n = a.n as f64;
                let mut mean = [0.0_f32; FEAT_DIMS];
                let mut inv_var = [0.0_f32; FEAT_DIMS];
                let mut log_norm = 0.0_f64;
                for d in 0..FEAT_DIMS {
                    let mu = a.sum[d] / n;
                    let var = (a.sq[d] / n - mu * mu).max(floor[d]);
                    mean[d] = mu as f32;
                    inv_var[d] = (1.0 / var) as f32;
                    log_norm -= 0.5 * (std::f64::consts::TAU * var).ln();
                }
                Some(PhoneGauss {
                    mean,
                    inv_var,
                    log_norm: log_norm as f32,
                })
            })
            .collect();
        Self { models }
    }

    /// Number of phone symbols with a trained model.
    #[must_use]
    pub fn trained_symbols(&self) -> usize {
        self.models.iter().filter(|m| m.is_some()).count()
    }

    /// Mean frame log-likelihood of `feats` under every phone model (`-inf` when untrained).
    fn segment_scores(&self, feats: &[Feat]) -> [f32; NUM_DIPHONE_SYMBOLS] {
        let mut out = [f32::NEG_INFINITY; NUM_DIPHONE_SYMBOLS];
        if feats.is_empty() {
            return out;
        }
        let inv_n = 1.0 / feats.len() as f32;
        for (s, model) in self.models.iter().enumerate() {
            if let Some(m) = model {
                out[s] = feats.iter().map(|v| m.log_likelihood(v)).sum::<f32>() * inv_n;
            }
        }
        out
    }

    fn score_core(
        &self,
        feats: &[Feat],
        expected: DiphoneSymbol,
        time_s: f32,
        acc: &mut RecogAccum,
    ) {
        if expected == DiphoneSymbol::Pau || feats.len() < MIN_SEG_FRAMES {
            return;
        }
        if self.models[expected.index()].is_none() {
            return;
        }
        let scores = self.segment_scores(feats);
        let exp_ll = scores[expected.index()];
        // Silence is excluded from the competitor set: we only ask "which speech sound is it".
        let mut best = DiphoneSymbol::Pau;
        let mut best_ll = f32::NEG_INFINITY;
        let mut rank = 0usize;
        for (s, &ll) in scores.iter().enumerate() {
            if s == DiphoneSymbol::Pau.index() || !ll.is_finite() {
                continue;
            }
            if ll > best_ll {
                best_ll = ll;
                best = DiphoneSymbol::ALL[s];
            }
            if ll > exp_ll {
                rank += 1;
            }
        }
        if !best_ll.is_finite() {
            return;
        }
        let gop = (exp_ll - best_ll) / FEAT_DIMS as f32;
        acc.phones += 1;
        if rank == 0 {
            acc.top1 += 1;
        }
        if rank < 3 {
            acc.top3 += 1;
        }
        if broad_class(best) == broad_class(expected) {
            acc.broad += 1;
        }
        acc.gop_sum += f64::from(gop);
        acc.confusion[expected.index() * NUM_DIPHONE_SYMBOLS + best.index()] += 1;
        acc.worst.push((time_s, expected, best, gop));
        if acc.worst.len() > 64 {
            acc.worst.sort_by(|a, b| a.3.total_cmp(&b.3));
            acc.worst.truncate(16);
        }
    }

    /// Scores every aligned non-silent phone of a frame stream (central `60 %` of each phone).
    #[must_use]
    pub fn recognize_alignment(
        &self,
        frames: &[AcousticFrame],
        labs: &[LabSegment],
    ) -> PhoneRecognition {
        let feats = slice_features(frames);
        let mut acc = RecogAccum::new();
        for seg in labs {
            let lo = ((seg.start_s / FRAME_HOP_S).round().max(0.0) as usize).min(feats.len());
            let hi = ((seg.end_s / FRAME_HOP_S).round().max(0.0) as usize).min(feats.len());
            if hi <= lo {
                continue;
            }
            let len = hi - lo;
            let core_lo = lo + len / 5;
            let core_hi = (hi - len / 5).max(core_lo + 1).min(hi);
            self.score_core(&feats[core_lo..core_hi], seg.symbol, seg.start_s, &mut acc);
        }
        acc.finish()
    }
}

/// Measures how self-consistent a bank's phone labels are: models trained on even utterances
/// classify the phone cores of odd utterances and vice versa.
///
/// Well force-aligned single-speaker corpora score clearly higher than banks whose labels drift
/// (wrong boundaries make every model a blur of neighbouring sounds).
#[must_use]
pub fn bank_label_purity(bank: &DiphoneBank) -> PhoneRecognition {
    let even = PhoneClassifier::from_bank(bank, |u| u % 2 == 0);
    let odd = PhoneClassifier::from_bank(bank, |u| u % 2 == 1);
    let mut acc = RecogAccum::new();
    for unit in &bank.units {
        let clf = if unit.utt_id % 2 == 0 { &odd } else { &even };
        let frames = bank.frames_for_unit(unit);
        if frames.len() < 2 {
            continue;
        }
        let feats = slice_features(frames);
        let bound = usize::from(unit.boundary_frame).min(feats.len());
        let left_end = (bound * 3) / 5;
        let right_start = bound + ((feats.len() - bound) * 2) / 5;
        clf.score_core(
            &feats[..left_end],
            unit.left,
            f32::from(unit.utt_id),
            &mut acc,
        );
        clf.score_core(
            &feats[right_start..],
            unit.right,
            f32::from(unit.utt_id),
            &mut acc,
        );
    }
    acc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustic_frame::MCEP_ORDER;

    fn frame_for(sym: DiphoneSymbol, jitter: f32) -> AcousticFrame {
        let mut f = AcousticFrame::default();
        let k = sym.index() as f32;
        for (d, c) in f.mcep.iter_mut().enumerate().take(MCEP_ORDER) {
            *c = ((k + 1.0) * (d as f32 + 1.0) * 0.37).sin() * 2.0
                + jitter * ((d as f32) * 1.3).cos();
        }
        f.voiced = sym.is_vowel() || sym.is_nasal();
        f.ap = if f.voiced { [0.1; 5] } else { [0.9; 5] };
        f.log_energy = -3.0;
        f
    }

    #[test]
    fn broad_classes_are_distinct() {
        assert_eq!(broad_class(DiphoneSymbol::Pau), 0);
        assert_eq!(broad_class(DiphoneSymbol::Aa), 1);
        assert_eq!(broad_class(DiphoneSymbol::M), 2);
        assert_eq!(broad_class(DiphoneSymbol::S), 7);
        assert_ne!(broad_class(DiphoneSymbol::T), broad_class(DiphoneSymbol::D));
    }

    #[test]
    fn classifier_recognizes_separable_phones_and_flags_swapped_labels() {
        use crate::acoustic_frame::BankSpeakerMeta;
        use crate::diphone::DiphoneUnit;
        let syms = [
            DiphoneSymbol::Aa,
            DiphoneSymbol::Iy,
            DiphoneSymbol::S,
            DiphoneSymbol::M,
        ];
        let mut units = Vec::new();
        for utt in 0..40u16 {
            for w in 0..syms.len() {
                let (l, r) = (syms[w], syms[(w + 1) % syms.len()]);
                let mut frames = Vec::new();
                for i in 0..20 {
                    frames.push(frame_for(
                        l,
                        (f32::from(utt) * 0.31 + i as f32 * 0.7).sin() * 0.2,
                    ));
                }
                for i in 0..20 {
                    frames.push(frame_for(
                        r,
                        (f32::from(utt) * 0.17 + i as f32 * 0.5).cos() * 0.2,
                    ));
                }
                units.push(DiphoneUnit::new(l, r, 0, 0, 0, utt, w as u16, 20, frames));
            }
        }
        let bank = DiphoneBank::from_units(BankSpeakerMeta::default(), units);
        let purity = bank_label_purity(&bank);
        assert!(purity.phones > 100);
        assert!(purity.top1_pct > 95.0, "{}", purity.summary());

        let clf = PhoneClassifier::from_bank(&bank, |_| true);
        let frames: Vec<AcousticFrame> = (0..60)
            .map(|i| {
                frame_for(
                    if i < 30 {
                        DiphoneSymbol::Aa
                    } else {
                        DiphoneSymbol::S
                    },
                    0.1,
                )
            })
            .collect();
        let good = [
            LabSegment {
                symbol: DiphoneSymbol::Aa,
                start_s: 0.0,
                end_s: 30.0 * FRAME_HOP_S,
            },
            LabSegment {
                symbol: DiphoneSymbol::S,
                start_s: 30.0 * FRAME_HOP_S,
                end_s: 60.0 * FRAME_HOP_S,
            },
        ];
        let swapped = [
            LabSegment {
                symbol: DiphoneSymbol::M,
                start_s: 0.0,
                end_s: 30.0 * FRAME_HOP_S,
            },
            LabSegment {
                symbol: DiphoneSymbol::Iy,
                start_s: 30.0 * FRAME_HOP_S,
                end_s: 60.0 * FRAME_HOP_S,
            },
        ];
        let rg = clf.recognize_alignment(&frames, &good);
        let rs = clf.recognize_alignment(&frames, &swapped);
        assert!((rg.top1_pct - 100.0).abs() < 1e-3, "{}", rg.summary());
        assert!(rs.top1_pct < 1.0, "{}", rs.summary());
        assert!(rs.mean_gop < rg.mean_gop - 1.0);
    }
}
