//! Zero-dependency English text-to-phoneme (G2P) and discourse-aware prosody engine.

use std::collections::HashSet;

use crate::nlp::{DiscourseAnalysis, DiscourseRole, TokenAnalysis, analyze_discourse};
use crate::profile::{GasMedium, WallMaterial};
use crate::prosody::{
    ClauseKind, DiphthongKind, DiscourseMelody, EventDirectorMod, Phoneme, PhonemeEvent, Utterance,
    VocalEventKind, accent_code_from_name,
};

/// High-frequency function words that are naturally compressed and de-accented in running speech
/// (English + Ukrainian Cyrillic).
const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "had",
    "has", "have", "he", "her", "him", "his", "i", "if", "in", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "she", "so", "that", "the", "their", "them", "they", "this", "to", "us",
    "was", "we", "were", "with", "you", "your", // Ukrainian function words
    "і", "й", "та", "а", "але", "в", "у", "на", "до", "від", "з", "із", "зі", "за", "по", "про",
    "для", "не", "ні", "ти", "я", "він", "вона", "ми", "ви", "вони", "це", "то", "що", "як", "чи",
];

/// WH-interrogative words whose questions follow a focused falling/dramatic contour rather than
/// a polar yes/no final pitch rise (English + Ukrainian Cyrillic).
const WH_WORDS: &[&str] = &[
    "who",
    "what",
    "what's",
    "where",
    "where's",
    "wheres",
    "when",
    "why",
    "how",
    "which",
    // Ukrainian interrogatives
    "хто",
    "що",
    "де",
    "коли",
    "чому",
    "як",
    "який",
    "яка",
    "яке",
    "які",
    "куди",
    "звідки",
];

/// Parses a singing pitch specification in Hz (`"220hz"`, `"440"`) or scientific pitch
/// notation (`"c3"`, `"f#3"`, `"bb3"`, `"a3"`, `"c4"`, `"c5"`), returning the frequency in Hz.
#[must_use]
pub fn parse_pitch_spec_hz(spec: &str) -> Option<f32> {
    let s = spec.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }

    // Numeric Hz form: "220hz", "220.5hz", or bare "220".
    if let Some(hz_str) = s.strip_suffix("hz") {
        let hz = hz_str.trim().parse::<f32>().ok()?;
        return (hz.is_finite() && (45.0..=1200.0).contains(&hz)).then_some(hz);
    }
    if s.as_bytes()[0].is_ascii_digit() {
        let hz = s.parse::<f32>().ok()?;
        return (hz.is_finite() && (45.0..=1200.0).contains(&hz)).then_some(hz);
    }

    // Musical note form: [a-g][#|b]?[1-6], e.g. "c3", "a3", "f#4", "bb3", "c5".
    let bytes = s.as_bytes();
    let base_semi: i32 = match bytes[0] {
        b'c' => 0,
        b'd' => 2,
        b'e' => 4,
        b'f' => 5,
        b'g' => 7,
        b'a' => 9,
        b'b' => 11,
        _ => return None,
    };
    let (accidental, oct_idx): (i32, usize) = match bytes.get(1).copied() {
        Some(b'#') => (1, 2),
        Some(b'b') => (-1, 2),
        _ => (0, 1),
    };
    let octave_str = s.get(oct_idx..)?;
    if octave_str.is_empty() {
        return None;
    }
    let octave = octave_str.parse::<i32>().ok()?;
    if !(1..=6).contains(&octave) {
        return None;
    }
    let midi = (octave + 1) * 12 + base_semi + accidental;
    let hz = 440.0 * 2.0_f32.powf(((midi - 69) as f32) / 12.0);
    (hz.is_finite() && (45.0..=1200.0).contains(&hz)).then_some(hz)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutoKind {
    Oq,
    Sq,
    TiltDb,
    F0Hz,
    PitchShiftSt,
    Larynx,
    Twang,
    Rate,
    Tension,
    Nasality,
}

#[derive(Debug, Clone, Copy)]
enum SavedAutoValue {
    Opt(Option<f32>),
    Scalar(f32),
}

const EXPLICIT_EFFORT: u16 = 1 << 0;
const EXPLICIT_LARYNX: u16 = 1 << 1;
const EXPLICIT_TWANG: u16 = 1 << 2;
const EXPLICIT_TENSION: u16 = 1 << 3;
const EXPLICIT_RATE: u16 = 1 << 4;
const VOICE_EXPLICIT_MASK: u16 = EXPLICIT_TENSION | EXPLICIT_LARYNX | EXPLICIT_TWANG;
const EMOTION_EXPLICIT_MASK: u16 = EXPLICIT_EFFORT | EXPLICIT_LARYNX | EXPLICIT_TWANG;

const fn auto_explicit_flag(kind: AutoKind) -> u16 {
    match kind {
        AutoKind::Larynx => EXPLICIT_LARYNX,
        AutoKind::Twang => EXPLICIT_TWANG,
        AutoKind::Rate => EXPLICIT_RATE,
        AutoKind::Tension => EXPLICIT_TENSION,
        AutoKind::Oq
        | AutoKind::Sq
        | AutoKind::TiltDb
        | AutoKind::F0Hz
        | AutoKind::PitchShiftSt
        | AutoKind::Nasality => 0,
    }
}

#[derive(Debug, Clone, Copy)]
struct SavedVoiceState {
    register_tension: f32,
    oq: Option<f32>,
    tilt_db: Option<f32>,
    twang: f32,
    larynx_height: f32,
    false_fold_engagement: f32,
    f0_shift_st: f32,
    explicit_mask: u16,
}

impl SavedVoiceState {
    const fn capture(director: &EventDirectorMod, explicit_mask: u16) -> Self {
        Self {
            register_tension: director.register_tension,
            oq: director.oq,
            tilt_db: director.tilt_db,
            twang: director.twang,
            larynx_height: director.larynx_height,
            false_fold_engagement: director.false_fold_engagement,
            f0_shift_st: director.f0_shift_st,
            explicit_mask: explicit_mask & VOICE_EXPLICIT_MASK,
        }
    }

    const fn restore(self, director: &mut EventDirectorMod, explicit_mask: &mut u16) {
        director.register_tension = self.register_tension;
        director.oq = self.oq;
        director.tilt_db = self.tilt_db;
        director.twang = self.twang;
        director.larynx_height = self.larynx_height;
        director.false_fold_engagement = self.false_fold_engagement;
        director.f0_shift_st = self.f0_shift_st;
        *explicit_mask = (*explicit_mask & !VOICE_EXPLICIT_MASK) | self.explicit_mask;
    }

    const fn reset_neutral(director: &mut EventDirectorMod, explicit_mask: &mut u16) {
        director.register_tension = 0.0;
        director.oq = None;
        director.tilt_db = None;
        director.twang = 0.0;
        director.larynx_height = 0.0;
        director.false_fold_engagement = 0.0;
        director.f0_shift_st = 0.0;
        *explicit_mask &= !VOICE_EXPLICIT_MASK;
    }
}

#[derive(Debug, Clone)]
struct AutomationSpan {
    start_event_idx: usize,
    kind: AutoKind,
    knots: Vec<f32>,
    saved_prev: SavedAutoValue,
    saved_explicit: bool,
}

struct TagParserState {
    whisper_mode: bool,
    emotion_whisper: bool,
    force_stress_next: bool,
    director: EventDirectorMod,
    open_spans: Vec<AutomationSpan>,
    saved_voice: Option<SavedVoiceState>,
    explicit_mask: u16,
}

fn parse_finite_f32(val: &str) -> Option<f32> {
    let parsed = val.trim().parse::<f32>().ok()?;
    parsed.is_finite().then_some(parsed)
}

fn parse_knots(val: &str, parse_elem: impl Fn(&str) -> Option<f32>) -> Option<Vec<f32>> {
    let mut knots = Vec::new();
    for piece in val.split("->") {
        let v = parse_elem(piece.trim())?;
        knots.push(v);
    }
    (!knots.is_empty()).then_some(knots)
}

fn eval_knots(knots: &[f32], u: f32) -> f32 {
    let Some(&first) = knots.first() else {
        return 0.0;
    };
    if knots.len() == 1 {
        return first;
    }
    let u = u.clamp(0.0, 1.0);
    let scaled = u * ((knots.len() - 1) as f32);
    let seg = (scaled.floor() as usize).min(knots.len() - 2);
    let frac = (scaled - (seg as f32)).clamp(0.0, 1.0);
    knots[seg] + (knots[seg + 1] - knots[seg]) * frac
}

const fn get_auto_value(director: &EventDirectorMod, kind: AutoKind) -> SavedAutoValue {
    match kind {
        AutoKind::Oq => SavedAutoValue::Opt(director.oq),
        AutoKind::Sq => SavedAutoValue::Opt(director.sq),
        AutoKind::TiltDb => SavedAutoValue::Opt(director.tilt_db),
        AutoKind::F0Hz => SavedAutoValue::Opt(director.sing_f0_hz),
        AutoKind::PitchShiftSt => SavedAutoValue::Scalar(director.f0_shift_st),
        AutoKind::Larynx => SavedAutoValue::Scalar(director.larynx_height),
        AutoKind::Twang => SavedAutoValue::Scalar(director.twang),
        AutoKind::Rate => SavedAutoValue::Scalar(director.rate_scale),
        AutoKind::Tension => SavedAutoValue::Scalar(director.register_tension),
        AutoKind::Nasality => SavedAutoValue::Scalar(director.nasality),
    }
}

const fn restore_auto_value(
    director: &mut EventDirectorMod,
    kind: AutoKind,
    saved: SavedAutoValue,
) {
    match (kind, saved) {
        (AutoKind::Oq, SavedAutoValue::Opt(v)) => director.oq = v,
        (AutoKind::Sq, SavedAutoValue::Opt(v)) => director.sq = v,
        (AutoKind::TiltDb, SavedAutoValue::Opt(v)) => director.tilt_db = v,
        (AutoKind::F0Hz, SavedAutoValue::Opt(v)) => director.sing_f0_hz = v,
        (AutoKind::PitchShiftSt, SavedAutoValue::Scalar(v)) => director.f0_shift_st = v,
        (AutoKind::Larynx, SavedAutoValue::Scalar(v)) => director.larynx_height = v,
        (AutoKind::Twang, SavedAutoValue::Scalar(v)) => director.twang = v,
        (AutoKind::Rate, SavedAutoValue::Scalar(v)) => director.rate_scale = v,
        (AutoKind::Tension, SavedAutoValue::Scalar(v)) => director.register_tension = v,
        (AutoKind::Nasality, SavedAutoValue::Scalar(v)) => director.nasality = v,
        _ => {}
    }
}

const fn reset_auto_neutral(director: &mut EventDirectorMod, kind: AutoKind) {
    match kind {
        AutoKind::Oq => director.oq = None,
        AutoKind::Sq => director.sq = None,
        AutoKind::TiltDb => director.tilt_db = None,
        AutoKind::F0Hz => director.sing_f0_hz = None,
        AutoKind::PitchShiftSt => director.f0_shift_st = 0.0,
        AutoKind::Larynx => director.larynx_height = 0.0,
        AutoKind::Twang => director.twang = 0.0,
        AutoKind::Rate => director.rate_scale = 1.0,
        AutoKind::Tension => director.register_tension = 0.0,
        AutoKind::Nasality => director.nasality = 0.0,
    }
}

const fn apply_auto_scalar(director: &mut EventDirectorMod, kind: AutoKind, val: f32) {
    match kind {
        AutoKind::Oq => director.oq = Some(val),
        AutoKind::Sq => director.sq = Some(val),
        AutoKind::TiltDb => director.tilt_db = Some(val),
        AutoKind::F0Hz => director.sing_f0_hz = Some(val),
        AutoKind::PitchShiftSt => director.f0_shift_st = val,
        AutoKind::Larynx => director.larynx_height = val,
        AutoKind::Twang => director.twang = val,
        AutoKind::Rate => director.rate_scale = val,
        AutoKind::Tension => director.register_tension = val,
        AutoKind::Nasality => director.nasality = val,
    }
}

fn apply_voice_quality_preset(
    name: &str,
    state: &mut TagParserState,
    events: &mut [PhonemeEvent],
) -> bool {
    let _ = close_open_span(AutoKind::Tension, state, events);
    match name {
        "modal" | "neutral" | "normal" | "default" => {
            if let Some(saved) = state.saved_voice.take() {
                saved.restore(&mut state.director, &mut state.explicit_mask);
            } else {
                SavedVoiceState::reset_neutral(&mut state.director, &mut state.explicit_mask);
            }
            true
        }
        "breathy" | "pressed" | "tense" | "slack" | "creaky" | "fry" | "vocal-fry"
        | "vocal_fry" | "pharyngeal" | "pharyngealized" | "falsetto" => {
            if let Some(saved) = state.saved_voice {
                saved.restore(&mut state.director, &mut state.explicit_mask);
            } else {
                state.saved_voice = Some(SavedVoiceState::capture(
                    &state.director,
                    state.explicit_mask,
                ));
            }
            match name {
                "breathy" => {
                    state.director.register_tension = -0.65;
                    state.director.oq = Some(0.72);
                    state.director.tilt_db = Some(9.0);
                }
                "pressed" | "tense" => {
                    state.director.register_tension = 0.65;
                    state.director.oq = Some(0.42);
                    state.director.twang = 0.20;
                }
                "slack" => {
                    state.director.register_tension = -0.50;
                    state.director.oq = Some(0.66);
                    state.director.tilt_db = Some(6.0);
                }
                "creaky" | "fry" | "vocal-fry" | "vocal_fry" => {
                    state.director.register_tension = 0.35;
                    state.director.oq = Some(0.38);
                    state.director.false_fold_engagement = 0.35;
                }
                "pharyngeal" | "pharyngealized" => {
                    state.director.register_tension = 0.55;
                    state.director.larynx_height = -0.30;
                    state.director.twang = 0.35;
                }
                "falsetto" => {
                    state.director.register_tension = -0.45;
                    state.director.oq = Some(0.76);
                    state.director.tilt_db = Some(11.0);
                    state.director.f0_shift_st = 7.0;
                }
                _ => {}
            }
            state.explicit_mask |= VOICE_EXPLICIT_MASK;
            true
        }
        _ => false,
    }
}

fn apply_automation_span(span: &AutomationSpan, end_event_idx: usize, events: &mut [PhonemeEvent]) {
    let end = end_event_idx.min(events.len());
    if span.start_event_idx >= end {
        return;
    }
    let speech_indices: Vec<usize> = (span.start_event_idx..end)
        .filter(|&i| {
            let ev = &events[i];
            ev.director.vocal_kind == VocalEventKind::Speech
                && !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
        })
        .collect();
    let count = speech_indices.len();
    for (k, &ev_idx) in speech_indices.iter().enumerate() {
        let u = if count <= 1 {
            0.5
        } else {
            (k as f32) / ((count - 1) as f32)
        };
        let value = eval_knots(&span.knots, u);
        apply_auto_scalar(&mut events[ev_idx].director, span.kind, value);
    }
}

fn close_open_span(
    kind: AutoKind,
    state: &mut TagParserState,
    events: &mut [PhonemeEvent],
) -> bool {
    let Some(pos) = state.open_spans.iter().rposition(|s| s.kind == kind) else {
        return false;
    };
    let span = state.open_spans.remove(pos);
    apply_automation_span(&span, events.len(), events);
    restore_auto_value(&mut state.director, kind, span.saved_prev);
    let flag = auto_explicit_flag(kind);
    if span.saved_explicit {
        state.explicit_mask |= flag;
    } else {
        state.explicit_mask &= !flag;
    }
    true
}

fn handle_auto_open(
    kind: AutoKind,
    knots: Vec<f32>,
    state: &mut TagParserState,
    events: &mut [PhonemeEvent],
) {
    let _ = close_open_span(kind, state, events);
    let flag = auto_explicit_flag(kind);
    if knots.len() == 1 {
        apply_auto_scalar(&mut state.director, kind, knots[0]);
        state.explicit_mask |= flag;
    } else {
        let saved_prev = get_auto_value(&state.director, kind);
        let saved_explicit = (state.explicit_mask & flag) != 0;
        apply_auto_scalar(&mut state.director, kind, knots[0]);
        state.explicit_mask |= flag;
        state.open_spans.push(AutomationSpan {
            start_event_idx: events.len(),
            kind,
            knots,
            saved_prev,
            saved_explicit,
        });
    }
}

fn handle_auto_close(kind: AutoKind, state: &mut TagParserState, events: &mut [PhonemeEvent]) {
    if !close_open_span(kind, state, events) {
        reset_auto_neutral(&mut state.director, kind);
        state.explicit_mask &= !auto_explicit_flag(kind);
    }
}

fn split_tokens_with_tags(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut iter = text.char_indices().peekable();
    while let Some(&(start, ch)) = iter.peek() {
        if ch.is_whitespace() {
            iter.next();
            continue;
        }
        if ch == '[' {
            let mut look = iter.clone();
            look.next();
            let mut close_end = None;
            for (idx, c) in look {
                if c == ']' {
                    close_end = Some(idx + c.len_utf8());
                    break;
                }
                if c == '[' || c == '\n' || c == '\r' {
                    break;
                }
            }
            if let Some(end) = close_end {
                out.push(&text[start..end]);
                while let Some(&(idx, _)) = iter.peek() {
                    if idx >= end {
                        break;
                    }
                    iter.next();
                }
                continue;
            }
        }
        let mut end = start;
        while let Some(&(idx, c)) = iter.peek() {
            if c.is_whitespace() || (idx > start && c == '[') {
                break;
            }
            end = idx + c.len_utf8();
            iter.next();
        }
        if end > start {
            out.push(&text[start..end]);
        }
    }
    out
}

/// Attempts to parse and apply a single bracketed tag (`[...]` lowercased).
/// Returns `true` if the tag was recognized and handled.
#[allow(clippy::too_many_lines)]
fn apply_inline_tag(tag: &str, state: &mut TagParserState, events: &mut Vec<PhonemeEvent>) -> bool {
    let emit_non_speech =
        |kind: VocalEventKind, dur: f32, dir: EventDirectorMod, evs: &mut Vec<PhonemeEvent>| {
            let mut ev = PhonemeEvent::non_speech(kind, dur);
            let mut d = dir;
            d.vocal_kind = kind;
            ev.director = d;
            evs.push(ev);
        };

    match tag {
        "[breath]" => {
            let mut d = state.director;
            d.vocal_kind = VocalEventKind::Speech;
            d.sing_f0_hz = None;
            events.push(PhonemeEvent::new(Phoneme::Breath, 0.0).with_director(d));
            return true;
        }
        "[stress]" => {
            state.force_stress_next = true;
            return true;
        }
        "[whisper]" => {
            state.whisper_mode = true;
            return true;
        }
        "[/whisper]" => {
            state.whisper_mode = false;
            return true;
        }
        "[/sing]" | "[/f0]" => {
            handle_auto_close(AutoKind::F0Hz, state, events);
            return true;
        }
        "[/oq]" => {
            handle_auto_close(AutoKind::Oq, state, events);
            return true;
        }
        "[/sq]" => {
            handle_auto_close(AutoKind::Sq, state, events);
            return true;
        }
        "[/tl]" | "[/tilt]" => {
            handle_auto_close(AutoKind::TiltDb, state, events);
            return true;
        }
        "[/pitch]" | "[/f0-shift]" | "[/f0_shift]" => {
            handle_auto_close(AutoKind::PitchShiftSt, state, events);
            return true;
        }
        "[/larynx]" => {
            handle_auto_close(AutoKind::Larynx, state, events);
            return true;
        }
        "[/twang]" => {
            handle_auto_close(AutoKind::Twang, state, events);
            return true;
        }
        "[/rate]" => {
            handle_auto_close(AutoKind::Rate, state, events);
            return true;
        }
        "[/tension]" => {
            handle_auto_close(AutoKind::Tension, state, events);
            return true;
        }
        "[/nasality]" => {
            handle_auto_close(AutoKind::Nasality, state, events);
            return true;
        }
        "[/voice]" => {
            let _ = close_open_span(AutoKind::Tension, state, events);
            if let Some(saved) = state.saved_voice.take() {
                saved.restore(&mut state.director, &mut state.explicit_mask);
            } else {
                SavedVoiceState::reset_neutral(&mut state.director, &mut state.explicit_mask);
            }
            return true;
        }
        "[focus]" => {
            state.director.focus_boost = 1.0;
            return true;
        }
        "[/focus]" => {
            state.director.focus_boost = 0.0;
            return true;
        }
        "[/gas]" => {
            state.director.gas_override = None;
            return true;
        }
        "[/material]" => {
            state.director.wall_material = None;
            return true;
        }
        "[/accent]" => {
            state.director.accent_code = None;
            return true;
        }
        "[cold]" => {
            state.director.congestion = 0.85;
            return true;
        }
        "[/cold]" => {
            state.director.congestion = 0.0;
            return true;
        }
        "[clenched]" => {
            state.director.jaw_clench = 0.80;
            return true;
        }
        "[/clenched]" => {
            state.director.jaw_clench = 0.0;
            return true;
        }
        "[dry]" => {
            state.director.hydration = 0.15;
            return true;
        }
        "[/dry]" => {
            state.director.hydration = 0.8;
            return true;
        }
        "[sigh]" => {
            emit_non_speech(VocalEventKind::Sigh, 0.42, state.director, events);
            return true;
        }
        "[laugh]" => {
            emit_non_speech(VocalEventKind::Laugh, 0.42, state.director, events);
            return true;
        }
        "[grunt]" => {
            emit_non_speech(VocalEventKind::Grunt, 0.22, state.director, events);
            return true;
        }
        "[throat-clear]" | "[throat_clear]" | "[clear-throat]" | "[clear_throat]" => {
            emit_non_speech(VocalEventKind::ThroatClear, 0.30, state.director, events);
            return true;
        }
        "[/emotion]" => {
            let _ = close_open_span(AutoKind::Twang, state, events);
            let _ = close_open_span(AutoKind::Larynx, state, events);
            state.director.apply_emotion(EventDirectorMod::neutral());
            state.emotion_whisper = false;
            state.explicit_mask &= !EMOTION_EXPLICIT_MASK;
            return true;
        }
        "[gasp]" => {
            emit_non_speech(VocalEventKind::Gasp, 0.24, state.director, events);
            return true;
        }
        _ => {}
    }

    let Some(inner) = tag.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    let Some((key, val)) = inner.split_once(':') else {
        return false;
    };
    let key = key.trim();
    let val = val.trim();

    match key {
        "pause" => {
            if let Some(ms_str) = val.strip_suffix("ms")
                && let Some(ms) = parse_finite_f32(ms_str)
            {
                let dur = (ms / 1000.0).clamp(0.02, 3.0);
                events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, dur));
                return true;
            }
        }
        "voice" => {
            if apply_voice_quality_preset(val, state, events) {
                return true;
            }
        }
        "tension" => {
            if let Some(knots) =
                parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(-1.0, 1.0)))
            {
                handle_auto_open(AutoKind::Tension, knots, state, events);
                return true;
            }
        }
        "nasality" => {
            if let Some(knots) =
                parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(-0.5, 0.5)))
            {
                handle_auto_open(AutoKind::Nasality, knots, state, events);
                return true;
            }
        }
        "focus" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.focus_boost = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "emotion" => {
            if let Some(preset) = EventDirectorMod::from_emotion_name(val) {
                let _ = close_open_span(AutoKind::Twang, state, events);
                let _ = close_open_span(AutoKind::Larynx, state, events);
                state.director.apply_emotion(preset);
                state.emotion_whisper = matches!(
                    val,
                    "whisper" | "intimate-whisper" | "intimate_whisper" | "intimate"
                );
                if matches!(val, "neutral" | "normal" | "default" | "none") {
                    state.explicit_mask &= !EMOTION_EXPLICIT_MASK;
                } else {
                    state.explicit_mask |= EMOTION_EXPLICIT_MASK;
                }
                return true;
            }
        }
        "oq" => {
            if let Some(knots) =
                parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(0.25, 0.88)))
            {
                handle_auto_open(AutoKind::Oq, knots, state, events);
                return true;
            }
        }
        "sq" => {
            if let Some(knots) =
                parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(1.0, 5.0)))
            {
                handle_auto_open(AutoKind::Sq, knots, state, events);
                return true;
            }
        }
        "tl" | "tilt" => {
            if let Some(knots) = parse_knots(val, |s| {
                let num = s.strip_suffix("db").unwrap_or(s);
                parse_finite_f32(num).map(|v| v.clamp(0.0, 28.0))
            }) {
                handle_auto_open(AutoKind::TiltDb, knots, state, events);
                return true;
            }
        }
        "f0" => {
            if let Some(knots) = parse_knots(val, parse_pitch_spec_hz) {
                handle_auto_open(AutoKind::F0Hz, knots, state, events);
                return true;
            }
        }
        "rate" => {
            if let Some(knots) = parse_knots(val, |s| {
                let num = s.strip_suffix('x').unwrap_or(s);
                parse_finite_f32(num).map(|v| v.clamp(0.45, 2.0))
            }) {
                handle_auto_open(AutoKind::Rate, knots, state, events);
                return true;
            }
        }
        "twang" => {
            if let Some(knots) =
                parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(-0.5, 1.0)))
            {
                handle_auto_open(AutoKind::Twang, knots, state, events);
                return true;
            }
        }
        "larynx" => {
            if let Some(knots) =
                parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(-1.0, 1.0)))
            {
                handle_auto_open(AutoKind::Larynx, knots, state, events);
                return true;
            }
        }
        "effort" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.effort = v.clamp(0.0, 1.0);
                state.explicit_mask |= EXPLICIT_EFFORT;
                return true;
            }
        }
        "tremor" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.tremor = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "vibrato" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.vibrato_depth = v.clamp(0.0, 1.5);
                return true;
            }
        }
        "smile" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.smile = v.clamp(-1.0, 1.0);
                return true;
            }
        }
        "precision" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.precision = v.clamp(0.4, 1.6);
                return true;
            }
        }
        "exertion" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.exertion = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "distance" => {
            let num = val.strip_suffix('m').unwrap_or(val);
            if let Some(v) = parse_finite_f32(num) {
                state.director.mic_distance_m = v.clamp(0.05, 20.0);
                return true;
            }
        }
        "angle" => {
            let num = val
                .strip_suffix("deg")
                .or_else(|| val.strip_suffix('°'))
                .unwrap_or(val);
            if let Some(v) = parse_finite_f32(num) {
                state.director.head_angle_deg = v.clamp(-180.0, 180.0);
                return true;
            }
        }
        "sing" => {
            if let Some(hz) = parse_pitch_spec_hz(val) {
                let _ = close_open_span(AutoKind::F0Hz, state, events);
                state.director.sing_f0_hz = Some(hz);
                return true;
            }
        }
        "gas" => {
            if let Some(gas) = GasMedium::from_name(val) {
                state.director.gas_override = Some(gas);
                return true;
            }
        }
        "material" => {
            if let Some(mat) = WallMaterial::from_name(val) {
                state.director.wall_material = Some(mat);
                return true;
            }
        }
        "congestion" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.congestion = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "clench" | "jaw-clench" | "jaw_clench" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.jaw_clench = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "hydration" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.hydration = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "bpm" | "heart-rate" | "heart_rate" => {
            let num = val.strip_suffix("bpm").unwrap_or(val);
            if let Some(v) = parse_finite_f32(num) {
                state.director.heart_rate_bpm = v.clamp(45.0, 200.0);
                return true;
            }
        }
        "adrenaline" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.adrenaline = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "accent" => {
            if let Some(code) = accent_code_from_name(val) {
                state.director.accent_code = Some(code);
                return true;
            }
        }
        "self-voice" | "selfvoice" | "self_voice" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.self_voice_mix = v.clamp(0.0, 1.0);
                return true;
            }
        }
        "azimuth" => {
            let num = val
                .strip_suffix("deg")
                .or_else(|| val.strip_suffix('°'))
                .unwrap_or(val);
            if let Some(v) = parse_finite_f32(num) {
                state.director.azimuth_deg = v.clamp(-180.0, 180.0);
                return true;
            }
        }
        "pitch" | "f0-shift" | "f0_shift" => {
            if let Some(knots) = parse_knots(val, |s| {
                let num = s.strip_suffix("st").unwrap_or(s);
                parse_finite_f32(num).map(|v| v.clamp(-24.0, 24.0))
            }) {
                handle_auto_open(AutoKind::PitchShiftSt, knots, state, events);
                return true;
            }
        }
        _ => {}
    }

    false
}

fn is_closing_state_tag(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "[/whisper]"
            | "[/sing]"
            | "[/f0]"
            | "[/oq]"
            | "[/sq]"
            | "[/tl]"
            | "[/tilt]"
            | "[/pitch]"
            | "[/f0-shift]"
            | "[/f0_shift]"
            | "[/larynx]"
            | "[/twang]"
            | "[/rate]"
            | "[/tension]"
            | "[/nasality]"
            | "[/voice]"
            | "[/focus]"
            | "[/emotion]"
            | "[/gas]"
            | "[/material]"
            | "[/accent]"
            | "[/cold]"
            | "[/clenched]"
            | "[/dry]"
    )
}

fn is_barrier_inline_tag(tag_lower: &str) -> bool {
    matches!(
        tag_lower,
        "[breath]"
            | "[sigh]"
            | "[laugh]"
            | "[grunt]"
            | "[throat-clear]"
            | "[throat_clear]"
            | "[clear-throat]"
            | "[clear_throat]"
            | "[gasp]"
    ) || tag_lower.starts_with("[pause:")
}

fn is_recognized_inline_tag(tag_lower: &str) -> bool {
    let mut probe_state = TagParserState {
        whisper_mode: false,
        emotion_whisper: false,
        force_stress_next: false,
        director: EventDirectorMod::neutral(),
        open_spans: Vec::new(),
        saved_voice: None,
        explicit_mask: 0,
    };
    let mut probe_events = Vec::new();
    apply_inline_tag(tag_lower, &mut probe_state, &mut probe_events)
}

fn is_syntactic_boundary_trigger(word: &str) -> bool {
    matches!(
        word,
        "but"
            | "because"
            | "while"
            | "although"
            | "though"
            | "which"
            | "where"
            | "when"
            | "until"
            | "unless"
            | "however"
            | "whereas"
            | "before"
            | "after"
            | "since"
            | "whether"
            | "whenever"
            | "wherever"
            | "without"
            | "despite"
            | "instead"
    )
}

/// Returns `true` when `word` is a participial `-ing` phrase head (e.g., *"moving through..."*,
/// *"carrying every..."*) suitable for natural intermediate-phrase chunking inside long
/// unpunctuated sentences, excluding common non-participial `-ing` nouns/adjectives.
fn is_participial_phrase_head(word: &str) -> bool {
    word.len() >= 6
        && word.ends_with("ing")
        && !matches!(
            word,
            "morning"
                | "evening"
                | "nothing"
                | "something"
                | "anything"
                | "everything"
                | "building"
                | "feeling"
                | "meaning"
                | "meeting"
                | "spring"
                | "string"
                | "ceiling"
                | "darling"
                | "wedding"
                | "warning"
                | "lightning"
        )
}

enum ParsedToken<'a> {
    Tag {
        tag_lower: String,
        is_barrier: bool,
        trailing_punct: Option<char>,
    },
    Word {
        raw: &'a str,
        clean: String,
        nlp_key: String,
        is_num_continuation: bool,
        trailing_punct: Option<char>,
    },
    PunctOnly(char),
}

const ONES_WORDS: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS_WORDS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

const ORDINAL_ONES_WORDS: [&str; 20] = [
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
];

const ORDINAL_TENS_WORDS: [&str; 10] = [
    "",
    "",
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
];

fn push_cardinal_under_1000(n: u16, out: &mut Vec<&'static str>) {
    let hundreds = n / 100;
    let rem = n % 100;
    if hundreds > 0 {
        out.push(ONES_WORDS[usize::from(hundreds)]);
        out.push("hundred");
        if rem == 0 {
            return;
        }
    }
    if rem < 20 {
        out.push(ONES_WORDS[usize::from(rem)]);
    } else {
        out.push(TENS_WORDS[usize::from(rem / 10)]);
        let ones = rem % 10;
        if ones > 0 {
            out.push(ONES_WORDS[usize::from(ones)]);
        }
    }
}

fn push_cardinal(n: u16, allow_year_style: bool, out: &mut Vec<&'static str>) {
    if n < 1000 {
        push_cardinal_under_1000(n, out);
        return;
    }
    if allow_year_style && ((1100..=1999).contains(&n) || (2010..=2099).contains(&n)) {
        let hi = n / 100;
        let lo = n % 100;
        push_cardinal_under_1000(hi, out);
        if lo == 0 {
            out.push("hundred");
        } else if lo < 10 {
            out.push("oh");
            out.push(ONES_WORDS[usize::from(lo)]);
        } else {
            push_cardinal_under_1000(lo, out);
        }
        return;
    }
    let thousands = n / 1000;
    let rem = n % 1000;
    out.push(ONES_WORDS[usize::from(thousands)]);
    out.push("thousand");
    if rem > 0 {
        push_cardinal_under_1000(rem, out);
    }
}

fn push_ordinal_under_1000(n: u16, out: &mut Vec<&'static str>) {
    let hundreds = n / 100;
    let rem = n % 100;
    if hundreds > 0 {
        out.push(ONES_WORDS[usize::from(hundreds)]);
        if rem == 0 {
            out.push("hundredth");
            return;
        }
        out.push("hundred");
    }
    if rem < 20 {
        out.push(ORDINAL_ONES_WORDS[usize::from(rem)]);
    } else {
        let tens = rem / 10;
        let ones = rem % 10;
        if ones == 0 {
            out.push(ORDINAL_TENS_WORDS[usize::from(tens)]);
        } else {
            out.push(TENS_WORDS[usize::from(tens)]);
            out.push(ORDINAL_ONES_WORDS[usize::from(ones)]);
        }
    }
}

fn push_ordinal(n: u16, out: &mut Vec<&'static str>) {
    if n < 1000 {
        push_ordinal_under_1000(n, out);
        return;
    }
    let thousands = n / 1000;
    let rem = n % 1000;
    out.push(ONES_WORDS[usize::from(thousands)]);
    if rem == 0 {
        out.push("thousandth");
    } else {
        out.push("thousand");
        push_ordinal_under_1000(rem, out);
    }
}

const fn expected_ordinal_suffix(n: u16) -> &'static str {
    let last_two = n % 100;
    if matches!(last_two, 11..=13) {
        return "th";
    }
    match n % 10 {
        1 => "st",
        2 => "nd",
        3 => "rd",
        _ => "th",
    }
}

/// Expands integer tokens `0..=9999` (including years like `1995`/`2026` and comma-grouped
/// thousands like `1,500`) and English ordinals (`1st`, `2nd`, `3rd`, `4th..=9999th`) into
/// spoken lowercase English words before lexicon lookup.
fn expand_numeric_token(token: &str) -> Option<Vec<&'static str>> {
    let lower = token.to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }

    for suffix in ["st", "nd", "rd", "th"] {
        if let Some(digits) = lower.strip_suffix(suffix)
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = digits.parse::<u16>()
            && (1..=9999).contains(&n)
            && expected_ordinal_suffix(n) == suffix
        {
            let mut out = Vec::with_capacity(4);
            push_ordinal(n, &mut out);
            return Some(out);
        }
    }

    let bytes = lower.as_bytes();
    if bytes.len() == 5
        && bytes[1] == b','
        && bytes[0].is_ascii_digit()
        && bytes[2..].iter().all(u8::is_ascii_digit)
    {
        let compact = format!("{}{}", &lower[..1], &lower[2..]);
        if let Ok(n) = compact.parse::<u16>()
            && (1000..=9999).contains(&n)
        {
            let mut out = Vec::with_capacity(5);
            push_cardinal(n, false, &mut out);
            return Some(out);
        }
    }

    if bytes.iter().all(u8::is_ascii_digit)
        && let Ok(n) = lower.parse::<u16>()
        && n <= 9999
    {
        let mut out = Vec::with_capacity(5);
        push_cardinal(n, true, &mut out);
        return Some(out);
    }

    None
}

#[inline]
const fn is_cyrillic_letter(ch: char) -> bool {
    matches!(ch, '\u{0400}'..='\u{045F}' | '\u{0490}' | '\u{0491}')
}

#[inline]
const fn is_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || is_cyrillic_letter(ch)
}

fn strip_token_affixes(raw: &str) -> (&str, Option<char>) {
    let mut trailing_punct = None;
    let mut end = raw.len();
    for (idx, ch) in raw.char_indices().rev() {
        if is_word_char(ch) {
            end = idx + ch.len_utf8();
            break;
        }
        if trailing_punct.is_none() && matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | '\u{2014}')
        {
            trailing_punct = Some(ch);
        }
        end = idx;
    }
    let trimmed_end = &raw[..end];
    let start = trimmed_end
        .char_indices()
        .find(|&(_, ch)| is_word_char(ch))
        .map_or(trimmed_end.len(), |(idx, _)| idx);
    (&trimmed_end[start..], trailing_punct)
}

fn split_em_dash_segments(raw: &str) -> Vec<&str> {
    if !raw.contains('\u{2014}') && !raw.contains("--") {
        return vec![raw];
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if raw[i..].starts_with('\u{2014}') {
            parts.push(&raw[start..i]);
            i += '\u{2014}'.len_utf8();
            start = i;
        } else if bytes[i] == b'-' && bytes.get(i + 1) == Some(&b'-') {
            parts.push(&raw[start..i]);
            while i < bytes.len() && bytes[i] == b'-' {
                i += 1;
            }
            start = i;
        } else if let Some(ch) = raw[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    parts.push(&raw[start..]);
    parts
}

fn clean_word_piece(piece: &str) -> String {
    let mut clean = String::with_capacity(piece.len());
    for ch in piece.chars() {
        if ch.is_ascii_alphabetic() {
            clean.push(ch.to_ascii_lowercase());
        } else if is_cyrillic_letter(ch) {
            for lower in ch.to_lowercase() {
                clean.push(lower);
            }
        } else if matches!(ch, '\'' | '\u{2019}' | '\u{02BC}') {
            clean.push('\'');
        }
    }
    clean.trim_matches('\'').to_string()
}

fn parse_token_stream<'a>(tokens: &[&'a str]) -> Vec<ParsedToken<'a>> {
    let mut out = Vec::with_capacity(tokens.len());
    for &raw_token in tokens {
        if raw_token.starts_with('[')
            && let Some(close_idx) = raw_token.find(']')
        {
            let tag_str = raw_token[..=close_idx].to_ascii_lowercase();
            let after_tag = &raw_token[close_idx + 1..];
            if is_recognized_inline_tag(&tag_str) {
                let mut trailing_punct = None;
                for ch in after_tag.chars() {
                    if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | '\u{2014}') {
                        trailing_punct = Some(ch);
                    }
                }
                let is_barrier = is_barrier_inline_tag(&tag_str);
                out.push(ParsedToken::Tag {
                    tag_lower: tag_str,
                    is_barrier,
                    trailing_punct,
                });
                continue;
            }
        }

        if matches!(raw_token, "-" | "--" | "---" | "\u{2013}" | "\u{2014}") {
            out.push(ParsedToken::PunctOnly('\u{2014}'));
            continue;
        }

        let dash_segs = split_em_dash_segments(raw_token);
        let seg_count = dash_segs.len();
        for (seg_idx, seg) in dash_segs.into_iter().enumerate() {
            let dash_after_seg = seg_idx + 1 < seg_count;
            let (core, seg_punct) = strip_token_affixes(seg);
            let effective_punct = seg_punct.or_else(|| dash_after_seg.then_some('\u{2014}'));
            let mut expanded: Vec<(&'a str, String, String, bool)> = Vec::new();
            for piece in core.split(['-', '\u{2013}']) {
                if piece.is_empty() {
                    continue;
                }
                if let Some(num_words) = expand_numeric_token(piece) {
                    let nlp_key = piece.to_ascii_lowercase();
                    for (num_idx, word) in num_words.into_iter().enumerate() {
                        expanded.push((word, word.to_string(), nlp_key.clone(), num_idx > 0));
                    }
                } else {
                    let clean = clean_word_piece(piece);
                    if !clean.is_empty() {
                        let nlp_key = clean.clone();
                        expanded.push((piece, clean, nlp_key, false));
                    }
                }
            }

            if expanded.is_empty() {
                if let Some(p) = effective_punct {
                    out.push(ParsedToken::PunctOnly(p));
                }
            } else {
                let last_idx = expanded.len() - 1;
                for (i, (piece_raw, piece_clean, nlp_key, is_num_continuation)) in
                    expanded.into_iter().enumerate()
                {
                    out.push(ParsedToken::Word {
                        raw: piece_raw,
                        clean: piece_clean,
                        nlp_key,
                        is_num_continuation,
                        trailing_punct: if i == last_idx { effective_punct } else { None },
                    });
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NextClauseBreak {
    None,
    ExplicitBreath,
    ExplicitPause,
}

fn inspect_next_clause_break(parsed: &[ParsedToken<'_>], start_idx: usize) -> NextClauseBreak {
    for tok in &parsed[start_idx..] {
        match tok {
            ParsedToken::Tag { tag_lower, .. } => {
                if tag_lower.starts_with("[pause:") {
                    return NextClauseBreak::ExplicitPause;
                }
                if matches!(tag_lower.as_str(), "[breath]" | "[gasp]" | "[sigh]") {
                    return NextClauseBreak::ExplicitBreath;
                }
            }
            ParsedToken::Word { .. } => return NextClauseBreak::None,
            ParsedToken::PunctOnly(_) => {}
        }
    }
    NextClauseBreak::None
}

fn next_word_in_clause(parsed: &[ParsedToken<'_>], cur_idx: usize) -> Option<usize> {
    for (offset, tok) in parsed[cur_idx + 1..].iter().enumerate() {
        match tok {
            ParsedToken::Word { .. } => return Some(cur_idx + 1 + offset),
            ParsedToken::PunctOnly(_) => return None,
            ParsedToken::Tag {
                is_barrier,
                trailing_punct,
                ..
            } => {
                if *is_barrier || trailing_punct.is_some() {
                    return None;
                }
            }
        }
    }
    None
}

fn count_words_after_in_clause(parsed: &[ParsedToken<'_>], cur_idx: usize) -> usize {
    let mut count = 0usize;
    for tok in &parsed[cur_idx + 1..] {
        match tok {
            ParsedToken::Word { trailing_punct, .. } => {
                count += 1;
                if trailing_punct.is_some() {
                    break;
                }
            }
            ParsedToken::PunctOnly(_) => break,
            ParsedToken::Tag {
                is_barrier,
                trailing_punct,
                ..
            } => {
                if *is_barrier || trailing_punct.is_some() {
                    break;
                }
            }
        }
    }
    count
}

fn resolve_function_word_form(
    word: &str,
    strong: bool,
    next_initial: Option<Phoneme>,
    next_is_content: bool,
) -> Option<(&'static [Phoneme], usize, Option<usize>)> {
    use Phoneme::{Ae, Ah, Aw, B, D, Dh, Ee, Er, F, H, K, M, N, Oo, R, Schwa, T, Uh, V, Y, Z};
    let next_is_vowel = next_initial.is_some_and(Phoneme::is_vowel);
    let next_is_cons = next_initial.is_some_and(|p| !p.is_vowel());

    match word {
        "the" => Some(if strong || next_is_vowel {
            (&[Dh, Ee], 0, None)
        } else {
            (&[Dh, Schwa], 0, None)
        }),
        "to" => Some(if strong || next_is_vowel {
            (&[T, Oo], 0, None)
        } else {
            (&[T, Schwa], 0, None)
        }),
        "for" => Some(if strong {
            (&[F, Aw, R], 0, None)
        } else {
            (&[F, Er], 0, None)
        }),
        "and" => Some(if strong {
            (&[Ae, N, D], 0, None)
        } else if next_is_vowel {
            (&[Schwa, N, D], 0, None)
        } else {
            (&[Schwa, N], 0, None)
        }),
        "of" => Some(if strong {
            (&[Uh, V], 0, None)
        } else {
            (&[Schwa, V], 0, None)
        }),
        "from" => Some(if strong {
            (&[F, R, Uh, M], 0, None)
        } else {
            (&[F, R, Schwa, M], 0, None)
        }),
        "but" => Some(if strong {
            (&[B, Uh, T], 0, None)
        } else {
            (&[B, Schwa, T], 0, None)
        }),
        "can" => Some(if strong {
            (&[K, Ae, N], 0, None)
        } else {
            (&[K, Schwa, N], 0, None)
        }),
        "at" => Some(if strong {
            (&[Ae, T], 0, None)
        } else {
            (&[Schwa, T], 0, None)
        }),
        "as" => Some(if strong {
            (&[Ae, Z], 0, None)
        } else {
            (&[Schwa, Z], 0, None)
        }),
        "that" => Some(if strong {
            (&[Dh, Ae, T], 0, None)
        } else {
            (&[Dh, Schwa, T], 0, None)
        }),
        "you" => Some(if !strong && next_is_cons {
            (&[Y, Schwa], 0, None)
        } else {
            (&[Y, Oo], 0, None)
        }),
        "are" => Some(if !strong && next_is_cons {
            (&[Er], 0, None)
        } else {
            (&[Ah, R], 0, None)
        }),
        "have" => Some(if !strong && next_is_content {
            (&[H, Schwa, V], 0, None)
        } else {
            (&[H, Ae, V], 0, None)
        }),
        _ => None,
    }
}

const fn diphthong_kind_for_pair(first: Phoneme, second: Phoneme) -> Option<DiphthongKind> {
    match (first, second) {
        (Phoneme::Ah, Phoneme::Ee) => Some(DiphthongKind::Ai),
        (Phoneme::Eh, Phoneme::Ee) => Some(DiphthongKind::Ei),
        (Phoneme::Oh, Phoneme::Uu) => Some(DiphthongKind::Ou),
        (Phoneme::Ah, Phoneme::Oo) => Some(DiphthongKind::Au),
        (Phoneme::Aw, Phoneme::Ee) => Some(DiphthongKind::Oi),
        _ => None,
    }
}

const fn map_discourse_melody(role: DiscourseRole) -> DiscourseMelody {
    match role {
        DiscourseRole::ListItem => DiscourseMelody::ListItem,
        DiscourseRole::ListFinal => DiscourseMelody::ListFinal,
        DiscourseRole::Parenthetical => DiscourseMelody::Parenthetical,
        DiscourseRole::TagQuestion => DiscourseMelody::TagQuestion,
        DiscourseRole::Vocative => DiscourseMelody::Vocative,
        DiscourseRole::ContrastTarget => DiscourseMelody::ContrastTarget,
        DiscourseRole::Normal
        | DiscourseRole::ContentFocus
        | DiscourseRole::ContrastPivot
        | DiscourseRole::CompoundHead
        | DiscourseRole::CompoundTail
        | DiscourseRole::PhrasalVerbHead
        | DiscourseRole::PhrasalParticle
        | DiscourseRole::GivenDeaccented => DiscourseMelody::Normal,
    }
}

/// Returns the starting vowel index of each syllable nucleus in `phonemes`, treating native
/// English diphthong pairs as a single syllable so heteronym stress shifts target exact
/// syllables even on words like *"`PROtest`"* vs. *"`proTEST`"*.
fn syllable_vowel_indices(phonemes: &[Phoneme]) -> Vec<usize> {
    let mut indices = Vec::new();
    let mut vowel_idx = 0usize;
    let mut i = 0usize;
    while i < phonemes.len() {
        if phonemes[i].is_vowel() {
            indices.push(vowel_idx);
            if i + 1 < phonemes.len()
                && diphthong_kind_for_pair(phonemes[i], phonemes[i + 1]).is_some()
            {
                vowel_idx += 2;
                i += 2;
                continue;
            }
            vowel_idx += 1;
        }
        i += 1;
    }
    indices
}

/// Aligns a spoken word token to its sequential [`TokenAnalysis`] using a bounded forward
/// lookahead cursor so numeric expansions (`"18"` -> `"eighteen"`, `"1995"` -> `"nineteen ninety
/// five"`) and hyphenated pieces stay strictly synchronized without drift.
fn align_nlp_token<'a>(
    discourse: &'a DiscourseAnalysis,
    nlp_cursor: &mut usize,
    nlp_key: &str,
    is_num_continuation: bool,
    last_num_tok: &mut Option<&'a TokenAnalysis>,
) -> Option<&'a TokenAnalysis> {
    if is_num_continuation {
        return *last_num_tok;
    }
    let tokens = &discourse.tokens;
    let search_end = (*nlp_cursor + 4).min(tokens.len());
    for (offset, tok) in tokens[*nlp_cursor..search_end].iter().enumerate() {
        if tok.word == nlp_key {
            *nlp_cursor += offset + 1;
            *last_num_tok = Some(tok);
            return Some(tok);
        }
    }
    *last_num_tok = None;
    None
}

/// Checks whether the current clause contains an explicit user `[focus]` or `[stress]` tag so
/// automatic NLP nuclear-focus elevation yields cleanly to explicit user focus placement.
fn clause_contains_explicit_focus(
    parsed: &[ParsedToken<'_>],
    start_idx: usize,
    focus_already_active: bool,
) -> bool {
    if focus_already_active {
        return true;
    }
    for tok in &parsed[start_idx..] {
        match tok {
            ParsedToken::Tag {
                tag_lower,
                is_barrier,
                trailing_punct,
            } => {
                if tag_lower == "[stress]"
                    || tag_lower == "[focus]"
                    || tag_lower.starts_with("[focus:")
                {
                    return true;
                }
                if *is_barrier || trailing_punct.is_some() {
                    break;
                }
            }
            ParsedToken::Word { trailing_punct, .. } => {
                if trailing_punct.is_some() {
                    break;
                }
            }
            ParsedToken::PunctOnly(_) => break,
        }
    }
    false
}

/// Computes cohesive word-level lexical stress combining explicit emphasis, function-word status,
/// repetition deaccenting, and symbolic NLP discourse roles & prominence.
fn compute_word_stress(
    is_emphatic: bool,
    is_function: bool,
    is_repeated: bool,
    nlp_tok: Option<&TokenAnalysis>,
) -> f32 {
    if is_emphatic {
        return 1.0;
    }
    if let Some(tok) = nlp_tok {
        if tok.role == DiscourseRole::PhrasalParticle {
            return (0.76 + (tok.prominence - 0.85).clamp(0.0, 0.50) * 0.36).clamp(0.76, 0.94);
        }
        if is_function {
            return if tok.role == DiscourseRole::ContrastPivot {
                0.28
            } else {
                0.15
            };
        }
        return match tok.role {
            DiscourseRole::ContrastTarget => {
                (0.90 + (tok.prominence - 1.20).clamp(0.0, 0.30) * 0.23).clamp(0.90, 0.97)
            }
            DiscourseRole::ContentFocus | DiscourseRole::ListFinal
                if tok.is_nuclear_focus && tok.prominence >= 1.12 =>
            {
                (0.88 + (tok.prominence - 1.12).clamp(0.0, 0.38) * 0.21).clamp(0.88, 0.96)
            }
            DiscourseRole::CompoundHead => {
                (0.88 + (tok.prominence - 0.95).clamp(0.0, 0.45) * 0.16).clamp(0.88, 0.95)
            }
            DiscourseRole::CompoundTail => {
                (0.64 + (tok.prominence - 0.60).clamp(-0.18, 0.20) * 0.45).clamp(0.56, 0.72)
            }
            DiscourseRole::PhrasalVerbHead => 0.72,
            DiscourseRole::Parenthetical => {
                (0.54 + (tok.prominence - 0.45).clamp(-0.15, 0.30) * 0.40).clamp(0.48, 0.66)
            }
            DiscourseRole::GivenDeaccented => 0.45,
            DiscourseRole::ListItem => 0.86,
            DiscourseRole::Normal
            | DiscourseRole::ContentFocus
            | DiscourseRole::ListFinal
            | DiscourseRole::ContrastPivot
            | DiscourseRole::TagQuestion
            | DiscourseRole::Vocative
            | DiscourseRole::PhrasalParticle => {
                if is_repeated {
                    0.45
                } else {
                    0.85
                }
            }
        };
    }
    if is_function {
        0.15
    } else if is_repeated {
        0.45
    } else {
        0.85
    }
}

/// Projects symbolic NLP discourse, prominence, and affective acting annotations onto a word's
/// [`EventDirectorMod`] non-destructively so explicit inline tags remain dominant and `tilt_db`
/// stays automatic (`None`) unless explicitly locked.
fn apply_nlp_to_director(
    director: &mut EventDirectorMod,
    tok: &TokenAnalysis,
    explicit_mask: u16,
    is_emphatic: bool,
    clause_has_explicit_focus: bool,
) {
    director.discourse_melody = map_discourse_melody(tok.role);
    let base_prom = tok.prominence.clamp(0.0, 1.5);
    director.prominence = if is_emphatic {
        base_prom.max(1.25)
    } else {
        base_prom
    };

    if !clause_has_explicit_focus && tok.is_nuclear_focus {
        let auto_focus = match tok.role {
            DiscourseRole::ContrastTarget => {
                Some((0.55 + (tok.prominence - 1.0).clamp(0.0, 0.50) * 0.60).clamp(0.55, 0.85))
            }
            DiscourseRole::ListFinal => {
                Some((0.32 + (tok.prominence - 1.0).clamp(0.0, 0.45) * 0.40).clamp(0.30, 0.50))
            }
            DiscourseRole::ContentFocus if tok.prominence >= 1.12 => {
                Some((0.30 + (tok.prominence - 1.12).clamp(0.0, 0.35) * 0.55).clamp(0.30, 0.50))
            }
            _ => None,
        };
        if let Some(boost) = auto_focus {
            director.focus_boost = director.focus_boost.max(boost);
        }
    }

    if (explicit_mask & EXPLICIT_EFFORT) == 0 {
        director.effort = (director.effort + tok.effort_delta).clamp(0.15, 0.92);
    }
    if (explicit_mask & EXPLICIT_LARYNX) == 0 {
        director.larynx_height = (director.larynx_height + tok.larynx_delta).clamp(-0.65, 0.65);
    }
    if (explicit_mask & EXPLICIT_TWANG) == 0 {
        director.twang = (director.twang + tok.twang_delta).clamp(-0.35, 0.55);
    }
    if (explicit_mask & EXPLICIT_RATE) == 0 {
        director.rate_scale = (director.rate_scale * tok.rate_mult).clamp(0.65, 1.45);
    }
    if (explicit_mask & EXPLICIT_TENSION) == 0 && tok.tilt_delta_db.abs() > 0.55 {
        let tension_delta = (-tok.tilt_delta_db * 0.08).clamp(-0.28, 0.28);
        director.register_tension = (director.register_tension + tension_delta).clamp(-0.65, 0.65);
    }
}

/// Converts one word's phonemes into [`PhonemeEvent`]s with 3-tier lexical stress and native
/// continuous diphthong coalescing (`Ai`, `Ei`, `Ou`, `Au`, `Oi`), guarded against cross-syllable
/// vowel hiatus.
fn build_word_events(
    phonemes: &[Phoneme],
    primary_vowel_idx: usize,
    secondary_vowel_idx: Option<usize>,
    word_stress: f32,
    speech_director: EventDirectorMod,
    is_unforced_function: bool,
    effective_whisper: bool,
) -> Vec<PhonemeEvent> {
    let vowel_stress = |v_idx: usize, ph: Phoneme| -> f32 {
        if v_idx == primary_vowel_idx {
            word_stress
        } else if secondary_vowel_idx == Some(v_idx) {
            word_stress * 0.62
        } else if ph == Phoneme::Schwa {
            word_stress * 0.30
        } else {
            word_stress * 0.35
        }
    };

    let mut word_events = Vec::with_capacity(phonemes.len());
    let mut vowel_idx = 0usize;
    let mut idx = 0usize;
    while idx < phonemes.len() {
        let ph = phonemes[idx];
        let mut ph_director = speech_director;
        ph_director.word_initial = idx == 0;
        ph_director.is_function_word = is_unforced_function;
        ph_director.diphthong = DiphthongKind::None;
        ph_director.is_syllabic = false;

        if ph.is_vowel() {
            let lead_stress = vowel_stress(vowel_idx, ph);
            let lead_is_primary = vowel_idx == primary_vowel_idx;
            let lead_is_secondary = secondary_vowel_idx == Some(vowel_idx);

            if let Some(&next_ph) = phonemes.get(idx + 1)
                && let Some(diph_kind) = diphthong_kind_for_pair(ph, next_ph)
            {
                let next_v_idx = vowel_idx + 1;
                let next_is_primary = next_v_idx == primary_vowel_idx;
                let next_is_secondary = secondary_vowel_idx == Some(next_v_idx);
                let is_hiatus = (next_is_primary && !lead_is_primary)
                    || (next_is_secondary && !lead_is_primary && !lead_is_secondary);
                if !is_hiatus {
                    let glide_stress = vowel_stress(next_v_idx, next_ph);
                    ph_director.diphthong = diph_kind;
                    let mut ev = PhonemeEvent::new(ph, lead_stress.max(glide_stress))
                        .with_director(ph_director);
                    ev.whisper = effective_whisper;
                    word_events.push(ev);
                    vowel_idx += 2;
                    idx += 2;
                    continue;
                }
            }

            let mut ev = PhonemeEvent::new(ph, lead_stress).with_director(ph_director);
            ev.whisper = effective_whisper;
            word_events.push(ev);
            vowel_idx += 1;
            idx += 1;
        } else {
            let mut ev = PhonemeEvent::new(ph, word_stress * 0.30).with_director(ph_director);
            ev.whisper = effective_whisper;
            word_events.push(ev);
            idx += 1;
        }
    }
    word_events
}

fn is_medial_syncope_word(clean: &str) -> bool {
    matches!(
        clean,
        "every"
            | "different"
            | "differences"
            | "family"
            | "families"
            | "camera"
            | "cameras"
            | "memory"
            | "memories"
            | "natural"
            | "naturally"
            | "general"
            | "generally"
            | "several"
            | "evening"
            | "evenings"
            | "favorite"
            | "favorites"
            | "history"
            | "histories"
            | "listening"
            | "actually"
    )
}

/// Applies natural connected-speech medial schwa / weak-rhotic syncope in high-frequency words
/// (*"different"*, *"family"*, *"camera"*, *"memory"*, *"natural"*, *"general"*, *"several"*,
/// *"favorite"*, *"history"*, *"listening"*, *"actually"*) when not emphatically articulated or
/// deliberately slowed down.
fn apply_medial_schwa_syncope(
    clean: &str,
    word_events: &mut Vec<PhonemeEvent>,
    is_emphatic: bool,
    rate_scale: f32,
) {
    if is_emphatic || rate_scale < 0.82 || word_events.len() < 4 || !is_medial_syncope_word(clean) {
        return;
    }

    // 1. Reduce unstressed medial `/ɚ/` before a following vowel into consonantal `/ɹ/`
    //    ("natural", "general", "several", "different", "camera", "memory", "favorite", "history").
    let mut seen_vowel = false;
    for i in 0..word_events.len().saturating_sub(1) {
        if word_events[i].phoneme == Phoneme::Er
            && seen_vowel
            && i >= 2
            && word_events[i].stress < 0.45
            && !word_events[i].director.diphthong.is_diphthong()
            && word_events[i + 1].phoneme.is_vowel()
        {
            word_events[i].phoneme = Phoneme::R;
            word_events[i].stress = word_events[i].stress.min(0.26);
            return;
        }
        if word_events[i].phoneme.is_vowel() {
            seen_vowel = true;
        }
    }

    // 2. Elide unstressed medial schwa before a sonorant + vowel ("family", "listening", "actually").
    let mut seen_earlier_vowel = false;
    for i in 0..word_events.len().saturating_sub(2) {
        if word_events[i].phoneme == Phoneme::Schwa
            && seen_earlier_vowel
            && i >= 2
            && word_events[i].stress < 0.45
            && matches!(
                word_events[i + 1].phoneme,
                Phoneme::L | Phoneme::N | Phoneme::R
            )
            && word_events[i + 2].phoneme.is_vowel()
        {
            word_events.remove(i);
            return;
        }
        if word_events[i].phoneme.is_vowel() {
            seen_earlier_vowel = true;
        }
    }
}

const fn is_syllabic_obstruent(phoneme: Phoneme) -> bool {
    matches!(
        phoneme,
        Phoneme::P
            | Phoneme::B
            | Phoneme::T
            | Phoneme::D
            | Phoneme::K
            | Phoneme::G
            | Phoneme::F
            | Phoneme::V
            | Phoneme::Th
            | Phoneme::Dh
            | Phoneme::S
            | Phoneme::Z
            | Phoneme::Sh
            | Phoneme::Zh
    )
}

/// Reduces post-obstruent word-final `[Schwa?, L | N]` (optionally followed by voiced
/// inflectional `-s`/`-ed` `Z | D`) in polysyllabic words into syllabic sonorant nuclei
/// (`director.is_syllabic = true`) so `prosody.rs` realizes `Allophone::Syllabic`.
fn apply_syllabic_consonant_reduction(word_events: &mut Vec<PhonemeEvent>) {
    let len = word_events.len();
    if len < 3 {
        return;
    }

    let sonorant_idx = if matches!(word_events[len - 1].phoneme, Phoneme::Z | Phoneme::D)
        && len >= 4
        && matches!(word_events[len - 2].phoneme, Phoneme::L | Phoneme::N)
    {
        len - 2
    } else if matches!(word_events[len - 1].phoneme, Phoneme::L | Phoneme::N) {
        len - 1
    } else {
        return;
    };

    if sonorant_idx >= 2
        && word_events[sonorant_idx - 1].phoneme == Phoneme::Schwa
        && word_events[sonorant_idx - 1].stress < 0.45
        && is_syllabic_obstruent(word_events[sonorant_idx - 2].phoneme)
    {
        let obstruent_idx = sonorant_idx - 2;
        if !word_events[..obstruent_idx]
            .iter()
            .any(|ev| ev.phoneme.is_vowel())
        {
            return;
        }

        word_events[sonorant_idx].director.is_syllabic = true;

        // Preserve American English intervocalic alveolar flapping (`/ɾ/`) before syllabic `/l̩/`
        // ("little", "subtle", "settles") via a brief 24 ms schwa bridge; elide the schwa cleanly
        // in all other contexts ("button", "gentle", "people", "simple", "listen", "written", ...).
        let keep_flap_bridge = word_events[sonorant_idx].phoneme == Phoneme::L
            && matches!(word_events[obstruent_idx].phoneme, Phoneme::T | Phoneme::D)
            && obstruent_idx > 0
            && word_events[obstruent_idx - 1].phoneme.is_vowel();
        if keep_flap_bridge {
            word_events[sonorant_idx - 1].duration_s = Some(0.024);
        } else {
            word_events.remove(sonorant_idx - 1);
        }
        return;
    }

    if sonorant_idx >= 1 && is_syllabic_obstruent(word_events[sonorant_idx - 1].phoneme) {
        let obstruent_idx = sonorant_idx - 1;
        if word_events[..obstruent_idx]
            .iter()
            .any(|ev| ev.phoneme.is_vowel())
        {
            word_events[sonorant_idx].director.is_syllabic = true;
        }
    }
}

fn is_palatal_coalesce_word(word: &str) -> bool {
    matches!(
        word,
        "you"
            | "your"
            | "yours"
            | "yourself"
            | "yourselves"
            | "you're"
            | "you'd"
            | "you'll"
            | "you've"
    )
}

/// Post-lexicon cross-word motor assimilation pass operating strictly across adjacent non-pause
/// words within the same clause (never modifying isolated single-word probes):
/// - Palatal coalescence: `/d/ + "you"/"your"` -> `/dʒ/`, `/t/ + "you"/"your"` -> `/tʃ/`,
///   and `/s, z/ + "you"/"your"` -> `/ʃ, ʒ/`.
/// - Unstressed function/preposition word-final nasal place assimilation: `/n/ -> /m/` before
///   bilabial `/p, b, m/` and `/n/ -> /ŋ/` before velar `/k, g/`.
fn apply_cross_word_motor_assimilation(
    phonemes: &mut Vec<Phoneme>,
    is_unforced_function: bool,
    adj_next_clean: Option<&str>,
    adj_next_initial: Option<Phoneme>,
    pending_coalesce_y: &mut Option<Phoneme>,
) {
    if let Some(replacement) = pending_coalesce_y.take()
        && phonemes.first() == Some(&Phoneme::Y)
    {
        phonemes[0] = replacement;
    }

    let Some(next_ph) = adj_next_initial else {
        return;
    };

    if next_ph == Phoneme::Y && adj_next_clean.is_some_and(is_palatal_coalesce_word) {
        match phonemes.last().copied() {
            Some(Phoneme::T) => {
                *pending_coalesce_y = Some(Phoneme::Sh);
            }
            Some(Phoneme::D) => {
                *pending_coalesce_y = Some(Phoneme::Zh);
            }
            Some(Phoneme::S) if phonemes.len() >= 2 => {
                phonemes.pop();
                *pending_coalesce_y = Some(Phoneme::Sh);
            }
            Some(Phoneme::Z) if phonemes.len() >= 2 => {
                phonemes.pop();
                *pending_coalesce_y = Some(Phoneme::Zh);
            }
            _ => {}
        }
    } else if is_unforced_function && phonemes.last() == Some(&Phoneme::N) {
        match next_ph {
            Phoneme::P | Phoneme::B | Phoneme::M => {
                if let Some(last) = phonemes.last_mut() {
                    *last = Phoneme::M;
                }
            }
            Phoneme::K | Phoneme::G => {
                if let Some(last) = phonemes.last_mut() {
                    *last = Phoneme::Ng;
                }
            }
            _ => {}
        }
    }
}

/// Inserts a cross-word intrusive linking glide (`/j/` after tense front vowels & `/aɪ, eɪ, ɔɪ/`,
/// `/w/` after rounded vowels & `/oʊ, aʊ/`) or brief `20 ms` hiatus silence across adjacent
/// non-pause vowel-to-vowel (`V#V`) word boundaries within the same clause.
fn push_cross_word_linking_glide(
    events: &mut Vec<PhonemeEvent>,
    word_events: &[PhonemeEvent],
    speech_director: EventDirectorMod,
    effective_whisper: bool,
) {
    if !word_events.first().is_some_and(|ev| ev.phoneme.is_vowel()) {
        return;
    }
    let Some(prev_ev) = events.last().copied() else {
        return;
    };
    if prev_ev.director.vocal_kind != VocalEventKind::Speech || !prev_ev.phoneme.is_vowel() {
        return;
    }

    let mut glide_dir = speech_director;
    glide_dir.word_initial = false;
    glide_dir.is_function_word = false;
    glide_dir.diphthong = DiphthongKind::None;
    glide_dir.is_syllabic = false;

    let glide_ph = match prev_ev.director.diphthong {
        DiphthongKind::Ou | DiphthongKind::Au => Some(Phoneme::W),
        DiphthongKind::Ai | DiphthongKind::Ei | DiphthongKind::Oi => Some(Phoneme::Y),
        DiphthongKind::None => match prev_ev.phoneme {
            Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw => Some(Phoneme::W),
            Phoneme::Ee | Phoneme::Ih | Phoneme::Eh => Some(Phoneme::Y),
            _ => None,
        },
    };

    if let Some(ph) = glide_ph {
        let mut glide = PhonemeEvent::with_duration(ph, 0.20, 0.032).with_director(glide_dir);
        glide.whisper = effective_whisper;
        events.push(glide);
    } else {
        events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.020));
    }
}

/// Converts arbitrary English text into a timed, prosodically stressed [`Utterance`].
///
/// Supports inline SSML-lite Director, Voice-Quality, Focus, Biometric, Material, Non-Speech &
/// Multi-Knot Automation tags:
/// - `[breath]`, `[pause:250ms]`, `[stress]`, `[focus]` / `[/focus]`, `[whisper]` / `[/whisper]`
/// - `[voice:modal|breathy|creaky|pressed|tense|slack|falsetto|pharyngeal]` / `[/voice]`
/// - `[tension:-0.8]` / `[tension:-0.5->0.7]` / `[/tension]`
/// - `[nasality:0.35]` / `[nasality:0.0->0.4]` / `[/nasality]`
/// - `[emotion:authority|whisper|shout|exhausted|terrified|singing|neutral]` / `[/emotion]`
/// - `[twang:0.8]` / `[twang:0.1->0.8]` / `[/twang]`, `[larynx:-0.4]` / `[larynx:-0.5->+0.4]` / `[/larynx]`
/// - `[oq:0.55]` / `[oq:0.42->0.78]` / `[/oq]`, `[sq:2.2]` / `[sq:1.5->3.5]` / `[/sq]`
/// - `[tl:12]` / `[tilt:4->20]` / `[/tl]` / `[/tilt]`, `[rate:0.85]` / `[/rate]`
/// - `[f0:130]` / `[f0:110->155->95]` / `[/f0]`
/// - `[effort:0.9]`, `[tremor:0.5]`, `[vibrato:0.6]`, `[smile:0.6]`
/// - `[distance:0.08m]` / `[distance:10m]`, `[angle:75deg]`, `[azimuth:-60deg]`, `[self-voice:0.6]`
/// - `[sing:220hz]` / `[sing:a3]` / `[/sing]`, `[pitch:+2st]` / `[pitch:-2st->+4st->-2st]` / `[/pitch]`
/// - `[gas:helium|sf6|trimix|alpine|air]` / `[/gas]`
/// - `[material:mucosa|cello|brass|stone|glass|chitin]` / `[/material]`
/// - `[congestion:0.8]` / `[cold]`, `[clench:0.8]` / `[clenched]`, `[hydration:0.2]` / `[dry]`
/// - `[bpm:150]`, `[adrenaline:0.8]`, `[accent:american|rp|slavic|twang|french|tough|neutral]`
/// - Non-speech physical vocalizations: `[sigh]`, `[laugh]`, `[grunt]`, `[throat-clear]`, `[gasp]`
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn text_to_utterance(text: &str) -> Utterance {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Utterance {
            events: vec![PhonemeEvent::new(Phoneme::Silence, 0.0)],
            is_question: false,
        };
    }

    let discourse = analyze_discourse(trimmed);
    let mut nlp_cursor = 0usize;
    let mut last_num_tok: Option<&TokenAnalysis> = None;

    let is_question = trimmed.ends_with('?');
    let mut events = Vec::new();
    let mut seen_content_words: HashSet<String> = HashSet::new();
    let mut tag_state = TagParserState {
        whisper_mode: false,
        emotion_whisper: false,
        force_stress_next: false,
        director: EventDirectorMod::neutral(),
        open_spans: Vec::new(),
        saved_voice: None,
        explicit_mask: 0,
    };
    let mut emitted_word = false;
    let mut clause_has_wh = false;
    let mut words_since_boundary = 0usize;
    let mut pending_coalesce_y: Option<Phoneme> = None;
    let mut final_clause_kind = if is_question {
        ClauseKind::YesNoQuestion
    } else if trimmed.ends_with('!') {
        ClauseKind::Exclamation
    } else {
        ClauseKind::Statement
    };

    // Subtle pre-phrase inhalation breath at the start of an utterance.
    events.push(PhonemeEvent::with_duration(Phoneme::Breath, 0.0, 0.145));

    let raw_tokens = split_tokens_with_tags(trimmed);
    let parsed = parse_token_stream(&raw_tokens);
    let mut clause_has_explicit_focus = clause_contains_explicit_focus(&parsed, 0, false);

    for (idx, token) in parsed.iter().enumerate() {
        let trailing_punct = match token {
            ParsedToken::Tag {
                tag_lower,
                is_barrier,
                trailing_punct,
            } => {
                let _ = apply_inline_tag(tag_lower, &mut tag_state, &mut events);
                if *is_barrier {
                    words_since_boundary = 0;
                    pending_coalesce_y = None;
                    clause_has_explicit_focus = clause_contains_explicit_focus(
                        &parsed,
                        idx + 1,
                        tag_state.director.focus_boost > 0.05 || tag_state.force_stress_next,
                    );
                }
                *trailing_punct
            }
            ParsedToken::PunctOnly(p) => Some(*p),
            ParsedToken::Word {
                raw,
                clean,
                nlp_key,
                is_num_continuation,
                trailing_punct,
            } => {
                let nlp_tok = align_nlp_token(
                    &discourse,
                    &mut nlp_cursor,
                    nlp_key,
                    *is_num_continuation,
                    &mut last_num_tok,
                );

                // Syntactic IntermediatePhrase auto-phrasing inside long unpunctuated stretches
                // before subordinators/prepositions (`>= 4` words in, `>= 2` remaining) or
                // participial `-ing` modifiers (`>= 4` words in, `>= 3` remaining), matching
                // natural human prosodic chunking (Wightman et al. 1992).
                let remaining_words = count_words_after_in_clause(&parsed, idx);
                let triggers_ip = (words_since_boundary >= 4
                    && is_syntactic_boundary_trigger(clean)
                    && remaining_words >= 2)
                    || (words_since_boundary >= 4
                        && is_participial_phrase_head(clean)
                        && remaining_words >= 3);
                if triggers_ip {
                    events.push(
                        PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.075)
                            .with_clause_kind(ClauseKind::IntermediatePhrase),
                    );
                    words_since_boundary = 0;
                    pending_coalesce_y = None;
                }

                // Subtle rhetorical pre-pause from symbolic discourse pragmatics (e.g. mid-clause
                // "but / yet / however" pivots and parenthetical asides).
                if emitted_word
                    && !*is_num_continuation
                    && let Some(tok) = nlp_tok
                    && tok.pre_pause_ms >= 20.0
                    && events
                        .last()
                        .is_none_or(|ev| !matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath))
                {
                    let pause_s = (tok.pre_pause_ms / 1000.0).clamp(0.025, 0.095);
                    events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, pause_s));
                    pending_coalesce_y = None;
                }

                if WH_WORDS.contains(&clean.as_str()) {
                    clause_has_wh = true;
                }

                // Lookahead to the immediately following spoken word in the same prosodic phrase.
                let next_word_idx = if trailing_punct.is_some() {
                    None
                } else {
                    next_word_in_clause(&parsed, idx)
                };
                let next_word_clean = next_word_idx.and_then(|ni| match &parsed[ni] {
                    ParsedToken::Word { clean: nc, .. } => Some((ni, nc.as_str())),
                    _ => None,
                });
                let next_breaks_ip = next_word_clean.is_some_and(|(ni, nc)| {
                    let rem = count_words_after_in_clause(&parsed, ni);
                    (words_since_boundary + 1 >= 4 && is_syntactic_boundary_trigger(nc) && rem >= 2)
                        || (words_since_boundary + 1 >= 4
                            && is_participial_phrase_head(nc)
                            && rem >= 3)
                });
                let adj_next_clean = if next_breaks_ip {
                    None
                } else {
                    next_word_clean.map(|(_, nc)| nc)
                };
                let adj_next_initial = adj_next_clean
                    .and_then(|nc| word_to_phonemes_with_stress(nc).0.first().copied());
                let adj_next_is_content =
                    adj_next_clean.is_some_and(|nc| !FUNCTION_WORDS.contains(&nc));

                let is_function = FUNCTION_WORDS.contains(&clean.as_str());
                let seen_before = !is_function && !seen_content_words.insert(clean.clone());
                let is_repeated =
                    !is_function && (nlp_tok.is_some_and(|tok| tok.is_given_info) || seen_before);
                let forced_stress = tag_state.force_stress_next;
                let focus_active = tag_state.director.focus_boost > 0.05;
                let mut alpha_chars = raw
                    .chars()
                    .filter(|c| c.is_ascii_alphabetic() || is_cyrillic_letter(*c));
                let is_all_caps =
                    alpha_chars.clone().count() > 1 && alpha_chars.all(char::is_uppercase);
                let is_emphatic = forced_stress || focus_active || is_all_caps;
                if is_emphatic {
                    clause_has_explicit_focus = true;
                }
                let is_phrasal_particle =
                    nlp_tok.is_some_and(|tok| tok.role == DiscourseRole::PhrasalParticle);
                let is_unforced_function = is_function && !is_emphatic && !is_phrasal_particle;
                let is_clause_final = trailing_punct.is_some() || adj_next_clean.is_none();
                tag_state.force_stress_next = false;

                let word_stress =
                    compute_word_stress(is_emphatic, is_function, is_repeated, nlp_tok);

                let (mut phonemes, mut primary_vowel_idx, mut secondary_vowel_idx) = if is_function
                {
                    let strong = is_emphatic || is_clause_final || is_phrasal_particle;
                    if let Some((lex, pri, sec)) = resolve_function_word_form(
                        clean,
                        strong,
                        adj_next_initial,
                        adj_next_is_content,
                    ) {
                        (lex.to_vec(), pri, sec)
                    } else {
                        word_to_phonemes_with_stress(clean)
                    }
                } else {
                    word_to_phonemes_with_stress(clean)
                };

                // Heteronym noun/verb stress shift from symbolic POS disambiguation
                // ("REcord" vs "reCORD", "PREsent" vs "preSENT", "CONtrast" vs "conTRAST").
                if let Some(stress_first) = nlp_tok.and_then(|tok| tok.heteronym_stress_first) {
                    let syl_vowels = syllable_vowel_indices(&phonemes);
                    if syl_vowels.len() >= 2 {
                        primary_vowel_idx = if stress_first {
                            syl_vowels[0]
                        } else {
                            syl_vowels[1]
                        };
                        if secondary_vowel_idx == Some(primary_vowel_idx) {
                            secondary_vowel_idx = None;
                        }
                    }
                }

                // Cross-word connected-speech motor pass (palatal coalescence & unstressed nasal
                // place assimilation across adjacent non-pause clause neighbors).
                apply_cross_word_motor_assimilation(
                    &mut phonemes,
                    is_unforced_function,
                    adj_next_clean,
                    adj_next_initial,
                    &mut pending_coalesce_y,
                );

                let effective_whisper = tag_state.whisper_mode || tag_state.emotion_whisper;
                let mut speech_director = tag_state.director;
                speech_director.vocal_kind = VocalEventKind::Speech;
                speech_director.diphthong = DiphthongKind::None;
                speech_director.is_syllabic = false;
                speech_director.discourse_melody = DiscourseMelody::Normal;
                speech_director.prominence = 0.75;
                if let Some(tok) = nlp_tok {
                    apply_nlp_to_director(
                        &mut speech_director,
                        tok,
                        tag_state.explicit_mask,
                        is_emphatic,
                        clause_has_explicit_focus,
                    );
                } else if is_emphatic {
                    speech_director.prominence = 1.25;
                }

                let mut word_events = build_word_events(
                    &phonemes,
                    primary_vowel_idx,
                    secondary_vowel_idx,
                    word_stress,
                    speech_director,
                    is_unforced_function,
                    effective_whisper,
                );
                apply_medial_schwa_syncope(
                    clean,
                    &mut word_events,
                    is_emphatic,
                    speech_director.rate_scale,
                );
                apply_syllabic_consonant_reduction(&mut word_events);

                // Connected-speech vowel-to-vowel linking glides (`/j, w/`) or hiatus across
                // adjacent non-pause words within the same clause.
                if emitted_word {
                    push_cross_word_linking_glide(
                        &mut events,
                        &word_events,
                        speech_director,
                        effective_whisper,
                    );
                }

                events.extend(word_events);
                emitted_word = true;
                words_since_boundary += 1;
                *trailing_punct
            }
        };

        if let Some(punct) = trailing_punct {
            let is_last = parsed[idx + 1..].iter().all(|t| match t {
                ParsedToken::Tag {
                    tag_lower,
                    trailing_punct,
                    ..
                } => trailing_punct.is_none() && is_closing_state_tag(tag_lower),
                _ => false,
            });
            let clause_kind = match punct {
                ',' | ';' | ':' | '\u{2014}' => ClauseKind::Continuation,
                '!' => ClauseKind::Exclamation,
                '?' => {
                    if clause_has_wh {
                        ClauseKind::WhQuestion
                    } else {
                        ClauseKind::YesNoQuestion
                    }
                }
                _ => ClauseKind::Statement,
            };
            if is_last {
                final_clause_kind = clause_kind;
            } else if emitted_word {
                match punct {
                    ',' => {
                        events.push(
                            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.210)
                                .with_clause_kind(clause_kind),
                        );
                    }
                    ':' => {
                        events.push(
                            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.255)
                                .with_clause_kind(clause_kind),
                        );
                    }
                    ';' | '\u{2014}' => {
                        if let Some(last_ev) = events.last_mut()
                            && last_ev.phoneme == Phoneme::Silence
                            && last_ev.clause_kind == Some(ClauseKind::Continuation)
                        {
                            last_ev.duration_s = Some(0.295);
                        } else {
                            events.push(
                                PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.295)
                                    .with_clause_kind(clause_kind),
                            );
                        }
                    }
                    '.' | '!' | '?' => {
                        let next_break = inspect_next_clause_break(&parsed, idx + 1);
                        let (quiet_s, breath_s) = match punct {
                            '?' => (0.420_f32, 0.215_f32),
                            '!' => (0.330_f32, 0.210_f32),
                            _ => (0.315_f32, 0.210_f32),
                        };
                        match next_break {
                            NextClauseBreak::ExplicitPause => {
                                events.push(
                                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.040)
                                        .with_clause_kind(clause_kind),
                                );
                            }
                            NextClauseBreak::ExplicitBreath => {
                                events.push(
                                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, quiet_s)
                                        .with_clause_kind(clause_kind),
                                );
                            }
                            NextClauseBreak::None => {
                                events.push(
                                    PhonemeEvent::with_duration(Phoneme::Silence, 0.0, quiet_s)
                                        .with_clause_kind(clause_kind),
                                );
                                events.push(PhonemeEvent::with_duration(
                                    Phoneme::Breath,
                                    0.0,
                                    breath_s,
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            clause_has_wh = false;
            words_since_boundary = 0;
            pending_coalesce_y = None;
            clause_has_explicit_focus = clause_contains_explicit_focus(
                &parsed,
                idx + 1,
                tag_state.director.focus_boost > 0.05 || tag_state.force_stress_next,
            );
        }
    }

    // Finalize any unclosed automation spans across the remaining utterance speech events.
    while let Some(span) = tag_state.open_spans.pop() {
        apply_automation_span(&span, events.len(), &mut events);
    }

    events.push(
        PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.24)
            .with_clause_kind(final_clause_kind),
    );

    Utterance {
        events,
        is_question,
    }
}

/// Converts a single lowercase English word into a sequence of [`Phoneme`]s.
#[must_use]
pub fn word_to_phonemes(word: &str) -> Vec<Phoneme> {
    word_to_phonemes_with_stress(word).0
}

fn combine_word_sequence_phonemes(words: &[&str]) -> (Vec<Phoneme>, usize, Option<usize>) {
    if words.len() == 1 {
        return word_to_phonemes_with_stress(words[0]);
    }
    let mut combined = Vec::new();
    let mut first_primary = None;
    let mut last_primary = 0usize;
    let mut vowels_so_far = 0usize;
    for &part in words {
        let (phs, pri, _) = word_to_phonemes_with_stress(part);
        let part_primary = vowels_so_far + pri;
        if first_primary.is_none() {
            first_primary = Some(part_primary);
        }
        last_primary = part_primary;
        vowels_so_far += phs.iter().filter(|p| p.is_vowel()).count();
        combined.extend(phs);
    }
    let secondary = first_primary.filter(|&fp| fp != last_primary);
    (combined, last_primary, secondary)
}

/// Converts a single English or Ukrainian Cyrillic word (or numeric / hyphenated token) into
/// ``(phonemes, primary_stress_vowel_idx, secondary_stress_vowel_idx)``.
fn word_to_phonemes_with_stress(word: &str) -> (Vec<Phoneme>, usize, Option<usize>) {
    if word.chars().any(is_cyrillic_letter) {
        return ukrainian_word_to_phonemes_with_stress(word);
    }
    if word.bytes().any(|b| b.is_ascii_uppercase()) {
        return word_to_phonemes_with_stress(&word.to_ascii_lowercase());
    }
    if let Some(words) = expand_numeric_token(word) {
        return combine_word_sequence_phonemes(&words);
    }
    if word.contains('-') {
        let parts: Vec<&str> = word.split('-').filter(|p| !p.is_empty()).collect();
        if parts.len() > 1 {
            return combine_word_sequence_phonemes(&parts);
        }
    }
    if let Some((lex, primary, secondary)) = lookup_lexicon(word) {
        return (lex.to_vec(), primary, secondary);
    }
    if let Some(morph) = analyze_morphology(word) {
        return morph;
    }
    let phs = apply_g2p_rules(word);
    let (primary, secondary) = estimate_oov_stress(word, &phs);
    (phs, primary, secondary)
}

#[inline]
const fn is_cyrillic_vowel(ch: char) -> bool {
    matches!(
        ch,
        'а' | 'е' | 'є' | 'и' | 'і' | 'ї' | 'о' | 'у' | 'ю' | 'я' | 'ы' | 'э' | 'ё'
    )
}

/// Deterministic zero-dependency Ukrainian Cyrillic grapheme-to-phoneme (G2P) converter.
///
/// Maps Ukrainian orthography (including digraphs `дж`/`дз`, affricate `щ`/`ч`/`ц`, voiced
/// glottal `г`, velar `ґ`/`х`, palatalization `ь`, apostrophe `'`, iotated vowels `я`/`ю`/`є`/`ї`,
/// and prevocalic vs. coda `в` -> `/v/` vs. `/w/`) into [`Phoneme`] sequences so Ukrainian corpora
/// align and synthesize cleanly alongside English.
#[allow(clippy::too_many_lines)]
fn ukrainian_word_to_phonemes_with_stress(word: &str) -> (Vec<Phoneme>, usize, Option<usize>) {
    use Phoneme::{
        Ah, Aw, B, D, Ee, Eh, F, G, H, Ih, K, L, M, N, Oo, P, R, S, Sh, T, V, W, Y, Z, Zh,
    };

    let chars: Vec<char> = word
        .chars()
        .flat_map(|ch| {
            let norm = if matches!(ch, '\u{2019}' | '\u{02BC}') {
                '\''
            } else {
                ch
            };
            norm.to_lowercase()
        })
        .collect();

    let mut out: Vec<Phoneme> = Vec::with_capacity(chars.len() + 4);
    let push_cons = |dst: &mut Vec<Phoneme>, ph: Phoneme| {
        if dst.last().copied() != Some(ph) {
            dst.push(ph);
        }
    };

    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let next = chars.get(i + 1).copied();
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let iotated_ctx =
            prev.is_none_or(|p| is_cyrillic_vowel(p) || matches!(p, '\'' | 'ь' | 'ъ' | '-'));

        // Two-letter Ukrainian affricate digraphs `дж` (`/dʒ/`) and `дз` (`/dz/`).
        if ch == 'д' && next == Some('ж') {
            push_cons(&mut out, D);
            out.push(Zh);
            i += 2;
            continue;
        }
        if ch == 'д' && next == Some('з') {
            push_cons(&mut out, D);
            out.push(Z);
            i += 2;
            continue;
        }

        match ch {
            'а' => out.push(Ah),
            'о' => out.push(Aw),
            'у' => out.push(Oo),
            'е' | 'э' => out.push(Eh),
            'и' | 'ы' => out.push(Ih),
            'і' => out.push(Ee),
            'ї' => {
                out.push(Y);
                out.push(Ee);
            }
            'я' => {
                if iotated_ctx {
                    out.push(Y);
                }
                out.push(Ah);
            }
            'ю' => {
                if iotated_ctx {
                    out.push(Y);
                }
                out.push(Oo);
            }
            'є' => {
                if iotated_ctx {
                    out.push(Y);
                }
                out.push(Eh);
            }
            'ё' => {
                if iotated_ctx {
                    out.push(Y);
                }
                out.push(Aw);
            }
            'б' => push_cons(&mut out, B),
            'п' => push_cons(&mut out, P),
            'в' => {
                if next.is_some_and(is_cyrillic_vowel) {
                    push_cons(&mut out, V);
                } else {
                    push_cons(&mut out, W);
                }
            }
            'ф' => push_cons(&mut out, F),
            'д' => push_cons(&mut out, D),
            'т' => push_cons(&mut out, T),
            'з' => push_cons(&mut out, Z),
            'с' => push_cons(&mut out, S),
            'ж' => push_cons(&mut out, Zh),
            'ш' => push_cons(&mut out, Sh),
            'ч' => {
                push_cons(&mut out, T);
                out.push(Sh);
            }
            'щ' => {
                push_cons(&mut out, Sh);
                out.push(T);
                out.push(Sh);
            }
            'ц' => {
                push_cons(&mut out, T);
                out.push(S);
            }
            'к' => push_cons(&mut out, K),
            'ґ' => push_cons(&mut out, G),
            'г' | 'х' => push_cons(&mut out, H),
            'л' => push_cons(&mut out, L),
            'м' => push_cons(&mut out, M),
            'н' => push_cons(&mut out, N),
            'р' => push_cons(&mut out, R),
            'й' => push_cons(&mut out, Y),
            // Soft sign (`ь`), hard sign (`ъ`), apostrophe (`'`), hyphen, or non-phonetic marks.
            _ => {}
        }
        i += 1;
    }

    let vowel_count = out.iter().filter(|p| p.is_vowel()).count();
    let primary = vowel_count.saturating_sub(2);
    (out, primary, None)
}

/// Built-in English lexicon returning
/// `(phonemes, primary_stress_vowel_idx, secondary_stress_vowel_idx)` where stress indices count
/// vowel phonemes (`0`-based, including both elements of diphthong glides).
fn lookup_lexicon(word: &str) -> Option<(&'static [Phoneme], usize, Option<usize>)> {
    lexicon::lookup(word)
}

#[path = "text_lexicon.rs"]
mod lexicon;

const fn is_diphthong_pair(first: Phoneme, second: Phoneme) -> bool {
    matches!(
        (first, second),
        (Phoneme::Ah | Phoneme::Eh | Phoneme::Aw, Phoneme::Ee)
            | (Phoneme::Oh, Phoneme::Uu)
            | (Phoneme::Ah, Phoneme::Oo)
    )
}

fn syllable_nucleus_vowel_indices(phs: &[Phoneme]) -> Vec<usize> {
    let mut nuclei = Vec::new();
    let mut v_idx = 0usize;
    let mut i = 0usize;
    while i < phs.len() {
        if phs[i].is_vowel() {
            nuclei.push(v_idx);
            if i + 1 < phs.len() && phs[i + 1].is_vowel() && is_diphthong_pair(phs[i], phs[i + 1]) {
                v_idx += 2;
                i += 2;
            } else {
                v_idx += 1;
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    nuclei
}

const fn is_ascii_vowel_byte(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

fn has_ascii_vowel(s: &str) -> bool {
    s.bytes().any(|b| is_ascii_vowel_byte(b) || b == b'y')
}

fn count_vowel_groups(s: &str) -> usize {
    let mut groups = 0usize;
    let mut in_vowel = false;
    for b in s.bytes() {
        let is_v = is_ascii_vowel_byte(b) || b == b'y';
        if is_v && !in_vowel {
            groups += 1;
        }
        in_vowel = is_v;
    }
    groups
}

fn looks_like_dropped_silent_e_stem(stem: &str) -> bool {
    let bytes = stem.as_bytes();
    if bytes.len() < 3 || count_vowel_groups(stem) != 1 {
        return false;
    }
    let last = bytes[bytes.len() - 1];
    let prev = bytes[bytes.len() - 2];
    let prev2 = bytes[bytes.len() - 3];
    !is_ascii_vowel_byte(last)
        && !matches!(last, b'w' | b'x' | b'y' | b'h')
        && is_ascii_vowel_byte(prev)
        && !is_ascii_vowel_byte(prev2)
}

fn undouble_trailing_consonant(stem: &str) -> Option<&str> {
    let bytes = stem.as_bytes();
    if bytes.len() >= 3 {
        let last = bytes[bytes.len() - 1];
        let prev = bytes[bytes.len() - 2];
        if last == prev && !matches!(last, b'a' | b'e' | b'i' | b'o' | b'u' | b's' | b'l' | b'f') {
            return Some(&stem[..bytes.len() - 1]);
        }
    }
    None
}

fn resolve_stem_with_fallback(
    lex_candidates: &[String],
    oov_fallback: Option<&str>,
    min_g2p_len: usize,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    for cand in lex_candidates {
        if cand.len() >= 2
            && let Some((lex, pri, sec)) = lookup_lexicon(cand)
        {
            return Some((lex.to_vec(), pri, sec));
        }
    }
    if let Some(base) = oov_fallback
        && base.len() >= min_g2p_len
        && has_ascii_vowel(base)
    {
        let phs = apply_g2p_rules(base);
        let (pri, sec) = estimate_oov_stress(base, &phs);
        return Some((phs, pri, sec));
    }
    None
}

fn unreduce_last_stem_vowel(phs: &mut [Phoneme]) {
    if let Some(last_v) = phs.iter_mut().rev().find(|p| p.is_vowel())
        && *last_v == Phoneme::Schwa
    {
        *last_v = Phoneme::Ah;
    }
}

fn append_s_allomorph(phs: &mut Vec<Phoneme>) {
    use Phoneme::{F, Ih, K, P, S, Sh, T, Th, Z, Zh};
    match phs.last().copied() {
        Some(S | Z | Sh | Zh) => phs.extend_from_slice(&[Ih, Z]),
        Some(P | T | K | F | Th) => phs.push(S),
        _ => phs.push(Z),
    }
}

fn append_ed_allomorph(phs: &mut Vec<Phoneme>) {
    use Phoneme::{D, F, Ih, K, P, S, Sh, T, Th};
    match phs.last().copied() {
        Some(T | D) => phs.extend_from_slice(&[Ih, D]),
        Some(P | K | F | Th | S | Sh) => phs.push(T),
        _ => phs.push(D),
    }
}

/// Productive English morphological analyzer decomposing possessives, productive prefixes,
/// and inflectional / derivational suffixes (with Chomsky-Halle stress-shifting rules and
/// exact English allomorphic voicing for `-s/-es/-ies` and `-ed/-d/-ied`) before falling
/// back to raw G2P.
fn analyze_morphology(word: &str) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    if let Some(stem) = word.strip_suffix("'s")
        && stem.len() >= 2
        && !stem.contains('\'')
    {
        let (mut phs, pri, sec) = word_to_phonemes_with_stress(stem);
        append_s_allomorph(&mut phs);
        return Some((phs, pri, sec));
    }
    if let Some(stem) = word.strip_suffix("s'")
        && stem.len() >= 2
        && !stem.contains('\'')
    {
        return Some(word_to_phonemes_with_stress(&format!("{stem}s")));
    }
    if word.len() < 4 || word.contains('\'') {
        return None;
    }
    if let Some(res) = try_analyze_prefix(word) {
        return Some(res);
    }
    try_analyze_suffix(word, false)
}

fn try_analyze_prefix(word: &str) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{Ah, B, D, Ee, Er, Ih, M, N, Oh, Oo, P, R, S, T, Uh, Uu, V};
    const PREFIXES: &[(&str, &[Phoneme], usize)] = &[
        ("under", &[Uh, N, D, Er], 3),
        ("over", &[Oh, Uu, V, Er], 3),
        ("dis", &[D, Ih, S], 3),
        ("pre", &[P, R, Ee], 3),
        ("mis", &[M, Ih, S], 3),
        ("non", &[N, Ah, N], 3),
        ("sub", &[S, Uh, B], 3),
        ("out", &[Ah, Oo, T], 3),
        ("un", &[Uh, N], 3),
        ("re", &[R, Ee], 3),
        ("in", &[Ih, N], 4),
        ("im", &[Ih, M], 4),
    ];

    for &(prefix, pre_phs, min_rest) in PREFIXES {
        let Some(rest) = word.strip_prefix(prefix) else {
            continue;
        };
        if rest.len() < min_rest {
            continue;
        }
        let root = if let Some((lex, pri, _)) = lookup_lexicon(rest) {
            Some((lex.to_vec(), pri))
        } else if min_rest <= 3
            && let Some((phs, pri, _)) = try_analyze_suffix(rest, true)
        {
            Some((phs, pri))
        } else {
            None
        };
        if let Some((root_phs, root_pri)) = root {
            let pre_vowels = pre_phs.iter().filter(|p| p.is_vowel()).count();
            let mut combined = Vec::with_capacity(pre_phs.len() + root_phs.len());
            combined.extend_from_slice(pre_phs);
            combined.extend_from_slice(&root_phs);
            let primary = root_pri + pre_vowels;
            let secondary = (pre_vowels > 0 && primary > 0).then_some(0);
            return Some((combined, primary, secondary));
        }
    }
    None
}

fn try_analyze_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    if let Some(res) = try_analyze_stress_shifting_suffix(word, lexicon_root_only) {
        return Some(res);
    }
    if let Some(res) = try_analyze_derivational_suffix(word, lexicon_root_only) {
        return Some(res);
    }
    try_analyze_inflectional_suffix(word, lexicon_root_only)
}

fn try_analyze_stress_shifting_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{Ae, B, D, Ee, Eh, Ih, K, L, N, S, Schwa, Sh, T, Z, Zh};

    // 1. Stress-shifting `-tion` / `-ation` (primary stress immediately before `-tion`).
    if let Some(stem) = word.strip_suffix("tion")
        && stem.len() >= 3
    {
        let cands = vec![format!("{stem}t"), format!("{stem}te"), stem.to_string()];
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, None, 3) {
            if phs.last() == Some(&T) {
                phs.pop();
            }
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Sh, Schwa, N]);
            return Some((phs, primary, secondary));
        }
        if let Some(a_stem) = word.strip_suffix("ation")
            && a_stem.len() >= 3
        {
            let a_cands = vec![a_stem.to_string(), format!("{a_stem}e")];
            if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&a_cands, None, 3) {
                let nuclei = syllable_nucleus_vowel_indices(&phs);
                let primary = phs.iter().filter(|p| p.is_vowel()).count();
                let secondary = (!nuclei.is_empty()).then_some(nuclei[0]);
                phs.extend_from_slice(&[Eh, Ee, Sh, Schwa, N]);
                return Some((phs, primary, secondary));
            }
        }
    }

    // 2. Stress-shifting `-sion` (`/ʒən/` after vowel, `/ʃən/` after consonant).
    if let Some(stem) = word.strip_suffix("sion")
        && stem.len() >= 3
    {
        let cands = vec![
            format!("{stem}de"),
            format!("{stem}d"),
            format!("{stem}se"),
            format!("{stem}ss"),
            format!("{stem}s"),
            stem.to_string(),
        ];
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, None, 3) {
            if matches!(phs.last(), Some(D | T | S | Z)) {
                phs.pop();
            }
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            let fric = if phs.last().copied().is_some_and(Phoneme::is_vowel) {
                Zh
            } else {
                Sh
            };
            phs.extend_from_slice(&[fric, Schwa, N]);
            return Some((phs, primary, secondary));
        }
    }

    // 3. Stress-shifting `-ity` (`/əti/`, primary stress immediately before `-ity`).
    if let Some(stem) = word.strip_suffix("ity")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string(), format!("{stem}e")];
        if let Some(b_stem) = stem.strip_suffix("il") {
            cands.push(format!("{b_stem}le"));
        }
        if let Some(o_stem) = stem.strip_suffix("os") {
            cands.push(format!("{o_stem}ous"));
        }
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, None, 3) {
            let n = phs.len();
            if n >= 3 && phs[n - 3] == B && phs[n - 2] == Schwa && phs[n - 1] == L {
                phs[n - 2] = Ih;
            } else if n >= 2 && phs[n - 2] == Schwa && phs[n - 1] == L {
                phs[n - 2] = Ae;
            } else if let Some(last) = phs.last_mut()
                && *last == K
            {
                *last = S;
            }
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Schwa, T, Ee]);
            return Some((phs, primary, secondary));
        }
    }

    try_analyze_ic_and_ee_suffix(word, lexicon_root_only)
}

fn try_analyze_ic_and_ee_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{Ee, Ih, K, L, R, Schwa};

    // 4. Stress-shifting `-ical` (`/ɪkəl/`) and `-ic` (`/ɪk/`).
    if let Some(stem) = word.strip_suffix("ical")
        && stem.len() >= 3
    {
        let ic_word = format!("{stem}ic");
        if let Some((lex, pri, sec)) = lookup_lexicon(&ic_word) {
            let mut phs = lex.to_vec();
            phs.extend_from_slice(&[Schwa, L]);
            return Some((phs, pri, sec));
        }
        let cands = vec![stem.to_string(), format!("{stem}y"), format!("{stem}e")];
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, None, 3) {
            if lookup_lexicon(&format!("{stem}y")).is_some() && phs.last() == Some(&Ee) {
                phs.pop();
            }
            unreduce_last_stem_vowel(&mut phs);
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Ih, K, Schwa, L]);
            return Some((phs, primary, secondary));
        }
    }
    if let Some(stem) = word.strip_suffix("ic")
        && stem.len() >= 3
    {
        let cands = vec![
            stem.to_string(),
            format!("{stem}e"),
            format!("{stem}y"),
            format!("{stem}a"),
        ];
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, None, 3) {
            if lookup_lexicon(&format!("{stem}y")).is_some() && phs.last() == Some(&Ee) {
                phs.pop();
            }
            unreduce_last_stem_vowel(&mut phs);
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Ih, K]);
            return Some((phs, primary, secondary));
        }
    }

    // 5. Stress-shifting `-eer` (`/ɪr/`) and `-ee` (`/i/`): primary on final suffix syllable.
    if let Some(stem) = word.strip_suffix("eer")
        && stem.len() >= 3
    {
        let cands = vec![stem.to_string(), format!("{stem}e")];
        let oov = (!lexicon_root_only).then_some(stem);
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, oov, 3) {
            let v_before = phs.iter().filter(|p| p.is_vowel()).count();
            phs.extend_from_slice(&[Ih, R]);
            let secondary = (v_before > 0).then_some(0);
            return Some((phs, v_before, secondary));
        }
    }
    if let Some(stem) = word.strip_suffix("ee")
        && stem.len() >= 3
    {
        let cands = vec![stem.to_string(), format!("{stem}e")];
        let oov = (!lexicon_root_only).then_some(stem);
        if let Some((mut phs, _, _)) = resolve_stem_with_fallback(&cands, oov, 4) {
            let v_before = phs.iter().filter(|p| p.is_vowel()).count();
            phs.push(Ee);
            let secondary = (v_before > 0).then_some(0);
            return Some((phs, v_before, secondary));
        }
    }

    None
}

fn reconstruct_oov_stem(stem: &str) -> String {
    if let Some(i_stem) = stem.strip_suffix('i')
        && i_stem.len() >= 2
    {
        return format!("{i_stem}y");
    }
    if let Some(und) = undouble_trailing_consonant(stem) {
        return und.to_string();
    }
    if looks_like_dropped_silent_e_stem(stem) {
        return format!("{stem}e");
    }
    stem.to_string()
}

fn try_analyze_derivational_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{B, F, Ih, L, M, N, Ng, S, Schwa, T, Uu};

    const SIMPLE_SUFFIXES: &[(&str, &[Phoneme], bool)] = &[
        ("ness", &[N, Schwa, S], false),
        ("ment", &[M, Schwa, N, T], true),
        ("ful", &[F, Uu, L], false),
        ("less", &[L, Schwa, S], false),
    ];

    for &(suffix, add_phs, allow_silent_e) in SIMPLE_SUFFIXES {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            let mut cands = vec![stem.to_string()];
            if allow_silent_e {
                cands.push(format!("{stem}e"));
            }
            if let Some(i_stem) = stem.strip_suffix('i') {
                cands.push(format!("{i_stem}y"));
            }
            let fallback_owned = stem
                .strip_suffix('i')
                .map_or_else(|| stem.to_string(), |i_stem| format!("{i_stem}y"));
            let oov = (!lexicon_root_only).then_some(fallback_owned.as_str());
            if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, oov, 3) {
                phs.extend_from_slice(add_phs);
                return Some((phs, pri, sec));
            }
        }
    }

    if let Some(stem) = word
        .strip_suffix("able")
        .or_else(|| word.strip_suffix("ible"))
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string(), format!("{stem}e")];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        if let Some(und) = undouble_trailing_consonant(stem) {
            cands.push(und.to_string());
        }
        let oov_owned = reconstruct_oov_stem(stem);
        let oov = (!lexicon_root_only).then_some(oov_owned.as_str());
        if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, oov, 3) {
            phs.extend_from_slice(&[Schwa, B, Schwa, L]);
            return Some((phs, pri, sec));
        }
    }

    if let Some(stem) = word.strip_suffix("ing")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string(), format!("{stem}e")];
        if let Some(und) = undouble_trailing_consonant(stem) {
            cands.push(und.to_string());
        }
        let oov_owned = reconstruct_oov_stem(stem);
        let oov = (!lexicon_root_only).then_some(oov_owned.as_str());
        if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, oov, 3) {
            phs.extend_from_slice(&[Ih, Ng]);
            return Some((phs, pri, sec));
        }
    }

    try_analyze_adverb_and_comp_suffix(word, lexicon_root_only)
}

fn try_analyze_adverb_and_comp_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{Ee, Er, L, S, Schwa, T};

    if let Some(stem) = word.strip_suffix("ly")
        && stem.len() >= 3
    {
        if let Some(b_stem) = stem.strip_suffix('b')
            && let Some((lex, pri, sec)) = lookup_lexicon(&format!("{b_stem}ble"))
        {
            let mut phs = lex.to_vec();
            if phs.ends_with(&[Schwa, L]) {
                phs.truncate(phs.len() - 2);
            }
            phs.extend_from_slice(&[L, Ee]);
            return Some((phs, pri, sec));
        }
        let mut cands = vec![stem.to_string()];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        let oov_owned = stem
            .strip_suffix('i')
            .map_or_else(|| stem.to_string(), |i_stem| format!("{i_stem}y"));
        let oov = (!lexicon_root_only).then_some(oov_owned.as_str());
        if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, oov, 3) {
            if phs.last() == Some(&L) {
                phs.push(Ee);
            } else {
                phs.extend_from_slice(&[L, Ee]);
            }
            return Some((phs, pri, sec));
        }
    }

    for &(suffix, add_phs) in &[("est", &[Schwa, S, T][..]), ("er", &[Er][..])] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            let mut cands = vec![stem.to_string(), format!("{stem}e")];
            if let Some(i_stem) = stem.strip_suffix('i') {
                cands.push(format!("{i_stem}y"));
            }
            if let Some(und) = undouble_trailing_consonant(stem) {
                cands.push(und.to_string());
            }
            let oov_owned = reconstruct_oov_stem(stem);
            let oov = (!lexicon_root_only).then_some(oov_owned.as_str());
            if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, oov, 4) {
                phs.extend_from_slice(add_phs);
                return Some((phs, pri, sec));
            }
        }
    }

    None
}

fn try_analyze_inflectional_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    // 7. Regular past `-ed` / `-d` / `-ied` with exact allomorphic voicing (`/ɪd/`, `/t/`, `/d/`).
    if let Some(stem) = word.strip_suffix("ed")
        && stem.len() >= 2
    {
        let mut cands = Vec::with_capacity(4);
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        cands.push(stem.to_string());
        cands.push(format!("{stem}e"));
        if let Some(und) = undouble_trailing_consonant(stem) {
            cands.push(und.to_string());
        }
        let oov_owned = reconstruct_oov_stem(stem);
        let oov = (!lexicon_root_only).then_some(oov_owned.as_str());
        if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, oov, 3) {
            append_ed_allomorph(&mut phs);
            return Some((phs, pri, sec));
        }
    }

    // 8. Regular plural/3sg `-s` / `-es` / `-ies` with exact allomorphic voicing (`/ɪz/`, `/s/`, `/z/`).
    if let Some(stem) = word.strip_suffix('s')
        && stem.len() >= 2
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
        && !word.ends_with("ous")
    {
        let mut cands = Vec::with_capacity(3);
        let oov_owned = if let Some(i_stem) = word.strip_suffix("ies")
            && i_stem.len() >= 2
        {
            let y_stem = format!("{i_stem}y");
            cands.push(y_stem.clone());
            y_stem
        } else if let Some(e_stem) = word.strip_suffix("es")
            && e_stem.len() >= 2
        {
            let takes_es = e_stem.ends_with("sh")
                || e_stem.ends_with("ch")
                || e_stem.ends_with('x')
                || e_stem.ends_with('z')
                || e_stem.ends_with('s')
                || e_stem.ends_with('o');
            if takes_es {
                cands.push(e_stem.to_string());
                cands.push(stem.to_string());
                e_stem.to_string()
            } else {
                cands.push(stem.to_string());
                cands.push(e_stem.to_string());
                stem.to_string()
            }
        } else {
            cands.push(stem.to_string());
            stem.to_string()
        };

        if let Some((mut phs, pri, sec)) = resolve_stem_with_fallback(&cands, None, 3) {
            append_s_allomorph(&mut phs);
            return Some((phs, pri, sec));
        }
        if !lexicon_root_only {
            for cand in &cands {
                if cand.len() >= 4
                    && let Some((mut phs, pri, sec)) =
                        try_analyze_stress_shifting_suffix(cand, true)
                            .or_else(|| try_analyze_derivational_suffix(cand, true))
                {
                    append_s_allomorph(&mut phs);
                    return Some((phs, pri, sec));
                }
            }
            if let Some((mut phs, pri, sec)) =
                resolve_stem_with_fallback(&[], Some(oov_owned.as_str()), 3)
            {
                append_s_allomorph(&mut phs);
                return Some((phs, pri, sec));
            }
        }
    }

    None
}

/// Linguistically grounded English primary/secondary stress estimator for out-of-vocabulary
/// words produced by `apply_g2p_rules` (penultimate stress before `-tion/-sion/-ic`,
/// antepenultimate stress before `-ity/-ate/-ize/-ify/-ical/-ogy`, final stress on
/// `-eer/-ee/-ese/-ique`, and unstressed prefix avoidance).
fn estimate_oov_stress(word: &str, phs: &[Phoneme]) -> (usize, Option<usize>) {
    const UNSTRESSED_PREFIXES: &[&str] = &[
        "con", "com", "dis", "per", "pre", "pro", "sub", "be", "de", "en", "ex", "im", "in", "ob",
        "re", "un", "a",
    ];
    const FINAL_STRESS_SUFFIXES: &[&str] = &["eer", "ee", "ese", "esque", "ette", "ique", "oon"];
    const PENULT_SUFFIXES: &[&str] = &[
        "tion", "sion", "cion", "cious", "tious", "cial", "tial", "ics", "ic", "ian", "ious",
        "eous",
    ];
    const ANTEPENULT_SUFFIXES: &[&str] = &[
        "ity", "ety", "ate", "ize", "ise", "ify", "ical", "ogy", "omy", "ophy", "graphy", "metry",
        "cracy", "pathy",
    ];

    let nuclei = syllable_nucleus_vowel_indices(phs);
    let syl_count = nuclei.len();
    if syl_count <= 1 {
        return (0, None);
    }

    let has_unstressed_prefix = word.len() >= 5
        && UNSTRESSED_PREFIXES
            .iter()
            .any(|p| word.starts_with(p) && word.len() >= p.len() + 3);

    let pri_syl = if FINAL_STRESS_SUFFIXES.iter().any(|s| word.ends_with(s)) {
        syl_count - 1
    } else if PENULT_SUFFIXES.iter().any(|s| word.ends_with(s)) {
        syl_count - 2
    } else if syl_count >= 3 && ANTEPENULT_SUFFIXES.iter().any(|s| word.ends_with(s)) {
        syl_count - 3
    } else if syl_count == 2 {
        usize::from(has_unstressed_prefix)
    } else {
        select_general_polysyllabic_stress(word, phs, &nuclei, has_unstressed_prefix)
    };

    let primary = nuclei[pri_syl];
    let secondary = if pri_syl >= 2 {
        Some(nuclei[0])
    } else if pri_syl == 0 && syl_count >= 3 {
        let is_heavy_final = word.ends_with("ate")
            || word.ends_with("ize")
            || word.ends_with("ise")
            || word.ends_with("ify");
        Some(nuclei[if is_heavy_final { syl_count - 1 } else { 2 }])
    } else {
        None
    };
    (primary, secondary)
}

fn select_general_polysyllabic_stress(
    word: &str,
    phs: &[Phoneme],
    nuclei: &[usize],
    has_unstressed_prefix: bool,
) -> usize {
    let syl_count = nuclei.len();
    let penult_is_latinate = [
        "a", "o", "us", "um", "is", "on", "en", "al", "ar", "or", "er", "ive", "ous", "ent", "ant",
    ]
    .iter()
    .any(|end| word.ends_with(end));

    let penult_v_idx = nuclei[syl_count - 2];
    let mut penult_ph_pos = 0usize;
    let mut seen_v = 0usize;
    for (i, &p) in phs.iter().enumerate() {
        if p.is_vowel() {
            if seen_v == penult_v_idx {
                penult_ph_pos = i;
                break;
            }
            seen_v += 1;
        }
    }
    let penult_diphthong = penult_ph_pos + 1 < phs.len()
        && phs[penult_ph_pos + 1].is_vowel()
        && is_diphthong_pair(phs[penult_ph_pos], phs[penult_ph_pos + 1]);
    let after_penult = penult_ph_pos + if penult_diphthong { 2 } else { 1 };
    let inter_cons = phs[after_penult..]
        .iter()
        .take_while(|p| !p.is_vowel())
        .count();
    let penult_heavy = penult_diphthong || inter_cons >= 2;

    if penult_heavy || penult_is_latinate {
        syl_count - 2
    } else {
        let ante = syl_count - 3;
        if ante == 0 && has_unstressed_prefix {
            1
        } else {
            ante
        }
    }
}

/// Elovitz (1976) NRL-inspired context-sensitive English letter-to-sound fallback for
/// arbitrary out-of-vocabulary words.
fn apply_g2p_rules(word: &str) -> Vec<Phoneme> {
    let bytes = word.as_bytes();
    let len = bytes.len();
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        let cur = bytes[i];
        if cur == b'\'' {
            i += 1;
            continue;
        }
        if cur == b'e' && i + 1 == len && len > 2 {
            i += 1;
            continue;
        }
        if let Some(step) = match_g2p_quad_or_tri(bytes, i, &mut out) {
            i += step;
            continue;
        }
        if let Some(step) = match_g2p_digraph(bytes, i, &mut out) {
            i += step;
            continue;
        }
        i += match_g2p_single(bytes, i, &mut out);
    }

    if out.is_empty() {
        out.push(Phoneme::Schwa);
    }
    out
}

fn match_g2p_quad_or_tri(bytes: &[u8], i: usize, out: &mut Vec<Phoneme>) -> Option<usize> {
    use Phoneme::{Ah, Aw, Dh, Ee, Eh, Er, L, N, Oh, Oo, S, Schwa, Sh, T, Uu, Zh};

    let rem = &bytes[i..];
    let len = bytes.len();
    let prev = (i > 0).then(|| bytes[i - 1]);

    // 5-letter English orthographic patterns.
    if rem.starts_with(b"cious") || rem.starts_with(b"tious") {
        out.extend_from_slice(&[Sh, Schwa, S]);
        return Some(5);
    }
    if rem.starts_with(b"stion") {
        out.extend_from_slice(&[S, T, Sh, Schwa, N]);
        return Some(5);
    }
    if rem.starts_with(b"ought") {
        out.extend_from_slice(&[Aw, T]);
        return Some(5);
    }

    // 4-letter English patterns.
    if rem == b"stle" && i > 0 {
        out.extend_from_slice(&[S, Schwa, L]);
        return Some(4);
    }
    if rem == b"ther" && prev.is_some_and(is_ascii_vowel_byte) {
        out.extend_from_slice(&[Dh, Er]);
        return Some(4);
    }
    if rem.starts_with(b"eigh") {
        out.extend_from_slice(&[Eh, Ee]);
        return Some(4);
    }
    if rem.starts_with(b"augh") {
        out.push(Aw);
        return Some(4);
    }
    if rem.starts_with(b"ough") {
        if prev == Some(b'b') || (i >= 2 && &bytes[i - 2..i] == b"pl") {
            out.extend_from_slice(&[Ah, Oo]);
        } else {
            out.extend_from_slice(&[Oh, Uu]);
        }
        return Some(4);
    }
    if rem.starts_with(b"tion") {
        out.extend_from_slice(&[Sh, Schwa, N]);
        return Some(4);
    }
    if rem.starts_with(b"sion") {
        let fric = if prev.is_some_and(is_ascii_vowel_byte) {
            Zh
        } else {
            Sh
        };
        out.extend_from_slice(&[fric, Schwa, N]);
        return Some(4);
    }
    if rem.starts_with(b"cial") || rem.starts_with(b"tial") {
        out.extend_from_slice(&[Sh, Schwa, L]);
        return Some(4);
    }
    if rem.starts_with(b"ture") && i > 0 {
        out.extend_from_slice(&[T, Sh, Er]);
        return Some(4);
    }
    if rem.starts_with(b"sure") && i > 0 {
        let fric = if prev.is_some_and(is_ascii_vowel_byte) {
            Zh
        } else {
            Sh
        };
        out.extend_from_slice(&[fric, Er]);
        return Some(4);
    }

    match_g2p_trigraph(rem, i, len, prev, out)
}

fn match_g2p_trigraph(
    rem: &[u8],
    i: usize,
    len: usize,
    prev: Option<u8>,
    out: &mut Vec<Phoneme>,
) -> Option<usize> {
    use Phoneme::{
        Ah, Aw, D, Ee, Eh, Er, F, G, Ih, K, L, N, Oh, Oo, R, S, Schwa, Sh, T, Uu, Y, Zh,
    };

    let head = rem.get(..3)?;
    let exact_end = rem.len() == 3;

    let phs: Option<&[Phoneme]> = match head {
        b"igh" => Some(&[Ah, Ee]),
        b"ign" if exact_end && i > 0 => Some(&[Ah, Ee, N]),
        b"tch" => Some(&[T, Sh]),
        b"dge" => Some(&[D, Zh]),
        b"sch" => Some(&[S, K]),
        b"que" if exact_end => Some(&[K]),
        b"gue" if exact_end => Some(&[G]),
        b"air" | b"are" if head == b"air" || (exact_end && i > 0) => Some(&[Eh, R]),
        b"eer" | b"ier"
            if head == b"eer" || exact_end || matches!(rem.get(3), Some(b'c' | b's')) =>
        {
            Some(&[Ih, R])
        }
        b"ear" => {
            if rem.get(3).copied().is_some_and(|c| !is_ascii_vowel_byte(c)) {
                Some(&[Er])
            } else {
                Some(&[Ih, R])
            }
        }
        b"oor" | b"ore" if head == b"oor" || (exact_end && i > 0) => Some(&[Aw, R]),
        b"our" if exact_end && i > 0 => Some(if len <= 5 { &[Ah, Oo, Er] } else { &[Er] }),
        b"ire" if exact_end && i > 0 => Some(&[Ah, Ee, Er]),
        b"ure" if exact_end && i > 0 => {
            if matches!(prev, Some(b'b' | b'c' | b'f' | b'k' | b'm' | b'p' | b'v')) {
                Some(&[Y, Uu, R])
            } else {
                Some(&[Uu, R])
            }
        }
        b"ous" if exact_end && i > 0 => Some(&[Schwa, S]),
        b"ful" if exact_end && i > 0 => Some(&[F, Uu, L]),
        b"alk" if i > 0 => Some(&[Aw, K]),
        b"all" if exact_end && i > 0 => Some(&[Aw, L]),
        b"ind" if exact_end && len <= 5 => Some(&[Ah, Ee, N, D]),
        b"ild" if exact_end && len <= 5 => Some(&[Ah, Ee, L, D]),
        b"old" if exact_end && len <= 5 => Some(&[Oh, Uu, L, D]),
        b"olt" if exact_end && len <= 5 => Some(&[Oh, Uu, L, T]),
        _ => None,
    };

    if let Some(matched) = phs {
        out.extend_from_slice(matched);
        return Some(3);
    }
    None
}

fn match_g2p_digraph(bytes: &[u8], i: usize, out: &mut Vec<Phoneme>) -> Option<usize> {
    use Phoneme::{F, G, H, K, L, M, N, Ng, R, S, Schwa, Sh, T, Th, W};

    let next = *bytes.get(i + 1)?;
    let pair = [bytes[i], next];
    let len = bytes.len();
    let prev = (i > 0).then(|| bytes[i - 1]);
    let next2 = bytes.get(i + 2).copied();

    // Silent-letter and context-sensitive consonant digraphs.
    let consonant_match: Option<&[Phoneme]> = match &pair {
        b"kn" | b"pn" | b"gn" if i == 0 || (&pair == b"gn" && i + 2 == len) => Some(&[N]),
        b"wr" if i == 0 => Some(&[R]),
        b"wh" => Some(if next2 == Some(b'o') { &[H] } else { &[W] }),
        b"mb" | b"mn" if i + 2 == len => Some(&[M]),
        b"bt" | b"pt" if (&pair == b"bt" && i + 2 == len) || (&pair == b"pt" && i == 0) => {
            Some(&[T])
        }
        b"ps" if i == 0 => Some(&[S]),
        b"gh" => Some(if i == 0 { &[G] } else { &[] }),
        b"le" if i + 2 == len && prev.is_some_and(|p| !is_ascii_vowel_byte(p) && p != b'l') => {
            Some(&[Schwa, L])
        }
        b"ph" => Some(&[F]),
        b"th" => Some(&[Th]),
        b"sh" => Some(&[Sh]),
        b"ch" => Some(&[T, Sh]),
        b"ng" if !matches!(next2, Some(b'e' | b'i' | b'y')) => Some(&[Ng]),
        b"ck" => Some(&[K]),
        b"qu" => Some(&[K, W]),
        b"gu" if matches!(next2, Some(b'e' | b'i' | b'y')) => Some(&[G]),
        b"cc" if matches!(next2, Some(b'e' | b'i' | b'y')) => Some(&[K, S]),
        _ => None,
    };

    if let Some(matched) = consonant_match {
        out.extend_from_slice(matched);
        return Some(2);
    }

    match_g2p_vowel_digraph(pair, i, len, prev, next2, out)
}

fn match_g2p_vowel_digraph(
    pair: [u8; 2],
    i: usize,
    len: usize,
    prev: Option<u8>,
    next2: Option<u8>,
    out: &mut Vec<Phoneme>,
) -> Option<usize> {
    use Phoneme::{Ah, Aw, Ee, Eh, Er, L, Oh, Oo, R, Uu, Y};

    match &pair {
        b"ee" | b"ea" => out.push(Ee),
        b"ah" if i + 2 == len => out.push(Ah),
        b"oo" => out.push(if next2 == Some(b'k') { Uu } else { Oo }),
        b"ai" | b"ay" => out.extend_from_slice(&[Eh, Ee]),
        b"oi" | b"oy" => out.extend_from_slice(&[Aw, Ee]),
        b"ou" => out.extend_from_slice(&[Ah, Oo]),
        b"ow" => {
            if i + 2 == len {
                out.extend_from_slice(&[Oh, Uu]);
            } else {
                out.extend_from_slice(&[Ah, Oo]);
            }
        }
        b"oa" => out.extend_from_slice(&[Oh, Uu]),
        b"au" | b"aw" => out.push(Aw),
        b"ew" => {
            if matches!(prev, Some(b'f' | b'h' | b'm' | b'p' | b'v')) {
                out.extend_from_slice(&[Y, Oo]);
            } else {
                out.push(Oo);
            }
        }
        b"ue" if i + 2 == len => out.push(Oo),
        b"ie" => {
            if i + 2 == len && len <= 4 {
                out.extend_from_slice(&[Ah, Ee]);
            } else {
                out.push(Ee);
            }
        }
        b"ei" => {
            if prev != Some(b'c') && matches!(next2, Some(b'n' | b'g' | b'l')) {
                out.extend_from_slice(&[Eh, Ee]);
            } else {
                out.push(Ee);
            }
        }
        b"ar" => {
            if prev == Some(b'w') {
                out.extend_from_slice(&[Aw, R]);
            } else {
                out.extend_from_slice(&[Ah, R]);
            }
        }
        b"er" | b"ir" | b"ur" if next2.is_none_or(|c| !is_ascii_vowel_byte(c)) => out.push(Er),
        b"or" => out.extend_from_slice(&[Aw, R]),
        b"al" if matches!(next2, Some(b't' | b'd')) && i + 3 == len => {
            out.extend_from_slice(&[Aw, L]);
        }
        _ => return None,
    }
    Some(2)
}

fn match_g2p_single_vowel(bytes: &[u8], i: usize, out: &mut Vec<Phoneme>) -> bool {
    use Phoneme::{Ae, Ah, Ee, Eh, Ih, Oh, Oo, Uh, Uu, Y};

    let len = bytes.len();
    let cur = bytes[i];
    let prev = (i > 0).then(|| bytes[i - 1]);
    let next = bytes.get(i + 1).copied();
    let next2 = bytes.get(i + 2).copied();

    let has_silent_e =
        (i + 3 == len && next.is_some_and(|c| !is_ascii_vowel_byte(c)) && next2 == Some(b'e'))
            || (i + 4 == len
                && next.is_some_and(|c| !is_ascii_vowel_byte(c))
                && next2 == Some(b'l')
                && bytes[i + 3] == b'e');
    let rest = &bytes[i + 1..];
    let before_latinate_palatal = rest.starts_with(b"tion")
        || rest.starts_with(b"sion")
        || rest.starts_with(b"cious")
        || rest.starts_with(b"tious")
        || rest.starts_with(b"cial")
        || rest.starts_with(b"tial");

    match cur {
        b'a' => {
            if has_silent_e || before_latinate_palatal {
                out.extend_from_slice(&[Eh, Ee]);
            } else {
                out.push(Ae);
            }
        }
        b'e' => out.push(if has_silent_e || before_latinate_palatal {
            Ee
        } else {
            Eh
        }),
        b'i' => {
            if has_silent_e {
                out.extend_from_slice(&[Ah, Ee]);
            } else {
                out.push(Ih);
            }
        }
        b'o' => {
            if has_silent_e || before_latinate_palatal {
                out.extend_from_slice(&[Oh, Uu]);
            } else {
                out.push(Ah);
            }
        }
        b'u' => {
            if has_silent_e || before_latinate_palatal {
                if matches!(prev, Some(b'b' | b'c' | b'f' | b'h' | b'm' | b'p' | b'v')) {
                    out.extend_from_slice(&[Y, Oo]);
                } else {
                    out.push(Oo);
                }
            } else {
                out.push(Uh);
            }
        }
        b'y' => {
            if i == 0 {
                out.push(Y);
            } else if has_silent_e {
                out.extend_from_slice(&[Ah, Ee]);
            } else if i + 1 == len {
                let has_earlier_vowel = bytes[..i].iter().copied().any(is_ascii_vowel_byte);
                if has_earlier_vowel {
                    out.push(Ee);
                } else {
                    out.extend_from_slice(&[Ah, Ee]);
                }
            } else {
                out.push(Ih);
            }
        }
        _ => return false,
    }
    true
}

fn match_g2p_single(bytes: &[u8], i: usize, out: &mut Vec<Phoneme>) -> usize {
    use Phoneme::{B, D, F, G, H, K, L, M, N, P, R, S, Schwa, T, V, W, Z, Zh};

    let len = bytes.len();
    let cur = bytes[i];
    let prev = (i > 0).then(|| bytes[i - 1]);
    let next = bytes.get(i + 1).copied();

    if !match_g2p_single_vowel(bytes, i, out) {
        match cur {
            b'b' => out.push(B),
            b'c' => out.push(if matches!(next, Some(b'e' | b'i' | b'y')) {
                S
            } else {
                K
            }),
            b'd' => out.push(D),
            b'f' => out.push(F),
            b'g' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.extend_from_slice(&[D, Zh]);
                } else {
                    out.push(G);
                }
            }
            b'h' => out.push(H),
            b'j' => out.extend_from_slice(&[D, Zh]),
            b'k' | b'q' => out.push(K),
            b'l' => out.push(L),
            b'm' => out.push(M),
            b'n' => out.push(N),
            b'p' => out.push(P),
            b'r' => out.push(R),
            b's' => {
                if next == Some(b'e') && i + 2 == len && prev.is_some_and(is_ascii_vowel_byte) {
                    out.push(Z);
                } else {
                    out.push(S);
                }
            }
            b't' => out.push(T),
            b'v' => out.push(V),
            b'w' => out.push(W),
            b'x' => {
                if i == 0 {
                    out.push(Z);
                } else {
                    out.extend_from_slice(&[K, S]);
                }
            }
            b'z' => out.push(Z),
            _ => out.push(Schwa),
        }
    }

    if next == Some(cur) && !is_ascii_vowel_byte(cur) {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_sentence_with_discourse_deaccenting() {
        let utt = text_to_utterance("Hello world, hello?");
        assert!(utt.is_question);
        assert!(utt.events.len() > 8);
        assert_eq!(utt.events[0].phoneme, Phoneme::Breath);
        let hello_oh_stresses: Vec<f32> = utt
            .events
            .iter()
            .filter(|e| e.phoneme == Phoneme::Oh && e.director.diphthong == DiphthongKind::Ou)
            .map(|e| e.stress)
            .collect();
        assert_eq!(
            hello_oh_stresses.len(),
            2,
            "expected two stressed /oʊ/ nuclei for the two 'hello' occurrences"
        );
        assert!(hello_oh_stresses[0] >= 0.80);
        assert!(
            hello_oh_stresses[1] <= 0.50 && hello_oh_stresses[1] < hello_oh_stresses[0] * 0.65,
            "expected second 'hello' to be discourse-deaccented: {hello_oh_stresses:?}"
        );
    }

    #[test]
    fn pronounces_zone_names_from_the_lexicon() {
        let phones = |text: &str| -> Vec<Phoneme> {
            text_to_utterance(text)
                .events
                .into_iter()
                .map(|event| event.phoneme)
                .filter(|phoneme| !matches!(phoneme, Phoneme::Breath | Phoneme::Silence))
                .collect()
        };
        assert_eq!(
            phones("Skif"),
            vec![Phoneme::S, Phoneme::K, Phoneme::Ih, Phoneme::F]
        );
        assert_eq!(
            phones("Hermann"),
            vec![
                Phoneme::H,
                Phoneme::Er,
                Phoneme::M,
                Phoneme::Schwa,
                Phoneme::N
            ]
        );
        assert!(
            phones("SIRCAA")
                .windows(2)
                .any(|pair| pair == [Phoneme::K, Phoneme::Ah])
        );
        assert!(phones("stalker").starts_with(&[Phoneme::S, Phoneme::T, Phoneme::Aw, Phoneme::K]));
    }

    #[test]
    fn converts_ukrainian_cyrillic_words_and_sentences() {
        let phones = |text: &str| -> Vec<Phoneme> {
            text_to_utterance(text)
                .events
                .into_iter()
                .map(|event| event.phoneme)
                .filter(|phoneme| !matches!(phoneme, Phoneme::Breath | Phoneme::Silence))
                .collect()
        };
        assert_eq!(
            phones("Скіф"),
            vec![Phoneme::S, Phoneme::K, Phoneme::Ee, Phoneme::F]
        );
        assert_eq!(
            phones("Україна"),
            vec![
                Phoneme::Oo,
                Phoneme::K,
                Phoneme::R,
                Phoneme::Ah,
                Phoneme::Y,
                Phoneme::Ee,
                Phoneme::N,
                Phoneme::Ah
            ]
        );
        // Digraph `дж` -> `[D, Zh]`, `щ` -> `[Sh, T, Sh]`, apostrophe iotates `я` -> `[Y, Ah]`.
        assert_eq!(phones("джерело")[..2], [Phoneme::D, Phoneme::Zh]);
        assert_eq!(
            phones("що"),
            vec![Phoneme::Sh, Phoneme::T, Phoneme::Sh, Phoneme::Aw]
        );
        assert_eq!(
            phones("пʼять"),
            vec![Phoneme::P, Phoneme::Y, Phoneme::Ah, Phoneme::T]
        );
        // Mixed Ukrainian + English utterance preserves both scripts and question mark.
        let utt = text_to_utterance("Скіф, ти живий? SIRCAA вже поруч!");
        assert!(utt.events.len() > 15);
    }

    #[test]
    fn handles_out_of_vocabulary_words() {
        let phs = word_to_phonemes("synthesizer");
        assert_eq!(
            phs,
            vec![
                Phoneme::S,
                Phoneme::Ih,
                Phoneme::N,
                Phoneme::Th,
                Phoneme::Schwa,
                Phoneme::S,
                Phoneme::Ah,
                Phoneme::Ee,
                Phoneme::Z,
                Phoneme::Er,
            ]
        );
        assert!(lookup_lexicon("quasar").is_none());
        assert_eq!(
            word_to_phonemes("quasar"),
            vec![
                Phoneme::K,
                Phoneme::W,
                Phoneme::Ae,
                Phoneme::S,
                Phoneme::Ah,
                Phoneme::R,
            ]
        );
    }

    #[test]
    fn parses_director_tags() {
        let utt = text_to_utterance("[whisper] hello [/whisper] [pause:250ms] [stress] world");
        let pause_idx = utt
            .events
            .iter()
            .position(|e| e.phoneme == Phoneme::Silence && e.duration_s == Some(0.25))
            .expect("expected 250ms pause");
        let hello_events: Vec<&PhonemeEvent> = utt.events[..pause_idx]
            .iter()
            .filter(|e| !matches!(e.phoneme, Phoneme::Breath | Phoneme::Silence))
            .collect();
        let world_events: Vec<&PhonemeEvent> = utt.events[pause_idx + 1..]
            .iter()
            .filter(|e| !matches!(e.phoneme, Phoneme::Breath | Phoneme::Silence))
            .collect();
        assert!(hello_events.len() >= 4);
        assert!(
            hello_events.iter().all(|e| e.whisper),
            "all phonemes inside [whisper]...[/whisper] must be whispered"
        );
        assert!(world_events.len() >= 4);
        assert!(
            world_events.iter().all(|e| !e.whisper),
            "[/whisper] must clear whisper mode before 'world'"
        );
        let stressed_er = world_events
            .iter()
            .find(|e| e.phoneme == Phoneme::Er)
            .expect("stressed vowel in 'world'")
            .stress;
        let baseline_er = text_to_utterance("world")
            .events
            .into_iter()
            .find(|e| e.phoneme == Phoneme::Er)
            .expect("baseline vowel in 'world'")
            .stress;
        assert!(
            stressed_er >= 0.99 && stressed_er > baseline_er + 0.05,
            "[stress] must elevate vowel stress ({stressed_er:.2}) above baseline ({baseline_er:.2})"
        );
    }

    #[test]
    fn applies_primary_lexical_stress_and_vowel_reduction() {
        let utt = text_to_utterance("hello");
        // Skip leading Breath (0); "hello" = H(1), Eh(2), L(3), Oh(4, DiphthongKind::Ou).
        assert_eq!(utt.events[2].phoneme, Phoneme::Eh);
        assert_eq!(utt.events[4].phoneme, Phoneme::Oh);
        assert_eq!(utt.events[4].director.diphthong, DiphthongKind::Ou);
        assert!((utt.events[4].stress - 0.85).abs() < 1e-5);
        assert!((utt.events[2].stress - 0.85 * 0.35).abs() < 1e-5);
        assert_eq!(utt.events[5].phoneme, Phoneme::Silence);
    }

    #[test]
    fn inserts_micro_gap_before_vowel_initial_words() {
        // Rounded vowel + vowel ("hello again") inserts a brief linking /w/ glide.
        let utt = text_to_utterance("hello again");
        assert!(
            utt.events
                .iter()
                .any(|e| e.phoneme == Phoneme::W && e.duration_s == Some(0.032)),
            "expected linking /w/ glide in `hello again`"
        );

        // Front high/mid vowel + vowel ("be able") inserts a brief linking /j/ glide.
        let utt_y = text_to_utterance("be able");
        assert!(
            utt_y
                .events
                .iter()
                .any(|e| e.phoneme == Phoneme::Y && e.duration_s == Some(0.032)),
            "expected linking /j/ glide in `be able`"
        );

        // Open/central vowel + vowel ("extra effort") keeps a brief 20 ms hiatus boundary.
        let utt_hiatus = text_to_utterance("extra effort");
        assert!(
            utt_hiatus
                .events
                .iter()
                .any(|e| e.phoneme == Phoneme::Silence && e.duration_s == Some(0.020)),
            "expected brief 20 ms hiatus silence in `extra effort`"
        );

        let utt_single = text_to_utterance("again");
        assert!(
            !utt_single
                .events
                .iter()
                .any(|e| e.phoneme == Phoneme::Silence && e.duration_s == Some(0.020))
        );
        assert!(
            !utt_single.events.iter().any(
                |e| matches!(e.phoneme, Phoneme::W | Phoneme::Y) && e.duration_s == Some(0.032)
            )
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lexicon_covers_demo_words_with_valid_stress_indices() {
        let required = [
            "hello",
            "world",
            "this",
            "glottis",
            "speaking",
            "calibrated",
            "vocal",
            "tract",
            "physics",
            "how",
            "does",
            "voice",
            "sound",
            "today",
            "clear",
            "beginning",
            "there",
            "only",
            "air",
            "cloned",
            "purely",
            "waves",
            "anatomy",
            "natural",
            "human",
            "speech",
            "system",
            "better",
            "much",
            "more",
            "work",
            "start",
            "rust",
            "water",
            "music",
            "people",
            "time",
            "every",
            "about",
            "after",
            "again",
            "always",
            "around",
            "because",
            "before",
            "between",
            "different",
            "first",
            "great",
            "house",
            "little",
            "morning",
            "never",
            "night",
            "other",
            "place",
            "right",
            "should",
            "small",
            "still",
            "story",
            "think",
            "three",
            "through",
            "under",
            "very",
            "where",
            "which",
            "while",
            "without",
            "would",
            "write",
            "years",
            "young",
            "thank",
            "please",
            "welcome",
            "friend",
            "happy",
            "wonderful",
            "amazing",
            "beautiful",
            "listening",
            "hearing",
            "talking",
            "saying",
            "using",
            "engine",
            "model",
            "simple",
            "real",
            "audio",
            "signal",
            "pitch",
            "frequency",
            "resonance",
            "filter",
            "vowel",
            "consonant",
            "breath",
            "whisper",
            "stress",
            "computer",
            "synthesizer",
        ];
        for word in required {
            let Some((phs, stress_idx, secondary_idx)) = lookup_lexicon(word) else {
                panic!("missing required lexicon word: {word}");
            };
            let vowel_count = phs.iter().filter(|p| p.is_vowel()).count();
            assert!(
                stress_idx < vowel_count,
                "invalid stress index {stress_idx} for {word} ({vowel_count} vowels)"
            );
            if let Some(sec) = secondary_idx {
                assert!(
                    sec < vowel_count && sec != stress_idx,
                    "invalid secondary stress index {sec} for {word} (primary={stress_idx}, vowels={vowel_count})"
                );
            }
        }
    }

    #[test]
    fn contractions_dramatic_words_and_nasal_anticipation() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::schedule_utterance;
        use Phoneme::{Ae, Ah, D, Ee, Eh, G, K, L, N, Oo, R, Schwa, Sh, T, W, Z};

        assert_eq!(lookup_lexicon("i'd"), Some((&[Ah, Ee, D][..], 0, None)));
        assert_eq!(lookup_lexicon("id"), Some((&[Ah, Ee, D][..], 0, None)));
        assert_eq!(
            lookup_lexicon("where's"),
            Some((&[W, Eh, R, Z][..], 0, None))
        );
        assert_eq!(
            lookup_lexicon("wheres"),
            Some((&[W, Eh, R, Z][..], 0, None))
        );
        assert_eq!(
            lookup_lexicon("guarantee"),
            Some((&[G, Eh, R, Schwa, N, T, Ee][..], 2, Some(0)))
        );
        assert_eq!(
            lookup_lexicon("actually"),
            Some((&[Ae, K, T, Sh, Oo, Schwa, L, Ee][..], 0, None))
        );

        let utt = text_to_utterance("men");
        assert_eq!(utt.events[0].phoneme, Phoneme::Breath);
        assert_eq!(utt.events[0].duration_s, Some(0.145));

        let profile = SpeakerProfile::neutral_male();
        let sched = schedule_utterance(&utt, &profile.habits);
        let vowel = sched
            .iter()
            .find(|s| s.phoneme == Eh)
            .expect("missing /eh/ in men");
        assert!(vowel.nasal_anticipate > 0.0);
        assert!((vowel.nasal_anticipate - 0.38).abs() < 1e-5);
    }

    #[test]
    fn assigns_distinct_clause_intonation_for_statements_wh_and_yes_no_questions() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::{ClauseKind, schedule_utterance};

        let utt =
            text_to_utterance("I'd pay. But where's the guarantee you actually let my men go?");
        let sched = schedule_utterance(&utt, &SpeakerProfile::gravelly_veteran().habits);
        let has_stmt = sched.iter().any(|s| s.clause_kind == ClauseKind::Statement);
        let has_wh = sched
            .iter()
            .any(|s| s.clause_kind == ClauseKind::WhQuestion);
        assert!(has_stmt, "expected statement clause on `I'd pay.`");
        assert!(has_wh, "expected WH-question clause on `But where's ...?`");

        let multi = text_to_utterance("Hello! How does my voice sound today? Is it clear?");
        let m_sched = schedule_utterance(&multi, &SpeakerProfile::neutral_female().habits);
        assert!(
            m_sched
                .iter()
                .any(|s| s.clause_kind == ClauseKind::Exclamation)
        );
        assert!(
            m_sched
                .iter()
                .any(|s| s.clause_kind == ClauseKind::WhQuestion)
        );
        assert!(
            m_sched
                .iter()
                .any(|s| s.clause_kind == ClauseKind::YesNoQuestion)
        );
    }

    #[test]
    fn parses_pitch_specs_in_hz_and_musical_notes() {
        assert!((parse_pitch_spec_hz("220hz").expect("220hz") - 220.0).abs() < 1e-4);
        assert!((parse_pitch_spec_hz("a3").expect("a3") - 220.0).abs() < 1e-3);
        assert!((parse_pitch_spec_hz("A4").expect("A4") - 440.0).abs() < 1e-3);
        assert!((parse_pitch_spec_hz("c3").expect("c3") - 130.8128).abs() < 0.05);
        assert!((parse_pitch_spec_hz("c4").expect("c4") - 261.6256).abs() < 0.05);
        assert!((parse_pitch_spec_hz("c5").expect("c5") - 523.2511).abs() < 0.05);
        assert!((parse_pitch_spec_hz("f#3").expect("f#3") - 184.9972).abs() < 0.05);
        assert!((parse_pitch_spec_hz("bb3").expect("bb3") - 233.0819).abs() < 0.05);
        assert!(parse_pitch_spec_hz("invalid").is_none());
    }

    #[test]
    fn parses_inline_director_emotion_singing_gas_and_non_speech_tags() {
        let script = "[sigh] [emotion:authority] [twang:0.8] [larynx:-0.4] [effort:0.9] \
                      [tremor:0.5] [vibrato:0.6] [smile:0.6] [distance:0.08m] [angle:75deg] \
                      [gas:helium] [sing:a3] sing [/sing] [gas:sf6] [distance:10m] giant \
                      [laugh] [grunt] [throat-clear] [gasp]";
        let utt = text_to_utterance(script);

        // Non-speech vocalizations emitted with realistic durations.
        assert!(utt.events.iter().any(|e| {
            e.director.vocal_kind == VocalEventKind::Sigh && e.duration_s == Some(0.42)
        }));
        assert!(utt.events.iter().any(|e| {
            e.director.vocal_kind == VocalEventKind::Laugh && e.duration_s == Some(0.42)
        }));
        assert!(utt.events.iter().any(|e| {
            e.director.vocal_kind == VocalEventKind::Grunt && e.duration_s == Some(0.22)
        }));
        assert!(utt.events.iter().any(|e| {
            e.director.vocal_kind == VocalEventKind::ThroatClear && e.duration_s == Some(0.30)
        }));
        assert!(utt.events.iter().any(|e| {
            e.director.vocal_kind == VocalEventKind::Gasp && e.duration_s == Some(0.24)
        }));

        // "sing" phonemes carry all active scalar modifiers + Helium + A3 (220 Hz).
        let sing_vowel = utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Ih && e.director.sing_f0_hz.is_some())
            .expect("missing sung /ih/ in sing");
        assert!((sing_vowel.director.twang - 0.8).abs() < 1e-5);
        assert!((sing_vowel.director.larynx_height - (-0.4)).abs() < 1e-5);
        assert!((sing_vowel.director.effort - 0.9).abs() < 1e-5);
        assert!((sing_vowel.director.tremor - 0.5).abs() < 1e-5);
        assert!((sing_vowel.director.vibrato_depth - 0.6).abs() < 1e-5);
        assert!((sing_vowel.director.smile - 0.6).abs() < 1e-5);
        assert!((sing_vowel.director.mic_distance_m - 0.08).abs() < 1e-5);
        assert!((sing_vowel.director.head_angle_deg - 75.0).abs() < 1e-5);
        assert_eq!(sing_vowel.director.gas_override, Some(GasMedium::Helium));
        assert!((sing_vowel.director.sing_f0_hz.expect("sing hz") - 220.0).abs() < 1e-3);

        // "giant" after [/sing] [gas:sf6] [distance:10m] clears singing and switches gas/distance.
        let giant_vowel = utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Ah && e.director.gas_override == Some(GasMedium::Sf6))
            .expect("missing /ah/ in giant with SF6 gas");
        assert!(giant_vowel.director.sing_f0_hz.is_none());
        assert!((giant_vowel.director.mic_distance_m - 10.0).abs() < 1e-5);

        // Emotion whisper sets whisper flag and resets cleanly on [emotion:neutral].
        let w_utt = text_to_utterance("[emotion:whisper] hello [emotion:neutral] world");
        let hello_v = w_utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Oh)
            .expect("missing hello vowel");
        let world_v = w_utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Er)
            .expect("missing world vowel");
        assert!(hello_v.whisper);
        assert!(!world_v.whisper);
    }

    #[test]
    fn connected_english_allophonic_pipeline_end_to_end() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::{Allophone, ArticulationPhase, schedule_utterance};

        let habits = SpeakerProfile::neutral_male().habits;

        // Unreleased stops + affricate + nuclear accent in dramatic benchmark sentence.
        let utt =
            text_to_utterance("I'd pay. But where's the guarantee you actually let my men go?");
        let sched = schedule_utterance(&utt, &habits);

        // "I'd pay" -> D before P is unreleased; "let my" -> T before M is unreleased.
        assert!(
            sched
                .iter()
                .any(|s| s.phoneme == Phoneme::D && s.allophone == Allophone::Unreleased),
            "expected unreleased /d/ in `I'd pay`"
        );
        assert!(
            sched
                .iter()
                .any(|s| s.phoneme == Phoneme::T && s.allophone == Allophone::Unreleased),
            "expected unreleased /t/ in `let my`"
        );
        // "actually" -> K before T unreleased, T+Sh fused affricate.
        assert!(
            sched
                .iter()
                .any(|s| s.phoneme == Phoneme::K && s.allophone == Allophone::Unreleased),
            "expected unreleased /k/ in `actually`"
        );
        assert!(
            sched.iter().any(|s| {
                s.phoneme == Phoneme::T
                    && s.phase == ArticulationPhase::Burst
                    && s.allophone == Allophone::AffricateStop
            }),
            "expected fused affricate stop in `actually`"
        );
        assert!(
            sched
                .iter()
                .any(|s| s.phoneme == Phoneme::Sh && s.allophone == Allophone::AffricateFric),
            "expected fused affricate fric in `actually`"
        );
        // Both clauses have nuclear accents.
        assert!(
            sched.iter().filter(|s| s.is_nuclear_accent).count() >= 2,
            "expected nuclear clause focus in both clauses"
        );

        // Intervocalic flapping across benchmark words.
        for word in ["better", "water", "calibrated", "city", "little", "later"] {
            let w_sched = schedule_utterance(&text_to_utterance(word), &habits);
            assert!(
                w_sched
                    .iter()
                    .any(|s| s.phoneme == Phoneme::T && s.allophone == Allophone::Flapped),
                "expected intervocalic flapped /t/ in `{word}`"
            );
        }

        // Dark vs. light /l/.
        for word in ["world", "deal", "all", "call", "tell"] {
            let w_sched = schedule_utterance(&text_to_utterance(word), &habits);
            assert!(
                w_sched
                    .iter()
                    .any(|s| s.phoneme == Phoneme::L && s.allophone == Allophone::DarkL),
                "expected dark coda /l/ in `{word}`"
            );
        }
        for word in ["let", "light", "hello"] {
            let w_sched = schedule_utterance(&text_to_utterance(word), &habits);
            assert!(
                w_sched
                    .iter()
                    .any(|s| s.phoneme == Phoneme::L && s.allophone == Allophone::Default),
                "expected light onset /l/ in `{word}`"
            );
        }
    }

    #[test]
    fn enriched_lexicon_covers_dramatic_and_physics_words() {
        let words = [
            "walk",
            "deal",
            "give",
            "word",
            "free",
            "men",
            "let",
            "pay",
            "guarantee",
            "actually",
            "giant",
            "helium",
            "sing",
            "voice",
            "clear",
            "physics",
            "human",
            "breath",
            "chest",
            "throat",
            "sound",
            "authority",
            "exhausted",
            "terrified",
            "urgent",
            "shout",
            "singing",
            "titan",
            "sulfur",
            "larynx",
            "formant",
            "waveguide",
            "syrinx",
        ];
        for word in words {
            let Some((phs, stress_idx, secondary_idx)) = lookup_lexicon(word) else {
                panic!("missing enriched lexicon word: {word}");
            };
            let vowel_count = phs.iter().filter(|p| p.is_vowel()).count();
            assert!(
                stress_idx < vowel_count,
                "invalid stress index {stress_idx} for {word} ({vowel_count} vowels)"
            );
            if let Some(sec) = secondary_idx {
                assert!(
                    sec < vowel_count && sec != stress_idx,
                    "invalid secondary stress index {sec} for {word} (primary={stress_idx}, vowels={vowel_count})"
                );
            }
        }
    }

    #[test]
    fn parses_extended_biometric_material_accent_and_binaural_tags() {
        let script = "[material:cello] [congestion:0.8] [clench:0.7] [hydration:0.2] \
                      [bpm:150] [adrenaline:0.8] [accent:rp] [self-voice:0.6] [azimuth:-60deg] \
                      [pitch:+2st] hello \
                      [material:brass] [cold] [clenched] [dry] [accent:slavic] \
                      [selfvoice:0.3] [azimuth:45] world \
                      [/material] [/cold] [/clenched] [/dry] [/accent] clear";
        let utt = text_to_utterance(script);

        // "hello" vowel (/oh/) carries all explicit numeric/named values.
        let hello_oh = utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Oh)
            .expect("missing /oh/ in hello");
        assert_eq!(
            hello_oh.director.wall_material,
            Some(WallMaterial::SpruceCello)
        );
        assert!((hello_oh.director.congestion - 0.8).abs() < 1e-5);
        assert!((hello_oh.director.jaw_clench - 0.7).abs() < 1e-5);
        assert!((hello_oh.director.hydration - 0.2).abs() < 1e-5);
        assert!((hello_oh.director.heart_rate_bpm - 150.0).abs() < 1e-4);
        assert!((hello_oh.director.adrenaline - 0.8).abs() < 1e-5);
        assert_eq!(hello_oh.director.accent_code, Some(2));
        assert!((hello_oh.director.self_voice_mix - 0.6).abs() < 1e-5);
        assert!((hello_oh.director.azimuth_deg - (-60.0)).abs() < 1e-4);
        assert!((hello_oh.director.f0_shift_st - 2.0).abs() < 1e-5);

        // "world" vowel (/er/) carries shorthand tags ([cold], [clenched], [dry], [selfvoice], bare azimuth).
        let world_er = utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Er)
            .expect("missing /er/ in world");
        assert_eq!(
            world_er.director.wall_material,
            Some(WallMaterial::BrassHorn)
        );
        assert!((world_er.director.congestion - 0.85).abs() < 1e-5);
        assert!((world_er.director.jaw_clench - 0.80).abs() < 1e-5);
        assert!((world_er.director.hydration - 0.15).abs() < 1e-5);
        assert_eq!(world_er.director.accent_code, Some(3));
        assert!((world_er.director.self_voice_mix - 0.3).abs() < 1e-5);
        assert!((world_er.director.azimuth_deg - 45.0).abs() < 1e-4);

        // "clear" vowel (/ih/) resets after closing tags.
        let clear_ih = utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Ih)
            .expect("missing /ih/ in clear");
        assert_eq!(clear_ih.director.wall_material, None);
        assert!((clear_ih.director.congestion - 0.0).abs() < 1e-5);
        assert!((clear_ih.director.jaw_clench - 0.0).abs() < 1e-5);
        assert!((clear_ih.director.hydration - 0.8).abs() < 1e-5);
        assert_eq!(clear_ih.director.accent_code, None);

        // Verify all 6 wall materials and all 8 accents parse via inline tags.
        for (tag, expected) in [
            ("[material:mucosa] a", WallMaterial::LivingMucosa),
            ("[material:cello] a", WallMaterial::SpruceCello),
            ("[material:brass] a", WallMaterial::BrassHorn),
            ("[material:stone] a", WallMaterial::WetStone),
            ("[material:glass] a", WallMaterial::CrystalGlass),
            ("[material:chitin] a", WallMaterial::InsectChitin),
        ] {
            let u = text_to_utterance(tag);
            let v = u
                .events
                .iter()
                .find(|e| e.phoneme.is_vowel())
                .expect("vowel");
            assert_eq!(v.director.wall_material, Some(expected), "tag={tag}");
        }
        for (tag, expected) in [
            ("[accent:neutral] a", 0_u8),
            ("[accent:american] a", 1_u8),
            ("[accent:rp] a", 2_u8),
            ("[accent:slavic] a", 3_u8),
            ("[accent:twang] a", 4_u8),
            ("[accent:french] a", 5_u8),
            ("[accent:tough] a", 6_u8),
            ("[accent:ukrainian-zone] a", 7_u8),
        ] {
            let u = text_to_utterance(tag);
            let v = u
                .events
                .iter()
                .find(|e| e.phoneme.is_vowel())
                .expect("vowel");
            assert_eq!(v.director.accent_code, Some(expected), "tag={tag}");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_and_interpolates_inline_automation_curves_without_leaking_tags() {
        let speech_of = |utt: &Utterance| -> Vec<PhonemeEvent> {
            utt.events
                .iter()
                .copied()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .collect()
        };

        // Reference plain phoneme sequence for leak-detection check.
        let plain = speech_of(&text_to_utterance("hello world"));
        let plain_phs: Vec<Phoneme> = plain.iter().map(|e| e.phoneme).collect();

        // 1. `[oq:0.4->0.8]...[/oq]` ramps monotonically from 0.4 to 0.8 and resets afterwards.
        let oq_utt = text_to_utterance("[oq:0.4->0.8] hello world [/oq]");
        let oq_speech = speech_of(&oq_utt);
        let oq_phs: Vec<Phoneme> = oq_speech.iter().map(|e| e.phoneme).collect();
        assert_eq!(oq_phs, plain_phs, "oq tags must not leak as spoken words");
        let oq_vals: Vec<f32> = oq_speech
            .iter()
            .map(|e| e.director.oq.expect("oq populated"))
            .collect();
        assert!((oq_vals[0] - 0.4).abs() < 1e-5);
        assert!((*oq_vals.last().expect("last") - 0.8).abs() < 1e-5);
        assert!(
            oq_vals.windows(2).all(|w| w[1] > w[0]),
            "oq curve must increase strictly monotonically: {oq_vals:?}"
        );

        // 2. `[tl:4->20]...[/tl]` ramps monotonically from 4 dB to 20 dB without leaking tags.
        let tl_utt = text_to_utterance("[tl:4->20] hello world [/tl]");
        let tl_speech = speech_of(&tl_utt);
        let tl_phs: Vec<Phoneme> = tl_speech.iter().map(|e| e.phoneme).collect();
        assert_eq!(tl_phs, plain_phs, "tl tags must not leak as spoken words");
        let tl_vals: Vec<f32> = tl_speech
            .iter()
            .map(|e| e.director.tilt_db.expect("tilt_db populated"))
            .collect();
        assert!((tl_vals[0] - 4.0).abs() < 1e-4);
        assert!((*tl_vals.last().expect("last") - 20.0).abs() < 1e-4);
        assert!(
            tl_vals.windows(2).all(|w| w[1] > w[0]),
            "tilt curve must increase strictly monotonically: {tl_vals:?}"
        );

        // 3. `[f0:110->160->100]...[/f0]` rises to midpoint peak then descends to 100 Hz.
        let f0_utt = text_to_utterance("[f0:110->160->100] hello world [/f0]");
        let f0_speech = speech_of(&f0_utt);
        let f0_phs: Vec<Phoneme> = f0_speech.iter().map(|e| e.phoneme).collect();
        assert_eq!(f0_phs, plain_phs, "f0 tags must not leak as spoken words");
        let f0_vals: Vec<f32> = f0_speech
            .iter()
            .map(|e| e.director.sing_f0_hz.expect("sing_f0_hz populated"))
            .collect();
        let peak_idx = f0_vals
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        let expected_peak = eval_knots(
            &[110.0, 160.0, 100.0],
            (peak_idx as f32) / ((f0_vals.len() - 1) as f32),
        );
        assert!((f0_vals[0] - 110.0).abs() < 1e-3);
        assert!((f0_vals[peak_idx] - expected_peak).abs() < 1e-3);
        assert!(f0_vals[peak_idx] > 150.0);
        assert!((*f0_vals.last().expect("last") - 100.0).abs() < 1e-3);
        assert!(f0_vals[..=peak_idx].windows(2).all(|w| w[1] > w[0]));
        assert!(f0_vals[peak_idx..].windows(2).all(|w| w[1] < w[0]));

        // 4. `[rate:0.75]...[/rate]` sets rate_scale=0.75 inside span and restores baseline outside.
        let rate_utt = text_to_utterance("[rate:0.75] hello [/rate] world");
        let rate_speech = speech_of(&rate_utt);
        let rate_phs: Vec<Phoneme> = rate_speech.iter().map(|e| e.phoneme).collect();
        assert_eq!(
            rate_phs, plain_phs,
            "rate tags must not leak as spoken words"
        );
        let hello_len = speech_of(&text_to_utterance("hello")).len();
        for ev in &rate_speech[..hello_len] {
            assert!((ev.director.rate_scale - 0.75).abs() < 1e-5);
        }
        for (ev, plain_ev) in rate_speech[hello_len..].iter().zip(&plain[hello_len..]) {
            assert!((ev.director.rate_scale - plain_ev.director.rate_scale).abs() < 1e-5);
            assert!(ev.director.rate_scale > 0.85);
        }

        // 5. Additional multi-knot curves: sq, pitch, larynx, twang, and unclosed span flush.
        let combo = text_to_utterance(
            "[sq:1.5->3.5] [pitch:-2st->+4st->-2st] [larynx:-0.5->+0.4] [twang:0.1->0.8] hello world",
        );
        let combo_speech = speech_of(&combo);
        assert_eq!(
            combo_speech.iter().map(|e| e.phoneme).collect::<Vec<_>>(),
            plain_phs
        );
        let first = combo_speech[0].director;
        let last = combo_speech[combo_speech.len() - 1].director;
        let mid_idx = combo_speech.len() / 2;
        let mid_dir = combo_speech[mid_idx].director;
        let expected_mid_pitch = eval_knots(
            &[-2.0, 4.0, -2.0],
            (mid_idx as f32) / ((combo_speech.len() - 1) as f32),
        );
        assert!((first.sq.expect("sq0") - 1.5).abs() < 1e-4);
        assert!((last.sq.expect("sq1") - 3.5).abs() < 1e-4);
        assert!((first.f0_shift_st - (-2.0)).abs() < 1e-4);
        assert!((mid_dir.f0_shift_st - expected_mid_pitch).abs() < 1e-4);
        assert!(mid_dir.f0_shift_st > 3.0);
        assert!((last.f0_shift_st - (-2.0)).abs() < 1e-4);
        assert!((first.larynx_height - (-0.5)).abs() < 1e-4);
        assert!((last.larynx_height - 0.4).abs() < 1e-4);
        assert!((first.twang - 0.1).abs() < 1e-4);
        assert!((last.twang - 0.8).abs() < 1e-4);
    }

    #[test]
    fn parses_static_voice_quality_tags_and_resets_on_close() {
        let speech_of = |utt: &Utterance| -> Vec<PhonemeEvent> {
            utt.events
                .iter()
                .copied()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .collect()
        };
        let plain_phs: Vec<Phoneme> = speech_of(&text_to_utterance("hello world"))
            .iter()
            .map(|e| e.phoneme)
            .collect();
        let hello_len = speech_of(&text_to_utterance("hello")).len();

        let static_utt =
            text_to_utterance("[oq:0.55] [tilt:12] [f0:130] hello [/oq] [/tilt] [/f0] world");
        let static_speech = speech_of(&static_utt);
        assert_eq!(
            static_speech.iter().map(|e| e.phoneme).collect::<Vec<_>>(),
            plain_phs
        );
        for ev in &static_speech[..hello_len] {
            assert!((ev.director.oq.expect("static oq") - 0.55).abs() < 1e-5);
            assert!((ev.director.tilt_db.expect("static tilt") - 12.0).abs() < 1e-4);
            assert!((ev.director.sing_f0_hz.expect("static f0") - 130.0).abs() < 1e-3);
        }
        for ev in &static_speech[hello_len..] {
            assert_eq!(ev.director.oq, None);
            assert_eq!(ev.director.tilt_db, None);
            assert_eq!(ev.director.sing_f0_hz, None);
        }
    }

    #[test]
    fn marks_word_initial_and_function_word_flags_accurately() {
        let utt = text_to_utterance("The cat sat on a mat.");
        let speech: Vec<PhonemeEvent> = utt
            .events
            .iter()
            .copied()
            .filter(|e| {
                e.director.vocal_kind == VocalEventKind::Speech
                    && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
            })
            .collect();

        // Expected word breakdown:
        // "the" (function), "cat" (content), "sat" (content),
        // "on" (function), "a" (function), "mat" (content).
        let expected_words = [
            ("the", true),
            ("cat", false),
            ("sat", false),
            ("on", true),
            ("a", true),
            ("mat", false),
        ];

        let mut cursor = 0usize;
        for (word, is_fn) in expected_words {
            let phs = word_to_phonemes(word);
            for (ph_idx, expected_ph) in phs.iter().enumerate() {
                let ev = speech[cursor];
                assert_eq!(ev.phoneme, *expected_ph, "word `{word}` ph {ph_idx}");
                assert_eq!(
                    ev.director.word_initial,
                    ph_idx == 0,
                    "word `{word}` ph {ph_idx} word_initial mismatch"
                );
                assert_eq!(
                    ev.director.is_function_word, is_fn,
                    "word `{word}` ph {ph_idx} is_function_word mismatch"
                );
                cursor += 1;
            }
        }
        assert_eq!(cursor, speech.len());

        // `[stress]` on a function word clears `is_function_word`.
        let stressed_fn = text_to_utterance("[stress] the cat");
        let stressed_speech: Vec<PhonemeEvent> = stressed_fn
            .events
            .iter()
            .copied()
            .filter(|e| {
                e.director.vocal_kind == VocalEventKind::Speech
                    && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
            })
            .collect();
        let the_len = word_to_phonemes("the").len();
        assert!(stressed_speech[0].director.word_initial);
        for ev in &stressed_speech[..the_len] {
            assert!(
                !ev.director.is_function_word,
                "[stress] before function word must clear is_function_word"
            );
        }
    }

    #[test]
    fn parses_voice_quality_tension_nasality_and_focus_tags() {
        let speech_of = |utt: &Utterance| -> Vec<PhonemeEvent> {
            utt.events
                .iter()
                .copied()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .collect()
        };
        let plain_phs: Vec<Phoneme> = speech_of(&text_to_utterance("hello world"))
            .iter()
            .map(|e| e.phoneme)
            .collect();

        // 1. Voice-quality presets & clean reset on [/voice] / [voice:modal].
        let script = "[voice:breathy] hello [voice:pressed] world [voice:creaky] sound \
                      [voice:pharyngeal] clear [voice:falsetto] voice [voice:slack] smooth \
                      [/voice] time";
        let utt = text_to_utterance(script);
        let find_v = |ph: Phoneme| {
            utt.events
                .iter()
                .find(|e| e.phoneme == ph)
                .expect("missing test vowel")
                .director
        };
        let d_breathy = find_v(Phoneme::Oh);
        assert!((d_breathy.register_tension - (-0.65)).abs() < 1e-5);
        assert_eq!(d_breathy.tilt_db, Some(9.0));
        let d_pressed = find_v(Phoneme::Er);
        assert!((d_pressed.register_tension - 0.65).abs() < 1e-5);
        assert!((d_pressed.twang - 0.20).abs() < 1e-5);
        assert_eq!(d_pressed.tilt_db, None);
        let d_creaky = find_v(Phoneme::Ah);
        assert!((d_creaky.register_tension - 0.35).abs() < 1e-5);
        assert!((d_creaky.false_fold_engagement - 0.35).abs() < 1e-5);
        assert_eq!(d_creaky.diphthong, DiphthongKind::Au);
        let d_phar = find_v(Phoneme::Ih);
        assert!((d_phar.register_tension - 0.55).abs() < 1e-5);
        assert!((d_phar.larynx_height - (-0.30)).abs() < 1e-5);
        assert!((d_phar.twang - 0.35).abs() < 1e-5);
        let d_falsetto = find_v(Phoneme::Aw);
        assert!((d_falsetto.register_tension - (-0.45)).abs() < 1e-5);
        assert!((d_falsetto.f0_shift_st - 7.0).abs() < 1e-5);
        let d_modal = utt
            .events
            .iter()
            .rfind(|e| e.phoneme == Phoneme::Ah)
            .expect("time /ah/")
            .director;
        assert!(d_modal.register_tension.abs() < 1e-5);
        assert_eq!(d_modal.tilt_db, None);
        assert!(d_modal.f0_shift_st.abs() < 1e-5);

        // 2. Multi-knot `[tension:...]` & `[nasality:...]` curves without tag leakage.
        let curves = text_to_utterance(
            "[tension:-0.5->0.7] [nasality:0.0->0.4] hello world [/nasality] [/tension]",
        );
        let curve_speech = speech_of(&curves);
        assert_eq!(
            curve_speech.iter().map(|e| e.phoneme).collect::<Vec<_>>(),
            plain_phs
        );
        assert!((curve_speech[0].director.register_tension - (-0.5)).abs() < 1e-5);
        assert!((curve_speech.last().expect("last").director.register_tension - 0.7).abs() < 1e-5);
        assert!(
            curve_speech
                .windows(2)
                .all(|w| w[1].director.register_tension > w[0].director.register_tension)
        );
        assert!((curve_speech[0].director.nasality - 0.0).abs() < 1e-5);
        assert!((curve_speech.last().expect("last").director.nasality - 0.4).abs() < 1e-5);
        assert!(
            curve_speech
                .windows(2)
                .all(|w| w[1].director.nasality > w[0].director.nasality)
        );

        // 3. Static `[tension:-0.8]` / `[nasality:0.35]` and contrastive `[focus]...[/focus]`.
        let focus_utt = text_to_utterance(
            "[tension:-0.8] [nasality:0.35] the [focus] red [/focus] door [/tension] [/nasality]",
        );
        let red_eh = focus_utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Eh)
            .expect("red /eh/");
        let door_aw = focus_utt
            .events
            .iter()
            .find(|e| e.phoneme == Phoneme::Aw)
            .expect("door /aw/");
        assert!((red_eh.director.register_tension - (-0.8)).abs() < 1e-5);
        assert!((red_eh.director.nasality - 0.35).abs() < 1e-5);
        assert!((red_eh.director.focus_boost - 1.0).abs() < 1e-5);
        assert!((red_eh.stress - 1.0).abs() < 1e-5);
        assert!(door_aw.director.focus_boost.abs() < 1e-5);
    }

    #[test]
    fn assigns_three_tier_lexical_stress_and_morphological_decomposition() {
        use Phoneme::{Ae, Aw, D, Ee, Eh, G, Ih, K, L, M, N, Oh, P, R, S, Schwa, Sh, T, Uh, Uu, Z};

        // 1. 3-tier lexical stress on multi-syllabic words: Primary (1.0x) > Secondary (0.62x) > Unstressed (0.30x).
        let guar = text_to_utterance("guarantee");
        let vowels: Vec<_> = guar
            .events
            .iter()
            .filter(|e| e.phoneme.is_vowel())
            .collect();
        assert_eq!(vowels.len(), 3); // Eh (sec), Schwa (unstr), Ee (pri)
        assert!((vowels[0].stress - 0.85 * 0.62).abs() < 1e-5);
        assert!((vowels[1].stress - 0.85 * 0.30).abs() < 1e-5);
        assert!((vowels[2].stress - 0.85).abs() < 1e-5);

        for word in [
            "guarantee",
            "calibrated",
            "synthesizer",
            "understanding",
            "electricity",
            "information",
            "conversation",
            "pronunciation",
            "articulation",
            "university",
            "everybody",
            "everything",
            "impossible",
            "interesting",
        ] {
            let (phs, pri, sec) = word_to_phonemes_with_stress(word);
            let vc = phs.iter().filter(|p| p.is_vowel()).count();
            assert!(pri < vc, "invalid primary stress for {word}");
            let sec_idx = sec.unwrap_or_else(|| panic!("expected secondary stress for {word}"));
            assert!(
                sec_idx < vc && sec_idx != pri,
                "invalid secondary stress for {word}"
            );
        }

        // 2. Inflectional `-s/-es` allomorphic voicing: /s/ vs /z/ vs /ɪz/.
        assert_eq!(word_to_phonemes("cats"), vec![K, Ae, T, S]);
        assert_eq!(word_to_phonemes("dogs"), vec![D, Aw, G, Z]);
        assert!(word_to_phonemes("buses").ends_with(&[S, Ih, Z]));
        assert!(word_to_phonemes("boxes").ends_with(&[K, S, Ih, Z]));
        assert!(word_to_phonemes("watches").ends_with(&[T, Sh, Ih, Z]));

        // 3. Inflectional `-ed/-d` allomorphic voicing: /t/ vs /d/ vs /ɪd/.
        assert!(word_to_phonemes("walked").ends_with(&[K, T]));
        assert!(word_to_phonemes("stopped").ends_with(&[P, T]));
        assert!(word_to_phonemes("played").ends_with(&[Eh, Ee, D]));
        assert!(word_to_phonemes("planned").ends_with(&[N, D]));
        assert!(word_to_phonemes("wanted").ends_with(&[T, Ih, D]));
        assert!(word_to_phonemes("needed").ends_with(&[D, Ih, D]));

        // 4. Chomsky-Halle stress-shifting suffixes (`-tion`, `-ic`, `-ity`, `-ee`).
        let (creation_phs, creation_pri, _) = word_to_phonemes_with_stress("creation");
        assert!(creation_phs.ends_with(&[Sh, Schwa, N]));
        assert_eq!(
            creation_pri, 1,
            "primary stress in `creation` falls before -tion"
        );

        let (atomic_phs, atomic_pri, _) = word_to_phonemes_with_stress("atomic");
        assert!(atomic_phs.ends_with(&[M, Ih, K]));
        assert_eq!(atomic_pri, 1, "primary stress in `atomic` falls before -ic");

        let (reality_phs, reality_pri, _) = word_to_phonemes_with_stress("reality");
        assert!(reality_phs.ends_with(&[Ae, L, Schwa, T, Ee]));
        assert_eq!(
            reality_pri, 1,
            "primary stress in `reality` falls before -ity"
        );

        let (trainee_phs, trainee_pri, trainee_sec) = word_to_phonemes_with_stress("trainee");
        assert!(trainee_phs.ends_with(&[N, Ee]));
        assert_eq!(
            trainee_pri, 2,
            "primary stress in `trainee` falls on final -ee"
        );
        assert_eq!(
            trainee_sec,
            Some(0),
            "secondary stress in `trainee` falls on syllable 0"
        );

        // 5. Productive prefixes (`un-`, `re-`, `over-`) preserve root stress + prefix secondary.
        let (unhappy_phs, unhappy_pri, unhappy_sec) = word_to_phonemes_with_stress("unhappy");
        assert!(unhappy_phs.starts_with(&[Uh, N]));
        assert_eq!(unhappy_pri, 1);
        assert_eq!(unhappy_sec, Some(0));

        let (rebuild_phs, rebuild_pri, rebuild_sec) = word_to_phonemes_with_stress("rebuild");
        assert!(rebuild_phs.starts_with(&[R, Ee]));
        assert_eq!(rebuild_pri, 1);
        assert_eq!(rebuild_sec, Some(0));

        let (overcome_phs, overcome_pri, overcome_sec) = word_to_phonemes_with_stress("overcome");
        assert!(overcome_phs.starts_with(&[Oh, Uu]));
        assert_eq!(overcome_pri, 3);
        assert_eq!(overcome_sec, Some(0));
    }

    #[test]
    fn selects_context_sensitive_weak_and_strong_function_words() {
        use Phoneme::{Ae, Aw, Dh, Ee, Er, F, K, N, Oo, R, Schwa, T, Y};

        let speech_phs = |text: &str| -> Vec<Phoneme> {
            text_to_utterance(text)
                .events
                .into_iter()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .map(|e| e.phoneme)
                .collect()
        };

        // "the apple" -> [Dh, Ee, Y(linking), ...] vs "the guarantee" -> [Dh, Schwa, ...].
        assert!(speech_phs("the apple").starts_with(&[Dh, Ee, Y]));
        assert!(speech_phs("the guarantee").starts_with(&[Dh, Schwa]));

        // "to ask" -> [T, Oo, W(linking), ...] vs "to speak" -> [T, Schwa, ...].
        assert!(speech_phs("to ask").starts_with(&[T, Oo, Phoneme::W]));
        assert!(speech_phs("to speak").starts_with(&[T, Schwa]));
        assert!(speech_phs("I want to.").ends_with(&[T, Oo]));

        // "I can speak." (weak /kən/) vs "Yes I can." (strong /kæn/) vs "[focus] can [/focus] speak".
        let weak_can = speech_phs("I can speak.");
        assert!(weak_can.windows(3).any(|w| w == [K, Schwa, N]));
        assert!(speech_phs("Yes I can.").ends_with(&[K, Ae, N]));
        assert!(speech_phs("[focus] can [/focus] speak").starts_with(&[K, Ae, N]));

        // "for" weak /fɚ/ vs strong /fɔr/ clause-final; "from" weak vs strong.
        assert!(speech_phs("for time").starts_with(&[F, Er]));
        assert!(speech_phs("What is it for?").ends_with(&[F, Aw, R]));
        assert!(speech_phs("from home").starts_with(&[F, R, Schwa, Phoneme::M]));
        assert!(speech_phs("Where is it from?").ends_with(&[F, R, Phoneme::Uh, Phoneme::M]));

        // "and" drops /d/ before consonant ("men and women"), keeps /d/ before vowel ("and all").
        let men_and = speech_phs("men and women");
        assert!(men_and.windows(3).any(|w| w == [Schwa, N, Phoneme::W]));
        let and_all = speech_phs("and all");
        assert!(and_all.starts_with(&[Schwa, N, Phoneme::D]));

        // "you" stays /ju/ before vowel ("you actually"), reduces before consonant ("you speak").
        assert!(speech_phs("you actually").starts_with(&[Y, Oo, Phoneme::W]));
        assert!(speech_phs("you speak").starts_with(&[Y, Schwa]));
    }

    #[test]
    fn applies_cross_word_palatalization_nasal_assimilation_flapping_and_auto_phrasing() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::{Allophone, ArticulationPhase, schedule_utterance};
        use Phoneme::{D, M, Ng, Sh, T, Zh};

        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Coalescent palatalization: "let you" -> T+Sh affricate; "did you" -> D+Zh affricate;
        //    "miss you" -> Sh; "as you" -> Zh.
        let let_you = schedule_utterance(&text_to_utterance("let you"), &habits);
        assert!(
            let_you
                .iter()
                .any(|s| s.phoneme == T && s.allophone == Allophone::AffricateStop)
                && let_you
                    .iter()
                    .any(|s| s.phoneme == Sh && s.allophone == Allophone::AffricateFric),
            "expected coalescent /tʃ/ affricate in `let you`"
        );
        let did_you = schedule_utterance(&text_to_utterance("did you"), &habits);
        assert!(
            did_you
                .iter()
                .any(|s| s.phoneme == D && s.allophone == Allophone::AffricateStop)
                && did_you
                    .iter()
                    .any(|s| s.phoneme == Zh && s.allophone == Allophone::AffricateFric),
            "expected coalescent /dʒ/ affricate in `did you`"
        );
        assert!(
            text_to_utterance("miss you")
                .events
                .iter()
                .any(|e| e.phoneme == Sh)
        );
        assert!(
            text_to_utterance("as you")
                .events
                .iter()
                .any(|e| e.phoneme == Zh)
        );

        // 2. Nasal place assimilation: N -> M before P/B/M; N -> Ng before K/G.
        let in_place: Vec<Phoneme> = text_to_utterance("in place")
            .events
            .into_iter()
            .map(|e| e.phoneme)
            .collect();
        assert!(in_place.windows(2).any(|w| w == [M, Phoneme::P]));
        let in_case: Vec<Phoneme> = text_to_utterance("in case")
            .events
            .into_iter()
            .map(|e| e.phoneme)
            .collect();
        assert!(in_case.windows(2).any(|w| w == [Ng, Phoneme::K]));

        // 3. Cross-word alveolar flapping ("let it", "what a", "get a", "at a", "put it", "not a").
        for phrase in ["let it", "what a", "get a", "at a", "put it", "not a"] {
            let sched = schedule_utterance(&text_to_utterance(phrase), &habits);
            assert!(
                sched
                    .iter()
                    .any(|s| s.phoneme == T && s.allophone == Allophone::Flapped),
                "expected cross-word flapped /t/ in `{phrase}`"
            );
        }

        // 4. End-to-end geminate stop fusion ("black cat") and glottalized /t/ ("button").
        let bc_sched = schedule_utterance(&text_to_utterance("black cat"), &habits);
        assert_eq!(
            bc_sched
                .iter()
                .filter(|s| s.phoneme == Phoneme::K && s.phase == ArticulationPhase::Burst)
                .count(),
            1,
            "black cat must fuse K+K into a single release burst"
        );
        let btn_sched = schedule_utterance(&text_to_utterance("button"), &habits);
        assert!(
            btn_sched
                .iter()
                .any(|s| s.phoneme == T && s.allophone == Allophone::Glottalized),
            "button must schedule glottalized coda /t/"
        );

        // 5. Syntactic IntermediatePhrase auto-phrasing on long unpunctuated clauses.
        let long = text_to_utterance(
            "I walked through the quiet forest because the morning air felt cool.",
        );
        assert!(
            long.events.iter().any(|e| {
                e.phoneme == Phoneme::Silence
                    && e.clause_kind == Some(ClauseKind::IntermediatePhrase)
                    && e.duration_s.is_some_and(|d| d >= 0.075)
            }),
            "expected automatic syntactic IntermediatePhrase break before `because`"
        );
        let short = text_to_utterance("I left because it rained.");
        assert!(
            !short
                .events
                .iter()
                .any(|e| e.clause_kind == Some(ClauseKind::IntermediatePhrase)),
            "short < 5 word stretch must not insert syntactic IntermediatePhrase"
        );
    }

    #[test]
    fn lexicon_tables_are_sorted_valid_and_comprehensive() {
        let mut total_words = 0usize;
        for &(letter, table) in lexicon::ALL_TABLES {
            let bucket = char::from(letter);
            assert!(!table.is_empty(), "lexicon bucket `{bucket}` is empty");
            assert!(
                table.windows(2).all(|w| w[0].word < w[1].word),
                "lexicon bucket `{bucket}` must be strictly sorted without duplicates"
            );
            for &entry in table {
                assert_eq!(
                    entry.word.as_bytes()[0],
                    letter,
                    "word `{}` placed in wrong bucket",
                    entry.word
                );
                assert!(
                    !entry.phonemes.is_empty(),
                    "empty phonemes for `{}`",
                    entry.word
                );
                let vc = entry.phonemes.iter().filter(|p| p.is_vowel()).count();
                assert!(
                    usize::from(entry.primary) < vc,
                    "invalid primary stress {} for `{}` ({vc} vowels)",
                    entry.primary,
                    entry.word
                );
                if let Some(sec) = entry.secondary {
                    assert!(
                        usize::from(sec) < vc && sec != entry.primary,
                        "invalid secondary stress {sec} for `{}` (primary={}, vowels={vc})",
                        entry.word,
                        entry.primary
                    );
                }
                assert_eq!(
                    lookup_lexicon(entry.word).map(|(p, _, _)| p),
                    Some(entry.phonemes),
                    "binary search failed for `{}`",
                    entry.word
                );
                total_words += 1;
            }
        }
        assert!(
            total_words >= 2_200,
            "expected >= 2,200 curated lexicon entries, found {total_words}"
        );

        // Key everyday and showcase words recovered from the OOV audit.
        for word in [
            "eighteen",
            "twenty",
            "thirty",
            "forty",
            "sixty",
            "hi",
            "hey",
            "here",
            "one",
            "right",
            "says",
            "honestly",
            "wild",
            "studio",
            "phrase",
            "stories",
            "age",
            "grace",
            "mile",
            "walked",
            "weathered",
            "neural",
            "networks",
            "podcast",
            "baritone",
            "tenor",
            "broadcast",
            "smoky",
            "confidence",
            "executive",
            "clinician",
            "matriarch",
            "unhurried",
            "intricate",
            "dance",
            "heading",
            "afternoon",
            "evolves",
            "winters",
        ] {
            assert!(
                lookup_lexicon(word).is_some(),
                "missing curated audit word `{word}`"
            );
        }
    }

    #[test]
    fn pronounces_all_twenty_character_names_accurately() {
        use Phoneme::{
            Ah, Aw, D, Ee, Eh, Er, Ih, K, L, M, N, Oh, Oo, R, S, Schwa, Sh, T, Th, Uu, V, W, Y, Z,
            Zh,
        };

        let expected: &[(&str, &[Phoneme], usize)] = &[
            ("chloe", &[K, L, Oh, Uu, Ee], 0),
            ("maya", &[M, Ah, Y, Schwa], 0),
            ("zoe", &[Z, Oh, Uu, Ee], 0),
            ("aria", &[Ah, R, Ee, Schwa], 0),
            ("elena", &[Schwa, L, Eh, Ee, N, Schwa], 1),
            ("nadia", &[N, Ah, D, Ee, Schwa], 0),
            ("claire", &[K, L, Eh, R], 0),
            ("simone", &[S, Ih, M, Oh, Uu, N], 1),
            ("eleanor", &[Eh, L, Schwa, N, Aw, R], 0),
            ("marta", &[M, Ah, R, T, Schwa], 0),
            ("liam", &[L, Ee, Schwa, M], 0),
            ("noah", &[N, Oh, Uu, Schwa], 0),
            ("ethan", &[Ee, Th, Schwa, N], 0),
            ("devon", &[D, Eh, V, Schwa, N], 0),
            ("marcus", &[M, Ah, R, K, Schwa, S], 0),
            ("julian", &[D, Zh, Oo, L, Ee, Schwa, N], 0),
            ("david", &[D, Eh, Ee, V, Ih, D], 0),
            ("victor", &[V, Ih, K, T, Er], 0),
            ("arthur", &[Ah, R, Th, Er], 0),
            ("walter", &[W, Aw, L, T, Er], 0),
        ];

        for &(name, want_phs, want_pri) in expected {
            let (phs, pri, _) = word_to_phonemes_with_stress(name);
            assert_eq!(phs, want_phs, "unexpected pronunciation for `{name}`");
            assert_eq!(pri, want_pri, "unexpected primary stress for `{name}`");
        }

        // Chloe specifically starts with /k l/, never /tʃ/.
        let chloe = word_to_phonemes("Chloe");
        assert!(chloe.starts_with(&[K, L]));
        assert!(!chloe.starts_with(&[T, Sh]));
    }

    #[test]
    fn expands_numeric_and_ordinal_tokens_before_g2p() {
        assert_eq!(expand_numeric_token("0"), Some(vec!["zero"]));
        assert_eq!(expand_numeric_token("18"), Some(vec!["eighteen"]));
        assert_eq!(expand_numeric_token("21"), Some(vec!["twenty", "one"]));
        assert_eq!(expand_numeric_token("30"), Some(vec!["thirty"]));
        assert_eq!(expand_numeric_token("40"), Some(vec!["forty"]));
        assert_eq!(expand_numeric_token("60"), Some(vec!["sixty"]));
        assert_eq!(
            expand_numeric_token("1905"),
            Some(vec!["nineteen", "oh", "five"])
        );
        assert_eq!(
            expand_numeric_token("1995"),
            Some(vec!["nineteen", "ninety", "five"])
        );
        assert_eq!(expand_numeric_token("2000"), Some(vec!["two", "thousand"]));
        assert_eq!(
            expand_numeric_token("2026"),
            Some(vec!["twenty", "twenty", "six"])
        );
        assert_eq!(
            expand_numeric_token("1,500"),
            Some(vec!["one", "thousand", "five", "hundred"])
        );
        assert_eq!(expand_numeric_token("1st"), Some(vec!["first"]));
        assert_eq!(expand_numeric_token("2nd"), Some(vec!["second"]));
        assert_eq!(expand_numeric_token("3rd"), Some(vec!["third"]));
        assert_eq!(expand_numeric_token("4th"), Some(vec!["fourth"]));
        assert_eq!(expand_numeric_token("12th"), Some(vec!["twelfth"]));
        assert_eq!(expand_numeric_token("20th"), Some(vec!["twentieth"]));
        assert_eq!(expand_numeric_token("21st"), Some(vec!["twenty", "first"]));

        assert_eq!(word_to_phonemes("18"), word_to_phonemes("eighteen"));
        assert_eq!(word_to_phonemes("21"), word_to_phonemes("twenty-one"));
        assert_eq!(word_to_phonemes("60"), word_to_phonemes("sixty"));
        let mut y1995 = word_to_phonemes("nineteen");
        y1995.extend(word_to_phonemes("ninety"));
        y1995.extend(word_to_phonemes("five"));
        assert_eq!(word_to_phonemes("1995"), y1995);

        let speech_phs = |text: &str| -> Vec<Phoneme> {
            text_to_utterance(text)
                .events
                .into_iter()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .map(|e| e.phoneme)
                .collect()
        };
        assert_eq!(speech_phs("Age 18."), speech_phs("Age eighteen."));
        assert_eq!(speech_phs("twenty-one"), speech_phs("twenty one"));
        assert_eq!(
            speech_phs("In 1995, 21 people came on the 3rd day."),
            speech_phs("In nineteen ninety five, twenty one people came on the third day.")
        );
    }

    #[test]
    fn morphological_voicing_assimilation_and_possessives() {
        use Phoneme::{Ae, D, Ee, Eh, Ih, K, L, M, Ng, Oh, S, Sh, T, Uu, Z};

        // Regular past voicing assimilation: /t/ after voiceless, /d/ after voiced, /ɪd/ after T/D.
        assert!(word_to_phonemes("walked").ends_with(&[K, T]));
        assert!(lookup_lexicon("worked").is_none());
        assert!(word_to_phonemes("worked").ends_with(&[K, T]));
        assert!(lookup_lexicon("baked").is_none());
        assert!(word_to_phonemes("baked").ends_with(&[K, T]));
        assert!(lookup_lexicon("glided").is_none());
        assert!(word_to_phonemes("glided").ends_with(&[D, Ih, D]));

        // Regular plural / 3sg voicing assimilation: /s/, /z/, /ɪz/.
        assert!(lookup_lexicon("brings").is_none());
        assert!(word_to_phonemes("brings").ends_with(&[Ng, Z]));
        assert!(word_to_phonemes("stories").ends_with(&[Ee, Z]));
        assert!(lookup_lexicon("diaries").is_none());
        assert!(word_to_phonemes("diaries").ends_with(&[Ee, Z]));
        assert!(lookup_lexicon("arches").is_none());
        assert!(word_to_phonemes("arches").ends_with(&[T, Sh, Ih, Z]));
        assert!(lookup_lexicon("foxes").is_none());
        assert!(word_to_phonemes("foxes").ends_with(&[K, S, Ih, Z]));

        // Dropped silent-e & doubled consonant `-ing`.
        assert!(lookup_lexicon("making").is_none());
        assert_eq!(word_to_phonemes("making"), vec![M, Eh, Ee, K, Ih, Ng]);

        // Possessive `'s` with exact voicing assimilation.
        assert!(lookup_lexicon("chloe's").is_none());
        assert_eq!(word_to_phonemes("chloe's"), vec![K, L, Oh, Uu, Ee, Z]);
        assert!(lookup_lexicon("cat's").is_none());
        assert_eq!(word_to_phonemes("cat's"), vec![K, Ae, T, S]);
        assert!(lookup_lexicon("alex's").is_none());
        assert_eq!(word_to_phonemes("alex's"), vec![Ae, L, Ih, K, S, Ih, Z]);
    }

    #[test]
    fn elovitz_oov_rules_silent_letters_magic_e_and_stress() {
        use Phoneme::{
            Ae, Ah, B, D, Ee, Eh, Er, F, G, Ih, K, L, M, N, Oh, Oo, P, R, S, Schwa, Sh, T, Uu, V,
            Z, Zh,
        };

        // Confirm every probe word exercises the OOV LTS rules directly.
        for oov in [
            "knoll",
            "gnash",
            "wrack",
            "jamb",
            "bristle",
            "glaze",
            "flume",
            "snipe",
            "strobe",
            "blight",
            "neigh",
            "commotion",
            "tincture",
            "atrocious",
            "veracity",
            "telekinetic",
            "pacify",
            "harmonize",
        ] {
            assert!(
                lookup_lexicon(oov).is_none(),
                "`{oov}` must remain OOV for this test"
            );
        }

        // Silent letters: kn-, gn-, wr-, -mb#, -stle#.
        assert_eq!(word_to_phonemes("knoll"), vec![N, Ah, L]);
        assert_eq!(word_to_phonemes("gnash"), vec![N, Ae, Sh]);
        assert_eq!(word_to_phonemes("wrack"), vec![R, Ae, K]);
        assert_eq!(word_to_phonemes("jamb"), vec![D, Zh, Ae, M]);
        assert_eq!(word_to_phonemes("bristle"), vec![B, R, Ih, S, Schwa, L]);

        // Magic silent-e vowel lengthening (V C e#).
        assert_eq!(word_to_phonemes("glaze"), vec![G, L, Eh, Ee, Z]);
        assert_eq!(word_to_phonemes("flume"), vec![F, L, Oo, M]);
        assert_eq!(word_to_phonemes("snipe"), vec![S, N, Ah, Ee, P]);
        assert_eq!(word_to_phonemes("strobe"), vec![S, T, R, Oh, Uu, B]);

        // Trigraphs and Latinate suffixes: -igh, -eigh, -tion, -ture, -cious.
        assert_eq!(word_to_phonemes("blight"), vec![B, L, Ah, Ee, T]);
        assert_eq!(word_to_phonemes("neigh"), vec![N, Eh, Ee]);
        assert_eq!(word_to_phonemes("tincture"), vec![T, Ih, N, K, T, Sh, Er]);

        let (comm_phs, comm_pri, _) = word_to_phonemes_with_stress("commotion");
        assert_eq!(comm_phs, vec![K, Ah, M, Oh, Uu, Sh, Schwa, N]);
        assert_eq!(
            comm_pri, 1,
            "penultimate stress before `-tion` in `commotion`"
        );

        let (atr_phs, atr_pri, _) = word_to_phonemes_with_stress("atrocious");
        assert_eq!(atr_phs, vec![Ae, T, R, Oh, Uu, Sh, Schwa, S]);
        assert_eq!(
            atr_pri, 1,
            "penultimate stress before `-cious` in `atrocious`"
        );

        let (ver_phs, ver_pri, _) = word_to_phonemes_with_stress("veracity");
        assert_eq!(ver_phs, vec![V, Eh, R, Ae, S, Ih, T, Ee]);
        assert_eq!(ver_pri, 1, "stress immediately before `-ity` in `veracity`");

        let (_, tk_pri, tk_sec) = word_to_phonemes_with_stress("telekinetic");
        assert_eq!(
            tk_pri, 3,
            "penultimate stress before `-ic` in `telekinetic`"
        );
        assert_eq!(tk_sec, Some(0));

        let (_, pac_pri, pac_sec) = word_to_phonemes_with_stress("pacify");
        assert_eq!(
            pac_pri, 0,
            "antepenultimate stress before `-ify` in `pacify`"
        );
        assert_eq!(pac_sec, Some(2));

        let (_, harm_pri, harm_sec) = word_to_phonemes_with_stress("harmonize");
        assert_eq!(
            harm_pri, 0,
            "antepenultimate stress before `-ize` in `harmonize`"
        );
        assert_eq!(harm_sec, Some(2));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn coalesces_native_diphthongs_and_guards_vowel_hiatus() {
        use Phoneme::{Ah, Aw, D, Ee, Eh, G, K, L, N, Oh, P, R, S, Schwa, T, V, W, Y};

        let speech_of = |text: &str| -> Vec<PhonemeEvent> {
            text_to_utterance(text)
                .events
                .into_iter()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .collect()
        };
        let ph_diph = |text: &str| -> Vec<(Phoneme, DiphthongKind)> {
            speech_of(text)
                .into_iter()
                .map(|e| (e.phoneme, e.director.diphthong))
                .collect()
        };

        // 1. All 5 English diphthongs coalesce into single native diphthong events.
        let diphthongs: Vec<(Phoneme, DiphthongKind)> = ph_diph("I'd pay to go now with voice")
            .into_iter()
            .filter(|(_, d)| d.is_diphthong())
            .collect();
        assert_eq!(
            diphthongs,
            vec![
                (Ah, DiphthongKind::Ai),
                (Eh, DiphthongKind::Ei),
                (Oh, DiphthongKind::Ou),
                (Ah, DiphthongKind::Au),
                (Aw, DiphthongKind::Oi),
            ]
        );
        assert_eq!(
            ph_diph("I'd"),
            vec![(Ah, DiphthongKind::Ai), (D, DiphthongKind::None)]
        );
        assert_eq!(
            ph_diph("pay"),
            vec![(P, DiphthongKind::None), (Eh, DiphthongKind::Ei)]
        );
        assert_eq!(
            ph_diph("go"),
            vec![(G, DiphthongKind::None), (Oh, DiphthongKind::Ou)]
        );
        assert_eq!(
            ph_diph("now"),
            vec![(N, DiphthongKind::None), (Ah, DiphthongKind::Au)]
        );
        assert_eq!(
            ph_diph("voice"),
            vec![
                (V, DiphthongKind::None),
                (Aw, DiphthongKind::Oi),
                (S, DiphthongKind::None)
            ]
        );

        // 2. Hiatus-safe words: "chloe" -> [K, L, Oh(Ou), Ee(None)], "create", "chaos", "real".
        assert_eq!(
            ph_diph("chloe"),
            vec![
                (K, DiphthongKind::None),
                (L, DiphthongKind::None),
                (Oh, DiphthongKind::Ou),
                (Ee, DiphthongKind::None),
            ]
        );
        assert_eq!(
            ph_diph("create"),
            vec![
                (K, DiphthongKind::None),
                (R, DiphthongKind::None),
                (Ee, DiphthongKind::None),
                (Eh, DiphthongKind::Ei),
                (T, DiphthongKind::None),
            ]
        );
        assert_eq!(
            ph_diph("chaos"),
            vec![
                (K, DiphthongKind::None),
                (Eh, DiphthongKind::Ei),
                (Ah, DiphthongKind::None),
                (S, DiphthongKind::None),
            ]
        );
        assert_eq!(
            ph_diph("real"),
            vec![
                (R, DiphthongKind::None),
                (Ee, DiphthongKind::None),
                (Schwa, DiphthongKind::None),
                (L, DiphthongKind::None),
            ]
        );

        // 3. Explicit hiatus guard: second vowel carrying primary stress must NOT coalesce.
        let hiatus = build_word_events(
            &[N, Ah, Ee, V],
            1,
            None,
            0.85,
            EventDirectorMod::neutral(),
            false,
            false,
        );
        assert_eq!(hiatus.len(), 4);
        assert_eq!(hiatus[1].director.diphthong, DiphthongKind::None);
        assert!((hiatus[2].stress - 0.85).abs() < 1e-5);

        // 4. V#V linking glides follow diphthong offglide polarity ("my own" -> /j/, "now and" -> /w/).
        assert!(
            text_to_utterance("my own")
                .events
                .iter()
                .any(|e| e.phoneme == Y && e.duration_s == Some(0.032))
        );
        assert!(
            text_to_utterance("now and")
                .events
                .iter()
                .any(|e| e.phoneme == W && e.duration_s == Some(0.032))
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wires_symbolic_nlp_heteronyms_melodies_and_rhetorical_pauses() {
        let split_words = |utt: &Utterance| -> Vec<Vec<PhonemeEvent>> {
            let mut words: Vec<Vec<PhonemeEvent>> = Vec::new();
            for &ev in &utt.events {
                if ev.director.vocal_kind != VocalEventKind::Speech
                    || matches!(ev.phoneme, Phoneme::Silence | Phoneme::Breath)
                {
                    continue;
                }
                if ev.director.word_initial || words.is_empty() {
                    words.push(vec![ev]);
                } else if let Some(last) = words.last_mut() {
                    last.push(ev);
                }
            }
            words
        };
        let vowel_stresses = |word: &[PhonemeEvent]| -> Vec<f32> {
            word.iter()
                .filter(|e| e.phoneme.is_vowel())
                .map(|e| e.stress)
                .collect()
        };

        // 1. Noun/verb heteronym stress shift ("reCORD the REcord", "proTEST the PROtest").
        let rec_words = split_words(&text_to_utterance("We should record the record."));
        let verb_rec = vowel_stresses(&rec_words[2]);
        let noun_rec = vowel_stresses(&rec_words[4]);
        assert!(
            verb_rec[1] > verb_rec[0] * 2.0,
            "verb `record`: {verb_rec:?}"
        );
        assert!(
            noun_rec[0] > noun_rec[1] * 2.0,
            "noun `record`: {noun_rec:?}"
        );

        let prot_words = split_words(&text_to_utterance("They will protest the protest."));
        let verb_prot = vowel_stresses(&prot_words[2]);
        let noun_prot = vowel_stresses(&prot_words[4]);
        assert!(
            verb_prot[1] > verb_prot[0] * 2.0,
            "verb `protest`: {verb_prot:?}"
        );
        assert!(
            noun_prot[0] > noun_prot[1] * 2.0,
            "noun `protest`: {noun_prot:?}"
        );

        // 2. Parenthetical aside ("I'm Elena, thirty." & numeric alignment "I'm Elena, 30.").
        for line in ["I'm Elena, thirty.", "I'm Elena, 30."] {
            let words = split_words(&text_to_utterance(line));
            let age = words.last().expect("age word");
            assert_eq!(
                age[0].director.discourse_melody,
                DiscourseMelody::Parenthetical
            );
            assert!(age[0].director.rate_scale > 1.03);
            assert!(age[0].director.register_tension < -0.05);
            assert_eq!(age[0].director.tilt_db, None);
        }

        // 3. List intonation ("It sounds natural, warm, and easy.").
        let list_words = split_words(&text_to_utterance("It sounds natural, warm, and easy."));
        assert_eq!(
            list_words[2][0].director.discourse_melody,
            DiscourseMelody::ListItem
        );
        assert_eq!(
            list_words[3][0].director.discourse_melody,
            DiscourseMelody::ListItem
        );
        assert_eq!(
            list_words[5][0].director.discourse_melody,
            DiscourseMelody::ListFinal
        );
        assert!((0.30..=0.50).contains(&list_words[5][0].director.focus_boost));

        // 4. Contrast pivot & target + mid-clause rhetorical pre-pause.
        let dram_words = split_words(&text_to_utterance(
            "I'd pay. But where's the guarantee you actually let my men go?",
        ));
        let guarantee = &dram_words[5][0].director;
        assert_eq!(guarantee.discourse_melody, DiscourseMelody::ContrastTarget);
        assert!((0.55..=0.85).contains(&guarantee.focus_boost));
        assert!(guarantee.prominence >= 1.25);

        let mid_contrast = text_to_utterance("She tried hard but winter arrived early.");
        assert!(mid_contrast.events.iter().any(|e| {
            e.phoneme == Phoneme::Silence
                && e.clause_kind.is_none()
                && e.duration_s.is_some_and(|d| (0.025..=0.085).contains(&d))
        }));
        let mid_words = split_words(&mid_contrast);
        assert_eq!(
            mid_words[4][0].director.discourse_melody,
            DiscourseMelody::ContrastTarget
        );

        // 5. Tag questions ("zero neural networks, right?") & Vocatives ("Hello dear, ...").
        let tag_words = split_words(&text_to_utterance(
            "Pure physics, zero neural networks, right?",
        ));
        assert_eq!(
            tag_words.last().expect("right")[0]
                .director
                .discourse_melody,
            DiscourseMelody::TagQuestion
        );
        assert!(tag_words[3][0].director.prominence > tag_words[4][0].director.prominence + 0.15);

        let voc_words = split_words(&text_to_utterance("Hello dear, good morning."));
        assert_eq!(
            voc_words[0][0].director.discourse_melody,
            DiscourseMelody::Vocative
        );
    }

    #[test]
    fn projects_nlp_affective_acting_without_overriding_auto_tilt() {
        let mean_director = |text: &str, f: fn(EventDirectorMod) -> f32| -> f32 {
            let utt = text_to_utterance(text);
            let mut sum = 0.0_f32;
            let mut cnt = 0usize;
            for ev in &utt.events {
                if ev.director.vocal_kind == VocalEventKind::Speech && ev.phoneme.is_vowel() {
                    assert_eq!(ev.director.tilt_db, None);
                    sum += f(ev.director);
                    cnt += 1;
                }
            }
            sum / (cnt.max(1) as f32)
        };
        let calm = "In the quiet dark, listen softly.";
        let wild = "Wild, bright, urgent, shout!";
        let calm_effort = mean_director(calm, |d| d.effort);
        let wild_effort = mean_director(wild, |d| d.effort);
        let calm_tension = mean_director(calm, |d| d.register_tension);
        let wild_tension = mean_director(wild, |d| d.register_tension);
        assert!(
            wild_effort > calm_effort + 0.10,
            "intense speech effort ({wild_effort:.3}) should exceed calm ({calm_effort:.3})"
        );
        assert!(
            wild_tension > calm_tension + 0.12,
            "intense speech tension ({wild_tension:.3}) should exceed calm ({calm_tension:.3})"
        );
    }

    #[test]
    fn applies_syllabic_consonants_and_medial_schwa_syncope() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::{Allophone, schedule_utterance};

        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Word-final post-obstruent syllabic /l̩/ and /n̩/ mark `is_syllabic = true`
        //    and schedule `Allophone::Syllabic`.
        for word in [
            "little", "button", "gentle", "people", "simple", "subtle", "listen", "written",
            "broken", "open", "mountain", "garden", "settles",
        ] {
            let utt = text_to_utterance(word);
            assert!(
                utt.events
                    .iter()
                    .any(|e| matches!(e.phoneme, Phoneme::L | Phoneme::N) && e.director.is_syllabic),
                "expected `is_syllabic = true` coda sonorant in `{word}`"
            );
            let sched = schedule_utterance(&utt, &habits);
            assert!(
                sched.iter().any(|s| s.allophone == Allophone::Syllabic),
                "expected `Allophone::Syllabic` scheduling in `{word}`"
            );
        }

        // "button" elides Schwa -> T(Glottalized) + N(Syllabic);
        // "little" preserves flapped T + Syllabic L.
        let btn_utt = text_to_utterance("button");
        assert!(!btn_utt.events.iter().any(|e| e.phoneme == Phoneme::Schwa));
        let btn_sched = schedule_utterance(&btn_utt, &habits);
        assert!(
            btn_sched
                .iter()
                .any(|s| s.phoneme == Phoneme::T && s.allophone == Allophone::Glottalized)
        );
        assert!(
            btn_sched
                .iter()
                .any(|s| s.phoneme == Phoneme::N && s.allophone == Allophone::Syllabic)
        );

        let lit_sched = schedule_utterance(&text_to_utterance("little"), &habits);
        assert!(
            lit_sched
                .iter()
                .any(|s| s.phoneme == Phoneme::T && s.allophone == Allophone::Flapped)
        );
        assert!(
            lit_sched
                .iter()
                .any(|s| s.phoneme == Phoneme::L && s.allophone == Allophone::Syllabic)
        );

        // 2. Medial schwa syncope compresses weak medial syllables in conversational speech,
        //    while careful/emphasized speech preserves full articulation.
        let vowel_count = |text: &str| -> usize {
            text_to_utterance(text)
                .events
                .iter()
                .filter(|e| e.phoneme.is_vowel())
                .count()
        };
        assert_eq!(
            vowel_count("natural"),
            2,
            "conversational `natural` syncopates to 2 syllables"
        );
        assert_eq!(
            vowel_count("[stress] natural"),
            3,
            "stressed `natural` preserves all 3 vowels"
        );
        assert_eq!(
            vowel_count("different"),
            2,
            "conversational `different` syncopates to 2 syllables"
        );
        assert_eq!(
            vowel_count("[rate:0.75] different"),
            3,
            "slow `different` preserves full articulation"
        );
        assert_eq!(vowel_count("family"), 2);
        assert_eq!(vowel_count("listening"), 2);
        assert_eq!(vowel_count("actually"), 3);
    }

    #[test]
    fn pronounces_steady_ea_exceptions_and_script_a_morphology_accurately() {
        use Phoneme::{Ae, D, Ee, Eh, Er, F, Ih, K, L, M, N, Ng, R, S, Schwa, T, Uh, V, W, Z};

        // `"steady"` and its full family must realize `-ea-` as `/ɛ/` (`Eh`), never `/i/` (`Ee`).
        assert_eq!(
            word_to_phonemes_with_stress("steady"),
            (vec![S, T, Eh, D, Ee], 0, None)
        );
        assert_eq!(
            word_to_phonemes_with_stress("steadier"),
            (vec![S, T, Eh, D, Ee, Er], 0, None)
        );
        assert_eq!(
            word_to_phonemes_with_stress("steadiest"),
            (vec![S, T, Eh, D, Ee, Schwa, S, T], 0, None)
        );
        assert_eq!(
            word_to_phonemes_with_stress("steadily"),
            (vec![S, T, Eh, D, Schwa, L, Ee], 0, None)
        );
        assert_eq!(
            word_to_phonemes_with_stress("steadiness"),
            (vec![S, T, Eh, D, Ee, N, Schwa, S], 0, None)
        );
        assert_eq!(
            word_to_phonemes_with_stress("unsteady"),
            (vec![Uh, N, S, T, Eh, D, Ee], 1, None)
        );
        assert_eq!(
            word_to_phonemes_with_stress("endeavor"),
            (vec![Ih, N, D, Eh, V, Er], 1, None)
        );

        // Morphological stems in Script A yield exact General American pronunciations.
        assert_eq!(word_to_phonemes("wakes"), vec![W, Eh, Ee, K, S]);
        assert_eq!(word_to_phonemes("carrying"), vec![K, Eh, R, Ee, Ih, Ng]);
        assert_eq!(word_to_phonemes("feels"), vec![F, Ee, L, Z]);
        assert_eq!(word_to_phonemes("matters"), vec![M, Ae, T, Er, Z]);
        let wakes_utt = text_to_utterance("wakes");
        let wakes_v = wakes_utt
            .events
            .iter()
            .find(|e| e.phoneme == Eh)
            .expect("wakes /eɪ/");
        assert_eq!(wakes_v.director.diphthong, DiphthongKind::Ei);
    }

    #[test]
    fn schedules_human_sentence_question_comma_em_dash_pauses_and_auto_breaths() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::schedule_utterance;

        let script = "The air, crisp and cold, feels clear, warm, and steady \u{2014} waiting. \
                      Where does that spark come from? Usually one soft breath wakes it! \
                      Bright, sharp, and alive!";
        let utt = text_to_utterance(script);
        let habits = SpeakerProfile::neutral_male().habits;
        let sched = schedule_utterance(&utt, &habits);

        // Comma pauses >= 165 ms, em-dash pause >= 220 ms.
        let cont_pauses: Vec<f32> = sched
            .iter()
            .filter(|s| {
                s.phoneme == Phoneme::Silence
                    && s.clause_kind == ClauseKind::Continuation
                    && s.start_s >= s.clause_end_s - 1e-4
            })
            .map(|s| s.end_s - s.start_s)
            .collect();
        assert!(
            cont_pauses.len() >= 5,
            "expected comma + em-dash continuation pauses, got {cont_pauses:?}"
        );
        assert!(
            cont_pauses.iter().all(|&d| d >= 0.150),
            "all comma/em-dash pauses must be >= 150 ms, got {cont_pauses:?}"
        );
        assert!(
            cont_pauses.iter().any(|&d| d >= 0.220),
            "expected em-dash pause >= 220 ms, got {cont_pauses:?}"
        );

        // Sentence `.` / `!` breaks have >= 400 ms combined silence + automatic pre-sentence breath,
        // and `?` question breaks have >= 540 ms reflective silence + automatic breath.
        let mut stmt_totals = Vec::new();
        let mut quest_totals = Vec::new();
        for w in sched.windows(2) {
            if w[0].phoneme == Phoneme::Silence && w[1].phoneme == Phoneme::Breath {
                let total = (w[0].end_s - w[0].start_s) + (w[1].end_s - w[1].start_s);
                match w[0].clause_kind {
                    ClauseKind::Statement | ClauseKind::Exclamation => stmt_totals.push(total),
                    ClauseKind::WhQuestion | ClauseKind::YesNoQuestion => quest_totals.push(total),
                    _ => {}
                }
            }
        }
        assert_eq!(
            stmt_totals.len(),
            2,
            "expected `.` and `!` inter-sentence breaths"
        );
        assert!(
            stmt_totals.iter().all(|&d| d >= 0.400),
            "sentence `.`/`!` silence+breath must be >= 400 ms, got {stmt_totals:?}"
        );
        assert_eq!(
            quest_totals.len(),
            1,
            "expected `?` inter-sentence reflective breath"
        );
        assert!(
            quest_totals[0] >= 0.540,
            "question `?` silence+breath must be >= 540 ms, got {:.3} s",
            quest_totals[0]
        );

        // Explicit `[breath]` or `[pause:...]` before next sentence must suppress duplicate auto-breath.
        let explicit_br = text_to_utterance("First line. [breath] Second line.");
        let br_count = explicit_br
            .events
            .iter()
            .filter(|e| e.phoneme == Phoneme::Breath)
            .count();
        assert_eq!(
            br_count, 2,
            "expected only leading + explicit `[breath]` (no duplicate auto-breath), got {br_count}"
        );
        let explicit_pause = text_to_utterance("First line. [pause:500ms] Second line.");
        let p_br_count = explicit_pause
            .events
            .iter()
            .filter(|e| e.phoneme == Phoneme::Breath)
            .count();
        assert_eq!(
            p_br_count, 1,
            "explicit `[pause:...]` must suppress automatic inter-sentence breath, got {p_br_count}"
        );
    }

    #[test]
    fn pronounces_vowel_probes_and_script_a_benchmark_words_accurately() {
        use Phoneme::{
            Ah, B, D, Dh, Ee, Eh, Er, Ih, K, L, M, N, Ng, Oo, R, S, Schwa, T, Uh, W, Y, Zh,
        };

        // Vowel probes must render exact open /ɑ/, high front /i/, and high back /u/ (never /æ h/).
        for probe in ["ah", "aah", "aaah"] {
            assert_eq!(
                word_to_phonemes(probe),
                vec![Ah],
                "probe `{probe}` must map to [Ah]"
            );
        }
        for probe in ["ee", "eee", "eeee"] {
            assert_eq!(
                word_to_phonemes(probe),
                vec![Ee],
                "probe `{probe}` must map to [Ee]"
            );
        }
        for probe in ["oo", "ooo", "oooo", "ooh"] {
            assert_eq!(
                word_to_phonemes(probe),
                vec![Oo],
                "probe `{probe}` must map to [Oo]"
            );
        }

        let probe_utt = text_to_utterance("Ah... Ee... Oo...");
        let probe_speech: Vec<Phoneme> = probe_utt
            .events
            .iter()
            .filter(|e| {
                e.director.vocal_kind == VocalEventKind::Speech
                    && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
            })
            .map(|e| e.phoneme)
            .collect();
        assert_eq!(probe_speech, vec![Ah, Ee, Oo]);

        // Script A critical silent-letter, /ʒ/, diphthong, and contraction pronunciations.
        let subtle = word_to_phonemes("subtle");
        assert_eq!(subtle, vec![S, Uh, T, Schwa, L]);
        assert!(!subtle.contains(&B), "`subtle` must have silent b");

        let listen = word_to_phonemes("listen");
        assert_eq!(listen, vec![L, Ih, S, Schwa, N]);
        assert!(!listen.contains(&T), "`listen` must have silent t");

        let measure = word_to_phonemes("measure");
        assert_eq!(measure, vec![M, Eh, Zh, Er]);
        assert!(measure.contains(&Zh));

        let usually = word_to_phonemes("usually");
        assert_eq!(usually, vec![Y, Oo, Zh, Oo, Schwa, L, Ee]);
        assert!(usually.contains(&Zh));

        assert_eq!(word_to_phonemes("quiet"), vec![K, W, Ah, Ee, Schwa, T]);
        let quiet_utt = text_to_utterance("quiet");
        assert!(
            quiet_utt
                .events
                .iter()
                .any(|e| e.phoneme == Ah && e.director.diphthong == DiphthongKind::Ai),
            "`quiet` must coalesce /aɪ/ into DiphthongKind::Ai"
        );
        assert_eq!(word_to_phonemes("carrying"), vec![K, Eh, R, Ee, Ih, Ng]);
        assert_eq!(word_to_phonemes("you'd"), vec![Y, Oo, D]);
        assert_eq!(word_to_phonemes_with_stress("vibration").1, 2);
        assert_eq!(word_to_phonemes_with_stress("vibration").2, Some(0));

        // Function word "the" weak/strong selection in Script A ("the quiet" vs "The air").
        let speech_of = |text: &str| -> Vec<Phoneme> {
            text_to_utterance(text)
                .events
                .into_iter()
                .filter(|e| {
                    e.director.vocal_kind == VocalEventKind::Speech
                        && !matches!(e.phoneme, Phoneme::Silence | Phoneme::Breath)
                })
                .map(|e| e.phoneme)
                .collect()
        };
        assert!(speech_of("the quiet").starts_with(&[Dh, Schwa, K, W]));
        assert!(speech_of("The air").starts_with(&[Dh, Ee, Y, Eh, R]));
    }

    #[test]
    fn connected_speech_motor_pass_handles_coalescence_glides_and_nasal_assimilation_cleanly() {
        use crate::profile::SpeakerProfile;
        use crate::prosody::{Allophone, schedule_utterance};
        use Phoneme::{B, D, G, K, M, N, Ng, P, Sh, T, W, Y, Zh};

        let habits = SpeakerProfile::neutral_male().habits;

        // 1. Cross-word palatal coalescence: /d/ + "you"/"your" -> /dʒ/, /t/ + "you"/"your" -> /tʃ/.
        for phrase in ["would you", "did you", "could you", "would your"] {
            let sc = schedule_utterance(&text_to_utterance(phrase), &habits);
            assert!(
                sc.iter()
                    .any(|s| s.phoneme == D && s.allophone == Allophone::AffricateStop)
                    && sc
                        .iter()
                        .any(|s| s.phoneme == Zh && s.allophone == Allophone::AffricateFric),
                "expected smooth /dʒ/ coalescence in `{phrase}`"
            );
        }
        for phrase in ["let you", "get you", "that you", "get your"] {
            let sc = schedule_utterance(&text_to_utterance(phrase), &habits);
            assert!(
                sc.iter()
                    .any(|s| s.phoneme == T && s.allophone == Allophone::AffricateStop)
                    && sc
                        .iter()
                        .any(|s| s.phoneme == Sh && s.allophone == Allophone::AffricateFric),
                "expected smooth /tʃ/ coalescence in `{phrase}`"
            );
        }
        // Clause pause blocks palatal coalescence across boundaries.
        let paused = text_to_utterance("would, you");
        assert!(!paused.events.iter().any(|e| e.phoneme == Zh));

        // 2. Cross-word intrusive /j, w/ glides schedule at ~24 ms without touching paused or isolated words.
        for phrase in ["the air", "every afternoon"] {
            let utt = text_to_utterance(phrase);
            assert!(
                utt.events
                    .iter()
                    .any(|e| e.phoneme == Y && !e.director.word_initial),
                "expected intrusive /j/ linking glide in `{phrase}`"
            );
            let sc = schedule_utterance(&utt, &habits);
            let glide = sc
                .iter()
                .find(|s| s.phoneme == Y && !s.director.word_initial)
                .expect("scheduled /j/ glide");
            let dur = glide.end_s - glide.start_s;
            assert!(
                (0.019..=0.029).contains(&dur),
                "intrusive /j/ in `{phrase}` should schedule near ~24 ms, got {dur:.4} s"
            );
        }
        for phrase in ["you actually", "through every"] {
            let utt = text_to_utterance(phrase);
            assert!(
                utt.events
                    .iter()
                    .any(|e| e.phoneme == W && !e.director.word_initial),
                "expected intrusive /w/ linking glide in `{phrase}`"
            );
            let sc = schedule_utterance(&utt, &habits);
            let glide = sc
                .iter()
                .find(|s| s.phoneme == W && !s.director.word_initial)
                .expect("scheduled /w/ glide");
            let dur = glide.end_s - glide.start_s;
            assert!(
                (0.019..=0.029).contains(&dur),
                "intrusive /w/ in `{phrase}` should schedule near ~24 ms, got {dur:.4} s"
            );
        }
        assert!(
            !text_to_utterance("the, air")
                .events
                .iter()
                .any(|e| e.phoneme == Y && !e.director.word_initial)
        );

        // 3. Unstressed function/preposition /n/ assimilates place before bilabials and velars,
        //    while isolated words and stressed content words preserve crisp alveolar /n/.
        let phs_of = |text: &str| -> Vec<Phoneme> {
            text_to_utterance(text)
                .events
                .into_iter()
                .map(|e| e.phoneme)
                .collect()
        };
        assert!(phs_of("in place").windows(2).any(|w| w == [M, P]));
        assert!(phs_of("on board").windows(2).any(|w| w == [M, B]));
        assert!(phs_of("can make").windows(2).any(|w| w == [M, M]));
        assert!(phs_of("in case").windows(2).any(|w| w == [Ng, K]));
        assert!(phs_of("can go").windows(2).any(|w| w == [Ng, G]));

        assert!(phs_of("in").contains(&N));
        assert!(phs_of("on").contains(&N));
        assert!(phs_of("can").contains(&N));
        assert!(phs_of("[stress] can go").windows(2).any(|w| w == [N, G]));
        assert!(phs_of("green park").windows(2).any(|w| w == [N, P]));
    }
}
