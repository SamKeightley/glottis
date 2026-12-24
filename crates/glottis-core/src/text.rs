//! Zero-dependency English text-to-phoneme (G2P) and discourse-aware prosody engine.

use std::collections::HashSet;

use crate::nlp::{DiscourseAnalysis, DiscourseRole, TokenAnalysis, analyze_discourse};
use crate::profile::{GasMedium, WallMaterial};
use crate::prosody::{
    ClauseKind, DiphthongKind, DiscourseMelody, EventDirectorMod, Phoneme, PhonemeEvent, Utterance,
    VocalEventKind, accent_code_from_name,
};

/// High-frequency function words that are naturally compressed and de-accented in running speech.
const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "had",
    "has", "have", "he", "her", "him", "his", "i", "if", "in", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "she", "so", "that", "the", "their", "them", "they", "this", "to", "us",
    "was", "we", "were", "with", "you", "your",
];

/// WH-interrogative words whose questions follow a focused falling/dramatic contour rather than
/// a polar yes/no final pitch rise.
const WH_WORDS: &[&str] = &[
    "who", "what", "what's", "where", "where's", "wheres", "when", "why", "how", "which",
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

fn strip_token_affixes(raw: &str) -> (&str, Option<char>) {
    let mut trailing_punct = None;
    let mut end = raw.len();
    for (idx, ch) in raw.char_indices().rev() {
        if ch.is_ascii_alphanumeric() {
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
        .find(|&(_, ch)| ch.is_ascii_alphanumeric())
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
        } else if ch == '\'' || ch == '\u{2019}' {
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
                let mut alpha_chars = raw.chars().filter(char::is_ascii_alphabetic);
                let is_all_caps =
                    alpha_chars.clone().count() > 1 && alpha_chars.all(|c| c.is_ascii_uppercase());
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

/// Converts a single English word (or numeric / hyphenated token) into
/// ``(phonemes, primary_stress_vowel_idx, secondary_stress_vowel_idx)``.
fn word_to_phonemes_with_stress(word: &str) -> (Vec<Phoneme>, usize, Option<usize>) {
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

/// Built-in English lexicon returning
/// `(phonemes, primary_stress_vowel_idx, secondary_stress_vowel_idx)` where stress indices count
/// vowel phonemes (`0`-based, including both elements of diphthong glides).
fn lookup_lexicon(word: &str) -> Option<(&'static [Phoneme], usize, Option<usize>)> {
    lexicon::lookup(word)
}

mod lexicon {
    use crate::prosody::Phoneme::{
        self, Ae, Ah, Aw, B, D, Dh, Ee, Eh, Er, F, G, H, Ih, K, L, M, N, Ng, Oh, Oo, P, R, S,
        Schwa, Sh, T, Th, Uh, Uu, V, W, Y, Z, Zh,
    };

    #[derive(Clone, Copy)]
    pub(super) struct LexEntry {
        pub(super) word: &'static str,
        pub(super) phonemes: &'static [Phoneme],
        pub(super) primary: u8,
        pub(super) secondary: Option<u8>,
    }

    const fn lex(word: &'static str, phonemes: &'static [Phoneme], primary: u8) -> LexEntry {
        LexEntry {
            word,
            phonemes,
            primary,
            secondary: None,
        }
    }

    const fn lex2(
        word: &'static str,
        phonemes: &'static [Phoneme],
        primary: u8,
        secondary: u8,
    ) -> LexEntry {
        LexEntry {
            word,
            phonemes,
            primary,
            secondary: Some(secondary),
        }
    }

    pub(super) fn lookup(word: &str) -> Option<(&'static [Phoneme], usize, Option<usize>)> {
        let first = *word.as_bytes().first()?;
        let table = table_for_byte(first)?;
        let idx = table.binary_search_by_key(&word, |entry| entry.word).ok()?;
        let entry = table[idx];
        Some((
            entry.phonemes,
            usize::from(entry.primary),
            entry.secondary.map(usize::from),
        ))
    }

    const fn table_for_byte(b: u8) -> Option<&'static [LexEntry]> {
        match b {
            b'a' => Some(LEX_A),
            b'b' => Some(LEX_B),
            b'c' => Some(LEX_C),
            b'd' => Some(LEX_D),
            b'e' => Some(LEX_E),
            b'f' => Some(LEX_F),
            b'g' => Some(LEX_G),
            b'h' => Some(LEX_H),
            b'i' => Some(LEX_I),
            b'j' => Some(LEX_J),
            b'k' => Some(LEX_K),
            b'l' => Some(LEX_L),
            b'm' => Some(LEX_M),
            b'n' => Some(LEX_N),
            b'o' => Some(LEX_O),
            b'p' => Some(LEX_P),
            b'q' => Some(LEX_Q),
            b'r' => Some(LEX_R),
            b's' => Some(LEX_S),
            b't' => Some(LEX_T),
            b'u' => Some(LEX_U),
            b'v' => Some(LEX_V),
            b'w' => Some(LEX_W),
            b'x' => Some(LEX_X),
            b'y' => Some(LEX_Y),
            b'z' => Some(LEX_Z),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) const ALL_TABLES: &[(u8, &[LexEntry])] = &[
        (b'a', LEX_A),
        (b'b', LEX_B),
        (b'c', LEX_C),
        (b'd', LEX_D),
        (b'e', LEX_E),
        (b'f', LEX_F),
        (b'g', LEX_G),
        (b'h', LEX_H),
        (b'i', LEX_I),
        (b'j', LEX_J),
        (b'k', LEX_K),
        (b'l', LEX_L),
        (b'm', LEX_M),
        (b'n', LEX_N),
        (b'o', LEX_O),
        (b'p', LEX_P),
        (b'q', LEX_Q),
        (b'r', LEX_R),
        (b's', LEX_S),
        (b't', LEX_T),
        (b'u', LEX_U),
        (b'v', LEX_V),
        (b'w', LEX_W),
        (b'x', LEX_X),
        (b'y', LEX_Y),
        (b'z', LEX_Z),
    ];

    const LEX_A: &[LexEntry] = &[
        lex("a", &[Schwa], 0),
        lex("aaah", &[Ah], 0),
        lex("aah", &[Ah], 0),
        lex("abandon", &[Schwa, B, Ae, N, D, Schwa, N], 1),
        lex("ability", &[Schwa, B, Ih, L, Schwa, T, Ee], 1),
        lex("able", &[Eh, Ee, B, Schwa, L], 0),
        lex("about", &[Schwa, B, Ah, Oo, T], 1),
        lex("above", &[Schwa, B, Uh, V], 1),
        lex("abroad", &[Schwa, B, R, Aw, D], 1),
        lex("absence", &[Ae, B, S, Schwa, N, S], 0),
        lex("absent", &[Ae, B, S, Schwa, N, T], 0),
        lex2("absolute", &[Ae, B, S, Schwa, L, Oo, T], 2, 0),
        lex2("absolutely", &[Ae, B, S, Schwa, L, Oo, T, L, Ee], 2, 0),
        lex("absorb", &[Schwa, B, Z, Aw, R, B], 1),
        lex2("abstract", &[Ae, B, S, T, R, Ae, K, T], 0, 1),
        lex("absurd", &[Schwa, B, S, Er, D], 1),
        lex("abundant", &[Schwa, B, Uh, N, D, Schwa, N, T], 1),
        lex("abuse", &[Schwa, B, Y, Oo, S], 1),
        lex2("academic", &[Ae, K, Schwa, D, Eh, M, Ih, K], 2, 0),
        lex("academy", &[Schwa, K, Ae, D, Schwa, M, Ee], 1),
        lex("accent", &[Ae, K, S, Eh, N, T], 0),
        lex("accept", &[Ae, K, S, Eh, P, T], 1),
        lex("access", &[Ae, K, S, Eh, S], 0),
        lex("accident", &[Ae, K, S, Ih, D, Schwa, N, T], 0),
        lex("accompany", &[Schwa, K, Uh, M, P, Schwa, N, Ee], 1),
        lex("accomplish", &[Schwa, K, Ah, M, P, L, Ih, Sh], 1),
        lex("according", &[Schwa, K, Aw, R, D, Ih, Ng], 1),
        lex("account", &[Schwa, K, Ah, Oo, N, T], 1),
        lex("accurate", &[Ae, K, Y, Er, Schwa, T], 0),
        lex("accuse", &[Schwa, K, Y, Oo, Z], 1),
        lex("ache", &[Eh, Ee, K], 0),
        lex("achieve", &[Schwa, T, Sh, Ee, V], 1),
        lex("acid", &[Ae, S, Ih, D], 0),
        lex("acknowledge", &[Ae, K, N, Ah, L, Ih, D, Zh], 1),
        lex("acoustic", &[Schwa, K, Oo, S, T, Ih, K], 1),
        lex("acquire", &[Schwa, K, W, Ah, Ee, Er], 1),
        lex("acre", &[Eh, Ee, K, Er], 0),
        lex("across", &[Schwa, K, R, Aw, S], 1),
        lex("act", &[Ae, K, T], 0),
        lex("action", &[Ae, K, Sh, Schwa, N], 0),
        lex("active", &[Ae, K, T, Ih, V], 0),
        lex("actor", &[Ae, K, T, Er], 0),
        lex("actress", &[Ae, K, T, R, Ih, S], 0),
        lex("actual", &[Ae, K, T, Sh, Oo, Schwa, L], 0),
        lex("actually", &[Ae, K, T, Sh, Oo, Schwa, L, Ee], 0),
        lex("adapt", &[Schwa, D, Ae, P, T], 1),
        lex("add", &[Ae, D], 0),
        lex("addition", &[Schwa, D, Ih, Sh, Schwa, N], 1),
        lex("address", &[Schwa, D, R, Eh, S], 1),
        lex("adequate", &[Ae, D, Schwa, K, W, Schwa, T], 0),
        lex("adjust", &[Schwa, D, Zh, Uh, S, T], 1),
        lex("admire", &[Ae, D, M, Ah, Ee, Er], 1),
        lex("admit", &[Ae, D, M, Ih, T], 1),
        lex("adopt", &[Schwa, D, Ah, P, T], 1),
        lex("adult", &[Schwa, D, Uh, L, T], 1),
        lex("advance", &[Ae, D, V, Ae, N, S], 1),
        lex("advantage", &[Ae, D, V, Ae, N, T, Ih, D, Zh], 1),
        lex("adventure", &[Ae, D, V, Eh, N, T, Sh, Er], 1),
        lex("advice", &[Ae, D, V, Ah, Ee, S], 1),
        lex("advise", &[Ae, D, V, Ah, Ee, Z], 1),
        lex("affair", &[Schwa, F, Eh, R], 1),
        lex("affect", &[Schwa, F, Eh, K, T], 1),
        lex("afford", &[Schwa, F, Aw, R, D], 1),
        lex("afraid", &[Schwa, F, R, Eh, Ee, D], 1),
        lex("after", &[Ae, F, T, Er], 0),
        lex2("afternoon", &[Ae, F, T, Er, N, Oo, N], 2, 0),
        lex("afterward", &[Ae, F, T, Er, W, Er, D], 0),
        lex("again", &[Schwa, G, Eh, N], 1),
        lex("against", &[Schwa, G, Eh, N, S, T], 1),
        lex("age", &[Eh, Ee, D, Zh], 0),
        lex("aged", &[Eh, Ee, D, Zh, D], 0),
        lex("agency", &[Eh, Ee, D, Zh, Schwa, N, S, Ee], 0),
        lex("agenda", &[Schwa, D, Zh, Eh, N, D, Schwa], 1),
        lex("agent", &[Eh, Ee, D, Zh, Schwa, N, T], 0),
        lex("ages", &[Eh, Ee, D, Zh, Ih, Z], 0),
        lex("aging", &[Eh, Ee, D, Zh, Ih, Ng], 0),
        lex("ago", &[Schwa, G, Oh, Uu], 1),
        lex("agree", &[Schwa, G, R, Ee], 1),
        lex("agreement", &[Schwa, G, R, Ee, M, Schwa, N, T], 1),
        lex("ah", &[Ah], 0),
        lex("ahead", &[Schwa, H, Eh, D], 1),
        lex("aid", &[Eh, Ee, D], 0),
        lex("aim", &[Eh, Ee, M], 0),
        lex("ain't", &[Eh, Ee, N, T], 0),
        lex("air", &[Eh, R], 0),
        lex2("aircraft", &[Eh, R, K, R, Ae, F, T], 0, 1),
        lex2("airline", &[Eh, R, L, Ah, Ee, N], 0, 1),
        lex2("airport", &[Eh, R, P, Aw, R, T], 0, 1),
        lex("airy", &[Eh, R, Ee], 0),
        lex("aisle", &[Ah, Ee, L], 0),
        lex("alarm", &[Schwa, L, Ah, R, M], 1),
        lex("album", &[Ae, L, B, Schwa, M], 0),
        lex("alchemy", &[Ae, L, K, Schwa, M, Ee], 0),
        lex2("alcohol", &[Ae, L, K, Schwa, H, Aw, L], 0, 2),
        lex("alert", &[Schwa, L, Er, T], 1),
        lex("alex", &[Ae, L, Ih, K, S], 0),
        lex2("algorithm", &[Ae, L, G, Er, Ih, Dh, Schwa, M], 0, 2),
        lex("alice", &[Ae, L, Ih, S], 0),
        lex("alien", &[Eh, Ee, L, Ee, Schwa, N], 0),
        lex("align", &[Schwa, L, Ah, Ee, N], 1),
        lex("alike", &[Schwa, L, Ah, Ee, K], 1),
        lex("alive", &[Schwa, L, Ah, Ee, V], 1),
        lex("all", &[Aw, L], 0),
        lex("alley", &[Ae, L, Ee], 0),
        lex("alliance", &[Schwa, L, Ah, Ee, Schwa, N, S], 1),
        lex("allow", &[Schwa, L, Ah, Oo], 1),
        lex("ally", &[Ae, L, Ah, Ee], 0),
        lex("almond", &[Ah, M, Schwa, N, D], 0),
        lex2("almost", &[Aw, L, M, Oh, Uu, S, T], 0, 1),
        lex("alone", &[Schwa, L, Oh, Uu, N], 1),
        lex("along", &[Schwa, L, Aw, Ng], 1),
        lex("aloud", &[Schwa, L, Ah, Oo, D], 1),
        lex2("alphabet", &[Ae, L, F, Schwa, B, Eh, T], 0, 2),
        lex("alpine", &[Ae, L, P, Ah, Ee, N], 0),
        lex2("already", &[Aw, L, R, Eh, D, Ee], 1, 0),
        lex("also", &[Aw, L, S, Oh, Uu], 0),
        lex("alter", &[Aw, L, T, Er], 0),
        lex("alternate", &[Aw, L, T, Er, N, Schwa, T], 0),
        lex("alternative", &[Aw, L, T, Er, N, Schwa, T, Ih, V], 1),
        lex2("although", &[Aw, L, Dh, Oh, Uu], 1, 0),
        lex("alto", &[Ae, L, T, Oh, Uu], 0),
        lex2("always", &[Aw, L, W, Eh, Ee, Z], 0, 1),
        lex("am", &[Ae, M], 0),
        lex("amanda", &[Schwa, M, Ae, N, D, Schwa], 1),
        lex("amateur", &[Ae, M, Schwa, T, Er], 0),
        lex("amaze", &[Schwa, M, Eh, Ee, Z], 1),
        lex("amazing", &[Schwa, M, Eh, Ee, Z, Ih, Ng], 1),
        lex("ambition", &[Ae, M, B, Ih, Sh, Schwa, N], 1),
        lex("ambitious", &[Ae, M, B, Ih, Sh, Schwa, S], 1),
        lex("ambulance", &[Ae, M, B, Y, Schwa, L, Schwa, N, S], 0),
        lex("amend", &[Schwa, M, Eh, N, D], 1),
        lex("america", &[Schwa, M, Eh, R, Ih, K, Schwa], 1),
        lex("american", &[Schwa, M, Eh, R, Ih, K, Schwa, N], 1),
        lex("amid", &[Schwa, M, Ih, D], 1),
        lex("among", &[Schwa, M, Uh, Ng], 1),
        lex("amongst", &[Schwa, M, Uh, Ng, S, T], 1),
        lex("amount", &[Schwa, M, Ah, Oo, N, T], 1),
        lex("ample", &[Ae, M, P, Schwa, L], 0),
        lex2("amplify", &[Ae, M, P, L, Schwa, F, Ah, Ee], 0, 2),
        lex2("amplitude", &[Ae, M, P, L, Schwa, T, Oo, D], 0, 2),
        lex("amuse", &[Schwa, M, Y, Oo, Z], 1),
        lex("amy", &[Eh, Ee, M, Ee], 0),
        lex("an", &[Ae, N], 0),
        lex2("analog", &[Ae, N, Schwa, L, Aw, G], 0, 2),
        lex("analysis", &[Schwa, N, Ae, L, Schwa, S, Ih, S], 1),
        lex("analyst", &[Ae, N, Schwa, L, Ih, S, T], 0),
        lex2("analyze", &[Ae, N, Schwa, L, Ah, Ee, Z], 0, 2),
        lex("anatomy", &[Schwa, N, Ae, T, Schwa, M, Ee], 1),
        lex("ancestor", &[Ae, N, S, Eh, S, T, Er], 0),
        lex("anchor", &[Ae, Ng, K, Er], 0),
        lex("ancient", &[Eh, Ee, N, Sh, Schwa, N, T], 0),
        lex("and", &[Ae, N, D], 0),
        lex("andrew", &[Ae, N, D, R, Oo], 0),
        lex("angel", &[Eh, Ee, N, D, Zh, Schwa, L], 0),
        lex("angela", &[Ae, N, D, Zh, Schwa, L, Schwa], 0),
        lex("anger", &[Ae, Ng, G, Er], 0),
        lex("angle", &[Ae, Ng, G, Schwa, L], 0),
        lex("angry", &[Ae, Ng, G, R, Ee], 0),
        lex("animal", &[Ae, N, Schwa, M, Schwa, L], 0),
        lex2("animate", &[Ae, N, Schwa, M, Eh, Ee, T], 0, 2),
        lex("ankle", &[Ae, Ng, K, Schwa, L], 0),
        lex("anna", &[Ae, N, Schwa], 0),
        lex("announce", &[Schwa, N, Ah, Oo, N, S], 1),
        lex("annoy", &[Schwa, N, Aw, Ee], 1),
        lex("annual", &[Ae, N, Y, Oo, Schwa, L], 0),
        lex("annually", &[Ae, N, Y, Oo, Schwa, L, Ee], 0),
        lex("anonymous", &[Schwa, N, Ah, N, Schwa, M, Schwa, S], 1),
        lex("another", &[Schwa, N, Uh, Dh, Er], 1),
        lex("answer", &[Ae, N, S, Er], 0),
        lex("ant", &[Ae, N, T], 0),
        lex("antenna", &[Ae, N, T, Eh, N, Schwa], 1),
        lex("anthony", &[Ae, N, Th, Schwa, N, Ee], 0),
        lex2("anticipate", &[Ae, N, T, Ih, S, Schwa, P, Eh, Ee, T], 1, 3),
        lex("antique", &[Ae, N, T, Ee, K], 1),
        lex("anxiety", &[Ae, Ng, Z, Ah, Ee, Schwa, T, Ee], 1),
        lex("anxious", &[Ae, Ng, K, Sh, Schwa, S], 0),
        lex("any", &[Eh, N, Ee], 0),
        lex2("anybody", &[Eh, N, Ee, B, Ah, D, Ee], 0, 2),
        lex2("anyhow", &[Eh, N, Ee, H, Ah, Oo], 0, 2),
        lex2("anymore", &[Eh, N, Ee, M, Aw, R], 2, 0),
        lex2("anyone", &[Eh, N, Ee, W, Uh, N], 0, 2),
        lex2("anything", &[Eh, N, Ee, Th, Ih, Ng], 0, 2),
        lex2("anyway", &[Eh, N, Ee, W, Eh, Ee], 0, 2),
        lex2("anywhere", &[Eh, N, Ee, W, Eh, R], 0, 2),
        lex("apart", &[Schwa, P, Ah, R, T], 1),
        lex("apartment", &[Schwa, P, Ah, R, T, M, Schwa, N, T], 1),
        lex("apology", &[Schwa, P, Ah, L, Schwa, D, Zh, Ee], 1),
        lex("apparent", &[Schwa, P, Eh, R, Schwa, N, T], 1),
        lex("appeal", &[Schwa, P, Ee, L], 1),
        lex("appear", &[Schwa, P, Ih, R], 1),
        lex("appearance", &[Schwa, P, Ih, R, Schwa, N, S], 1),
        lex2("appetite", &[Ae, P, Schwa, T, Ah, Ee, T], 0, 2),
        lex("applause", &[Schwa, P, L, Aw, Z], 1),
        lex("apple", &[Ae, P, Schwa, L], 0),
        lex("apply", &[Schwa, P, L, Ah, Ee], 1),
        lex("appoint", &[Schwa, P, Aw, Ee, N, T], 1),
        lex2("appreciate", &[Schwa, P, R, Ee, Sh, Ee, Eh, Ee, T], 1, 3),
        lex("approach", &[Schwa, P, R, Oh, Uu, T, Sh], 1),
        lex("appropriate", &[Schwa, P, R, Oh, Uu, P, R, Ee, Schwa, T], 1),
        lex("approve", &[Schwa, P, R, Oo, V], 1),
        lex("april", &[Eh, Ee, P, R, Schwa, L], 0),
        lex("apron", &[Eh, Ee, P, R, Schwa, N], 0),
        lex("aquarium", &[Schwa, K, W, Eh, R, Ee, Schwa, M], 1),
        lex("arch", &[Ah, R, T, Sh], 0),
        lex2("archetype", &[Ah, R, K, Schwa, T, Ah, Ee, P], 0, 2),
        lex2("architect", &[Ah, R, K, Schwa, T, Eh, K, T], 0, 2),
        lex2("archive", &[Ah, R, K, Ah, Ee, V], 0, 1),
        lex("arctic", &[Ah, R, K, T, Ih, K], 0),
        lex("are", &[Ah, R], 0),
        lex("area", &[Eh, R, Ee, Schwa], 0),
        lex("aren't", &[Ah, R, N, T], 0),
        lex("arena", &[Schwa, R, Ee, N, Schwa], 1),
        lex("argue", &[Ah, R, G, Y, Oo], 0),
        lex("argument", &[Ah, R, G, Y, Schwa, M, Schwa, N, T], 0),
        lex("aria", &[Ah, R, Ee, Schwa], 0),
        lex("arise", &[Schwa, R, Ah, Ee, Z], 1),
        lex("arisen", &[Schwa, R, Ih, Z, Schwa, N], 1),
        lex("arm", &[Ah, R, M], 0),
        lex("armor", &[Ah, R, M, Er], 0),
        lex("arms", &[Ah, R, M, Z], 0),
        lex("army", &[Ah, R, M, Ee], 0),
        lex("arose", &[Schwa, R, Oh, Uu, Z], 1),
        lex("around", &[Schwa, R, Ah, Oo, N, D], 1),
        lex("arrange", &[Schwa, R, Eh, Ee, N, D, Zh], 1),
        lex("array", &[Schwa, R, Eh, Ee], 1),
        lex("arrest", &[Schwa, R, Eh, S, T], 1),
        lex("arrival", &[Schwa, R, Ah, Ee, V, Schwa, L], 1),
        lex("arrive", &[Schwa, R, Ah, Ee, V], 1),
        lex("arrow", &[Eh, R, Oh, Uu], 0),
        lex("art", &[Ah, R, T], 0),
        lex("arthur", &[Ah, R, Th, Er], 0),
        lex("article", &[Ah, R, T, Ih, K, Schwa, L], 0),
        lex("articulate", &[Ah, R, T, Ih, K, Y, Schwa, L, Schwa, T], 1),
        lex2(
            "articulation",
            &[Ah, R, T, Ih, K, Y, Schwa, L, Eh, Ee, Sh, Schwa, N],
            3,
            1,
        ),
        lex2("artificial", &[Ah, R, T, Schwa, F, Ih, Sh, Schwa, L], 2, 0),
        lex("artist", &[Ah, R, T, Ih, S, T], 0),
        lex("artistic", &[Ah, R, T, Ih, S, T, Ih, K], 1),
        lex("as", &[Ae, Z], 0),
        lex("ash", &[Ae, Sh], 0),
        lex("ashamed", &[Schwa, Sh, Eh, Ee, M, D], 1),
        lex("ashes", &[Ae, Sh, Ih, Z], 0),
        lex("aside", &[Schwa, S, Ah, Ee, D], 1),
        lex("ask", &[Ae, S, K], 0),
        lex("asleep", &[Schwa, S, L, Ee, P], 1),
        lex("aspect", &[Ae, S, P, Eh, K, T], 0),
        lex2("asphalt", &[Ae, S, F, Aw, L, T], 0, 1),
        lex("aspire", &[Schwa, S, P, Ah, Ee, Er], 1),
        lex("assemble", &[Schwa, S, Eh, M, B, Schwa, L], 1),
        lex("assert", &[Schwa, S, Er, T], 1),
        lex("assess", &[Schwa, S, Eh, S], 1),
        lex("asset", &[Ae, S, Eh, T], 0),
        lex("assign", &[Schwa, S, Ah, Ee, N], 1),
        lex("assist", &[Schwa, S, Ih, S, T], 1),
        lex("assistant", &[Schwa, S, Ih, S, T, Schwa, N, T], 1),
        lex2("associate", &[Schwa, S, Oh, Uu, S, Ee, Eh, Ee, T], 1, 4),
        lex("assume", &[Schwa, S, Oo, M], 1),
        lex("assure", &[Schwa, Sh, Uu, R], 1),
        lex("asthma", &[Ae, Z, M, Schwa], 0),
        lex("astonish", &[Schwa, S, T, Ah, N, Ih, Sh], 1),
        lex2("astronaut", &[Ae, S, T, R, Schwa, N, Aw, T], 0, 2),
        lex("astronomy", &[Schwa, S, T, R, Ah, N, Schwa, M, Ee], 1),
        lex("at", &[Ae, T], 0),
        lex("ate", &[Eh, Ee, T], 0),
        lex2("athlete", &[Ae, Th, L, Ee, T], 0, 1),
        lex("athletic", &[Ae, Th, L, Eh, T, Ih, K], 1),
        lex("atlas", &[Ae, T, L, Schwa, S], 0),
        lex2("atmosphere", &[Ae, T, M, Schwa, S, F, Ih, R], 0, 2),
        lex2("atmospheric", &[Ae, T, M, Schwa, S, F, Eh, R, Ih, K], 2, 0),
        lex("atom", &[Ae, T, Schwa, M], 0),
        lex("attach", &[Schwa, T, Ae, T, Sh], 1),
        lex("attack", &[Schwa, T, Ae, K], 1),
        lex("attain", &[Schwa, T, Eh, Ee, N], 1),
        lex("attempt", &[Schwa, T, Eh, M, P, T], 1),
        lex("attend", &[Schwa, T, Eh, N, D], 1),
        lex("attention", &[Schwa, T, Eh, N, Sh, Schwa, N], 1),
        lex("attic", &[Ae, T, Ih, K], 0),
        lex2("attitude", &[Ae, T, Schwa, T, Oo, D], 0, 2),
        lex("attorney", &[Schwa, T, Er, N, Ee], 1),
        lex("attract", &[Schwa, T, R, Ae, K, T], 1),
        lex("attractive", &[Schwa, T, R, Ae, K, T, Ih, V], 1),
        lex2("attribute", &[Ae, T, R, Schwa, B, Y, Oo, T], 0, 2),
        lex("auction", &[Aw, K, Sh, Schwa, N], 0),
        lex("audible", &[Aw, D, Schwa, B, Schwa, L], 0),
        lex("audience", &[Aw, D, Ee, Schwa, N, S], 0),
        lex("audio", &[Aw, D, Ee, Oh, Uu], 0),
        lex("audit", &[Aw, D, Ih, T], 0),
        lex("audition", &[Aw, D, Ih, Sh, Schwa, N], 1),
        lex("august", &[Aw, G, Schwa, S, T], 0),
        lex("aunt", &[Ae, N, T], 0),
        lex("aura", &[Aw, R, Schwa], 0),
        lex("authentic", &[Aw, Th, Eh, N, T, Ih, K], 1),
        lex("author", &[Aw, Th, Er], 0),
        lex2(
            "authoritative",
            &[Schwa, Th, Aw, R, Schwa, T, Eh, Ee, T, Ih, V],
            1,
            3,
        ),
        lex("authority", &[Schwa, Th, Aw, R, Ih, T, Ee], 1),
        lex("auto", &[Aw, T, Oh, Uu], 0),
        lex2("automatic", &[Aw, T, Schwa, M, Ae, T, Ih, K], 2, 0),
        lex("autumn", &[Aw, T, Schwa, M], 0),
        lex("available", &[Schwa, V, Eh, Ee, L, Schwa, B, Schwa, L], 1),
        lex2("avalanche", &[Ae, V, Schwa, L, Ae, N, T, Sh], 0, 2),
        lex2("avenue", &[Ae, V, Schwa, N, Oo], 0, 2),
        lex("average", &[Ae, V, Er, Ih, D, Zh], 0),
        lex("avoid", &[Schwa, V, Aw, Ee, D], 1),
        lex("await", &[Schwa, W, Eh, Ee, T], 1),
        lex("awake", &[Schwa, W, Eh, Ee, K], 1),
        lex("award", &[Schwa, W, Aw, R, D], 1),
        lex("aware", &[Schwa, W, Eh, R], 1),
        lex("awareness", &[Schwa, W, Eh, R, N, Schwa, S], 1),
        lex("away", &[Schwa, W, Eh, Ee], 1),
        lex("awesome", &[Aw, S, Schwa, M], 0),
        lex("awful", &[Aw, F, Schwa, L], 0),
        lex("awkward", &[Aw, K, W, Er, D], 0),
        lex("awoke", &[Schwa, W, Oh, Uu, K], 1),
        lex("awoken", &[Schwa, W, Oh, Uu, K, Schwa, N], 1),
        lex("axe", &[Ae, K, S], 0),
        lex("axis", &[Ae, K, S, Ih, S], 0),
        lex("axle", &[Ae, K, S, Schwa, L], 0),
        lex("azimuth", &[Ae, Z, Schwa, M, Schwa, Th], 0),
    ];

    const LEX_B: &[LexEntry] = &[
        lex("baby", &[B, Eh, Ee, B, Ee], 0),
        lex("bachelor", &[B, Ae, T, Sh, Schwa, L, Er], 0),
        lex("back", &[B, Ae, K], 0),
        lex2("background", &[B, Ae, K, G, R, Ah, Oo, N, D], 0, 1),
        lex("bacon", &[B, Eh, Ee, K, Schwa, N], 0),
        lex("bad", &[B, Ae, D], 0),
        lex("badge", &[B, Ae, D, Zh], 0),
        lex("badly", &[B, Ae, D, L, Ee], 0),
        lex("bag", &[B, Ae, G], 0),
        lex("baggage", &[B, Ae, G, Ih, D, Zh], 0),
        lex("bake", &[B, Eh, Ee, K], 0),
        lex("baker", &[B, Eh, Ee, K, Er], 0),
        lex("bakery", &[B, Eh, Ee, K, Er, Ee], 0),
        lex("balance", &[B, Ae, L, Schwa, N, S], 0),
        lex("balanced", &[B, Ae, L, Schwa, N, S, T], 0),
        lex("balcony", &[B, Ae, L, K, Schwa, N, Ee], 0),
        lex("bald", &[B, Aw, L, D], 0),
        lex("ball", &[B, Aw, L], 0),
        lex("ballad", &[B, Ae, L, Schwa, D], 0),
        lex2("ballet", &[B, Ae, L, Eh, Ee], 1, 0),
        lex("balloon", &[B, Schwa, L, Oo, N], 1),
        lex("ballot", &[B, Ae, L, Schwa, T], 0),
        lex2("bamboo", &[B, Ae, M, B, Oo], 1, 0),
        lex("ban", &[B, Ae, N], 0),
        lex("banana", &[B, Schwa, N, Ae, N, Schwa], 1),
        lex("band", &[B, Ae, N, D], 0),
        lex("bandage", &[B, Ae, N, D, Ih, D, Zh], 0),
        lex2("bandwidth", &[B, Ae, N, D, W, Ih, Th], 0, 1),
        lex("bang", &[B, Ae, Ng], 0),
        lex("banish", &[B, Ae, N, Ih, Sh], 0),
        lex("bank", &[B, Ae, Ng, K], 0),
        lex("banker", &[B, Ae, Ng, K, Er], 0),
        lex("banner", &[B, Ae, N, Er], 0),
        lex("banquet", &[B, Ae, Ng, K, W, Ih, T], 0),
        lex("bar", &[B, Ah, R], 0),
        lex("bare", &[B, Eh, R], 0),
        lex("barely", &[B, Eh, R, L, Ee], 0),
        lex("bargain", &[B, Ah, R, G, Schwa, N], 0),
        lex2("baritone", &[B, Eh, R, Ih, T, Oh, Uu, N], 0, 2),
        lex("bark", &[B, Ah, R, K], 0),
        lex("barn", &[B, Ah, R, N], 0),
        lex("baroque", &[B, Schwa, R, Oh, Uu, K], 1),
        lex("barrel", &[B, Eh, R, Schwa, L], 0),
        lex("barrier", &[B, Eh, R, Ee, Er], 0),
        lex("base", &[B, Eh, Ee, S], 0),
        lex2("baseball", &[B, Eh, Ee, S, B, Aw, L], 0, 2),
        lex("basement", &[B, Eh, Ee, S, M, Schwa, N, T], 0),
        lex("basic", &[B, Eh, Ee, S, Ih, K], 0),
        lex("basically", &[B, Eh, Ee, S, Ih, K, L, Ee], 0),
        lex("basin", &[B, Eh, Ee, S, Schwa, N], 0),
        lex("basis", &[B, Eh, Ee, S, Ih, S], 0),
        lex("basket", &[B, Ae, S, K, Ih, T], 0),
        lex2("basketball", &[B, Ae, S, K, Ih, T, B, Aw, L], 0, 2),
        lex("bass", &[B, Eh, Ee, S], 0),
        lex("bat", &[B, Ae, T], 0),
        lex("batch", &[B, Ae, T, Sh], 0),
        lex("bath", &[B, Ae, Th], 0),
        lex("bathe", &[B, Eh, Ee, Dh], 0),
        lex2("bathroom", &[B, Ae, Th, R, Oo, M], 0, 1),
        lex("battery", &[B, Ae, T, Er, Ee], 0),
        lex("battle", &[B, Ae, T, Schwa, L], 0),
        lex("bay", &[B, Eh, Ee], 0),
        lex("be", &[B, Ee], 0),
        lex("beach", &[B, Ee, T, Sh], 0),
        lex("beacon", &[B, Ee, K, Schwa, N], 0),
        lex("bead", &[B, Ee, D], 0),
        lex("beak", &[B, Ee, K], 0),
        lex("beam", &[B, Ee, M], 0),
        lex("bean", &[B, Ee, N], 0),
        lex("bear", &[B, Eh, R], 0),
        lex("beard", &[B, Ih, R, D], 0),
        lex("bearing", &[B, Eh, R, Ih, Ng], 0),
        lex("beast", &[B, Ee, S, T], 0),
        lex("beat", &[B, Ee, T], 0),
        lex("beautiful", &[B, Y, Oo, T, Ih, F, Schwa, L], 0),
        lex("beauty", &[B, Y, Oo, T, Ee], 0),
        lex("became", &[B, Ih, K, Eh, Ee, M], 1),
        lex("because", &[B, Ih, K, Aw, Z], 1),
        lex("become", &[B, Ih, K, Uh, M], 1),
        lex("bed", &[B, Eh, D], 0),
        lex2("bedroom", &[B, Eh, D, R, Oo, M], 0, 1),
        lex("bee", &[B, Ee], 0),
        lex("beef", &[B, Ee, F], 0),
        lex("been", &[B, Ih, N], 0),
        lex("beer", &[B, Ih, R], 0),
        lex("beetle", &[B, Ee, T, Schwa, L], 0),
        lex("before", &[B, Ih, F, Aw, R], 1),
        lex("began", &[B, Ih, G, Ae, N], 1),
        lex("beggar", &[B, Eh, G, Er], 0),
        lex("begin", &[B, Ih, G, Ih, N], 1),
        lex("beginning", &[B, Ih, G, Ih, N, Ih, Ng], 1),
        lex("begun", &[B, Ih, G, Uh, N], 1),
        lex("behalf", &[B, Ih, H, Ae, F], 1),
        lex("behave", &[B, Ih, H, Eh, Ee, V], 1),
        lex("behavior", &[B, Ih, H, Eh, Ee, V, Y, Er], 1),
        lex("behind", &[B, Ih, H, Ah, Ee, N, D], 1),
        lex("beige", &[B, Eh, Ee, Zh], 0),
        lex("being", &[B, Ee, Ih, Ng], 0),
        lex("belief", &[B, Ih, L, Ee, F], 1),
        lex("believe", &[B, Ih, L, Ee, V], 1),
        lex("bell", &[B, Eh, L], 0),
        lex("belly", &[B, Eh, L, Ee], 0),
        lex("belong", &[B, Ih, L, Aw, Ng], 1),
        lex("beloved", &[B, Ih, L, Uh, V, Ih, D], 1),
        lex("below", &[B, Ih, L, Oh, Uu], 1),
        lex("belt", &[B, Eh, L, T], 0),
        lex("ben", &[B, Eh, N], 0),
        lex("bench", &[B, Eh, N, T, Sh], 0),
        lex("bend", &[B, Eh, N, D], 0),
        lex("beneath", &[B, Ih, N, Ee, Th], 1),
        lex("benefit", &[B, Eh, N, Schwa, F, Ih, T], 0),
        lex("benign", &[B, Ih, N, Ah, Ee, N], 1),
        lex("benjamin", &[B, Eh, N, D, Zh, Schwa, M, Ih, N], 0),
        lex("bent", &[B, Eh, N, T], 0),
        lex("berry", &[B, Eh, R, Ee], 0),
        lex("beside", &[B, Ih, S, Ah, Ee, D], 1),
        lex("besides", &[B, Ih, S, Ah, Ee, D, Z], 1),
        lex("best", &[B, Eh, S, T], 0),
        lex("bet", &[B, Eh, T], 0),
        lex("betray", &[B, Ih, T, R, Eh, Ee], 1),
        lex("better", &[B, Eh, T, Er], 0),
        lex("between", &[B, Ih, T, W, Ee, N], 1),
        lex("beverage", &[B, Eh, V, Er, Ih, D, Zh], 0),
        lex("beware", &[B, Ih, W, Eh, R], 1),
        lex("beyond", &[B, Ee, Ah, N, D], 1),
        lex("bias", &[B, Ah, Ee, Schwa, S], 0),
        lex("bible", &[B, Ah, Ee, B, Schwa, L], 0),
        lex("bicycle", &[B, Ah, Ee, S, Ih, K, Schwa, L], 0),
        lex("bid", &[B, Ih, D], 0),
        lex("big", &[B, Ih, G], 0),
        lex("bike", &[B, Ah, Ee, K], 0),
        lex("bill", &[B, Ih, L], 0),
        lex("billion", &[B, Ih, L, Y, Schwa, N], 0),
        lex("bin", &[B, Ih, N], 0),
        lex2("binary", &[B, Ah, Ee, N, Eh, R, Ee], 0, 2),
        lex("bind", &[B, Ah, Ee, N, D], 0),
        lex("biology", &[B, Ah, Ee, Ah, L, Schwa, D, Zh, Ee], 2),
        lex2("biometric", &[B, Ah, Ee, Oh, Uu, M, Eh, T, R, Ih, K], 4, 0),
        lex("birch", &[B, Er, T, Sh], 0),
        lex("bird", &[B, Er, D], 0),
        lex("birth", &[B, Er, Th], 0),
        lex2("birthday", &[B, Er, Th, D, Eh, Ee], 0, 1),
        lex("biscuit", &[B, Ih, S, K, Ih, T], 0),
        lex("bishop", &[B, Ih, Sh, Schwa, P], 0),
        lex("bit", &[B, Ih, T], 0),
        lex("bite", &[B, Ah, Ee, T], 0),
        lex("bitten", &[B, Ih, T, Schwa, N], 0),
        lex("bitter", &[B, Ih, T, Er], 0),
        lex("black", &[B, L, Ae, K], 0),
        lex("blade", &[B, L, Eh, Ee, D], 0),
        lex("blame", &[B, L, Eh, Ee, M], 0),
        lex("blank", &[B, L, Ae, Ng, K], 0),
        lex("blanket", &[B, L, Ae, Ng, K, Ih, T], 0),
        lex("blast", &[B, L, Ae, S, T], 0),
        lex("blaze", &[B, L, Eh, Ee, Z], 0),
        lex("bleach", &[B, L, Ee, T, Sh], 0),
        lex("bleak", &[B, L, Ee, K], 0),
        lex("bled", &[B, L, Eh, D], 0),
        lex("bleed", &[B, L, Ee, D], 0),
        lex("blend", &[B, L, Eh, N, D], 0),
        lex("bless", &[B, L, Eh, S], 0),
        lex("blessing", &[B, L, Eh, S, Ih, Ng], 0),
        lex("blew", &[B, L, Oo], 0),
        lex("blind", &[B, L, Ah, Ee, N, D], 0),
        lex("blink", &[B, L, Ih, Ng, K], 0),
        lex("bliss", &[B, L, Ih, S], 0),
        lex("blizzard", &[B, L, Ih, Z, Er, D], 0),
        lex("block", &[B, L, Ah, K], 0),
        lex("blocked", &[B, L, Ah, K, T], 0),
        lex("blog", &[B, L, Aw, G], 0),
        lex("blonde", &[B, L, Ah, N, D], 0),
        lex("blood", &[B, L, Uh, D], 0),
        lex("bloom", &[B, L, Oo, M], 0),
        lex("blossom", &[B, L, Ah, S, Schwa, M], 0),
        lex("blouse", &[B, L, Ah, Oo, S], 0),
        lex("blow", &[B, L, Oh, Uu], 0),
        lex("blown", &[B, L, Oh, Uu, N], 0),
        lex("blue", &[B, L, Oo], 0),
        lex("bluff", &[B, L, Uh, F], 0),
        lex("blunt", &[B, L, Uh, N, T], 0),
        lex("blur", &[B, L, Er], 0),
        lex("blush", &[B, L, Uh, Sh], 0),
        lex("board", &[B, Aw, R, D], 0),
        lex2("boardroom", &[B, Aw, R, D, R, Oo, M], 0, 1),
        lex("boast", &[B, Oh, Uu, S, T], 0),
        lex("boat", &[B, Oh, Uu, T], 0),
        lex("bodies", &[B, Ah, D, Ee, Z], 0),
        lex("body", &[B, Ah, D, Ee], 0),
        lex("boil", &[B, Aw, Ee, L], 0),
        lex("bold", &[B, Oh, Uu, L, D], 0),
        lex("bolt", &[B, Oh, Uu, L, T], 0),
        lex("bomb", &[B, Ah, M], 0),
        lex("bond", &[B, Ah, N, D], 0),
        lex("bone", &[B, Oh, Uu, N], 0),
        lex("bones", &[B, Oh, Uu, N, Z], 0),
        lex2("bonfire", &[B, Ah, N, F, Ah, Ee, Er], 0, 1),
        lex("bonus", &[B, Oh, Uu, N, Schwa, S], 0),
        lex("book", &[B, Uu, K], 0),
        lex("boom", &[B, Oo, M], 0),
        lex("boost", &[B, Oo, S, T], 0),
        lex("boot", &[B, Oo, T], 0),
        lex("booth", &[B, Oo, Th], 0),
        lex("border", &[B, Aw, R, D, Er], 0),
        lex("bore", &[B, Aw, R], 0),
        lex("bored", &[B, Aw, R, D], 0),
        lex("boring", &[B, Aw, R, Ih, Ng], 0),
        lex("born", &[B, Aw, R, N], 0),
        lex("borne", &[B, Aw, R, N], 0),
        lex("borough", &[B, Er, Oh, Uu], 0),
        lex("borrow", &[B, Ah, R, Oh, Uu], 0),
        lex("boss", &[B, Aw, S], 0),
        lex("both", &[B, Oh, Uu, Th], 0),
        lex("bother", &[B, Ah, Dh, Er], 0),
        lex("bottle", &[B, Ah, T, Schwa, L], 0),
        lex("bottom", &[B, Ah, T, Schwa, M], 0),
        lex("bough", &[B, Ah, Oo], 0),
        lex("bought", &[B, Aw, T], 0),
        lex("boulder", &[B, Oh, Uu, L, D, Er], 0),
        lex("bounce", &[B, Ah, Oo, N, S], 0),
        lex("bound", &[B, Ah, Oo, N, D], 0),
        lex("boundary", &[B, Ah, Oo, N, D, Er, Ee], 0),
        lex("bouquet", &[B, Oo, K, Eh, Ee], 1),
        lex("boutique", &[B, Oo, T, Ee, K], 1),
        lex("bow", &[B, Oh, Uu], 0),
        lex("bowl", &[B, Oh, Uu, L], 0),
        lex("box", &[B, Ah, K, S], 0),
        lex("boy", &[B, Aw, Ee], 0),
        lex("brace", &[B, R, Eh, Ee, S], 0),
        lex("bracket", &[B, R, Ae, K, Ih, T], 0),
        lex("braid", &[B, R, Eh, Ee, D], 0),
        lex("brain", &[B, R, Eh, Ee, N], 0),
        lex("brake", &[B, R, Eh, Ee, K], 0),
        lex("branch", &[B, R, Ae, N, T, Sh], 0),
        lex("brand", &[B, R, Ae, N, D], 0),
        lex("brass", &[B, R, Ae, S], 0),
        lex("brave", &[B, R, Eh, Ee, V], 0),
        lex("bread", &[B, R, Eh, D], 0),
        lex("breadth", &[B, R, Eh, D, Th], 0),
        lex("break", &[B, R, Eh, Ee, K], 0),
        lex("breakfast", &[B, R, Eh, K, F, Schwa, S, T], 0),
        lex("breaking", &[B, R, Eh, Ee, K, Ih, Ng], 0),
        lex("breast", &[B, R, Eh, S, T], 0),
        lex("breath", &[B, R, Eh, Th], 0),
        lex("breathe", &[B, R, Ee, Dh], 0),
        lex("breathing", &[B, R, Ee, Dh, Ih, Ng], 0),
        lex("bred", &[B, R, Eh, D], 0),
        lex("breed", &[B, R, Ee, D], 0),
        lex("breeze", &[B, R, Ee, Z], 0),
        lex("brew", &[B, R, Oo], 0),
        lex("bribe", &[B, R, Ah, Ee, B], 0),
        lex("brick", &[B, R, Ih, K], 0),
        lex("bride", &[B, R, Ah, Ee, D], 0),
        lex("bridge", &[B, R, Ih, D, Zh], 0),
        lex("brief", &[B, R, Ee, F], 0),
        lex("briefly", &[B, R, Ee, F, L, Ee], 0),
        lex("brigade", &[B, R, Ih, G, Eh, Ee, D], 1),
        lex("bright", &[B, R, Ah, Ee, T], 0),
        lex("brilliant", &[B, R, Ih, L, Y, Schwa, N, T], 0),
        lex("brim", &[B, R, Ih, M], 0),
        lex("bring", &[B, R, Ih, Ng], 0),
        lex("brisk", &[B, R, Ih, S, K], 0),
        lex("british", &[B, R, Ih, T, Ih, Sh], 0),
        lex("brittle", &[B, R, Ih, T, Schwa, L], 0),
        lex("broad", &[B, R, Aw, D], 0),
        lex2("broadcast", &[B, R, Aw, D, K, Ae, S, T], 0, 1),
        lex2("broadcasting", &[B, R, Aw, D, K, Ae, S, T, Ih, Ng], 0, 1),
        lex2("broadcasts", &[B, R, Aw, D, K, Ae, S, T, S], 0, 1),
        lex("brochure", &[B, R, Oh, Uu, Sh, Uu, R], 2),
        lex("broke", &[B, R, Oh, Uu, K], 0),
        lex("broken", &[B, R, Oh, Uu, K, Schwa, N], 0),
        lex("bronze", &[B, R, Ah, N, Z], 0),
        lex("brook", &[B, R, Uu, K], 0),
        lex("broom", &[B, R, Oo, M], 0),
        lex("brother", &[B, R, Uh, Dh, Er], 0),
        lex("brought", &[B, R, Aw, T], 0),
        lex("brow", &[B, R, Ah, Oo], 0),
        lex("brown", &[B, R, Ah, Oo, N], 0),
        lex("browse", &[B, R, Ah, Oo, Z], 0),
        lex("bruise", &[B, R, Oo, Z], 0),
        lex("brush", &[B, R, Uh, Sh], 0),
        lex("brutal", &[B, R, Oo, T, Schwa, L], 0),
        lex("bubble", &[B, Uh, B, Schwa, L], 0),
        lex("buck", &[B, Uh, K], 0),
        lex("bucket", &[B, Uh, K, Ih, T], 0),
        lex("buckle", &[B, Uh, K, Schwa, L], 0),
        lex("bud", &[B, Uh, D], 0),
        lex("buddy", &[B, Uh, D, Ee], 0),
        lex("budget", &[B, Uh, D, Zh, Ih, T], 0),
        lex2("buffalo", &[B, Uh, F, Schwa, L, Oh, Uu], 0, 2),
        lex("buffer", &[B, Uh, F, Er], 0),
        lex2("buffet", &[B, Uh, F, Eh, Ee], 1, 0),
        lex("bug", &[B, Uh, G], 0),
        lex("build", &[B, Ih, L, D], 0),
        lex("builder", &[B, Ih, L, D, Er], 0),
        lex("building", &[B, Ih, L, D, Ih, Ng], 0),
        lex("built", &[B, Ih, L, T], 0),
        lex("bulb", &[B, Uh, L, B], 0),
        lex("bulk", &[B, Uh, L, K], 0),
        lex("bull", &[B, Uu, L], 0),
        lex("bullet", &[B, Uu, L, Ih, T], 0),
        lex("bulletin", &[B, Uu, L, Schwa, T, Ih, N], 0),
        lex("bump", &[B, Uh, M, P], 0),
        lex("bun", &[B, Uh, N], 0),
        lex("bunch", &[B, Uh, N, T, Sh], 0),
        lex("bundle", &[B, Uh, N, D, Schwa, L], 0),
        lex("bunker", &[B, Uh, Ng, K, Er], 0),
        lex("burden", &[B, Er, D, Schwa, N], 0),
        lex("bureau", &[B, Y, Uu, R, Oh, Uu], 0),
        lex("burger", &[B, Er, G, Er], 0),
        lex("burial", &[B, Eh, R, Ee, Schwa, L], 0),
        lex("burn", &[B, Er, N], 0),
        lex("burnt", &[B, Er, N, T], 0),
        lex("burst", &[B, Er, S, T], 0),
        lex("bury", &[B, Eh, R, Ee], 0),
        lex("bus", &[B, Uh, S], 0),
        lex("bush", &[B, Uu, Sh], 0),
        lex("business", &[B, Ih, Z, N, Schwa, S], 0),
        lex("bust", &[B, Uh, S, T], 0),
        lex("bustle", &[B, Uh, S, Schwa, L], 0),
        lex("busy", &[B, Ih, Z, Ee], 0),
        lex("but", &[B, Uh, T], 0),
        lex("butcher", &[B, Uu, T, Sh, Er], 0),
        lex("butter", &[B, Uh, T, Er], 0),
        lex2("butterfly", &[B, Uh, T, Er, F, L, Ah, Ee], 0, 2),
        lex("button", &[B, Uh, T, Schwa, N], 0),
        lex("buy", &[B, Ah, Ee], 0),
        lex("buzz", &[B, Uh, Z], 0),
        lex("by", &[B, Ah, Ee], 0),
        lex("bye", &[B, Ah, Ee], 0),
        lex("byte", &[B, Ah, Ee, T], 0),
        lex("bytes", &[B, Ah, Ee, T, S], 0),
    ];

    const LEX_C: &[LexEntry] = &[
        lex("cab", &[K, Ae, B], 0),
        lex("cabin", &[K, Ae, B, Ih, N], 0),
        lex("cabinet", &[K, Ae, B, Schwa, N, Ih, T], 0),
        lex("cable", &[K, Eh, Ee, B, Schwa, L], 0),
        lex("cache", &[K, Ae, Sh], 0),
        lex("cactus", &[K, Ae, K, T, Schwa, S], 0),
        lex("cadence", &[K, Eh, Ee, D, Schwa, N, S], 0),
        lex2("cafe", &[K, Ae, F, Eh, Ee], 1, 0),
        lex("cage", &[K, Eh, Ee, D, Zh], 0),
        lex("cake", &[K, Eh, Ee, K], 0),
        lex("calcium", &[K, Ae, L, S, Ee, Schwa, M], 0),
        lex2("calculate", &[K, Ae, L, K, Y, Schwa, L, Eh, Ee, T], 0, 2),
        lex("calendar", &[K, Ae, L, Schwa, N, D, Er], 0),
        lex("calf", &[K, Ae, F], 0),
        lex2("calibrate", &[K, Ae, L, Schwa, B, R, Eh, Ee, T], 0, 2),
        lex2("calibrated", &[K, Ae, L, Ih, B, R, Eh, Ee, T, Ih, D], 0, 2),
        lex("call", &[K, Aw, L], 0),
        lex("calm", &[K, Ah, M], 0),
        lex("calmly", &[K, Ah, M, L, Ee], 0),
        lex("calorie", &[K, Ae, L, Er, Ee], 0),
        lex("came", &[K, Eh, Ee, M], 0),
        lex("camel", &[K, Ae, M, Schwa, L], 0),
        lex("camera", &[K, Ae, M, Er, Schwa], 0),
        lex2("camouflage", &[K, Ae, M, Schwa, F, L, Ah, Zh], 0, 2),
        lex("camp", &[K, Ae, M, P], 0),
        lex("campaign", &[K, Ae, M, P, Eh, Ee, N], 1),
        lex("campus", &[K, Ae, M, P, Schwa, S], 0),
        lex("can", &[K, Ae, N], 0),
        lex("can't", &[K, Ae, N, T], 0),
        lex("canal", &[K, Schwa, N, Ae, L], 1),
        lex("cancel", &[K, Ae, N, S, Schwa, L], 0),
        lex("cancer", &[K, Ae, N, S, Er], 0),
        lex("candidate", &[K, Ae, N, D, Ih, D, Schwa, T], 0),
        lex("candle", &[K, Ae, N, D, Schwa, L], 0),
        lex("candy", &[K, Ae, N, D, Ee], 0),
        lex("cane", &[K, Eh, Ee, N], 0),
        lex2("cannot", &[K, Ae, N, Ah, T], 0, 1),
        lex("canoe", &[K, Schwa, N, Oo], 1),
        lex("canon", &[K, Ae, N, Schwa, N], 0),
        lex("canopy", &[K, Ae, N, Schwa, P, Ee], 0),
        lex("canvas", &[K, Ae, N, V, Schwa, S], 0),
        lex("canyon", &[K, Ae, N, Y, Schwa, N], 0),
        lex("cap", &[K, Ae, P], 0),
        lex("capable", &[K, Eh, Ee, P, Schwa, B, Schwa, L], 0),
        lex("capacity", &[K, Schwa, P, Ae, S, Schwa, T, Ee], 1),
        lex("cape", &[K, Eh, Ee, P], 0),
        lex("capital", &[K, Ae, P, Ih, T, Schwa, L], 0),
        lex("capsule", &[K, Ae, P, S, Schwa, L], 0),
        lex("captain", &[K, Ae, P, T, Schwa, N], 0),
        lex("caption", &[K, Ae, P, Sh, Schwa, N], 0),
        lex("capture", &[K, Ae, P, T, Sh, Er], 0),
        lex("car", &[K, Ah, R], 0),
        lex("carbon", &[K, Ah, R, B, Schwa, N], 0),
        lex("card", &[K, Ah, R, D], 0),
        lex("cardinal", &[K, Ah, R, D, Schwa, N, Schwa, L], 0),
        lex("care", &[K, Eh, R], 0),
        lex("career", &[K, Er, Ih, R], 1),
        lex("careful", &[K, Eh, R, F, Schwa, L], 0),
        lex("carefully", &[K, Eh, R, F, Schwa, L, Ee], 0),
        lex("careless", &[K, Eh, R, L, Schwa, S], 0),
        lex("cargo", &[K, Ah, R, G, Oh, Uu], 0),
        lex("carnival", &[K, Ah, R, N, Schwa, V, Schwa, L], 0),
        lex("carol", &[K, Eh, R, Schwa, L], 0),
        lex("carpenter", &[K, Ah, R, P, Schwa, N, T, Er], 0),
        lex("carpet", &[K, Ah, R, P, Ih, T], 0),
        lex("carriage", &[K, Eh, R, Ih, D, Zh], 0),
        lex("carrier", &[K, Eh, R, Ee, Er], 0),
        lex("carrot", &[K, Eh, R, Schwa, T], 0),
        lex("carry", &[K, Eh, R, Ee], 0),
        lex("cart", &[K, Ah, R, T], 0),
        lex("cartilage", &[K, Ah, R, T, Schwa, L, Ih, D, Zh], 0),
        lex("cartoon", &[K, Ah, R, T, Oo, N], 1),
        lex("carve", &[K, Ah, R, V], 0),
        lex("cascade", &[K, Ae, S, K, Eh, Ee, D], 1),
        lex("case", &[K, Eh, Ee, S], 0),
        lex("cash", &[K, Ae, Sh], 0),
        lex("casino", &[K, Schwa, S, Ee, N, Oh, Uu], 1),
        lex("cassette", &[K, Schwa, S, Eh, T], 1),
        lex("cast", &[K, Ae, S, T], 0),
        lex("castle", &[K, Ae, S, Schwa, L], 0),
        lex("casual", &[K, Ae, Zh, Oo, Schwa, L], 0),
        lex("cat", &[K, Ae, T], 0),
        lex2("catalog", &[K, Ae, T, Schwa, L, Aw, G], 0, 2),
        lex("catastrophe", &[K, Schwa, T, Ae, S, T, R, Schwa, F, Ee], 1),
        lex("catch", &[K, Ae, T, Sh], 0),
        lex2("category", &[K, Ae, T, Schwa, G, Aw, R, Ee], 0, 2),
        lex("cater", &[K, Eh, Ee, T, Er], 0),
        lex("cathedral", &[K, Schwa, Th, Ee, D, R, Schwa, L], 1),
        lex("catherine", &[K, Ae, Th, Er, Ih, N], 0),
        lex("cattle", &[K, Ae, T, Schwa, L], 0),
        lex("caught", &[K, Aw, T], 0),
        lex("cause", &[K, Aw, Z], 0),
        lex("caution", &[K, Aw, Sh, Schwa, N], 0),
        lex("cautious", &[K, Aw, Sh, Schwa, S], 0),
        lex("cave", &[K, Eh, Ee, V], 0),
        lex("cavern", &[K, Ae, V, Er, N], 0),
        lex("cavity", &[K, Ae, V, Schwa, T, Ee], 0),
        lex("cease", &[S, Ee, S], 0),
        lex("cedar", &[S, Ee, D, Er], 0),
        lex("ceiling", &[S, Ee, L, Ih, Ng], 0),
        lex2("celebrate", &[S, Eh, L, Schwa, B, R, Eh, Ee, T], 0, 2),
        lex("cell", &[S, Eh, L], 0),
        lex("cellar", &[S, Eh, L, Er], 0),
        lex("cello", &[T, Sh, Eh, L, Oh, Uu], 0),
        lex("cement", &[S, Ih, M, Eh, N, T], 1),
        lex2("cemetery", &[S, Eh, M, Schwa, T, Eh, R, Ee], 0, 2),
        lex("census", &[S, Eh, N, S, Schwa, S], 0),
        lex("cent", &[S, Eh, N, T], 0),
        lex("center", &[S, Eh, N, T, Er], 0),
        lex("central", &[S, Eh, N, T, R, Schwa, L], 0),
        lex("centuries", &[S, Eh, N, T, Sh, Er, Ee, Z], 0),
        lex("century", &[S, Eh, N, T, Sh, Er, Ee], 0),
        lex("ceramic", &[S, Er, Ae, M, Ih, K], 1),
        lex("cereal", &[S, Ih, R, Ee, Schwa, L], 0),
        lex2("ceremony", &[S, Eh, R, Schwa, M, Oh, Uu, N, Ee], 0, 2),
        lex("certain", &[S, Er, T, Schwa, N], 0),
        lex("certainly", &[S, Er, T, Schwa, N, L, Ee], 0),
        lex("certificate", &[S, Er, T, Ih, F, Ih, K, Schwa, T], 1),
        lex("chain", &[T, Sh, Eh, Ee, N], 0),
        lex("chair", &[T, Sh, Eh, R], 0),
        lex("chairman", &[T, Sh, Eh, R, M, Schwa, N], 0),
        lex("chalk", &[T, Sh, Aw, K], 0),
        lex("challenge", &[T, Sh, Ae, L, Ih, N, D, Zh], 0),
        lex("chamber", &[T, Sh, Eh, Ee, M, B, Er], 0),
        lex("champagne", &[Sh, Ae, M, P, Eh, Ee, N], 1),
        lex("champion", &[T, Sh, Ae, M, P, Ee, Schwa, N], 0),
        lex("chance", &[T, Sh, Ae, N, S], 0),
        lex("change", &[T, Sh, Eh, Ee, N, D, Zh], 0),
        lex("channel", &[T, Sh, Ae, N, Schwa, L], 0),
        lex("chant", &[T, Sh, Ae, N, T], 0),
        lex("chaos", &[K, Eh, Ee, Ah, S], 0),
        lex("chaotic", &[K, Eh, Ee, Ah, T, Ih, K], 2),
        lex("chapel", &[T, Sh, Ae, P, Schwa, L], 0),
        lex("chapter", &[T, Sh, Ae, P, T, Er], 0),
        lex("chapters", &[T, Sh, Ae, P, T, Er, Z], 0),
        lex("character", &[K, Eh, R, Ih, K, T, Er], 0),
        lex("characters", &[K, Eh, R, Ih, K, T, Er, Z], 0),
        lex2("charcoal", &[T, Sh, Ah, R, K, Oh, Uu, L], 0, 1),
        lex("charge", &[T, Sh, Ah, R, D, Zh], 0),
        lex("charity", &[T, Sh, Eh, R, Schwa, T, Ee], 0),
        lex("charles", &[T, Sh, Ah, R, L, Z], 0),
        lex("charlie", &[T, Sh, Ah, R, L, Ee], 0),
        lex("charlotte", &[T, Sh, Ah, R, L, Schwa, T], 0),
        lex("charm", &[T, Sh, Ah, R, M], 0),
        lex("chart", &[T, Sh, Ah, R, T], 0),
        lex("charter", &[T, Sh, Ah, R, T, Er], 0),
        lex("chase", &[T, Sh, Eh, Ee, S], 0),
        lex("chasm", &[K, Ae, Z, Schwa, M], 0),
        lex("chat", &[T, Sh, Ae, T], 0),
        lex("cheap", &[T, Sh, Ee, P], 0),
        lex("cheat", &[T, Sh, Ee, T], 0),
        lex("check", &[T, Sh, Eh, K], 0),
        lex("cheek", &[T, Sh, Ee, K], 0),
        lex("cheer", &[T, Sh, Ih, R], 0),
        lex("cheerful", &[T, Sh, Ih, R, F, Schwa, L], 0),
        lex("cheese", &[T, Sh, Ee, Z], 0),
        lex("chef", &[Sh, Eh, F], 0),
        lex("chemical", &[K, Eh, M, Ih, K, Schwa, L], 0),
        lex("chemistry", &[K, Eh, M, Ih, S, T, R, Ee], 0),
        lex("cherry", &[T, Sh, Eh, R, Ee], 0),
        lex("chess", &[T, Sh, Eh, S], 0),
        lex("chest", &[T, Sh, Eh, S, T], 0),
        lex("chew", &[T, Sh, Oo], 0),
        lex("chicken", &[T, Sh, Ih, K, Schwa, N], 0),
        lex("chief", &[T, Sh, Ee, F], 0),
        lex("child", &[T, Sh, Ah, Ee, L, D], 0),
        lex("children", &[T, Sh, Ih, L, D, R, Schwa, N], 0),
        lex("chill", &[T, Sh, Ih, L], 0),
        lex("chime", &[T, Sh, Ah, Ee, M], 0),
        lex("chimney", &[T, Sh, Ih, M, N, Ee], 0),
        lex("chin", &[T, Sh, Ih, N], 0),
        lex("china", &[T, Sh, Ah, Ee, N, Schwa], 0),
        lex("chip", &[T, Sh, Ih, P], 0),
        lex("chitin", &[K, Ah, Ee, T, Schwa, N], 0),
        lex("chloe", &[K, L, Oh, Uu, Ee], 0),
        lex("chocolate", &[T, Sh, Aw, K, L, Schwa, T], 0),
        lex("choice", &[T, Sh, Aw, Ee, S], 0),
        lex("choir", &[K, W, Ah, Ee, Er], 0),
        lex("choke", &[T, Sh, Oh, Uu, K], 0),
        lex("choose", &[T, Sh, Oo, Z], 0),
        lex("chop", &[T, Sh, Ah, P], 0),
        lex("chord", &[K, Aw, R, D], 0),
        lex("chore", &[T, Sh, Aw, R], 0),
        lex("chorus", &[K, Aw, R, Schwa, S], 0),
        lex("chose", &[T, Sh, Oh, Uu, Z], 0),
        lex("chosen", &[T, Sh, Oh, Uu, Z, Schwa, N], 0),
        lex("chris", &[K, R, Ih, S], 0),
        lex("christopher", &[K, R, Ih, S, T, Schwa, F, Er], 0),
        lex("chrome", &[K, R, Oh, Uu, M], 0),
        lex("chronic", &[K, R, Ah, N, Ih, K], 0),
        lex("chronicle", &[K, R, Ah, N, Ih, K, Schwa, L], 0),
        lex("chunk", &[T, Sh, Uh, Ng, K], 0),
        lex("church", &[T, Sh, Er, T, Sh], 0),
        lex("cider", &[S, Ah, Ee, D, Er], 0),
        lex("cigar", &[S, Ih, G, Ah, R], 1),
        lex("cinema", &[S, Ih, N, Schwa, M, Schwa], 0),
        lex("cinnamon", &[S, Ih, N, Schwa, M, Schwa, N], 0),
        lex("circle", &[S, Er, K, Schwa, L], 0),
        lex("circuit", &[S, Er, K, Ih, T], 0),
        lex("circular", &[S, Er, K, Y, Schwa, L, Er], 0),
        lex2("circulate", &[S, Er, K, Y, Schwa, L, Eh, Ee, T], 0, 2),
        lex("circus", &[S, Er, K, Schwa, S], 0),
        lex("cite", &[S, Ah, Ee, T], 0),
        lex("citizen", &[S, Ih, T, Schwa, Z, Schwa, N], 0),
        lex("citrus", &[S, Ih, T, R, Schwa, S], 0),
        lex("city", &[S, Ih, T, Ee], 0),
        lex("civic", &[S, Ih, V, Ih, K], 0),
        lex("civil", &[S, Ih, V, Schwa, L], 0),
        lex("civilian", &[S, Schwa, V, Ih, L, Y, Schwa, N], 1),
        lex("claim", &[K, L, Eh, Ee, M], 0),
        lex("claire", &[K, L, Eh, R], 0),
        lex("clamp", &[K, L, Ae, M, P], 0),
        lex("clan", &[K, L, Ae, N], 0),
        lex("clap", &[K, L, Ae, P], 0),
        lex("clara", &[K, L, Eh, R, Schwa], 0),
        lex2("clarify", &[K, L, Eh, R, Schwa, F, Ah, Ee], 0, 2),
        lex("clarity", &[K, L, Eh, R, Schwa, T, Ee], 0),
        lex("clash", &[K, L, Ae, Sh], 0),
        lex("clasp", &[K, L, Ae, S, P], 0),
        lex("class", &[K, L, Ae, S], 0),
        lex("classic", &[K, L, Ae, S, Ih, K], 0),
        lex("classical", &[K, L, Ae, S, Ih, K, Schwa, L], 0),
        lex2("classify", &[K, L, Ae, S, Schwa, F, Ah, Ee], 0, 2),
        lex2("classroom", &[K, L, Ae, S, R, Oo, M], 0, 1),
        lex("clause", &[K, L, Aw, Z], 0),
        lex("claw", &[K, L, Aw], 0),
        lex("clay", &[K, L, Eh, Ee], 0),
        lex("clean", &[K, L, Ee, N], 0),
        lex("cleanly", &[K, L, Ee, N, L, Ee], 0),
        lex("cleanse", &[K, L, Eh, N, Z], 0),
        lex("clear", &[K, L, Ih, R], 0),
        lex("clench", &[K, L, Eh, N, T, Sh], 0),
        lex("clenched", &[K, L, Eh, N, T, Sh, T], 0),
        lex("clerk", &[K, L, Er, K], 0),
        lex("clever", &[K, L, Eh, V, Er], 0),
        lex("click", &[K, L, Ih, K], 0),
        lex("client", &[K, L, Ah, Ee, Schwa, N, T], 0),
        lex("cliff", &[K, L, Ih, F], 0),
        lex("climate", &[K, L, Ah, Ee, M, Schwa, T], 0),
        lex2("climax", &[K, L, Ah, Ee, M, Ae, K, S], 0, 2),
        lex("climb", &[K, L, Ah, Ee, M], 0),
        lex("cling", &[K, L, Ih, Ng], 0),
        lex("clinic", &[K, L, Ih, N, Ih, K], 0),
        lex("clinical", &[K, L, Ih, N, Ih, K, Schwa, L], 0),
        lex("clinician", &[K, L, Ih, N, Ih, Sh, Schwa, N], 1),
        lex("clip", &[K, L, Ih, P], 0),
        lex("cloak", &[K, L, Oh, Uu, K], 0),
        lex("clock", &[K, L, Ah, K], 0),
        lex("clone", &[K, L, Oh, Uu, N], 0),
        lex("cloned", &[K, L, Oh, Uu, N, D], 0),
        lex("close", &[K, L, Oh, Uu, S], 0),
        lex("closed", &[K, L, Oh, Uu, Z, D], 0),
        lex("closely", &[K, L, Oh, Uu, S, L, Ee], 0),
        lex("closer", &[K, L, Oh, Uu, S, Er], 0),
        lex("closet", &[K, L, Ah, Z, Ih, T], 0),
        lex("closure", &[K, L, Oh, Uu, Zh, Er], 0),
        lex("cloth", &[K, L, Aw, Th], 0),
        lex("clothe", &[K, L, Oh, Uu, Dh], 0),
        lex("clothes", &[K, L, Oh, Uu, Dh, Z], 0),
        lex("clothing", &[K, L, Oh, Uu, Dh, Ih, Ng], 0),
        lex("cloud", &[K, L, Ah, Oo, D], 0),
        lex("clover", &[K, L, Oh, Uu, V, Er], 0),
        lex("clown", &[K, L, Ah, Oo, N], 0),
        lex("club", &[K, L, Uh, B], 0),
        lex("clue", &[K, L, Oo], 0),
        lex("clump", &[K, L, Uh, M, P], 0),
        lex("clumsy", &[K, L, Uh, M, Z, Ee], 0),
        lex("clung", &[K, L, Uh, Ng], 0),
        lex("cluster", &[K, L, Uh, S, T, Er], 0),
        lex("clutch", &[K, L, Uh, T, Sh], 0),
        lex("coach", &[K, Oh, Uu, T, Sh], 0),
        lex("coal", &[K, Oh, Uu, L], 0),
        lex("coarse", &[K, Aw, R, S], 0),
        lex("coast", &[K, Oh, Uu, S, T], 0),
        lex("coastal", &[K, Oh, Uu, S, T, Schwa, L], 0),
        lex("coat", &[K, Oh, Uu, T], 0),
        lex("cobra", &[K, Oh, Uu, B, R, Schwa], 0),
        lex2("cockpit", &[K, Ah, K, P, Ih, T], 0, 1),
        lex("cocoa", &[K, Oh, Uu, K, Oh, Uu], 0),
        lex2("coconut", &[K, Oh, Uu, K, Schwa, N, Uh, T], 0, 3),
        lex("code", &[K, Oh, Uu, D], 0),
        lex2("codec", &[K, Oh, Uu, D, Eh, K], 0, 2),
        lex("coffee", &[K, Aw, F, Ee], 0),
        lex("coffin", &[K, Aw, F, Ih, N], 0),
        lex("cognitive", &[K, Ah, G, N, Schwa, T, Ih, V], 0),
        lex("coherent", &[K, Oh, Uu, H, Ih, R, Schwa, N, T], 2),
        lex("coil", &[K, Aw, Ee, L], 0),
        lex("coin", &[K, Aw, Ee, N], 0),
        lex2("coincide", &[K, Oh, Uu, Ih, N, S, Ah, Ee, D], 3, 0),
        lex("cold", &[K, Oh, Uu, L, D], 0),
        lex("collapse", &[K, Schwa, L, Ae, P, S], 1),
        lex("collar", &[K, Ah, L, Er], 0),
        lex2("colleague", &[K, Ah, L, Ee, G], 0, 1),
        lex("collect", &[K, Schwa, L, Eh, K, T], 1),
        lex("collection", &[K, Schwa, L, Eh, K, Sh, Schwa, N], 1),
        lex("collective", &[K, Schwa, L, Eh, K, T, Ih, V], 1),
        lex("college", &[K, Ah, L, Ih, D, Zh], 0),
        lex("collide", &[K, Schwa, L, Ah, Ee, D], 1),
        lex("collision", &[K, Schwa, L, Ih, Zh, Schwa, N], 1),
        lex("colonel", &[K, Er, N, Schwa, L], 0),
        lex("colonial", &[K, Schwa, L, Oh, Uu, N, Ee, Schwa, L], 1),
        lex("colony", &[K, Ah, L, Schwa, N, Ee], 0),
        lex("color", &[K, Uh, L, Er], 0),
        lex("column", &[K, Ah, L, Schwa, M], 0),
        lex("comb", &[K, Oh, Uu, M], 0),
        lex2("combat", &[K, Ah, M, B, Ae, T], 0, 1),
        lex("combine", &[K, Schwa, M, B, Ah, Ee, N], 1),
        lex("come", &[K, Uh, M], 0),
        lex("comedy", &[K, Ah, M, Schwa, D, Ee], 0),
        lex("comet", &[K, Ah, M, Ih, T], 0),
        lex("comfort", &[K, Uh, M, F, Er, T], 0),
        lex("comfortable", &[K, Uh, M, F, T, Er, B, Schwa, L], 0),
        lex("comic", &[K, Ah, M, Ih, K], 0),
        lex("coming", &[K, Uh, M, Ih, Ng], 0),
        lex("command", &[K, Schwa, M, Ae, N, D], 1),
        lex("commander", &[K, Schwa, M, Ae, N, D, Er], 1),
        lex("commanding", &[K, Schwa, M, Ae, N, D, Ih, Ng], 1),
        lex("comment", &[K, Ah, M, Eh, N, T], 0),
        lex("commerce", &[K, Ah, M, Er, S], 0),
        lex("commercial", &[K, Schwa, M, Er, Sh, Schwa, L], 1),
        lex("commission", &[K, Schwa, M, Ih, Sh, Schwa, N], 1),
        lex("commit", &[K, Schwa, M, Ih, T], 1),
        lex("committee", &[K, Schwa, M, Ih, T, Ee], 1),
        lex("common", &[K, Ah, M, Schwa, N], 0),
        lex2(
            "communicate",
            &[K, Schwa, M, Y, Oo, N, Schwa, K, Eh, Ee, T],
            1,
            3,
        ),
        lex("community", &[K, Schwa, M, Y, Oo, N, Schwa, T, Ee], 1),
        lex("commute", &[K, Schwa, M, Y, Oo, T], 1),
        lex("compact", &[K, Schwa, M, P, Ae, K, T], 1),
        lex("companion", &[K, Schwa, M, P, Ae, N, Y, Schwa, N], 1),
        lex("company", &[K, Uh, M, P, Schwa, N, Ee], 0),
        lex("compare", &[K, Schwa, M, P, Eh, R], 1),
        lex("compass", &[K, Uh, M, P, Schwa, S], 0),
        lex("compassion", &[K, Schwa, M, P, Ae, Sh, Schwa, N], 1),
        lex(
            "compatible",
            &[K, Schwa, M, P, Ae, T, Schwa, B, Schwa, L],
            1,
        ),
        lex("compel", &[K, Schwa, M, P, Eh, L], 1),
        lex2("compensate", &[K, Ah, M, P, Schwa, N, S, Eh, Ee, T], 0, 2),
        lex("compete", &[K, Schwa, M, P, Ee, T], 1),
        lex("competent", &[K, Ah, M, P, Schwa, T, Schwa, N, T], 0),
        lex("compile", &[K, Schwa, M, P, Ah, Ee, L], 1),
        lex("compiler", &[K, Schwa, M, P, Ah, Ee, L, Er], 1),
        lex("complain", &[K, Schwa, M, P, L, Eh, Ee, N], 1),
        lex("complaint", &[K, Schwa, M, P, L, Eh, Ee, N, T], 1),
        lex("complement", &[K, Ah, M, P, L, Schwa, M, Schwa, N, T], 0),
        lex("complete", &[K, Schwa, M, P, L, Ee, T], 1),
        lex("completely", &[K, Schwa, M, P, L, Ee, T, L, Ee], 1),
        lex("complex", &[K, Ah, M, P, L, Eh, K, S], 1),
        lex2(
            "complicated",
            &[K, Ah, M, P, L, Schwa, K, Eh, Ee, T, Ih, D],
            0,
            2,
        ),
        lex("comply", &[K, Schwa, M, P, L, Ah, Ee], 1),
        lex("component", &[K, Schwa, M, P, Oh, Uu, N, Schwa, N, T], 1),
        lex("compose", &[K, Schwa, M, P, Oh, Uu, Z], 1),
        lex("composer", &[K, Schwa, M, P, Oh, Uu, Z, Er], 1),
        lex2("compound", &[K, Ah, M, P, Ah, Oo, N, D], 0, 1),
        lex2("comprehend", &[K, Ah, M, P, R, Ih, H, Eh, N, D], 2, 0),
        lex("compress", &[K, Schwa, M, P, R, Eh, S], 1),
        lex2("compromise", &[K, Ah, M, P, R, Schwa, M, Ah, Ee, Z], 0, 2),
        lex("compute", &[K, Schwa, M, P, Y, Oo, T], 1),
        lex("computer", &[K, Schwa, M, P, Y, Oo, T, Er], 1),
        lex("conceal", &[K, Schwa, N, S, Ee, L], 1),
        lex("concede", &[K, Schwa, N, S, Ee, D], 1),
        lex("conceive", &[K, Schwa, N, S, Ee, V], 1),
        lex2(
            "concentrate",
            &[K, Ah, N, S, Schwa, N, T, R, Eh, Ee, T],
            0,
            2,
        ),
        lex("concept", &[K, Ah, N, S, Eh, P, T], 0),
        lex("concern", &[K, Schwa, N, S, Er, N], 1),
        lex("concert", &[K, Ah, N, S, Er, T], 0),
        lex("conclude", &[K, Schwa, N, K, L, Oo, D], 1),
        lex("conclusion", &[K, Schwa, N, K, L, Oo, Zh, Schwa, N], 1),
        lex2("concrete", &[K, Ah, N, K, R, Ee, T], 0, 1),
        lex("condemn", &[K, Schwa, N, D, Eh, M], 1),
        lex("condition", &[K, Schwa, N, D, Ih, Sh, Schwa, N], 1),
        lex("conduct", &[K, Schwa, N, D, Uh, K, T], 1),
        lex("conductor", &[K, Schwa, N, D, Uh, K, T, Er], 1),
        lex("cone", &[K, Oh, Uu, N], 0),
        lex("conference", &[K, Ah, N, F, Er, Schwa, N, S], 0),
        lex("confess", &[K, Schwa, N, F, Eh, S], 1),
        lex("confidence", &[K, Ah, N, F, Ih, D, Schwa, N, S], 0),
        lex("confident", &[K, Ah, N, F, Ih, D, Schwa, N, T], 0),
        lex("confine", &[K, Schwa, N, F, Ah, Ee, N], 1),
        lex("confirm", &[K, Schwa, N, F, Er, M], 1),
        lex("conflict", &[K, Ah, N, F, L, Ih, K, T], 0),
        lex("conform", &[K, Schwa, N, F, Aw, R, M], 1),
        lex("confront", &[K, Schwa, N, F, R, Uh, N, T], 1),
        lex("confuse", &[K, Schwa, N, F, Y, Oo, Z], 1),
        lex("confusion", &[K, Schwa, N, F, Y, Oo, Zh, Schwa, N], 1),
        lex(
            "congestion",
            &[K, Schwa, N, D, Zh, Eh, S, T, Sh, Schwa, N],
            1,
        ),
        lex("congress", &[K, Ah, Ng, G, R, Schwa, S], 0),
        lex(
            "conjunction",
            &[K, Schwa, N, D, Zh, Uh, Ng, K, Sh, Schwa, N],
            1,
        ),
        lex("connect", &[K, Schwa, N, Eh, K, T], 1),
        lex("connection", &[K, Schwa, N, Eh, K, Sh, Schwa, N], 1),
        lex("conquer", &[K, Ah, Ng, K, Er], 0),
        lex("conscience", &[K, Ah, N, Sh, Schwa, N, S], 0),
        lex("conscious", &[K, Ah, N, Sh, Schwa, S], 0),
        lex("consensus", &[K, Schwa, N, S, Eh, N, S, Schwa, S], 1),
        lex("consent", &[K, Schwa, N, S, Eh, N, T], 1),
        lex("consequence", &[K, Ah, N, S, Schwa, K, W, Schwa, N, S], 0),
        lex("conserve", &[K, Schwa, N, S, Er, V], 1),
        lex("consider", &[K, Schwa, N, S, Ih, D, Er], 1),
        lex("consist", &[K, Schwa, N, S, Ih, S, T], 1),
        lex("consistent", &[K, Schwa, N, S, Ih, S, T, Schwa, N, T], 1),
        lex("console", &[K, Ah, N, S, Oh, Uu, L], 0),
        lex("consonant", &[K, Ah, N, S, Schwa, N, Schwa, N, T], 0),
        lex("constant", &[K, Ah, N, S, T, Schwa, N, T], 0),
        lex2("constitute", &[K, Ah, N, S, T, Schwa, T, Oo, T], 0, 2),
        lex("constrain", &[K, Schwa, N, S, T, R, Eh, Ee, N], 1),
        lex("construct", &[K, Schwa, N, S, T, R, Uh, K, T], 1),
        lex("consult", &[K, Schwa, N, S, Uh, L, T], 1),
        lex("consume", &[K, Schwa, N, S, Oo, M], 1),
        lex("consumer", &[K, Schwa, N, S, Oo, M, Er], 1),
        lex2("contact", &[K, Ah, N, T, Ae, K, T], 0, 1),
        lex("contain", &[K, Schwa, N, T, Eh, Ee, N], 1),
        lex("container", &[K, Schwa, N, T, Eh, Ee, N, Er], 1),
        lex2(
            "contemporary",
            &[K, Schwa, N, T, Eh, M, P, Er, Eh, R, Ee],
            1,
            3,
        ),
        lex("content", &[K, Ah, N, T, Eh, N, T], 0),
        lex("contest", &[K, Ah, N, T, Eh, S, T], 0),
        lex("context", &[K, Ah, N, T, Eh, K, S, T], 0),
        lex("continent", &[K, Ah, N, T, Schwa, N, Schwa, N, T], 0),
        lex("continue", &[K, Schwa, N, T, Ih, N, Y, Oo], 1),
        lex("continuous", &[K, Schwa, N, T, Ih, N, Y, Oo, Schwa, S], 1),
        lex2("contour", &[K, Ah, N, T, Uu, R], 0, 1),
        lex2("contract", &[K, Ah, N, T, R, Ae, K, T], 0, 1),
        lex("contralto", &[K, Schwa, N, T, R, Ae, L, T, Oh, Uu], 1),
        lex2("contrast", &[K, Ah, N, T, R, Ae, S, T], 0, 1),
        lex("contribute", &[K, Schwa, N, T, R, Ih, B, Y, Oo, T], 1),
        lex("control", &[K, Schwa, N, T, R, Oh, Uu, L], 1),
        lex2("controversy", &[K, Ah, N, T, R, Schwa, V, Er, S, Ee], 0, 2),
        lex("convenient", &[K, Schwa, N, V, Ee, N, Y, Schwa, N, T], 1),
        lex("convention", &[K, Schwa, N, V, Eh, N, Sh, Schwa, N], 1),
        lex2(
            "conversation",
            &[K, Ah, N, V, Er, S, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("converse", &[K, Schwa, N, V, Er, S], 1),
        lex("convert", &[K, Schwa, N, V, Er, T], 1),
        lex("convey", &[K, Schwa, N, V, Eh, Ee], 1),
        lex("convict", &[K, Schwa, N, V, Ih, K, T], 1),
        lex("convince", &[K, Schwa, N, V, Ih, N, S], 1),
        lex("cook", &[K, Uu, K], 0),
        lex("cookie", &[K, Uu, K, Ee], 0),
        lex("cool", &[K, Oo, L], 0),
        lex2("cooperate", &[K, Oh, Uu, Ah, P, Er, Eh, Ee, T], 2, 4),
        lex2(
            "coordinate",
            &[K, Oh, Uu, Aw, R, D, Schwa, N, Eh, Ee, T],
            2,
            4,
        ),
        lex("cop", &[K, Ah, P], 0),
        lex("cope", &[K, Oh, Uu, P], 0),
        lex("copper", &[K, Ah, P, Er], 0),
        lex("copy", &[K, Ah, P, Ee], 0),
        lex("coral", &[K, Aw, R, Schwa, L], 0),
        lex("cord", &[K, Aw, R, D], 0),
        lex("core", &[K, Aw, R], 0),
        lex("cork", &[K, Aw, R, K], 0),
        lex("corn", &[K, Aw, R, N], 0),
        lex("corner", &[K, Aw, R, N, Er], 0),
        lex("corporate", &[K, Aw, R, P, Er, Schwa, T], 0),
        lex("correct", &[K, Er, Eh, K, T], 1),
        lex2("corridor", &[K, Aw, R, Schwa, D, Aw, R], 0, 2),
        lex("corrupt", &[K, Er, Uh, P, T], 1),
        lex("cosmic", &[K, Ah, Z, M, Ih, K], 0),
        lex("cosmos", &[K, Ah, Z, M, Oh, Uu, S], 0),
        lex("cost", &[K, Aw, S, T], 0),
        lex2("costume", &[K, Ah, S, T, Oo, M], 0, 1),
        lex("cottage", &[K, Ah, T, Ih, D, Zh], 0),
        lex("cotton", &[K, Ah, T, Schwa, N], 0),
        lex("couch", &[K, Ah, Oo, T, Sh], 0),
        lex("cough", &[K, Aw, F], 0),
        lex("could", &[K, Uu, D], 0),
        lex("couldn't", &[K, Uu, D, Schwa, N, T], 0),
        lex("council", &[K, Ah, Oo, N, S, Schwa, L], 0),
        lex("counsel", &[K, Ah, Oo, N, S, Schwa, L], 0),
        lex("count", &[K, Ah, Oo, N, T], 0),
        lex("counter", &[K, Ah, Oo, N, T, Er], 0),
        lex("country", &[K, Uh, N, T, R, Ee], 0),
        lex("county", &[K, Ah, Oo, N, T, Ee], 0),
        lex("couple", &[K, Uh, P, Schwa, L], 0),
        lex2("coupon", &[K, Oo, P, Ah, N], 0, 1),
        lex("courage", &[K, Er, Ih, D, Zh], 0),
        lex("course", &[K, Aw, R, S], 0),
        lex("court", &[K, Aw, R, T], 0),
        lex("cousin", &[K, Uh, Z, Schwa, N], 0),
        lex("cove", &[K, Oh, Uu, V], 0),
        lex("cover", &[K, Uh, V, Er], 0),
        lex("cow", &[K, Ah, Oo], 0),
        lex("coward", &[K, Ah, Oo, Er, D], 0),
        lex2("cowboy", &[K, Ah, Oo, B, Aw, Ee], 0, 2),
        lex("cozy", &[K, Oh, Uu, Z, Ee], 0),
        lex("crab", &[K, R, Ae, B], 0),
        lex("crack", &[K, R, Ae, K], 0),
        lex("cradle", &[K, R, Eh, Ee, D, Schwa, L], 0),
        lex("craft", &[K, R, Ae, F, T], 0),
        lex("cramp", &[K, R, Ae, M, P], 0),
        lex("crane", &[K, R, Eh, Ee, N], 0),
        lex("crash", &[K, R, Ae, Sh], 0),
        lex("crate", &[K, R, Eh, Ee, T], 0),
        lex("crater", &[K, R, Eh, Ee, T, Er], 0),
        lex("crave", &[K, R, Eh, Ee, V], 0),
        lex("crawl", &[K, R, Aw, L], 0),
        lex("crazy", &[K, R, Eh, Ee, Z, Ee], 0),
        lex("creak", &[K, R, Ee, K], 0),
        lex("creaky", &[K, R, Ee, K, Ee], 0),
        lex("cream", &[K, R, Ee, M], 0),
        lex("crease", &[K, R, Ee, S], 0),
        lex("create", &[K, R, Ee, Eh, Ee, T], 1),
        lex("creative", &[K, R, Ee, Eh, Ee, T, Ih, V], 1),
        lex("creator", &[K, R, Ee, Eh, Ee, T, Er], 1),
        lex("creature", &[K, R, Ee, T, Sh, Er], 0),
        lex("credit", &[K, R, Eh, D, Ih, T], 0),
        lex("creed", &[K, R, Ee, D], 0),
        lex("creek", &[K, R, Ee, K], 0),
        lex("creep", &[K, R, Ee, P], 0),
        lex("crept", &[K, R, Eh, P, T], 0),
        lex("crest", &[K, R, Eh, S, T], 0),
        lex("crew", &[K, R, Oo], 0),
        lex("cricket", &[K, R, Ih, K, Ih, T], 0),
        lex("crime", &[K, R, Ah, Ee, M], 0),
        lex("criminal", &[K, R, Ih, M, Schwa, N, Schwa, L], 0),
        lex("crimson", &[K, R, Ih, M, Z, Schwa, N], 0),
        lex("crisp", &[K, R, Ih, S, P], 0),
        lex("criterion", &[K, R, Ah, Ee, T, Ih, R, Ee, Schwa, N], 2),
        lex("critic", &[K, R, Ih, T, Ih, K], 0),
        lex("critical", &[K, R, Ih, T, Ih, K, Schwa, L], 0),
        lex2("criticize", &[K, R, Ih, T, Schwa, S, Ah, Ee, Z], 0, 2),
        lex("critique", &[K, R, Ih, T, Ee, K], 1),
        lex("crop", &[K, R, Ah, P], 0),
        lex("cross", &[K, R, Aw, S], 0),
        lex("crouch", &[K, R, Ah, Oo, T, Sh], 0),
        lex("crow", &[K, R, Oh, Uu], 0),
        lex("crowd", &[K, R, Ah, Oo, D], 0),
        lex("crown", &[K, R, Ah, Oo, N], 0),
        lex("crucial", &[K, R, Oo, Sh, Schwa, L], 0),
        lex("crude", &[K, R, Oo, D], 0),
        lex("cruel", &[K, R, Oo, Schwa, L], 0),
        lex("cruise", &[K, R, Oo, Z], 0),
        lex("crumb", &[K, R, Uh, M], 0),
        lex("crumble", &[K, R, Uh, M, B, Schwa, L], 0),
        lex("crunch", &[K, R, Uh, N, T, Sh], 0),
        lex("crush", &[K, R, Uh, Sh], 0),
        lex("crust", &[K, R, Uh, S, T], 0),
        lex("cry", &[K, R, Ah, Ee], 0),
        lex("crypt", &[K, R, Ih, P, T], 0),
        lex("crystal", &[K, R, Ih, S, T, Schwa, L], 0),
        lex("cube", &[K, Y, Oo, B], 0),
        lex("cue", &[K, Y, Oo], 0),
        lex("cuff", &[K, Uh, F], 0),
        lex("cuisine", &[K, W, Ih, Z, Ee, N], 1),
        lex("cult", &[K, Uh, L, T], 0),
        lex2("cultivate", &[K, Uh, L, T, Schwa, V, Eh, Ee, T], 0, 2),
        lex("cultural", &[K, Uh, L, T, Sh, Er, Schwa, L], 0),
        lex("culture", &[K, Uh, L, T, Sh, Er], 0),
        lex("cup", &[K, Uh, P], 0),
        lex("cupboard", &[K, Uh, B, Er, D], 0),
        lex("curb", &[K, Er, B], 0),
        lex("cure", &[K, Y, Uu, R], 0),
        lex2("curiosity", &[K, Y, Uu, R, Ee, Ah, S, Schwa, T, Ee], 2, 0),
        lex("curious", &[K, Y, Uu, R, Ee, Schwa, S], 0),
        lex("curl", &[K, Er, L], 0),
        lex("currency", &[K, Er, Schwa, N, S, Ee], 0),
        lex("current", &[K, Er, Schwa, N, T], 0),
        lex("curriculum", &[K, Er, Ih, K, Y, Schwa, L, Schwa, M], 1),
        lex("curry", &[K, Er, Ee], 0),
        lex("curse", &[K, Er, S], 0),
        lex("cursor", &[K, Er, S, Er], 0),
        lex("curtain", &[K, Er, T, Schwa, N], 0),
        lex("curve", &[K, Er, V], 0),
        lex("cushion", &[K, Uu, Sh, Schwa, N], 0),
        lex("custom", &[K, Uh, S, T, Schwa, M], 0),
        lex("customer", &[K, Uh, S, T, Schwa, M, Er], 0),
        lex("cut", &[K, Uh, T], 0),
        lex("cute", &[K, Y, Oo, T], 0),
        lex("cyber", &[S, Ah, Ee, B, Er], 0),
        lex("cycle", &[S, Ah, Ee, K, Schwa, L], 0),
        lex("cylinder", &[S, Ih, L, Schwa, N, D, Er], 0),
        lex("cymbal", &[S, Ih, M, B, Schwa, L], 0),
        lex("cynic", &[S, Ih, N, Ih, K], 0),
    ];

    const LEX_D: &[LexEntry] = &[
        lex("dad", &[D, Ae, D], 0),
        lex("daddy", &[D, Ae, D, Ee], 0),
        lex("dagger", &[D, Ae, G, Er], 0),
        lex("daily", &[D, Eh, Ee, L, Ee], 0),
        lex("dairy", &[D, Eh, R, Ee], 0),
        lex("daisy", &[D, Eh, Ee, Z, Ee], 0),
        lex("dam", &[D, Ae, M], 0),
        lex("damage", &[D, Ae, M, Ih, D, Zh], 0),
        lex("dame", &[D, Eh, Ee, M], 0),
        lex("damn", &[D, Ae, M], 0),
        lex("damp", &[D, Ae, M, P], 0),
        lex("dance", &[D, Ae, N, S], 0),
        lex("danced", &[D, Ae, N, S, T], 0),
        lex("dancer", &[D, Ae, N, S, Er], 0),
        lex("dancing", &[D, Ae, N, S, Ih, Ng], 0),
        lex("danger", &[D, Eh, Ee, N, D, Zh, Er], 0),
        lex("dangerous", &[D, Eh, Ee, N, D, Zh, Er, Schwa, S], 0),
        lex("daniel", &[D, Ae, N, Y, Schwa, L], 0),
        lex("dar", &[D, Ah, R], 0),
        lex("dare", &[D, Eh, R], 0),
        lex("dark", &[D, Ah, R, K], 0),
        lex("darkness", &[D, Ah, R, K, N, Schwa, S], 0),
        lex("darling", &[D, Ah, R, L, Ih, Ng], 0),
        lex("dart", &[D, Ah, R, T], 0),
        lex("dash", &[D, Ae, Sh], 0),
        lex("data", &[D, Eh, Ee, T, Schwa], 0),
        lex2("database", &[D, Eh, Ee, T, Schwa, B, Eh, Ee, S], 0, 3),
        lex("date", &[D, Eh, Ee, T], 0),
        lex("daughter", &[D, Aw, T, Er], 0),
        lex("david", &[D, Eh, Ee, V, Ih, D], 0),
        lex("dawn", &[D, Aw, N], 0),
        lex("day", &[D, Eh, Ee], 0),
        lex2("daylight", &[D, Eh, Ee, L, Ah, Ee, T], 0, 2),
        lex("days", &[D, Eh, Ee, Z], 0),
        lex("dazzle", &[D, Ae, Z, Schwa, L], 0),
        lex("deacon", &[D, Ee, K, Schwa, N], 0),
        lex("dead", &[D, Eh, D], 0),
        lex2("deadline", &[D, Eh, D, L, Ah, Ee, N], 0, 1),
        lex("deadly", &[D, Eh, D, L, Ee], 0),
        lex("deaf", &[D, Eh, F], 0),
        lex("deal", &[D, Ee, L], 0),
        lex("dealer", &[D, Ee, L, Er], 0),
        lex("dealt", &[D, Eh, L, T], 0),
        lex("dean", &[D, Ee, N], 0),
        lex("dear", &[D, Ih, R], 0),
        lex("death", &[D, Eh, Th], 0),
        lex("debate", &[D, Ih, B, Eh, Ee, T], 1),
        lex("debris", &[D, Schwa, B, R, Ee], 1),
        lex("debt", &[D, Eh, T], 0),
        lex("debug", &[D, Ee, B, Uh, G], 1),
        lex("debut", &[D, Eh, Ee, B, Y, Oo], 2),
        lex2("decade", &[D, Eh, K, Eh, Ee, D], 0, 1),
        lex2("decades", &[D, Eh, K, Eh, Ee, D, Z], 0, 1),
        lex("decay", &[D, Ih, K, Eh, Ee], 1),
        lex("deceive", &[D, Ih, S, Ee, V], 1),
        lex("december", &[D, Ih, S, Eh, M, B, Er], 1),
        lex("decent", &[D, Ee, S, Schwa, N, T], 0),
        lex("decide", &[D, Ih, S, Ah, Ee, D], 1),
        lex("decimal", &[D, Eh, S, Schwa, M, Schwa, L], 0),
        lex("decision", &[D, Ih, S, Ih, Zh, Schwa, N], 1),
        lex("deck", &[D, Eh, K], 0),
        lex("declare", &[D, Ih, K, L, Eh, R], 1),
        lex("decline", &[D, Ih, K, L, Ah, Ee, N], 1),
        lex("decode", &[D, Ee, K, Oh, Uu, D], 1),
        lex2("decorate", &[D, Eh, K, Er, Eh, Ee, T], 0, 2),
        lex("decrease", &[D, Ih, K, R, Ee, S], 1),
        lex("decree", &[D, Ih, K, R, Ee], 1),
        lex2("dedicate", &[D, Eh, D, Schwa, K, Eh, Ee, T], 0, 2),
        lex("deed", &[D, Ee, D], 0),
        lex("deem", &[D, Ee, M], 0),
        lex("deep", &[D, Ee, P], 0),
        lex("deeply", &[D, Ee, P, L, Ee], 0),
        lex("deer", &[D, Ih, R], 0),
        lex("default", &[D, Ih, F, Aw, L, T], 1),
        lex("defeat", &[D, Ih, F, Ee, T], 1),
        lex("defect", &[D, Ee, F, Eh, K, T], 0),
        lex("defend", &[D, Ih, F, Eh, N, D], 1),
        lex("defense", &[D, Ih, F, Eh, N, S], 1),
        lex("deficiency", &[D, Ih, F, Ih, Sh, Schwa, N, S, Ee], 1),
        lex("deficit", &[D, Eh, F, Schwa, S, Ih, T], 0),
        lex("define", &[D, Ih, F, Ah, Ee, N], 1),
        lex("definite", &[D, Eh, F, Schwa, N, Schwa, T], 0),
        lex("definitely", &[D, Eh, F, Ih, N, Schwa, T, L, Ee], 0),
        lex2("definition", &[D, Eh, F, Schwa, N, Ih, Sh, Schwa, N], 2, 0),
        lex("defy", &[D, Ih, F, Ah, Ee], 1),
        lex("degree", &[D, Ih, G, R, Ee], 1),
        lex("delay", &[D, Ih, L, Eh, Ee], 1),
        lex("delegate", &[D, Eh, L, Schwa, G, Schwa, T], 0),
        lex("delete", &[D, Ih, L, Ee, T], 1),
        lex("deliberate", &[D, Ih, L, Ih, B, Er, Schwa, T], 1),
        lex("delicate", &[D, Eh, L, Schwa, K, Schwa, T], 0),
        lex("delicious", &[D, Ih, L, Ih, Sh, Schwa, S], 1),
        lex("delight", &[D, Ih, L, Ah, Ee, T], 1),
        lex("deliver", &[D, Ih, L, Ih, V, Er], 1),
        lex("delivery", &[D, Ih, L, Ih, V, Er, Ee], 1),
        lex("delta", &[D, Eh, L, T, Schwa], 0),
        lex("demand", &[D, Ih, M, Ae, N, D], 1),
        lex("demo", &[D, Eh, M, Oh, Uu], 0),
        lex("democracy", &[D, Ih, M, Ah, K, R, Schwa, S, Ee], 1),
        lex("demon", &[D, Ee, M, Schwa, N], 0),
        lex2(
            "demonstrate",
            &[D, Eh, M, Schwa, N, S, T, R, Eh, Ee, T],
            0,
            2,
        ),
        lex("den", &[D, Eh, N], 0),
        lex("denial", &[D, Ih, N, Ah, Ee, Schwa, L], 1),
        lex("denim", &[D, Eh, N, Ih, M], 0),
        lex("dense", &[D, Eh, N, S], 0),
        lex("density", &[D, Eh, N, S, Schwa, T, Ee], 0),
        lex("dent", &[D, Eh, N, T], 0),
        lex("dental", &[D, Eh, N, T, Schwa, L], 0),
        lex("dentist", &[D, Eh, N, T, Ih, S, T], 0),
        lex("deny", &[D, Ih, N, Ah, Ee], 1),
        lex("depart", &[D, Ih, P, Ah, R, T], 1),
        lex("department", &[D, Ih, P, Ah, R, T, M, Schwa, N, T], 1),
        lex("departure", &[D, Ih, P, Ah, R, T, Sh, Er], 1),
        lex("depend", &[D, Ih, P, Eh, N, D], 1),
        lex("dependent", &[D, Ih, P, Eh, N, D, Schwa, N, T], 1),
        lex("depict", &[D, Ih, P, Ih, K, T], 1),
        lex("deploy", &[D, Ih, P, L, Aw, Ee], 1),
        lex("deposit", &[D, Ih, P, Ah, Z, Ih, T], 1),
        lex("depot", &[D, Ee, P, Oh, Uu], 0),
        lex("depress", &[D, Ih, P, R, Eh, S], 1),
        lex("depth", &[D, Eh, P, Th], 0),
        lex("deputy", &[D, Eh, P, Y, Schwa, T, Ee], 0),
        lex("derive", &[D, Er, Ah, Ee, V], 1),
        lex("descend", &[D, Ih, S, Eh, N, D], 1),
        lex("descent", &[D, Ih, S, Eh, N, T], 1),
        lex("describe", &[D, Ih, S, K, R, Ah, Ee, B], 1),
        lex("description", &[D, Ih, S, K, R, Ih, P, Sh, Schwa, N], 1),
        lex("desert", &[D, Eh, Z, Er, T], 0),
        lex("deserve", &[D, Ih, Z, Er, V], 1),
        lex("design", &[D, Ih, Z, Ah, Ee, N], 1),
        lex("designer", &[D, Ih, Z, Ah, Ee, N, Er], 1),
        lex("desire", &[D, Ih, Z, Ah, Ee, Er], 1),
        lex("desk", &[D, Eh, S, K], 0),
        lex("despair", &[D, Ih, S, P, Eh, R], 1),
        lex("desperate", &[D, Eh, S, P, Er, Schwa, T], 0),
        lex("despite", &[D, Ih, S, P, Ah, Ee, T], 1),
        lex("dessert", &[D, Ih, Z, Er, T], 1),
        lex2(
            "destination",
            &[D, Eh, S, T, Schwa, N, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("destiny", &[D, Eh, S, T, Schwa, N, Ee], 0),
        lex("destroy", &[D, Ih, S, T, R, Aw, Ee], 1),
        lex("destruction", &[D, Ih, S, T, R, Uh, K, Sh, Schwa, N], 1),
        lex("detach", &[D, Ih, T, Ae, T, Sh], 1),
        lex("detail", &[D, Ih, T, Eh, Ee, L], 1),
        lex("detect", &[D, Ih, T, Eh, K, T], 1),
        lex("detective", &[D, Ih, T, Eh, K, T, Ih, V], 1),
        lex("detector", &[D, Ih, T, Eh, K, T, Er], 1),
        lex("determine", &[D, Ih, T, Er, M, Ih, N], 1),
        lex("develop", &[D, Ih, V, Eh, L, Schwa, P], 1),
        lex("device", &[D, Ih, V, Ah, Ee, S], 1),
        lex("devil", &[D, Eh, V, Schwa, L], 0),
        lex("devise", &[D, Ih, V, Ah, Ee, Z], 1),
        lex("devon", &[D, Eh, V, Schwa, N], 0),
        lex("devote", &[D, Ih, V, Oh, Uu, T], 1),
        lex("dew", &[D, Oo], 0),
        lex2("diagnose", &[D, Ah, Ee, Schwa, G, N, Oh, Uu, S], 3, 0),
        lex("diagonal", &[D, Ah, Ee, Ae, G, Schwa, N, Schwa, L], 2),
        lex2("diagram", &[D, Ah, Ee, Schwa, G, R, Ae, M], 0, 3),
        lex("dial", &[D, Ah, Ee, Schwa, L], 0),
        lex2("dialect", &[D, Ah, Ee, Schwa, L, Eh, K, T], 0, 3),
        lex2("dialogue", &[D, Ah, Ee, Schwa, L, Aw, G], 0, 3),
        lex("diameter", &[D, Ah, Ee, Ae, M, Schwa, T, Er], 2),
        lex("diamond", &[D, Ah, Ee, M, Schwa, N, D], 0),
        lex("diana", &[D, Ah, Ee, Ae, N, Schwa], 2),
        lex2("diaphragm", &[D, Ah, Ee, Schwa, F, R, Ae, M], 0, 3),
        lex("diary", &[D, Ah, Ee, Er, Ee], 0),
        lex("dice", &[D, Ah, Ee, S], 0),
        lex2("dictate", &[D, Ih, K, T, Eh, Ee, T], 0, 1),
        lex2("dictionary", &[D, Ih, K, Sh, Schwa, N, Eh, R, Ee], 0, 2),
        lex("did", &[D, Ih, D], 0),
        lex("didn't", &[D, Ih, D, Schwa, N, T], 0),
        lex("die", &[D, Ah, Ee], 0),
        lex("diesel", &[D, Ee, Z, Schwa, L], 0),
        lex("diet", &[D, Ah, Ee, Schwa, T], 0),
        lex("differ", &[D, Ih, F, Er], 0),
        lex("difference", &[D, Ih, F, Er, Schwa, N, S], 0),
        lex("different", &[D, Ih, F, Er, Schwa, N, T], 0),
        lex("difficult", &[D, Ih, F, Ih, K, Schwa, L, T], 0),
        lex("difficulty", &[D, Ih, F, Ih, K, Schwa, L, T, Ee], 0),
        lex("diffuse", &[D, Ih, F, Y, Oo, Z], 1),
        lex("dig", &[D, Ih, G], 0),
        lex("digest", &[D, Ah, Ee, D, Zh, Eh, S, T], 2),
        lex("digit", &[D, Ih, D, Zh, Ih, T], 0),
        lex("digital", &[D, Ih, D, Zh, Ih, T, Schwa, L], 0),
        lex("dignity", &[D, Ih, G, N, Schwa, T, Ee], 0),
        lex("dilemma", &[D, Ih, L, Eh, M, Schwa], 1),
        lex("diligent", &[D, Ih, L, Schwa, D, Zh, Schwa, N, T], 0),
        lex("dim", &[D, Ih, M], 0),
        lex("dime", &[D, Ah, Ee, M], 0),
        lex("dimension", &[D, Ih, M, Eh, N, Sh, Schwa, N], 1),
        lex("diminish", &[D, Ih, M, Ih, N, Ih, Sh], 1),
        lex("dine", &[D, Ah, Ee, N], 0),
        lex("dining", &[D, Ah, Ee, N, Ih, Ng], 0),
        lex("dinner", &[D, Ih, N, Er], 0),
        lex2("dinosaur", &[D, Ah, Ee, N, Schwa, S, Aw, R], 0, 3),
        lex("dip", &[D, Ih, P], 0),
        lex2("diphthong", &[D, Ih, F, Th, Aw, Ng], 0, 1),
        lex("diploma", &[D, Ih, P, L, Oh, Uu, M, Schwa], 1),
        lex2("diplomat", &[D, Ih, P, L, Schwa, M, Ae, T], 0, 2),
        lex("direct", &[D, Er, Eh, K, T], 1),
        lex("direction", &[D, Er, Eh, K, Sh, Schwa, N], 1),
        lex("directly", &[D, Er, Eh, K, T, L, Ee], 1),
        lex("director", &[D, Er, Eh, K, T, Er], 1),
        lex("directory", &[D, Er, Eh, K, T, Er, Ee], 1),
        lex("dirt", &[D, Er, T], 0),
        lex("dirty", &[D, Er, T, Ee], 0),
        lex("disable", &[D, Ih, S, Eh, Ee, B, Schwa, L], 1),
        lex2("disagree", &[D, Ih, S, Schwa, G, R, Ee], 2, 0),
        lex2("disappear", &[D, Ih, S, Schwa, P, Ih, R], 2, 0),
        lex2("disappoint", &[D, Ih, S, Schwa, P, Aw, Ee, N, T], 2, 0),
        lex("disaster", &[D, Ih, Z, Ae, S, T, Er], 1),
        lex("disc", &[D, Ih, S, K], 0),
        lex("discard", &[D, Ih, S, K, Ah, R, D], 1),
        lex("disciple", &[D, Ih, S, Ah, Ee, P, Schwa, L], 1),
        lex("discipline", &[D, Ih, S, Schwa, P, L, Ih, N], 0),
        lex("disclose", &[D, Ih, S, K, L, Oh, Uu, Z], 1),
        lex2("discount", &[D, Ih, S, K, Ah, Oo, N, T], 0, 1),
        lex2("discourse", &[D, Ih, S, K, Aw, R, S], 0, 1),
        lex("discover", &[D, Ih, S, K, Uh, V, Er], 1),
        lex("discovery", &[D, Ih, S, K, Uh, V, Er, Ee], 1),
        lex("discrete", &[D, Ih, S, K, R, Ee, T], 1),
        lex("discuss", &[D, Ih, S, K, Uh, S], 1),
        lex("discussion", &[D, Ih, S, K, Uh, Sh, Schwa, N], 1),
        lex("disease", &[D, Ih, Z, Ee, Z], 1),
        lex("disguise", &[D, Ih, S, G, Ah, Ee, Z], 1),
        lex("disgust", &[D, Ih, S, G, Uh, S, T], 1),
        lex("dish", &[D, Ih, Sh], 0),
        lex("disk", &[D, Ih, S, K], 0),
        lex("dismiss", &[D, Ih, S, M, Ih, S], 1),
        lex("disorder", &[D, Ih, S, Aw, R, D, Er], 1),
        lex("dispatch", &[D, Ih, S, P, Ae, T, Sh], 1),
        lex("display", &[D, Ih, S, P, L, Eh, Ee], 1),
        lex("dispose", &[D, Ih, S, P, Oh, Uu, Z], 1),
        lex("dispute", &[D, Ih, S, P, Y, Oo, T], 1),
        lex("disrupt", &[D, Ih, S, R, Uh, P, T], 1),
        lex("dissolve", &[D, Ih, Z, Ah, L, V], 1),
        lex("distance", &[D, Ih, S, T, Schwa, N, S], 0),
        lex("distant", &[D, Ih, S, T, Schwa, N, T], 0),
        lex("distinct", &[D, Ih, S, T, Ih, Ng, K, T], 1),
        lex("distinguish", &[D, Ih, S, T, Ih, Ng, G, W, Ih, Sh], 1),
        lex("distinguished", &[D, Ih, S, T, Ih, Ng, G, W, Ih, Sh, T], 1),
        lex("distort", &[D, Ih, S, T, Aw, R, T], 1),
        lex("distract", &[D, Ih, S, T, R, Ae, K, T], 1),
        lex("distress", &[D, Ih, S, T, R, Eh, S], 1),
        lex("distribute", &[D, Ih, S, T, R, Ih, B, Y, Oo, T], 1),
        lex("district", &[D, Ih, S, T, R, Ih, K, T], 0),
        lex("disturb", &[D, Ih, S, T, Er, B], 1),
        lex("ditch", &[D, Ih, T, Sh], 0),
        lex("dive", &[D, Ah, Ee, V], 0),
        lex("diverse", &[D, Ih, V, Er, S], 1),
        lex("diversity", &[D, Ih, V, Er, S, Schwa, T, Ee], 1),
        lex("divert", &[D, Ih, V, Er, T], 1),
        lex("divide", &[D, Ih, V, Ah, Ee, D], 1),
        lex("divine", &[D, Ih, V, Ah, Ee, N], 1),
        lex("diving", &[D, Ah, Ee, V, Ih, Ng], 0),
        lex("division", &[D, Ih, V, Ih, Zh, Schwa, N], 1),
        lex("divorce", &[D, Ih, V, Aw, R, S], 1),
        lex("dizzy", &[D, Ih, Z, Ee], 0),
        lex("do", &[D, Oo], 0),
        lex("dock", &[D, Ah, K], 0),
        lex("doctor", &[D, Ah, K, T, Er], 0),
        lex("doctrine", &[D, Ah, K, T, R, Ih, N], 0),
        lex("document", &[D, Ah, K, Y, Schwa, M, Schwa, N, T], 0),
        lex2(
            "documentary",
            &[D, Ah, K, Y, Schwa, M, Eh, N, T, Er, Ee],
            2,
            0,
        ),
        lex("dodge", &[D, Ah, D, Zh], 0),
        lex("does", &[D, Uh, Z], 0),
        lex("doesn't", &[D, Uh, Z, Schwa, N, T], 0),
        lex("dog", &[D, Aw, G], 0),
        lex("doll", &[D, Ah, L], 0),
        lex("dollar", &[D, Ah, L, Er], 0),
        lex("dolphin", &[D, Ah, L, F, Ih, N], 0),
        lex("domain", &[D, Oh, Uu, M, Eh, Ee, N], 2),
        lex("dome", &[D, Oh, Uu, M], 0),
        lex("domestic", &[D, Schwa, M, Eh, S, T, Ih, K], 1),
        lex("dominant", &[D, Ah, M, Schwa, N, Schwa, N, T], 0),
        lex2("dominate", &[D, Ah, M, Schwa, N, Eh, Ee, T], 0, 2),
        lex("don't", &[D, Oh, Uu, N, T], 0),
        lex2("donate", &[D, Oh, Uu, N, Eh, Ee, T], 0, 2),
        lex("done", &[D, Uh, N], 0),
        lex("donkey", &[D, Ah, Ng, K, Ee], 0),
        lex("donor", &[D, Oh, Uu, N, Er], 0),
        lex("doom", &[D, Oo, M], 0),
        lex("door", &[D, Aw, R], 0),
        lex2("doorway", &[D, Aw, R, W, Eh, Ee], 0, 1),
        lex("doppler", &[D, Ah, P, L, Er], 0),
        lex("dorm", &[D, Aw, R, M], 0),
        lex("dose", &[D, Oh, Uu, S], 0),
        lex("dot", &[D, Ah, T], 0),
        lex("double", &[D, Uh, B, Schwa, L], 0),
        lex("doubt", &[D, Ah, Oo, T], 0),
        lex("dough", &[D, Oh, Uu], 0),
        lex("dove", &[D, Uh, V], 0),
        lex("down", &[D, Ah, Oo, N], 0),
        lex2("download", &[D, Ah, Oo, N, L, Oh, Uu, D], 0, 2),
        lex2("downtown", &[D, Ah, Oo, N, T, Ah, Oo, N], 2, 0),
        lex("downward", &[D, Ah, Oo, N, W, Er, D], 0),
        lex("doze", &[D, Oh, Uu, Z], 0),
        lex("dozen", &[D, Uh, Z, Schwa, N], 0),
        lex("draft", &[D, R, Ae, F, T], 0),
        lex("drag", &[D, R, Ae, G], 0),
        lex("dragon", &[D, R, Ae, G, Schwa, N], 0),
        lex("drain", &[D, R, Eh, Ee, N], 0),
        lex("drama", &[D, R, Ah, M, Schwa], 0),
        lex("dramatic", &[D, R, Schwa, M, Ae, T, Ih, K], 1),
        lex("drank", &[D, R, Ae, Ng, K], 0),
        lex("drape", &[D, R, Eh, Ee, P], 0),
        lex("drastic", &[D, R, Ae, S, T, Ih, K], 0),
        lex("draw", &[D, R, Aw], 0),
        lex("drawer", &[D, R, Aw, R], 0),
        lex("drawing", &[D, R, Aw, Ih, Ng], 0),
        lex("drawn", &[D, R, Aw, N], 0),
        lex("dread", &[D, R, Eh, D], 0),
        lex("dream", &[D, R, Ee, M], 0),
        lex("dreams", &[D, R, Ee, M, Z], 0),
        lex("dreamt", &[D, R, Eh, M, P, T], 0),
        lex("dreary", &[D, R, Ih, R, Ee], 0),
        lex("dress", &[D, R, Eh, S], 0),
        lex("drew", &[D, R, Oo], 0),
        lex("drift", &[D, R, Ih, F, T], 0),
        lex("drill", &[D, R, Ih, L], 0),
        lex("drink", &[D, R, Ih, Ng, K], 0),
        lex("drip", &[D, R, Ih, P], 0),
        lex("drive", &[D, R, Ah, Ee, V], 0),
        lex("driven", &[D, R, Ih, V, Schwa, N], 0),
        lex("driver", &[D, R, Ah, Ee, V, Er], 0),
        lex("driving", &[D, R, Ah, Ee, V, Ih, Ng], 0),
        lex("drone", &[D, R, Oh, Uu, N], 0),
        lex("drop", &[D, R, Ah, P], 0),
        lex("drought", &[D, R, Ah, Oo, T], 0),
        lex("drove", &[D, R, Oh, Uu, V], 0),
        lex("drown", &[D, R, Ah, Oo, N], 0),
        lex("drug", &[D, R, Uh, G], 0),
        lex("drum", &[D, R, Uh, M], 0),
        lex("drunk", &[D, R, Uh, Ng, K], 0),
        lex("dry", &[D, R, Ah, Ee], 0),
        lex("dual", &[D, Oo, Schwa, L], 0),
        lex("duck", &[D, Uh, K], 0),
        lex("duct", &[D, Uh, K, T], 0),
        lex("dude", &[D, Oo, D], 0),
        lex("due", &[D, Oo], 0),
        lex("duel", &[D, Oo, Schwa, L], 0),
        lex("duet", &[D, Oo, Eh, T], 1),
        lex("dug", &[D, Uh, G], 0),
        lex("duke", &[D, Oo, K], 0),
        lex("dull", &[D, Uh, L], 0),
        lex("dumb", &[D, Uh, M], 0),
        lex("dump", &[D, Uh, M, P], 0),
        lex("dune", &[D, Oo, N], 0),
        lex("dungeon", &[D, Uh, N, D, Zh, Schwa, N], 0),
        lex("duo", &[D, Oo, Oh, Uu], 0),
        lex("duplicate", &[D, Oo, P, L, Schwa, K, Schwa, T], 0),
        lex("durable", &[D, Uu, R, Schwa, B, Schwa, L], 0),
        lex("duration", &[D, Uu, R, Eh, Ee, Sh, Schwa, N], 1),
        lex("during", &[D, Uu, R, Ih, Ng], 0),
        lex("dusk", &[D, Uh, S, K], 0),
        lex("dust", &[D, Uh, S, T], 0),
        lex("duty", &[D, Oo, T, Ee], 0),
        lex("dwarf", &[D, W, Aw, R, F], 0),
        lex("dwell", &[D, W, Eh, L], 0),
        lex("dye", &[D, Ah, Ee], 0),
        lex("dying", &[D, Ah, Ee, Ih, Ng], 0),
        lex("dynamic", &[D, Ah, Ee, N, Ae, M, Ih, K], 2),
        lex("dynasty", &[D, Ah, Ee, N, Schwa, S, T, Ee], 0),
    ];

    const LEX_E: &[LexEntry] = &[
        lex("each", &[Ee, T, Sh], 0),
        lex("eager", &[Ee, G, Er], 0),
        lex("eagle", &[Ee, G, Schwa, L], 0),
        lex("ear", &[Ih, R], 0),
        lex("early", &[Er, L, Ee], 0),
        lex("earn", &[Er, N], 0),
        lex("earnest", &[Er, N, Ih, S, T], 0),
        lex("earth", &[Er, Th], 0),
        lex("ease", &[Ee, Z], 0),
        lex("easily", &[Ee, Z, Schwa, L, Ee], 0),
        lex("east", &[Ee, S, T], 0),
        lex("easter", &[Ee, S, T, Er], 0),
        lex("eastern", &[Ee, S, T, Er, N], 0),
        lex("easy", &[Ee, Z, Ee], 0),
        lex("eat", &[Ee, T], 0),
        lex("eaten", &[Ee, T, Schwa, N], 0),
        lex("eating", &[Ee, T, Ih, Ng], 0),
        lex("ebb", &[Eh, B], 0),
        lex("echo", &[Eh, K, Oh, Uu], 0),
        lex("eclipse", &[Ih, K, L, Ih, P, S], 1),
        lex("ecology", &[Ih, K, Ah, L, Schwa, D, Zh, Ee], 1),
        lex2("economic", &[Ee, K, Schwa, N, Ah, M, Ih, K], 2, 0),
        lex("economy", &[Ih, K, Ah, N, Schwa, M, Ee], 1),
        lex("edge", &[Eh, D, Zh], 0),
        lex("edit", &[Eh, D, Ih, T], 0),
        lex("edition", &[Ih, D, Ih, Sh, Schwa, N], 1),
        lex("editor", &[Eh, D, Ih, T, Er], 0),
        lex2("educate", &[Eh, D, Zh, Schwa, K, Eh, Ee, T], 0, 2),
        lex2(
            "education",
            &[Eh, D, Zh, Schwa, K, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("edward", &[Eh, D, W, Er, D], 0),
        lex("ee", &[Ee], 0),
        lex("eee", &[Ee], 0),
        lex("eeee", &[Ee], 0),
        lex("eel", &[Ee, L], 0),
        lex("effect", &[Ih, F, Eh, K, T], 1),
        lex("effective", &[Ih, F, Eh, K, T, Ih, V], 1),
        lex("efficient", &[Ih, F, Ih, Sh, Schwa, N, T], 1),
        lex("effort", &[Eh, F, Er, T], 0),
        lex("egg", &[Eh, G], 0),
        lex("ego", &[Ee, G, Oh, Uu], 0),
        lex("eh", &[Eh], 0),
        lex("eight", &[Eh, Ee, T], 0),
        lex2("eighteen", &[Eh, Ee, T, Ee, N], 2, 0),
        lex2("eighteenth", &[Eh, Ee, T, Ee, N, Th], 2, 0),
        lex("eighth", &[Eh, Ee, T, Th], 0),
        lex("eightieth", &[Eh, Ee, T, Ee, Schwa, Th], 0),
        lex("eighty", &[Eh, Ee, T, Ee], 0),
        lex("either", &[Ee, Dh, Er], 0),
        lex("elaborate", &[Ih, L, Ae, B, Er, Schwa, T], 1),
        lex("elastic", &[Ih, L, Ae, S, T, Ih, K], 1),
        lex("elbow", &[Eh, L, B, Oh, Uu], 0),
        lex("elder", &[Eh, L, D, Er], 0),
        lex("elderly", &[Eh, L, D, Er, L, Ee], 0),
        lex2("eleanor", &[Eh, L, Schwa, N, Aw, R], 0, 2),
        lex("elect", &[Ih, L, Eh, K, T], 1),
        lex("election", &[Ih, L, Eh, K, Sh, Schwa, N], 1),
        lex("electric", &[Ih, L, Eh, K, T, R, Ih, K], 1),
        lex2(
            "electricity",
            &[Ih, L, Eh, K, T, R, Ih, S, Schwa, T, Ee],
            2,
            1,
        ),
        lex2("electron", &[Ih, L, Eh, K, T, R, Ah, N], 1, 2),
        lex("electronic", &[Ih, L, Eh, K, T, R, Ah, N, Ih, K], 2),
        lex("elegant", &[Eh, L, Schwa, G, Schwa, N, T], 0),
        lex("element", &[Eh, L, Schwa, M, Schwa, N, T], 0),
        lex("elena", &[Schwa, L, Eh, Ee, N, Schwa], 1),
        lex("elephant", &[Eh, L, Schwa, F, Schwa, N, T], 0),
        lex2("elevate", &[Eh, L, Schwa, V, Eh, Ee, T], 0, 2),
        lex2("elevator", &[Eh, L, Schwa, V, Eh, Ee, T, Er], 0, 2),
        lex("eleven", &[Ih, L, Eh, V, Schwa, N], 1),
        lex("eleventh", &[Ih, L, Eh, V, Schwa, N, Th], 1),
        lex("eligible", &[Eh, L, Schwa, D, Zh, Schwa, B, Schwa, L], 0),
        lex2("eliminate", &[Ih, L, Ih, M, Schwa, N, Eh, Ee, T], 1, 3),
        lex("elite", &[Ih, L, Ee, T], 1),
        lex("elizabeth", &[Ih, L, Ih, Z, Schwa, B, Schwa, Th], 1),
        lex("elm", &[Eh, L, M], 0),
        lex("eloquent", &[Eh, L, Schwa, K, W, Schwa, N, T], 0),
        lex("else", &[Eh, L, S], 0),
        lex2("elsewhere", &[Eh, L, S, W, Eh, R], 0, 1),
        lex2("email", &[Ee, M, Eh, Ee, L], 0, 1),
        lex("embark", &[Ih, M, B, Ah, R, K], 1),
        lex("embarrass", &[Ih, M, B, Eh, R, Schwa, S], 1),
        lex("embassy", &[Eh, M, B, Schwa, S, Ee], 0),
        lex("embed", &[Ih, M, B, Eh, D], 1),
        lex("ember", &[Eh, M, B, Er], 0),
        lex("emblem", &[Eh, M, B, L, Schwa, M], 0),
        lex("embody", &[Ih, M, B, Ah, D, Ee], 1),
        lex("embrace", &[Ih, M, B, R, Eh, Ee, S], 1),
        lex("emerge", &[Ih, M, Er, D, Zh], 1),
        lex("emergency", &[Ih, M, Er, D, Zh, Schwa, N, S, Ee], 1),
        lex("emily", &[Eh, M, Schwa, L, Ee], 0),
        lex("emit", &[Ih, M, Ih, T], 1),
        lex("emma", &[Eh, M, Schwa], 0),
        lex("emotion", &[Ih, M, Oh, Uu, Sh, Schwa, N], 1),
        lex("emotional", &[Ih, M, Oh, Uu, Sh, Schwa, N, Schwa, L], 1),
        lex("empathy", &[Eh, M, P, Schwa, Th, Ee], 0),
        lex("emperor", &[Eh, M, P, Er, Er], 0),
        lex("emphasis", &[Eh, M, F, Schwa, S, Ih, S], 0),
        lex2("emphasize", &[Eh, M, F, Schwa, S, Ah, Ee, Z], 0, 2),
        lex2("empire", &[Eh, M, P, Ah, Ee, Er], 0, 1),
        lex("employ", &[Ih, M, P, L, Aw, Ee], 1),
        lex2("employee", &[Ih, M, P, L, Aw, Ee, Ee], 3, 0),
        lex("employer", &[Ih, M, P, L, Aw, Ee, Er], 1),
        lex("employment", &[Ih, M, P, L, Aw, Ee, M, Schwa, N, T], 1),
        lex("empty", &[Eh, M, P, T, Ee], 0),
        lex("enable", &[Ih, N, Eh, Ee, B, Schwa, L], 1),
        lex("enact", &[Ih, N, Ae, K, T], 1),
        lex("enclose", &[Ih, N, K, L, Oh, Uu, Z], 1),
        lex("encode", &[Ih, N, K, Oh, Uu, D], 1),
        lex2("encore", &[Ah, Ng, K, Aw, R], 0, 1),
        lex("encounter", &[Ih, N, K, Ah, Oo, N, T, Er], 1),
        lex("encourage", &[Ih, N, K, Er, Ih, D, Zh], 1),
        lex("encrypt", &[Ih, N, K, R, Ih, P, T], 1),
        lex("end", &[Eh, N, D], 0),
        lex("endeavor", &[Ih, N, D, Eh, V, Er], 1),
        lex("endless", &[Eh, N, D, L, Schwa, S], 0),
        lex("endorse", &[Ih, N, D, Aw, R, S], 1),
        lex("endure", &[Ih, N, D, Uu, R], 1),
        lex("enemy", &[Eh, N, Schwa, M, Ee], 0),
        lex2("energetic", &[Eh, N, Er, D, Zh, Eh, T, Ih, K], 2, 0),
        lex("energy", &[Eh, N, Er, D, Zh, Ee], 0),
        lex("enforce", &[Ih, N, F, Aw, R, S], 1),
        lex("engage", &[Ih, N, G, Eh, Ee, D, Zh], 1),
        lex("engine", &[Eh, N, D, Zh, Ih, N], 0),
        lex2("engineer", &[Eh, N, D, Zh, Schwa, N, Ih, R], 2, 0),
        lex("english", &[Ih, Ng, G, L, Ih, Sh], 0),
        lex("enhance", &[Ih, N, H, Ae, N, S], 1),
        lex("enigma", &[Ih, N, Ih, G, M, Schwa], 1),
        lex("enjoy", &[Ih, N, D, Zh, Aw, Ee], 1),
        lex("enormous", &[Ih, N, Aw, R, M, Schwa, S], 1),
        lex("enough", &[Ih, N, Uh, F], 1),
        lex("ensure", &[Ih, N, Sh, Uu, R], 1),
        lex("enter", &[Eh, N, T, Er], 0),
        lex2("enterprise", &[Eh, N, T, Er, P, R, Ah, Ee, Z], 0, 2),
        lex2("entertain", &[Eh, N, T, Er, T, Eh, Ee, N], 2, 0),
        lex2("enthusiasm", &[Ih, N, Th, Oo, Z, Ee, Ae, Z, Schwa, M], 1, 3),
        lex("entire", &[Ih, N, T, Ah, Ee, Er], 1),
        lex("entirely", &[Ih, N, T, Ah, Ee, Er, L, Ee], 1),
        lex("entity", &[Eh, N, T, Schwa, T, Ee], 0),
        lex("entrance", &[Eh, N, T, R, Schwa, N, S], 0),
        lex("entropy", &[Eh, N, T, R, Schwa, P, Ee], 0),
        lex("entry", &[Eh, N, T, R, Ee], 0),
        lex2("envelope", &[Eh, N, V, Schwa, L, Oh, Uu, P], 0, 2),
        lex("environment", &[Ih, N, V, Ah, Ee, Er, N, M, Schwa, N, T], 1),
        lex("envy", &[Eh, N, V, Ee], 0),
        lex("epic", &[Eh, P, Ih, K], 0),
        lex2("epidemic", &[Eh, P, Schwa, D, Eh, M, Ih, K], 2, 0),
        lex2("episode", &[Eh, P, Schwa, S, Oh, Uu, D], 0, 2),
        lex2("episodes", &[Eh, P, Schwa, S, Oh, Uu, D, Z], 0, 2),
        lex("epoch", &[Eh, P, Schwa, K], 0),
        lex("equal", &[Ee, K, W, Schwa, L], 0),
        lex("equality", &[Ih, K, W, Ah, L, Schwa, T, Ee], 1),
        lex("equation", &[Ih, K, W, Eh, Ee, Zh, Schwa, N], 1),
        lex("equator", &[Ih, K, W, Eh, Ee, T, Er], 1),
        lex("equip", &[Ih, K, W, Ih, P], 1),
        lex("equipment", &[Ih, K, W, Ih, P, M, Schwa, N, T], 1),
        lex("equity", &[Eh, K, W, Schwa, T, Ee], 0),
        lex("equivalent", &[Ih, K, W, Ih, V, Schwa, L, Schwa, N, T], 1),
        lex("era", &[Ih, R, Schwa], 0),
        lex("erase", &[Ih, R, Eh, Ee, S], 1),
        lex("erect", &[Ih, R, Eh, K, T], 1),
        lex("eric", &[Eh, R, Ih, K], 0),
        lex("erode", &[Ih, R, Oh, Uu, D], 1),
        lex("erosion", &[Ih, R, Oh, Uu, Zh, Schwa, N], 1),
        lex("error", &[Eh, R, Er], 0),
        lex("erupt", &[Ih, R, Uh, P, T], 1),
        lex("escape", &[Ih, S, K, Eh, Ee, P], 1),
        lex2("escort", &[Eh, S, K, Aw, R, T], 0, 1),
        lex("especially", &[Ih, S, P, Eh, Sh, Schwa, L, Ee], 1),
        lex2("essay", &[Eh, S, Eh, Ee], 0, 1),
        lex("essence", &[Eh, S, Schwa, N, S], 0),
        lex("essential", &[Ih, S, Eh, N, Sh, Schwa, L], 1),
        lex("establish", &[Ih, S, T, Ae, B, L, Ih, Sh], 1),
        lex("estate", &[Ih, S, T, Eh, Ee, T], 1),
        lex("esteem", &[Ih, S, T, Ee, M], 1),
        lex("estimate", &[Eh, S, T, Schwa, M, Schwa, T], 0),
        lex("eternal", &[Ih, T, Er, N, Schwa, L], 1),
        lex("ethan", &[Ee, Th, Schwa, N], 0),
        lex("ether", &[Ee, Th, Er], 0),
        lex("ethic", &[Eh, Th, Ih, K], 0),
        lex("ethical", &[Eh, Th, Ih, K, Schwa, L], 0),
        lex("ethnic", &[Eh, Th, N, Ih, K], 0),
        lex("europe", &[Y, Uu, R, Schwa, P], 0),
        lex2("european", &[Y, Uu, R, Schwa, P, Ee, Schwa, N], 2, 0),
        lex("eva", &[Ee, V, Schwa], 0),
        lex2("evacuate", &[Ih, V, Ae, K, Y, Oo, Eh, Ee, T], 1, 3),
        lex("evade", &[Ih, V, Eh, Ee, D], 1),
        lex2("evaluate", &[Ih, V, Ae, L, Y, Oo, Eh, Ee, T], 1, 3),
        lex2("evaporate", &[Ih, V, Ae, P, Er, Eh, Ee, T], 1, 3),
        lex("eve", &[Ee, V], 0),
        lex("even", &[Ee, V, Schwa, N], 0),
        lex("evening", &[Ee, V, N, Ih, Ng], 0),
        lex("event", &[Ih, V, Eh, N, T], 1),
        lex("eventually", &[Ih, V, Eh, N, T, Sh, Oo, Schwa, L, Ee], 1),
        lex("ever", &[Eh, V, Er], 0),
        lex("every", &[Eh, V, R, Ee], 0),
        lex2("everybody", &[Eh, V, R, Ee, B, Ah, D, Ee], 0, 2),
        lex2("everyday", &[Eh, V, R, Ee, D, Eh, Ee], 0, 2),
        lex2("everyone", &[Eh, V, R, Ee, W, Uh, N], 0, 2),
        lex2("everyone's", &[Eh, V, R, Ee, W, Uh, N, Z], 0, 2),
        lex2("everything", &[Eh, V, R, Ee, Th, Ih, Ng], 0, 2),
        lex2("everywhere", &[Eh, V, R, Ee, W, Eh, R], 0, 2),
        lex("evidence", &[Eh, V, Ih, D, Schwa, N, S], 0),
        lex("evident", &[Eh, V, Ih, D, Schwa, N, T], 0),
        lex("evil", &[Ee, V, Schwa, L], 0),
        lex("evolve", &[Ih, V, Ah, L, V], 1),
        lex("evolved", &[Ih, V, Ah, L, V, D], 1),
        lex("evolves", &[Ih, V, Ah, L, V, Z], 1),
        lex("evolving", &[Ih, V, Ah, L, V, Ih, Ng], 1),
        lex("exact", &[Ih, G, Z, Ae, K, T], 1),
        lex("exactly", &[Ih, G, Z, Ae, K, T, L, Ee], 1),
        lex2("exaggerate", &[Ih, G, Z, Ae, D, Zh, Er, Eh, Ee, T], 1, 3),
        lex("exam", &[Ih, G, Z, Ae, M], 1),
        lex("examine", &[Ih, G, Z, Ae, M, Ih, N], 1),
        lex("example", &[Ih, G, Z, Ae, M, P, Schwa, L], 1),
        lex("exceed", &[Ih, K, S, Ee, D], 1),
        lex("excel", &[Ih, K, S, Eh, L], 1),
        lex("excellent", &[Eh, K, S, Schwa, L, Schwa, N, T], 0),
        lex("except", &[Ih, K, S, Eh, P, T], 1),
        lex("exception", &[Ih, K, S, Eh, P, Sh, Schwa, N], 1),
        lex("excess", &[Ih, K, S, Eh, S], 1),
        lex("exchange", &[Ih, K, S, T, Sh, Eh, Ee, N, D, Zh], 1),
        lex("excite", &[Ih, K, S, Ah, Ee, T], 1),
        lex("excited", &[Ih, K, S, Ah, Ee, T, Ih, D], 1),
        lex("excitement", &[Ih, K, S, Ah, Ee, T, M, Schwa, N, T], 1),
        lex("exclaim", &[Ih, K, S, K, L, Eh, Ee, M], 1),
        lex("exclude", &[Ih, K, S, K, L, Oo, D], 1),
        lex("exclusive", &[Ih, K, S, K, L, Oo, S, Ih, V], 1),
        lex("excuse", &[Ih, K, S, K, Y, Oo, S], 1),
        lex2("execute", &[Eh, K, S, Schwa, K, Y, Oo, T], 0, 2),
        lex("executive", &[Ih, G, Z, Eh, K, Y, Schwa, T, Ih, V], 1),
        lex("exempt", &[Ih, G, Z, Eh, M, P, T], 1),
        lex2("exercise", &[Eh, K, S, Er, S, Ah, Ee, Z], 0, 2),
        lex("exert", &[Ih, G, Z, Er, T], 1),
        lex("exertion", &[Ih, G, Z, Er, Sh, Schwa, N], 1),
        lex("exhale", &[Eh, K, S, H, Eh, Ee, L], 1),
        lex("exhaust", &[Ih, G, Z, Aw, S, T], 1),
        lex("exhausted", &[Ih, G, Z, Aw, S, T, Ih, D], 1),
        lex("exhibit", &[Ih, G, Z, Ih, B, Ih, T], 1),
        lex2("exile", &[Eh, G, Z, Ah, Ee, L], 0, 1),
        lex("exist", &[Ih, G, Z, Ih, S, T], 1),
        lex("existence", &[Ih, G, Z, Ih, S, T, Schwa, N, S], 1),
        lex("exit", &[Eh, G, Z, Ih, T], 0),
        lex("exotic", &[Ih, G, Z, Ah, T, Ih, K], 1),
        lex("expand", &[Ih, K, S, P, Ae, N, D], 1),
        lex("expansion", &[Ih, K, S, P, Ae, N, Sh, Schwa, N], 1),
        lex("expect", &[Ih, K, S, P, Eh, K, T], 1),
        lex2(
            "expedition",
            &[Eh, K, S, P, Schwa, D, Ih, Sh, Schwa, N],
            2,
            0,
        ),
        lex("expel", &[Ih, K, S, P, Eh, L], 1),
        lex("expense", &[Ih, K, S, P, Eh, N, S], 1),
        lex("expensive", &[Ih, K, S, P, Eh, N, S, Ih, V], 1),
        lex("experience", &[Ih, K, S, P, Ih, R, Ee, Schwa, N, S], 1),
        lex("experienced", &[Ih, K, S, P, Ih, R, Ee, Schwa, N, S, T], 1),
        lex(
            "experiment",
            &[Ih, K, S, P, Eh, R, Schwa, M, Schwa, N, T],
            1,
        ),
        lex("expert", &[Eh, K, S, P, Er, T], 0),
        lex("expire", &[Ih, K, S, P, Ah, Ee, Er], 1),
        lex("explain", &[Ih, K, S, P, L, Eh, Ee, N], 1),
        lex("explicit", &[Ih, K, S, P, L, Ih, S, Ih, T], 1),
        lex("explode", &[Ih, K, S, P, L, Oh, Uu, D], 1),
        lex("exploit", &[Ih, K, S, P, L, Aw, Ee, T], 1),
        lex("explore", &[Ih, K, S, P, L, Aw, R], 1),
        lex("explosion", &[Ih, K, S, P, L, Oh, Uu, Zh, Schwa, N], 1),
        lex2("export", &[Eh, K, S, P, Aw, R, T], 0, 1),
        lex("expose", &[Ih, K, S, P, Oh, Uu, Z], 1),
        lex("exposure", &[Ih, K, S, P, Oh, Uu, Zh, Er], 1),
        lex("express", &[Ih, K, S, P, R, Eh, S], 1),
        lex("expression", &[Ih, K, S, P, R, Eh, Sh, Schwa, N], 1),
        lex("expressive", &[Ih, K, S, P, R, Eh, S, Ih, V], 1),
        lex("extend", &[Ih, K, S, T, Eh, N, D], 1),
        lex("extension", &[Ih, K, S, T, Eh, N, Sh, Schwa, N], 1),
        lex("extensive", &[Ih, K, S, T, Eh, N, S, Ih, V], 1),
        lex("extent", &[Ih, K, S, T, Eh, N, T], 1),
        lex("exterior", &[Ih, K, S, T, Ih, R, Ee, Er], 1),
        lex("external", &[Ih, K, S, T, Er, N, Schwa, L], 1),
        lex("extinct", &[Ih, K, S, T, Ih, Ng, K, T], 1),
        lex("extra", &[Eh, K, S, T, R, Schwa], 0),
        lex("extract", &[Ih, K, S, T, R, Ae, K, T], 1),
        lex2(
            "extraordinary",
            &[Ih, K, S, T, R, Aw, R, D, Schwa, N, Eh, R, Ee],
            1,
            3,
        ),
        lex("extreme", &[Ih, K, S, T, R, Ee, M], 1),
        lex("eye", &[Ah, Ee], 0),
        lex2("eyebrow", &[Ah, Ee, B, R, Ah, Oo], 0, 2),
        lex2("eyelid", &[Ah, Ee, L, Ih, D], 0, 2),
        lex("eyes", &[Ah, Ee, Z], 0),
    ];

    const LEX_F: &[LexEntry] = &[
        lex("fable", &[F, Eh, Ee, B, Schwa, L], 0),
        lex("fabric", &[F, Ae, B, R, Ih, K], 0),
        lex("facade", &[F, Schwa, S, Ah, D], 1),
        lex("face", &[F, Eh, Ee, S], 0),
        lex("facial", &[F, Eh, Ee, Sh, Schwa, L], 0),
        lex("facility", &[F, Schwa, S, Ih, L, Schwa, T, Ee], 1),
        lex("fact", &[F, Ae, K, T], 0),
        lex("factor", &[F, Ae, K, T, Er], 0),
        lex("factory", &[F, Ae, K, T, Er, Ee], 0),
        lex("faculty", &[F, Ae, K, Schwa, L, T, Ee], 0),
        lex("fade", &[F, Eh, Ee, D], 0),
        lex("fail", &[F, Eh, Ee, L], 0),
        lex("failure", &[F, Eh, Ee, L, Y, Er], 0),
        lex("faint", &[F, Eh, Ee, N, T], 0),
        lex("fair", &[F, Eh, R], 0),
        lex("fairly", &[F, Eh, R, L, Ee], 0),
        lex("fairy", &[F, Eh, R, Ee], 0),
        lex("faith", &[F, Eh, Ee, Th], 0),
        lex("faithful", &[F, Eh, Ee, Th, F, Schwa, L], 0),
        lex("fake", &[F, Eh, Ee, K], 0),
        lex("falcon", &[F, Ae, L, K, Schwa, N], 0),
        lex("fall", &[F, Aw, L], 0),
        lex("fallen", &[F, Aw, L, Schwa, N], 0),
        lex("false", &[F, Aw, L, S], 0),
        lex("falsetto", &[F, Aw, L, S, Eh, T, Oh, Uu], 1),
        lex("fame", &[F, Eh, Ee, M], 0),
        lex("familiar", &[F, Schwa, M, Ih, L, Y, Er], 1),
        lex("family", &[F, Ae, M, Schwa, L, Ee], 0),
        lex("famous", &[F, Eh, Ee, M, Schwa, S], 0),
        lex("fan", &[F, Ae, N], 0),
        lex("fancy", &[F, Ae, N, S, Ee], 0),
        lex("fang", &[F, Ae, Ng], 0),
        lex("fantasy", &[F, Ae, N, T, Schwa, S, Ee], 0),
        lex("far", &[F, Ah, R], 0),
        lex("fare", &[F, Eh, R], 0),
        lex2("farewell", &[F, Eh, R, W, Eh, L], 1, 0),
        lex("farm", &[F, Ah, R, M], 0),
        lex("farmer", &[F, Ah, R, M, Er], 0),
        lex("farther", &[F, Ah, R, Dh, Er], 0),
        lex2("fascinate", &[F, Ae, S, Schwa, N, Eh, Ee, T], 0, 2),
        lex("fashion", &[F, Ae, Sh, Schwa, N], 0),
        lex("fast", &[F, Ae, S, T], 0),
        lex("fasten", &[F, Ae, S, Schwa, N], 0),
        lex("fat", &[F, Ae, T], 0),
        lex("fatal", &[F, Eh, Ee, T, Schwa, L], 0),
        lex("fate", &[F, Eh, Ee, T], 0),
        lex("father", &[F, Ah, Dh, Er], 0),
        lex("fatigue", &[F, Schwa, T, Ee, G], 1),
        lex("faucet", &[F, Aw, S, Ih, T], 0),
        lex("fault", &[F, Aw, L, T], 0),
        lex("favor", &[F, Eh, Ee, V, Er], 0),
        lex("favorite", &[F, Eh, Ee, V, Er, Ih, T], 0),
        lex("fawn", &[F, Aw, N], 0),
        lex("fear", &[F, Ih, R], 0),
        lex("feast", &[F, Ee, S, T], 0),
        lex("feat", &[F, Ee, T], 0),
        lex("feather", &[F, Eh, Dh, Er], 0),
        lex("feature", &[F, Ee, T, Sh, Er], 0),
        lex2("february", &[F, Eh, B, Y, Oo, Eh, R, Ee], 0, 2),
        lex("fed", &[F, Eh, D], 0),
        lex("federal", &[F, Eh, D, Er, Schwa, L], 0),
        lex("fee", &[F, Ee], 0),
        lex("feed", &[F, Ee, D], 0),
        lex2("feedback", &[F, Ee, D, B, Ae, K], 0, 1),
        lex("feel", &[F, Ee, L], 0),
        lex("feeling", &[F, Ee, L, Ih, Ng], 0),
        lex("feet", &[F, Ee, T], 0),
        lex("feign", &[F, Eh, Ee, N], 0),
        lex("fell", &[F, Eh, L], 0),
        lex("fellow", &[F, Eh, L, Oh, Uu], 0),
        lex("felt", &[F, Eh, L, T], 0),
        lex2("female", &[F, Ee, M, Eh, Ee, L], 0, 1),
        lex("feminine", &[F, Eh, M, Schwa, N, Ih, N], 0),
        lex("fence", &[F, Eh, N, S], 0),
        lex("fender", &[F, Eh, N, D, Er], 0),
        lex("fern", &[F, Er, N], 0),
        lex("ferocious", &[F, Er, Oh, Uu, Sh, Schwa, S], 1),
        lex("ferry", &[F, Eh, R, Ee], 0),
        lex("fertile", &[F, Er, T, Schwa, L], 0),
        lex("festival", &[F, Eh, S, T, Schwa, V, Schwa, L], 0),
        lex("fetch", &[F, Eh, T, Sh], 0),
        lex("fever", &[F, Ee, V, Er], 0),
        lex("few", &[F, Y, Oo], 0),
        lex("fiber", &[F, Ah, Ee, B, Er], 0),
        lex("fiction", &[F, Ih, K, Sh, Schwa, N], 0),
        lex("fiddle", &[F, Ih, D, Schwa, L], 0),
        lex("fidelity", &[F, Ih, D, Eh, L, Schwa, T, Ee], 1),
        lex("field", &[F, Ee, L, D], 0),
        lex("fierce", &[F, Ih, R, S], 0),
        lex("fiery", &[F, Ah, Ee, Er, Ee], 0),
        lex2("fifteen", &[F, Ih, F, T, Ee, N], 1, 0),
        lex2("fifteenth", &[F, Ih, F, T, Ee, N, Th], 1, 0),
        lex("fifth", &[F, Ih, F, Th], 0),
        lex("fiftieth", &[F, Ih, F, T, Ee, Schwa, Th], 0),
        lex("fifty", &[F, Ih, F, T, Ee], 0),
        lex("fig", &[F, Ih, G], 0),
        lex("fight", &[F, Ah, Ee, T], 0),
        lex("fighter", &[F, Ah, Ee, T, Er], 0),
        lex("figure", &[F, Ih, G, Y, Er], 0),
        lex("file", &[F, Ah, Ee, L], 0),
        lex("fill", &[F, Ih, L], 0),
        lex("film", &[F, Ih, L, M], 0),
        lex("filter", &[F, Ih, L, T, Er], 0),
        lex("filth", &[F, Ih, L, Th], 0),
        lex("fin", &[F, Ih, N], 0),
        lex("final", &[F, Ah, Ee, N, Schwa, L], 0),
        lex("finally", &[F, Ah, Ee, N, Schwa, L, Ee], 0),
        lex2("finance", &[F, Ah, Ee, N, Ae, N, S], 0, 2),
        lex("financial", &[F, Schwa, N, Ae, N, Sh, Schwa, L], 1),
        lex("finch", &[F, Ih, N, T, Sh], 0),
        lex("find", &[F, Ah, Ee, N, D], 0),
        lex("fine", &[F, Ah, Ee, N], 0),
        lex("finger", &[F, Ih, Ng, G, Er], 0),
        lex("finish", &[F, Ih, N, Ih, Sh], 0),
        lex2("finite", &[F, Ah, Ee, N, Ah, Ee, T], 0, 2),
        lex("fir", &[F, Er], 0),
        lex("fire", &[F, Ah, Ee, Er], 0),
        lex2("fireplace", &[F, Ah, Ee, Er, P, L, Eh, Ee, S], 0, 3),
        lex("firm", &[F, Er, M], 0),
        lex2("firmware", &[F, Er, M, W, Eh, R], 0, 1),
        lex("first", &[F, Er, S, T], 0),
        lex("fish", &[F, Ih, Sh], 0),
        lex("fist", &[F, Ih, S, T], 0),
        lex("fit", &[F, Ih, T], 0),
        lex("fitness", &[F, Ih, T, N, Schwa, S], 0),
        lex("five", &[F, Ah, Ee, V], 0),
        lex("fix", &[F, Ih, K, S], 0),
        lex("fixture", &[F, Ih, K, S, T, Sh, Er], 0),
        lex("flag", &[F, L, Ae, G], 0),
        lex("flair", &[F, L, Eh, R], 0),
        lex("flake", &[F, L, Eh, Ee, K], 0),
        lex("flame", &[F, L, Eh, Ee, M], 0),
        lex("flank", &[F, L, Ae, Ng, K], 0),
        lex("flannel", &[F, L, Ae, N, Schwa, L], 0),
        lex("flap", &[F, L, Ae, P], 0),
        lex("flare", &[F, L, Eh, R], 0),
        lex("flash", &[F, L, Ae, Sh], 0),
        lex("flask", &[F, L, Ae, S, K], 0),
        lex("flat", &[F, L, Ae, T], 0),
        lex("flavor", &[F, L, Eh, Ee, V, Er], 0),
        lex("flaw", &[F, L, Aw], 0),
        lex("flea", &[F, L, Ee], 0),
        lex("fled", &[F, L, Eh, D], 0),
        lex("flee", &[F, L, Ee], 0),
        lex("fleece", &[F, L, Ee, S], 0),
        lex("fleet", &[F, L, Ee, T], 0),
        lex("flesh", &[F, L, Eh, Sh], 0),
        lex("flew", &[F, L, Oo], 0),
        lex("flex", &[F, L, Eh, K, S], 0),
        lex("flexible", &[F, L, Eh, K, S, Schwa, B, Schwa, L], 0),
        lex("flick", &[F, L, Ih, K], 0),
        lex("flicker", &[F, L, Ih, K, Er], 0),
        lex("flight", &[F, L, Ah, Ee, T], 0),
        lex("flinch", &[F, L, Ih, N, T, Sh], 0),
        lex("fling", &[F, L, Ih, Ng], 0),
        lex("flint", &[F, L, Ih, N, T], 0),
        lex("flip", &[F, L, Ih, P], 0),
        lex("float", &[F, L, Oh, Uu, T], 0),
        lex("flock", &[F, L, Ah, K], 0),
        lex("flood", &[F, L, Uh, D], 0),
        lex("floor", &[F, L, Aw, R], 0),
        lex("flora", &[F, L, Aw, R, Schwa], 0),
        lex("floral", &[F, L, Aw, R, Schwa, L], 0),
        lex("flour", &[F, L, Ah, Oo, Er], 0),
        lex("flourish", &[F, L, Er, Ih, Sh], 0),
        lex("flow", &[F, L, Oh, Uu], 0),
        lex("flower", &[F, L, Ah, Oo, Er], 0),
        lex("flown", &[F, L, Oh, Uu, N], 0),
        lex("flu", &[F, L, Oo], 0),
        lex2("fluctuate", &[F, L, Uh, K, T, Sh, Oo, Eh, Ee, T], 0, 2),
        lex("fluent", &[F, L, Oo, Schwa, N, T], 0),
        lex("fluid", &[F, L, Oo, Ih, D], 0),
        lex("flung", &[F, L, Uh, Ng], 0),
        lex("flush", &[F, L, Uh, Sh], 0),
        lex("flute", &[F, L, Oo, T], 0),
        lex("flutter", &[F, L, Uh, T, Er], 0),
        lex("flux", &[F, L, Uh, K, S], 0),
        lex("fly", &[F, L, Ah, Ee], 0),
        lex("foam", &[F, Oh, Uu, M], 0),
        lex("focal", &[F, Oh, Uu, K, Schwa, L], 0),
        lex("focus", &[F, Oh, Uu, K, Schwa, S], 0),
        lex("foe", &[F, Oh, Uu], 0),
        lex("fog", &[F, Aw, G], 0),
        lex("foil", &[F, Aw, Ee, L], 0),
        lex("fold", &[F, Oh, Uu, L, D], 0),
        lex("folder", &[F, Oh, Uu, L, D, Er], 0),
        lex("foliage", &[F, Oh, Uu, L, Ee, Ih, D, Zh], 0),
        lex("folk", &[F, Oh, Uu, K], 0),
        lex("folks", &[F, Oh, Uu, K, S], 0),
        lex("follow", &[F, Ah, L, Oh, Uu], 0),
        lex("fond", &[F, Ah, N, D], 0),
        lex("font", &[F, Ah, N, T], 0),
        lex("food", &[F, Oo, D], 0),
        lex("fool", &[F, Oo, L], 0),
        lex("foolish", &[F, Oo, L, Ih, Sh], 0),
        lex("foot", &[F, Uu, T], 0),
        lex("footage", &[F, Uu, T, Ih, D, Zh], 0),
        lex2("football", &[F, Uu, T, B, Aw, L], 0, 1),
        lex2("footprint", &[F, Uu, T, P, R, Ih, N, T], 0, 1),
        lex("for", &[F, Aw, R], 0),
        lex("forbade", &[F, Aw, R, B, Ae, D], 1),
        lex("forbid", &[F, Aw, R, B, Ih, D], 1),
        lex("forbidden", &[F, Aw, R, B, Ih, D, Schwa, N], 1),
        lex("force", &[F, Aw, R, S], 0),
        lex2("forecast", &[F, Aw, R, K, Ae, S, T], 0, 1),
        lex2("forehead", &[F, Aw, R, H, Eh, D], 0, 1),
        lex("foreign", &[F, Aw, R, Schwa, N], 0),
        lex("foreigner", &[F, Aw, R, Schwa, N, Er], 0),
        lex2("foremost", &[F, Aw, R, M, Oh, Uu, S, T], 0, 1),
        lex("forest", &[F, Aw, R, Ih, S, T], 0),
        lex("forever", &[F, Aw, R, Eh, V, Er], 1),
        lex("forgave", &[F, Er, G, Eh, Ee, V], 1),
        lex("forge", &[F, Aw, R, D, Zh], 0),
        lex("forget", &[F, Er, G, Eh, T], 1),
        lex("forgive", &[F, Er, G, Ih, V], 1),
        lex("forgiven", &[F, Er, G, Ih, V, Schwa, N], 1),
        lex("forgot", &[F, Er, G, Ah, T], 1),
        lex("forgotten", &[F, Er, G, Ah, T, Schwa, N], 1),
        lex("fork", &[F, Aw, R, K], 0),
        lex("form", &[F, Aw, R, M], 0),
        lex("formal", &[F, Aw, R, M, Schwa, L], 0),
        lex("formant", &[F, Aw, R, M, Schwa, N, T], 0),
        lex("formants", &[F, Aw, R, M, Schwa, N, T, S], 0),
        lex2("format", &[F, Aw, R, M, Ae, T], 0, 1),
        lex("formation", &[F, Aw, R, M, Eh, Ee, Sh, Schwa, N], 1),
        lex("former", &[F, Aw, R, M, Er], 0),
        lex("formula", &[F, Aw, R, M, Y, Schwa, L, Schwa], 0),
        lex("fort", &[F, Aw, R, T], 0),
        lex("forth", &[F, Aw, R, Th], 0),
        lex("fortieth", &[F, Aw, R, T, Ee, Schwa, Th], 0),
        lex("fortress", &[F, Aw, R, T, R, Ih, S], 0),
        lex("fortune", &[F, Aw, R, T, Sh, Schwa, N], 0),
        lex("forty", &[F, Aw, R, T, Ee], 0),
        lex("forum", &[F, Aw, R, Schwa, M], 0),
        lex("forward", &[F, Aw, R, W, Er, D], 0),
        lex("fossil", &[F, Ah, S, Schwa, L], 0),
        lex("foster", &[F, Aw, S, T, Er], 0),
        lex("fought", &[F, Aw, T], 0),
        lex("foul", &[F, Ah, Oo, L], 0),
        lex("found", &[F, Ah, Oo, N, D], 0),
        lex("foundation", &[F, Ah, Oo, N, D, Eh, Ee, Sh, Schwa, N], 2),
        lex("founder", &[F, Ah, Oo, N, D, Er], 0),
        lex("fountain", &[F, Ah, Oo, N, T, Schwa, N], 0),
        lex("four", &[F, Aw, R], 0),
        lex2("fourteen", &[F, Aw, R, T, Ee, N], 1, 0),
        lex2("fourteenth", &[F, Aw, R, T, Ee, N, Th], 1, 0),
        lex("fourth", &[F, Aw, R, Th], 0),
        lex("fox", &[F, Ah, K, S], 0),
        lex("fraction", &[F, R, Ae, K, Sh, Schwa, N], 0),
        lex("fracture", &[F, R, Ae, K, T, Sh, Er], 0),
        lex("fragile", &[F, R, Ae, D, Zh, Schwa, L], 0),
        lex("fragment", &[F, R, Ae, G, M, Schwa, N, T], 0),
        lex("fragrance", &[F, R, Eh, Ee, G, R, Schwa, N, S], 0),
        lex("frail", &[F, R, Eh, Ee, L], 0),
        lex("frame", &[F, R, Eh, Ee, M], 0),
        lex2("framework", &[F, R, Eh, Ee, M, W, Er, K], 0, 2),
        lex("france", &[F, R, Ae, N, S], 0),
        lex("frank", &[F, R, Ae, Ng, K], 0),
        lex("frantic", &[F, R, Ae, N, T, Ih, K], 0),
        lex("fraud", &[F, R, Aw, D], 0),
        lex("freak", &[F, R, Ee, K], 0),
        lex("free", &[F, R, Ee], 0),
        lex("freedom", &[F, R, Ee, D, Schwa, M], 0),
        lex2("freeway", &[F, R, Ee, W, Eh, Ee], 0, 1),
        lex("freeze", &[F, R, Ee, Z], 0),
        lex("freight", &[F, R, Eh, Ee, T], 0),
        lex("french", &[F, R, Eh, N, T, Sh], 0),
        lex("frequency", &[F, R, Ee, K, W, Schwa, N, S, Ee], 0),
        lex("frequent", &[F, R, Ee, K, W, Schwa, N, T], 0),
        lex("fresh", &[F, R, Eh, Sh], 0),
        lex("freshman", &[F, R, Eh, Sh, M, Schwa, N], 0),
        lex("fricative", &[F, R, Ih, K, Schwa, T, Ih, V], 0),
        lex("friction", &[F, R, Ih, K, Sh, Schwa, N], 0),
        lex2("friday", &[F, R, Ah, Ee, D, Eh, Ee], 0, 2),
        lex("fridge", &[F, R, Ih, D, Zh], 0),
        lex("friend", &[F, R, Eh, N, D], 0),
        lex("friendly", &[F, R, Eh, N, D, L, Ee], 0),
        lex("friends", &[F, R, Eh, N, D, Z], 0),
        lex2("friendship", &[F, R, Eh, N, D, Sh, Ih, P], 0, 1),
        lex("fright", &[F, R, Ah, Ee, T], 0),
        lex("frighten", &[F, R, Ah, Ee, T, Schwa, N], 0),
        lex("fringe", &[F, R, Ih, N, D, Zh], 0),
        lex("frog", &[F, R, Aw, G], 0),
        lex("from", &[F, R, Uh, M], 0),
        lex("front", &[F, R, Uh, N, T], 0),
        lex("frontier", &[F, R, Uh, N, T, Ih, R], 1),
        lex("frost", &[F, R, Aw, S, T], 0),
        lex("frown", &[F, R, Ah, Oo, N], 0),
        lex("froze", &[F, R, Oh, Uu, Z], 0),
        lex("frozen", &[F, R, Oh, Uu, Z, Schwa, N], 0),
        lex("fruit", &[F, R, Oo, T], 0),
        lex2("frustrate", &[F, R, Uh, S, T, R, Eh, Ee, T], 0, 1),
        lex("fry", &[F, R, Ah, Ee], 0),
        lex("fuel", &[F, Y, Oo, Schwa, L], 0),
        lex("fulfill", &[F, Uu, L, F, Ih, L], 1),
        lex("full", &[F, Uu, L], 0),
        lex("fully", &[F, Uu, L, Ee], 0),
        lex("fumble", &[F, Uh, M, B, Schwa, L], 0),
        lex("fume", &[F, Y, Oo, M], 0),
        lex("fun", &[F, Uh, N], 0),
        lex("function", &[F, Uh, Ng, K, Sh, Schwa, N], 0),
        lex("fund", &[F, Uh, N, D], 0),
        lex2(
            "fundamental",
            &[F, Uh, N, D, Schwa, M, Eh, N, T, Schwa, L],
            2,
            0,
        ),
        lex("funeral", &[F, Y, Oo, N, Er, Schwa, L], 0),
        lex("fungus", &[F, Uh, Ng, G, Schwa, S], 0),
        lex("funnel", &[F, Uh, N, Schwa, L], 0),
        lex("funny", &[F, Uh, N, Ee], 0),
        lex("fur", &[F, Er], 0),
        lex("furious", &[F, Y, Uu, R, Ee, Schwa, S], 0),
        lex2("furlough", &[F, Er, L, Oh, Uu], 0, 1),
        lex("furnace", &[F, Er, N, Ih, S], 0),
        lex("furnish", &[F, Er, N, Ih, Sh], 0),
        lex("furniture", &[F, Er, N, Ih, T, Sh, Er], 0),
        lex("further", &[F, Er, Dh, Er], 0),
        lex2("furthermore", &[F, Er, Dh, Er, M, Aw, R], 2, 0),
        lex("fury", &[F, Y, Uu, R, Ee], 0),
        lex("fuse", &[F, Y, Oo, Z], 0),
        lex("fusion", &[F, Y, Oo, Zh, Schwa, N], 0),
        lex("fuss", &[F, Uh, S], 0),
        lex("future", &[F, Y, Oo, T, Sh, Er], 0),
        lex("fuzzy", &[F, Uh, Z, Ee], 0),
    ];

    const LEX_G: &[LexEntry] = &[
        lex("gadget", &[G, Ae, D, Zh, Ih, T], 0),
        lex("gain", &[G, Eh, Ee, N], 0),
        lex("gala", &[G, Ae, L, Schwa], 0),
        lex("galaxy", &[G, Ae, L, Schwa, K, S, Ee], 0),
        lex("gale", &[G, Eh, Ee, L], 0),
        lex("gallery", &[G, Ae, L, Er, Ee], 0),
        lex("gallon", &[G, Ae, L, Schwa, N], 0),
        lex("gallop", &[G, Ae, L, Schwa, P], 0),
        lex("gamble", &[G, Ae, M, B, Schwa, L], 0),
        lex("game", &[G, Eh, Ee, M], 0),
        lex("gamma", &[G, Ae, M, Schwa], 0),
        lex("gang", &[G, Ae, Ng], 0),
        lex("gap", &[G, Ae, P], 0),
        lex("gar", &[G, Ah, R], 0),
        lex("garage", &[G, Er, Ah, Zh], 1),
        lex("garbage", &[G, Ah, R, B, Ih, D, Zh], 0),
        lex("garden", &[G, Ah, R, D, Schwa, N], 0),
        lex("garlic", &[G, Ah, R, L, Ih, K], 0),
        lex("garment", &[G, Ah, R, M, Schwa, N, T], 0),
        lex("gas", &[G, Ae, S], 0),
        lex("gasp", &[G, Ae, S, P], 0),
        lex("gate", &[G, Eh, Ee, T], 0),
        lex2("gateway", &[G, Eh, Ee, T, W, Eh, Ee], 0, 2),
        lex("gather", &[G, Ae, Dh, Er], 0),
        lex("gauge", &[G, Eh, Ee, D, Zh], 0),
        lex("gaunt", &[G, Aw, N, T], 0),
        lex("gave", &[G, Eh, Ee, V], 0),
        lex("gaze", &[G, Eh, Ee, Z], 0),
        lex("gear", &[G, Ih, R], 0),
        lex("gel", &[D, Zh, Eh, L], 0),
        lex("gem", &[D, Zh, Eh, M], 0),
        lex("gender", &[D, Zh, Eh, N, D, Er], 0),
        lex("gene", &[D, Zh, Ee, N], 0),
        lex("general", &[D, Zh, Eh, N, Er, Schwa, L], 0),
        lex("generally", &[D, Zh, Eh, N, Er, Schwa, L, Ee], 0),
        lex2("generate", &[D, Zh, Eh, N, Er, Eh, Ee, T], 0, 2),
        lex2(
            "generation",
            &[D, Zh, Eh, N, Er, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex2(
            "generations",
            &[D, Zh, Eh, N, Er, Eh, Ee, Sh, Schwa, N, Z],
            2,
            0,
        ),
        lex2("generator", &[D, Zh, Eh, N, Er, Eh, Ee, T, Er], 0, 2),
        lex("generic", &[D, Zh, Schwa, N, Eh, R, Ih, K], 1),
        lex("generous", &[D, Zh, Eh, N, Er, Schwa, S], 0),
        lex("genetic", &[D, Zh, Schwa, N, Eh, T, Ih, K], 1),
        lex("genius", &[D, Zh, Ee, N, Y, Schwa, S], 0),
        lex2("genome", &[D, Zh, Ee, N, Oh, Uu, M], 0, 1),
        lex("genre", &[Zh, Ah, N, R, Schwa], 0),
        lex("gentle", &[D, Zh, Eh, N, T, Schwa, L], 0),
        lex("gentleman", &[D, Zh, Eh, N, T, Schwa, L, M, Schwa, N], 0),
        lex("gently", &[D, Zh, Eh, N, T, L, Ee], 0),
        lex("genuine", &[D, Zh, Eh, N, Y, Oo, Ih, N], 0),
        lex("geography", &[D, Zh, Ee, Ah, G, R, Schwa, F, Ee], 1),
        lex("geology", &[D, Zh, Ee, Ah, L, Schwa, D, Zh, Ee], 1),
        lex("geometry", &[D, Zh, Ee, Ah, M, Schwa, T, R, Ee], 1),
        lex("george", &[D, Zh, Aw, R, D, Zh], 0),
        lex("germ", &[D, Zh, Er, M], 0),
        lex("german", &[D, Zh, Er, M, Schwa, N], 0),
        lex("gesture", &[D, Zh, Eh, S, T, Sh, Er], 0),
        lex("get", &[G, Eh, T], 0),
        lex("ghost", &[G, Oh, Uu, S, T], 0),
        lex("giant", &[D, Zh, Ah, Ee, Schwa, N, T], 0),
        lex("giggle", &[G, Ih, G, Schwa, L], 0),
        lex("gild", &[G, Ih, L, D], 0),
        lex("gill", &[G, Ih, L], 0),
        lex("gimme", &[G, Ih, M, Ee], 0),
        lex("ginger", &[D, Zh, Ih, N, D, Zh, Er], 0),
        lex("giraffe", &[D, Zh, Er, Ae, F], 1),
        lex("girl", &[G, Er, L], 0),
        lex("girth", &[G, Er, Th], 0),
        lex("give", &[G, Ih, V], 0),
        lex("given", &[G, Ih, V, Schwa, N], 0),
        lex("glacier", &[G, L, Eh, Ee, Sh, Er], 0),
        lex("glad", &[G, L, Ae, D], 0),
        lex("glamour", &[G, L, Ae, M, Er], 0),
        lex("glance", &[G, L, Ae, N, S], 0),
        lex("gland", &[G, L, Ae, N, D], 0),
        lex("glare", &[G, L, Eh, R], 0),
        lex("glass", &[G, L, Ae, S], 0),
        lex("gleam", &[G, L, Ee, M], 0),
        lex("glide", &[G, L, Ah, Ee, D], 0),
        lex("glimmer", &[G, L, Ih, M, Er], 0),
        lex("glimpse", &[G, L, Ih, M, P, S], 0),
        lex("glint", &[G, L, Ih, N, T], 0),
        lex("glisten", &[G, L, Ih, S, Schwa, N], 0),
        lex("glitch", &[G, L, Ih, T, Sh], 0),
        lex("glitter", &[G, L, Ih, T, Er], 0),
        lex("global", &[G, L, Oh, Uu, B, Schwa, L], 0),
        lex("globe", &[G, L, Oh, Uu, B], 0),
        lex("gloom", &[G, L, Oo, M], 0),
        lex("gloomy", &[G, L, Oo, M, Ee], 0),
        lex("glorious", &[G, L, Aw, R, Ee, Schwa, S], 0),
        lex("glory", &[G, L, Aw, R, Ee], 0),
        lex("gloss", &[G, L, Aw, S], 0),
        lex("glottal", &[G, L, Ah, T, Schwa, L], 0),
        lex("glottis", &[G, L, Ah, T, Ih, S], 0),
        lex("glove", &[G, L, Uh, V], 0),
        lex("glow", &[G, L, Oh, Uu], 0),
        lex("glue", &[G, L, Oo], 0),
        lex("glyph", &[G, L, Ih, F], 0),
        lex("gnaw", &[N, Aw], 0),
        lex("gnome", &[N, Oh, Uu, M], 0),
        lex("go", &[G, Oh, Uu], 0),
        lex("goal", &[G, Oh, Uu, L], 0),
        lex("goat", &[G, Oh, Uu, T], 0),
        lex("goblin", &[G, Ah, B, L, Ih, N], 0),
        lex("god", &[G, Ah, D], 0),
        lex("goddess", &[G, Ah, D, Ih, S], 0),
        lex("goes", &[G, Oh, Uu, Z], 0),
        lex("going", &[G, Oh, Uu, Ih, Ng], 0),
        lex("gold", &[G, Oh, Uu, L, D], 0),
        lex("golden", &[G, Oh, Uu, L, D, Schwa, N], 0),
        lex("golf", &[G, Ah, L, F], 0),
        lex("gone", &[G, Aw, N], 0),
        lex("gonna", &[G, Uh, N, Schwa], 0),
        lex("good", &[G, Uu, D], 0),
        lex2("goodbye", &[G, Uu, D, B, Ah, Ee], 1, 0),
        lex("goodness", &[G, Uu, D, N, Schwa, S], 0),
        lex("goods", &[G, Uu, D, Z], 0),
        lex("goose", &[G, Oo, S], 0),
        lex("gorge", &[G, Aw, R, D, Zh], 0),
        lex("gorgeous", &[G, Aw, R, D, Zh, Schwa, S], 0),
        lex("gorilla", &[G, Er, Ih, L, Schwa], 1),
        lex("gospel", &[G, Ah, S, P, Schwa, L], 0),
        lex("gossip", &[G, Ah, S, Ih, P], 0),
        lex("got", &[G, Ah, T], 0),
        lex("gotta", &[G, Ah, T, Schwa], 0),
        lex("gotten", &[G, Ah, T, Schwa, N], 0),
        lex("govern", &[G, Uh, V, Er, N], 0),
        lex("government", &[G, Uh, V, Er, N, M, Schwa, N, T], 0),
        lex("governor", &[G, Uh, V, Er, N, Er], 0),
        lex("gown", &[G, Ah, Oo, N], 0),
        lex("grab", &[G, R, Ae, B], 0),
        lex("grace", &[G, R, Eh, Ee, S], 0),
        lex("graceful", &[G, R, Eh, Ee, S, F, Schwa, L], 0),
        lex("gracious", &[G, R, Eh, Ee, Sh, Schwa, S], 0),
        lex("grade", &[G, R, Eh, Ee, D], 0),
        lex("gradient", &[G, R, Eh, Ee, D, Ee, Schwa, N, T], 0),
        lex("gradual", &[G, R, Ae, D, Zh, Oo, Schwa, L], 0),
        lex("graduate", &[G, R, Ae, D, Zh, Oo, Schwa, T], 0),
        lex("graft", &[G, R, Ae, F, T], 0),
        lex("grain", &[G, R, Eh, Ee, N], 0),
        lex("gram", &[G, R, Ae, M], 0),
        lex("grammar", &[G, R, Ae, M, Er], 0),
        lex("grand", &[G, R, Ae, N, D], 0),
        lex2("grandfather", &[G, R, Ae, N, D, F, Ah, Dh, Er], 0, 1),
        lex2(
            "grandfatherly",
            &[G, R, Ae, N, D, F, Ah, Dh, Er, L, Ee],
            0,
            1,
        ),
        lex2("grandmother", &[G, R, Ae, N, D, M, Uh, Dh, Er], 0, 1),
        lex("granite", &[G, R, Ae, N, Ih, T], 0),
        lex("grant", &[G, R, Ae, N, T], 0),
        lex("grape", &[G, R, Eh, Ee, P], 0),
        lex("graph", &[G, R, Ae, F], 0),
        lex("graphic", &[G, R, Ae, F, Ih, K], 0),
        lex("graphics", &[G, R, Ae, F, Ih, K, S], 0),
        lex("grasp", &[G, R, Ae, S, P], 0),
        lex("grass", &[G, R, Ae, S], 0),
        lex("grate", &[G, R, Eh, Ee, T], 0),
        lex("grateful", &[G, R, Eh, Ee, T, F, Schwa, L], 0),
        lex2("gratitude", &[G, R, Ae, T, Schwa, T, Oo, D], 0, 2),
        lex("grave", &[G, R, Eh, Ee, V], 0),
        lex("gravel", &[G, R, Ae, V, Schwa, L], 0),
        lex("gravelly", &[G, R, Ae, V, Schwa, L, Ee], 0),
        lex2("gravitas", &[G, R, Ae, V, Ih, T, Ah, S], 0, 2),
        lex("gravity", &[G, R, Ae, V, Schwa, T, Ee], 0),
        lex("gravy", &[G, R, Eh, Ee, V, Ee], 0),
        lex("gray", &[G, R, Eh, Ee], 0),
        lex("graze", &[G, R, Eh, Ee, Z], 0),
        lex("grease", &[G, R, Ee, S], 0),
        lex("great", &[G, R, Eh, Ee, T], 0),
        lex("greedy", &[G, R, Ee, D, Ee], 0),
        lex("greek", &[G, R, Ee, K], 0),
        lex("green", &[G, R, Ee, N], 0),
        lex("greet", &[G, R, Ee, T], 0),
        lex("grew", &[G, R, Oo], 0),
        lex("grey", &[G, R, Eh, Ee], 0),
        lex("grid", &[G, R, Ih, D], 0),
        lex("grief", &[G, R, Ee, F], 0),
        lex("grieve", &[G, R, Ee, V], 0),
        lex("grill", &[G, R, Ih, L], 0),
        lex("grim", &[G, R, Ih, M], 0),
        lex("grin", &[G, R, Ih, N], 0),
        lex("grind", &[G, R, Ah, Ee, N, D], 0),
        lex("grip", &[G, R, Ih, P], 0),
        lex("grit", &[G, R, Ih, T], 0),
        lex("groan", &[G, R, Oh, Uu, N], 0),
        lex("grocery", &[G, R, Oh, Uu, S, Er, Ee], 0),
        lex("groom", &[G, R, Oo, M], 0),
        lex("groove", &[G, R, Oo, V], 0),
        lex("gross", &[G, R, Oh, Uu, S], 0),
        lex("grotesque", &[G, R, Oh, Uu, T, Eh, S, K], 2),
        lex("ground", &[G, R, Ah, Oo, N, D], 0),
        lex("grounded", &[G, R, Ah, Oo, N, D, Ih, D], 0),
        lex("group", &[G, R, Oo, P], 0),
        lex("grove", &[G, R, Oh, Uu, V], 0),
        lex("grow", &[G, R, Oh, Uu], 0),
        lex("growl", &[G, R, Ah, Oo, L], 0),
        lex("grown", &[G, R, Oh, Uu, N], 0),
        lex("growth", &[G, R, Oh, Uu, Th], 0),
        lex("grudge", &[G, R, Uh, D, Zh], 0),
        lex("grunt", &[G, R, Uh, N, T], 0),
        lex2("guarantee", &[G, Eh, R, Schwa, N, T, Ee], 2, 0),
        lex("guard", &[G, Ah, R, D], 0),
        lex("guardian", &[G, Ah, R, D, Ee, Schwa, N], 0),
        lex("guess", &[G, Eh, S], 0),
        lex("guest", &[G, Eh, S, T], 0),
        lex("guide", &[G, Ah, Ee, D], 0),
        lex("guild", &[G, Ih, L, D], 0),
        lex("guilt", &[G, Ih, L, T], 0),
        lex("guilty", &[G, Ih, L, T, Ee], 0),
        lex("guitar", &[G, Ih, T, Ah, R], 1),
        lex("gulf", &[G, Uh, L, F], 0),
        lex("gull", &[G, Uh, L], 0),
        lex("gulp", &[G, Uh, L, P], 0),
        lex("gum", &[G, Uh, M], 0),
        lex("gun", &[G, Uh, N], 0),
        lex("gust", &[G, Uh, S, T], 0),
        lex("gut", &[G, Uh, T], 0),
        lex("gutter", &[G, Uh, T, Er], 0),
        lex("guy", &[G, Ah, Ee], 0),
        lex("gym", &[D, Zh, Ih, M], 0),
    ];

    const LEX_H: &[LexEntry] = &[
        lex("habit", &[H, Ae, B, Ih, T], 0),
        lex2("habitat", &[H, Ae, B, Schwa, T, Ae, T], 0, 2),
        lex("hack", &[H, Ae, K], 0),
        lex("had", &[H, Ae, D], 0),
        lex("hadn't", &[H, Ae, D, Schwa, N, T], 0),
        lex("hail", &[H, Eh, Ee, L], 0),
        lex("hair", &[H, Eh, R], 0),
        lex("half", &[H, Ae, F], 0),
        lex2("halfway", &[H, Ae, F, W, Eh, Ee], 0, 1),
        lex("hall", &[H, Aw, L], 0),
        lex2("hallway", &[H, Aw, L, W, Eh, Ee], 0, 1),
        lex("halo", &[H, Eh, Ee, L, Oh, Uu], 0),
        lex("halt", &[H, Aw, L, T], 0),
        lex("halves", &[H, Ae, V, Z], 0),
        lex("ham", &[H, Ae, M], 0),
        lex("hammer", &[H, Ae, M, Er], 0),
        lex("hamper", &[H, Ae, M, P, Er], 0),
        lex("hand", &[H, Ae, N, D], 0),
        lex2("handbook", &[H, Ae, N, D, B, Uu, K], 0, 1),
        lex2("handful", &[H, Ae, N, D, F, Uu, L], 0, 1),
        lex("handle", &[H, Ae, N, D, Schwa, L], 0),
        lex("hands", &[H, Ae, N, D, Z], 0),
        lex("handsome", &[H, Ae, N, S, Schwa, M], 0),
        lex("handy", &[H, Ae, N, D, Ee], 0),
        lex("hang", &[H, Ae, Ng], 0),
        lex("hannah", &[H, Ae, N, Schwa], 0),
        lex("happen", &[H, Ae, P, Schwa, N], 0),
        lex("happy", &[H, Ae, P, Ee], 0),
        lex("harbor", &[H, Ah, R, B, Er], 0),
        lex("hard", &[H, Ah, R, D], 0),
        lex("hardly", &[H, Ah, R, D, L, Ee], 0),
        lex2("hardware", &[H, Ah, R, D, W, Eh, R], 0, 1),
        lex("hardy", &[H, Ah, R, D, Ee], 0),
        lex("hare", &[H, Eh, R], 0),
        lex("harm", &[H, Ah, R, M], 0),
        lex("harmonic", &[H, Ah, R, M, Ah, N, Ih, K], 1),
        lex("harmonics", &[H, Ah, R, M, Ah, N, Ih, K, S], 1),
        lex("harmony", &[H, Ah, R, M, Schwa, N, Ee], 0),
        lex("harness", &[H, Ah, R, N, Ih, S], 0),
        lex("harp", &[H, Ah, R, P], 0),
        lex("harsh", &[H, Ah, R, Sh], 0),
        lex("harvest", &[H, Ah, R, V, Ih, S, T], 0),
        lex("has", &[H, Ae, Z], 0),
        lex("hasn't", &[H, Ae, Z, Schwa, N, T], 0),
        lex("haste", &[H, Eh, Ee, S, T], 0),
        lex("hasty", &[H, Eh, Ee, S, T, Ee], 0),
        lex("hat", &[H, Ae, T], 0),
        lex("hatch", &[H, Ae, T, Sh], 0),
        lex("hate", &[H, Eh, Ee, T], 0),
        lex("haul", &[H, Aw, L], 0),
        lex("haunt", &[H, Aw, N, T], 0),
        lex("have", &[H, Ae, V], 0),
        lex("haven", &[H, Eh, Ee, V, Schwa, N], 0),
        lex("haven't", &[H, Ae, V, Schwa, N, T], 0),
        lex("havoc", &[H, Ae, V, Schwa, K], 0),
        lex("hawk", &[H, Aw, K], 0),
        lex("hay", &[H, Eh, Ee], 0),
        lex("hazard", &[H, Ae, Z, Er, D], 0),
        lex("haze", &[H, Eh, Ee, Z], 0),
        lex("hazel", &[H, Eh, Ee, Z, Schwa, L], 0),
        lex("he", &[H, Ee], 0),
        lex("he'd", &[H, Ee, D], 0),
        lex("he'll", &[H, Ee, L], 0),
        lex("he's", &[H, Ee, Z], 0),
        lex("head", &[H, Eh, D], 0),
        lex("headed", &[H, Eh, D, Ih, D], 0),
        lex("heading", &[H, Eh, D, Ih, Ng], 0),
        lex2("headline", &[H, Eh, D, L, Ah, Ee, N], 0, 1),
        lex2("headlines", &[H, Eh, D, L, Ah, Ee, N, Z], 0, 1),
        lex2("headphones", &[H, Eh, D, F, Oh, Uu, N, Z], 0, 1),
        lex2("headquarters", &[H, Eh, D, K, W, Aw, R, T, Er, Z], 0, 1),
        lex("heal", &[H, Ee, L], 0),
        lex("health", &[H, Eh, L, Th], 0),
        lex("healthy", &[H, Eh, L, Th, Ee], 0),
        lex("heap", &[H, Ee, P], 0),
        lex("hear", &[H, Ih, R], 0),
        lex("heard", &[H, Er, D], 0),
        lex("hearing", &[H, Ih, R, Ih, Ng], 0),
        lex("hearse", &[H, Er, S], 0),
        lex("heart", &[H, Ah, R, T], 0),
        lex("hearth", &[H, Ah, R, Th], 0),
        lex("hearts", &[H, Ah, R, T, S], 0),
        lex("heat", &[H, Ee, T], 0),
        lex("heater", &[H, Ee, T, Er], 0),
        lex("heave", &[H, Ee, V], 0),
        lex("heaven", &[H, Eh, V, Schwa, N], 0),
        lex("heavy", &[H, Eh, V, Ee], 0),
        lex("hedge", &[H, Eh, D, Zh], 0),
        lex("heed", &[H, Ee, D], 0),
        lex("heel", &[H, Ee, L], 0),
        lex("height", &[H, Ah, Ee, T], 0),
        lex("heir", &[Eh, R], 0),
        lex("held", &[H, Eh, L, D], 0),
        lex("helen", &[H, Eh, L, Schwa, N], 0),
        lex2("helicopter", &[H, Eh, L, Schwa, K, Ah, P, T, Er], 0, 2),
        lex("helium", &[H, Ee, L, Ee, Schwa, M], 0),
        lex("helix", &[H, Ee, L, Ih, K, S], 0),
        lex("hell", &[H, Eh, L], 0),
        lex("hello", &[H, Eh, L, Oh, Uu], 1),
        lex("helmet", &[H, Eh, L, M, Ih, T], 0),
        lex("help", &[H, Eh, L, P], 0),
        lex("helpful", &[H, Eh, L, P, F, Schwa, L], 0),
        lex2("hemisphere", &[H, Eh, M, Schwa, S, F, Ih, R], 0, 2),
        lex("hen", &[H, Eh, N], 0),
        lex("hence", &[H, Eh, N, S], 0),
        lex("henry", &[H, Eh, N, R, Ee], 0),
        lex("her", &[H, Er], 0),
        lex("herb", &[Er, B], 0),
        lex("herd", &[H, Er, D], 0),
        lex("here", &[H, Ih, R], 0),
        lex("here's", &[H, Ih, R, Z], 0),
        lex("heritage", &[H, Eh, R, Schwa, T, Ih, D, Zh], 0),
        lex("hermann", &[H, Er, M, Schwa, N], 0),
        lex("hero", &[H, Ih, R, Oh, Uu], 0),
        lex("heroic", &[H, Er, Oh, Uu, Ih, K], 1),
        lex("hers", &[H, Er, Z], 0),
        lex("herself", &[H, Er, S, Eh, L, F], 1),
        lex("hertz", &[H, Er, T, S], 0),
        lex2("hesitate", &[H, Eh, Z, Schwa, T, Eh, Ee, T], 0, 2),
        lex("hey", &[H, Eh, Ee], 0),
        lex("hi", &[H, Ah, Ee], 0),
        lex("hiatus", &[H, Ah, Ee, Eh, Ee, T, Schwa, S], 2),
        lex("hid", &[H, Ih, D], 0),
        lex("hidden", &[H, Ih, D, Schwa, N], 0),
        lex("hide", &[H, Ah, Ee, D], 0),
        lex2("hierarchy", &[H, Ah, Ee, Er, Ah, R, K, Ee], 0, 3),
        lex("high", &[H, Ah, Ee], 0),
        lex("highly", &[H, Ah, Ee, L, Ee], 0),
        lex2("highway", &[H, Ah, Ee, W, Eh, Ee], 0, 2),
        lex("hike", &[H, Ah, Ee, K], 0),
        lex("hill", &[H, Ih, L], 0),
        lex("him", &[H, Ih, M], 0),
        lex("himself", &[H, Ih, M, S, Eh, L, F], 1),
        lex("hind", &[H, Ah, Ee, N, D], 0),
        lex("hinge", &[H, Ih, N, D, Zh], 0),
        lex("hint", &[H, Ih, N, T], 0),
        lex("hip", &[H, Ih, P], 0),
        lex("hire", &[H, Ah, Ee, Er], 0),
        lex("his", &[H, Ih, Z], 0),
        lex("historic", &[H, Ih, S, T, Aw, R, Ih, K], 1),
        lex("historical", &[H, Ih, S, T, Aw, R, Ih, K, Schwa, L], 1),
        lex("history", &[H, Ih, S, T, Er, Ee], 0),
        lex("hit", &[H, Ih, T], 0),
        lex("hitch", &[H, Ih, T, Sh], 0),
        lex("hive", &[H, Ah, Ee, V], 0),
        lex("hoarse", &[H, Aw, R, S], 0),
        lex("hobby", &[H, Ah, B, Ee], 0),
        lex("hockey", &[H, Ah, K, Ee], 0),
        lex("hold", &[H, Oh, Uu, L, D], 0),
        lex("hole", &[H, Oh, Uu, L], 0),
        lex2("holiday", &[H, Ah, L, Schwa, D, Eh, Ee], 0, 2),
        lex("hollow", &[H, Ah, L, Oh, Uu], 0),
        lex("holly", &[H, Ah, L, Ee], 0),
        lex("holy", &[H, Oh, Uu, L, Ee], 0),
        lex("homage", &[H, Ah, M, Ih, D, Zh], 0),
        lex("home", &[H, Oh, Uu, M], 0),
        lex2("homeland", &[H, Oh, Uu, M, L, Ae, N, D], 0, 2),
        lex("homeless", &[H, Oh, Uu, M, L, Schwa, S], 0),
        lex2("homework", &[H, Oh, Uu, M, W, Er, K], 0, 2),
        lex("honest", &[Ah, N, Ih, S, T], 0),
        lex("honestly", &[Ah, N, Ih, S, T, L, Ee], 0),
        lex("honesty", &[Ah, N, Ih, S, T, Ee], 0),
        lex("honey", &[H, Uh, N, Ee], 0),
        lex("honor", &[Ah, N, Er], 0),
        lex("hood", &[H, Uu, D], 0),
        lex("hoof", &[H, Uu, F], 0),
        lex("hook", &[H, Uu, K], 0),
        lex("hoop", &[H, Oo, P], 0),
        lex("hop", &[H, Ah, P], 0),
        lex("hope", &[H, Oh, Uu, P], 0),
        lex("horizon", &[H, Er, Ah, Ee, Z, Schwa, N], 1),
        lex2(
            "horizontal",
            &[H, Aw, R, Schwa, Z, Ah, N, T, Schwa, L],
            2,
            0,
        ),
        lex2("hormone", &[H, Aw, R, M, Oh, Uu, N], 0, 1),
        lex("horn", &[H, Aw, R, N], 0),
        lex("horrible", &[H, Aw, R, Schwa, B, Schwa, L], 0),
        lex("horror", &[H, Aw, R, Er], 0),
        lex("horse", &[H, Aw, R, S], 0),
        lex("hose", &[H, Oh, Uu, Z], 0),
        lex("hospital", &[H, Ah, S, P, Ih, T, Schwa, L], 0),
        lex("host", &[H, Oh, Uu, S, T], 0),
        lex("hostage", &[H, Ah, S, T, Ih, D, Zh], 0),
        lex("hostile", &[H, Ah, S, T, Schwa, L], 0),
        lex("hot", &[H, Ah, T], 0),
        lex("hotel", &[H, Oh, Uu, T, Eh, L], 2),
        lex("hound", &[H, Ah, Oo, N, D], 0),
        lex("hour", &[Ah, Oo, Er], 0),
        lex("house", &[H, Ah, Oo, S], 0),
        lex2("household", &[H, Ah, Oo, S, H, Oh, Uu, L, D], 0, 2),
        lex("housing", &[H, Ah, Oo, Z, Ih, Ng], 0),
        lex("hover", &[H, Uh, V, Er], 0),
        lex("how", &[H, Ah, Oo], 0),
        lex("how's", &[H, Ah, Oo, Z], 0),
        lex2("however", &[H, Ah, Oo, Eh, V, Er], 2, 0),
        lex("howl", &[H, Ah, Oo, L], 0),
        lex("hub", &[H, Uh, B], 0),
        lex("huddle", &[H, Uh, D, Schwa, L], 0),
        lex("hue", &[H, Y, Oo], 0),
        lex("hug", &[H, Uh, G], 0),
        lex("huge", &[H, Y, Oo, D, Zh], 0),
        lex("hull", &[H, Uh, L], 0),
        lex("hum", &[H, Uh, M], 0),
        lex("human", &[H, Y, Oo, M, Schwa, N], 0),
        lex("humane", &[H, Y, Oo, M, Eh, Ee, N], 1),
        lex("humanity", &[H, Y, Oo, M, Ae, N, Schwa, T, Ee], 1),
        lex("humble", &[H, Uh, M, B, Schwa, L], 0),
        lex("humid", &[H, Y, Oo, M, Ih, D], 0),
        lex("humor", &[H, Y, Oo, M, Er], 0),
        lex("hump", &[H, Uh, M, P], 0),
        lex("hunch", &[H, Uh, N, T, Sh], 0),
        lex("hundred", &[H, Uh, N, D, R, Schwa, D], 0),
        lex("hundredth", &[H, Uh, N, D, R, Schwa, D, Th], 0),
        lex("hung", &[H, Uh, Ng], 0),
        lex("hunger", &[H, Uh, Ng, G, Er], 0),
        lex("hungry", &[H, Uh, Ng, G, R, Ee], 0),
        lex("hunt", &[H, Uh, N, T], 0),
        lex("hunter", &[H, Uh, N, T, Er], 0),
        lex("hurdle", &[H, Er, D, Schwa, L], 0),
        lex("hurl", &[H, Er, L], 0),
        lex2("hurricane", &[H, Er, Schwa, K, Eh, Ee, N], 0, 2),
        lex("hurried", &[H, Er, Ee, D], 0),
        lex("hurry", &[H, Er, Ee], 0),
        lex("hurt", &[H, Er, T], 0),
        lex("husband", &[H, Uh, Z, B, Schwa, N, D], 0),
        lex("hush", &[H, Uh, Sh], 0),
        lex("husk", &[H, Uh, S, K], 0),
        lex("husky", &[H, Uh, S, K, Ee], 0),
        lex("hustle", &[H, Uh, S, Schwa, L], 0),
        lex("hut", &[H, Uh, T], 0),
        lex("hybrid", &[H, Ah, Ee, B, R, Ih, D], 0),
        lex2("hydrate", &[H, Ah, Ee, D, R, Eh, Ee, T], 0, 2),
        lex("hydration", &[H, Ah, Ee, D, R, Eh, Ee, Sh, Schwa, N], 2),
        lex("hydrogen", &[H, Ah, Ee, D, R, Schwa, D, Zh, Schwa, N], 0),
        lex2("hygiene", &[H, Ah, Ee, D, Zh, Ee, N], 0, 2),
        lex("hymn", &[H, Ih, M], 0),
        lex("hype", &[H, Ah, Ee, P], 0),
        lex("hyphen", &[H, Ah, Ee, F, Schwa, N], 0),
        lex("hypothesis", &[H, Ah, Ee, P, Ah, Th, Schwa, S, Ih, S], 2),
    ];

    const LEX_I: &[LexEntry] = &[
        lex("i", &[Ah, Ee], 0),
        lex("i'd", &[Ah, Ee, D], 0),
        lex("i'll", &[Ah, Ee, L], 0),
        lex("i'm", &[Ah, Ee, M], 0),
        lex("i've", &[Ah, Ee, V], 0),
        lex("ice", &[Ah, Ee, S], 0),
        lex2("icon", &[Ah, Ee, K, Ah, N], 0, 2),
        lex("icy", &[Ah, Ee, S, Ee], 0),
        lex("id", &[Ah, Ee, D], 0),
        lex("idea", &[Ah, Ee, D, Ee, Schwa], 2),
        lex("ideal", &[Ah, Ee, D, Ee, Schwa, L], 2),
        lex("identical", &[Ah, Ee, D, Eh, N, T, Ih, K, Schwa, L], 2),
        lex2("identify", &[Ah, Ee, D, Eh, N, T, Schwa, F, Ah, Ee], 2, 4),
        lex("identity", &[Ah, Ee, D, Eh, N, T, Schwa, T, Ee], 2),
        lex2("ideology", &[Ah, Ee, D, Ee, Ah, L, Schwa, D, Zh, Ee], 3, 0),
        lex("idiom", &[Ih, D, Ee, Schwa, M], 0),
        lex("idiot", &[Ih, D, Ee, Schwa, T], 0),
        lex("idle", &[Ah, Ee, D, Schwa, L], 0),
        lex("idol", &[Ah, Ee, D, Schwa, L], 0),
        lex("if", &[Ih, F], 0),
        lex("ignite", &[Ih, G, N, Ah, Ee, T], 1),
        lex("ignore", &[Ih, G, N, Aw, R], 1),
        lex("ill", &[Ih, L], 0),
        lex("illegal", &[Ih, L, Ee, G, Schwa, L], 1),
        lex("illness", &[Ih, L, N, Schwa, S], 0),
        lex2("illuminate", &[Ih, L, Oo, M, Schwa, N, Eh, Ee, T], 1, 3),
        lex("illusion", &[Ih, L, Oo, Zh, Schwa, N], 1),
        lex2("illustrate", &[Ih, L, Schwa, S, T, R, Eh, Ee, T], 0, 2),
        lex("image", &[Ih, M, Ih, D, Zh], 0),
        lex("imagery", &[Ih, M, Ih, D, Zh, Er, Ee], 0),
        lex2("imaginary", &[Ih, M, Ae, D, Zh, Schwa, N, Eh, R, Ee], 1, 3),
        lex2(
            "imagination",
            &[Ih, M, Ae, D, Zh, Schwa, N, Eh, Ee, Sh, Schwa, N],
            3,
            1,
        ),
        lex("imagine", &[Ih, M, Ae, D, Zh, Ih, N], 1),
        lex2("imitate", &[Ih, M, Schwa, T, Eh, Ee, T], 0, 2),
        lex("immediate", &[Ih, M, Ee, D, Ee, Schwa, T], 1),
        lex("immediately", &[Ih, M, Ee, D, Ee, Schwa, T, L, Ee], 1),
        lex("immense", &[Ih, M, Eh, N, S], 1),
        lex("immerse", &[Ih, M, Er, S], 1),
        lex("immigrant", &[Ih, M, Schwa, G, R, Schwa, N, T], 0),
        lex("immune", &[Ih, M, Y, Oo, N], 1),
        lex2("impact", &[Ih, M, P, Ae, K, T], 0, 1),
        lex("impair", &[Ih, M, P, Eh, R], 1),
        lex("impatient", &[Ih, M, P, Eh, Ee, Sh, Schwa, N, T], 1),
        lex("impedance", &[Ih, M, P, Ee, D, Schwa, N, S], 1),
        lex("imperial", &[Ih, M, P, Ih, R, Ee, Schwa, L], 1),
        lex("implement", &[Ih, M, P, L, Schwa, M, Schwa, N, T], 0),
        lex("imply", &[Ih, M, P, L, Ah, Ee], 1),
        lex2("import", &[Ih, M, P, Aw, R, T], 0, 1),
        lex("importance", &[Ih, M, P, Aw, R, T, Schwa, N, S], 1),
        lex("important", &[Ih, M, P, Aw, R, T, Schwa, N, T], 1),
        lex("impose", &[Ih, M, P, Oh, Uu, Z], 1),
        lex2("impossible", &[Ih, M, P, Ah, S, Schwa, B, Schwa, L], 1, 0),
        lex("impress", &[Ih, M, P, R, Eh, S], 1),
        lex("impression", &[Ih, M, P, R, Eh, Sh, Schwa, N], 1),
        lex("impressive", &[Ih, M, P, R, Eh, S, Ih, V], 1),
        lex("improve", &[Ih, M, P, R, Oo, V], 1),
        lex2("impulse", &[Ih, M, P, Uh, L, S], 0, 1),
        lex("in", &[Ih, N], 0),
        lex2("inability", &[Ih, N, Schwa, B, Ih, L, Schwa, T, Ee], 2, 0),
        lex("incentive", &[Ih, N, S, Eh, N, T, Ih, V], 1),
        lex("inch", &[Ih, N, T, Sh], 0),
        lex("incident", &[Ih, N, S, Ih, D, Schwa, N, T], 0),
        lex("incline", &[Ih, N, K, L, Ah, Ee, N], 1),
        lex("include", &[Ih, N, K, L, Oo, D], 1),
        lex("including", &[Ih, N, K, L, Oo, D, Ih, Ng], 1),
        lex2("income", &[Ih, N, K, Uh, M], 0, 1),
        lex("increase", &[Ih, N, K, R, Ee, S], 1),
        lex("incredible", &[Ih, N, K, R, Eh, D, Schwa, B, Schwa, L], 1),
        lex("indeed", &[Ih, N, D, Ee, D], 1),
        lex2(
            "independent",
            &[Ih, N, D, Schwa, P, Eh, N, D, Schwa, N, T],
            2,
            0,
        ),
        lex2("index", &[Ih, N, D, Eh, K, S], 0, 1),
        lex("india", &[Ih, N, D, Ee, Schwa], 0),
        lex("indian", &[Ih, N, D, Ee, Schwa, N], 0),
        lex2("indicate", &[Ih, N, D, Schwa, K, Eh, Ee, T], 0, 2),
        lex("indie", &[Ih, N, D, Ee], 0),
        lex2("indigo", &[Ih, N, D, Ih, G, Oh, Uu], 0, 2),
        lex2("indirect", &[Ih, N, D, Er, Eh, K, T], 2, 0),
        lex2(
            "individual",
            &[Ih, N, D, Schwa, V, Ih, D, Zh, Oo, Schwa, L],
            2,
            0,
        ),
        lex2("indoor", &[Ih, N, D, Aw, R], 0, 1),
        lex("induce", &[Ih, N, D, Oo, S], 1),
        lex("indulge", &[Ih, N, D, Uh, L, D, Zh], 1),
        lex("industrial", &[Ih, N, D, Uh, S, T, R, Ee, Schwa, L], 1),
        lex("industry", &[Ih, N, D, Schwa, S, T, R, Ee], 0),
        lex("infant", &[Ih, N, F, Schwa, N, T], 0),
        lex("infect", &[Ih, N, F, Eh, K, T], 1),
        lex("infer", &[Ih, N, F, Er], 1),
        lex("inferior", &[Ih, N, F, Ih, R, Ee, Er], 1),
        lex("infinite", &[Ih, N, F, Schwa, N, Schwa, T], 0),
        lex("infinity", &[Ih, N, F, Ih, N, Schwa, T, Ee], 1),
        lex("inflate", &[Ih, N, F, L, Eh, Ee, T], 1),
        lex("inflation", &[Ih, N, F, L, Eh, Ee, Sh, Schwa, N], 1),
        lex("inflect", &[Ih, N, F, L, Eh, K, T], 1),
        lex("influence", &[Ih, N, F, L, Oo, Schwa, N, S], 0),
        lex("inform", &[Ih, N, F, Aw, R, M], 1),
        lex("informal", &[Ih, N, F, Aw, R, M, Schwa, L], 1),
        lex2(
            "information",
            &[Ih, N, F, Er, M, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex2("infrared", &[Ih, N, F, R, Schwa, R, Eh, D], 2, 0),
        lex2(
            "infrastructure",
            &[Ih, N, F, R, Schwa, S, T, R, Uh, K, T, Sh, Er],
            0,
            2,
        ),
        lex("infuse", &[Ih, N, F, Y, Oo, Z], 1),
        lex("ingenious", &[Ih, N, D, Zh, Ee, N, Y, Schwa, S], 1),
        lex("ingredient", &[Ih, N, G, R, Ee, D, Ee, Schwa, N, T], 1),
        lex("inhabit", &[Ih, N, H, Ae, B, Ih, T], 1),
        lex("inhale", &[Ih, N, H, Eh, Ee, L], 1),
        lex("inherit", &[Ih, N, H, Eh, R, Ih, T], 1),
        lex("inhibit", &[Ih, N, H, Ih, B, Ih, T], 1),
        lex("initial", &[Ih, N, Ih, Sh, Schwa, L], 1),
        lex2("initiate", &[Ih, N, Ih, Sh, Ee, Eh, Ee, T], 1, 3),
        lex("inject", &[Ih, N, D, Zh, Eh, K, T], 1),
        lex("injure", &[Ih, N, D, Zh, Er], 0),
        lex("injury", &[Ih, N, D, Zh, Er, Ee], 0),
        lex("ink", &[Ih, Ng, K], 0),
        lex("inland", &[Ih, N, L, Schwa, N, D], 0),
        lex2("inmate", &[Ih, N, M, Eh, Ee, T], 0, 1),
        lex("inn", &[Ih, N], 0),
        lex("inner", &[Ih, N, Er], 0),
        lex("innocent", &[Ih, N, Schwa, S, Schwa, N, T], 0),
        lex2("innovate", &[Ih, N, Schwa, V, Eh, Ee, T], 0, 2),
        lex2("input", &[Ih, N, P, Uu, T], 0, 1),
        lex("inquire", &[Ih, N, K, W, Ah, Ee, Er], 1),
        lex("inquiry", &[Ih, N, K, W, Ah, Ee, Er, Ee], 1),
        lex("insect", &[Ih, N, S, Eh, K, T], 0),
        lex("insert", &[Ih, N, S, Er, T], 1),
        lex("inside", &[Ih, N, S, Ah, Ee, D], 1),
        lex("insider", &[Ih, N, S, Ah, Ee, D, Er], 1),
        lex2("insight", &[Ih, N, S, Ah, Ee, T], 0, 1),
        lex("insist", &[Ih, N, S, Ih, S, T], 1),
        lex("inspect", &[Ih, N, S, P, Eh, K, T], 1),
        lex("inspire", &[Ih, N, S, P, Ah, Ee, Er], 1),
        lex("install", &[Ih, N, S, T, Aw, L], 1),
        lex("instance", &[Ih, N, S, T, Schwa, N, S], 0),
        lex("instant", &[Ih, N, S, T, Schwa, N, T], 0),
        lex("instead", &[Ih, N, S, T, Eh, D], 1),
        lex("instinct", &[Ih, N, S, T, Ih, Ng, K, T], 0),
        lex2("institute", &[Ih, N, S, T, Schwa, T, Oo, T], 0, 2),
        lex2(
            "institution",
            &[Ih, N, S, T, Schwa, T, Oo, Sh, Schwa, N],
            2,
            0,
        ),
        lex("instruct", &[Ih, N, S, T, R, Uh, K, T], 1),
        lex("instruction", &[Ih, N, S, T, R, Uh, K, Sh, Schwa, N], 1),
        lex("instrument", &[Ih, N, S, T, R, Schwa, M, Schwa, N, T], 0),
        lex2("insulate", &[Ih, N, S, Schwa, L, Eh, Ee, T], 0, 2),
        lex("insult", &[Ih, N, S, Uh, L, T], 0),
        lex("insurance", &[Ih, N, Sh, Uu, R, Schwa, N, S], 1),
        lex("insure", &[Ih, N, Sh, Uu, R], 1),
        lex("intact", &[Ih, N, T, Ae, K, T], 1),
        lex2("intake", &[Ih, N, T, Eh, Ee, K], 0, 1),
        lex("integer", &[Ih, N, T, Schwa, D, Zh, Er], 0),
        lex("integral", &[Ih, N, T, Schwa, G, R, Schwa, L], 0),
        lex2("integrate", &[Ih, N, T, Schwa, G, R, Eh, Ee, T], 0, 2),
        lex("integrity", &[Ih, N, T, Eh, G, R, Schwa, T, Ee], 1),
        lex2("intellect", &[Ih, N, T, Schwa, L, Eh, K, T], 0, 2),
        lex(
            "intelligent",
            &[Ih, N, T, Eh, L, Schwa, D, Zh, Schwa, N, T],
            1,
        ),
        lex("intend", &[Ih, N, T, Eh, N, D], 1),
        lex("intense", &[Ih, N, T, Eh, N, S], 1),
        lex("intensity", &[Ih, N, T, Eh, N, S, Schwa, T, Ee], 1),
        lex("intent", &[Ih, N, T, Eh, N, T], 1),
        lex("intention", &[Ih, N, T, Eh, N, Sh, Schwa, N], 1),
        lex2("interact", &[Ih, N, T, Er, Ae, K, T], 2, 0),
        lex("interest", &[Ih, N, T, R, Schwa, S, T], 0),
        lex2("interesting", &[Ih, N, T, R, Schwa, S, T, Ih, Ng], 0, 2),
        lex2("interface", &[Ih, N, T, Er, F, Eh, Ee, S], 0, 2),
        lex2("interfere", &[Ih, N, T, Er, F, Ih, R], 2, 0),
        lex("interior", &[Ih, N, T, Ih, R, Ee, Er], 1),
        lex2(
            "intermediate",
            &[Ih, N, T, Er, M, Ee, D, Ee, Schwa, T],
            2,
            0,
        ),
        lex("internal", &[Ih, N, T, Er, N, Schwa, L], 1),
        lex2(
            "international",
            &[Ih, N, T, Er, N, Ae, Sh, Schwa, N, Schwa, L],
            2,
            0,
        ),
        lex2("internet", &[Ih, N, T, Er, N, Eh, T], 0, 2),
        lex("interpret", &[Ih, N, T, Er, P, R, Ih, T], 1),
        lex2("interrupt", &[Ih, N, T, Er, Uh, P, T], 2, 0),
        lex2("intersect", &[Ih, N, T, Er, S, Eh, K, T], 2, 0),
        lex("interval", &[Ih, N, T, Er, V, Schwa, L], 0),
        lex2("intervene", &[Ih, N, T, Er, V, Ee, N], 2, 0),
        lex2("interview", &[Ih, N, T, Er, V, Y, Oo], 0, 2),
        lex("intimate", &[Ih, N, T, Schwa, M, Schwa, T], 0),
        lex("into", &[Ih, N, T, Oo], 0),
        lex2(
            "intonation",
            &[Ih, N, T, Schwa, N, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("intricate", &[Ih, N, T, R, Ih, K, Schwa, T], 0),
        lex("intrigue", &[Ih, N, T, R, Ee, G], 1),
        lex2("introduce", &[Ih, N, T, R, Schwa, D, Oo, S], 2, 0),
        lex2(
            "introduction",
            &[Ih, N, T, R, Schwa, D, Uh, K, Sh, Schwa, N],
            2,
            0,
        ),
        lex("intrude", &[Ih, N, T, R, Oo, D], 1),
        lex2("intuition", &[Ih, N, T, Oo, Ih, Sh, Schwa, N], 2, 0),
        lex("invade", &[Ih, N, V, Eh, Ee, D], 1),
        lex("invalid", &[Ih, N, V, Ae, L, Ih, D], 1),
        lex("invasion", &[Ih, N, V, Eh, Ee, Zh, Schwa, N], 1),
        lex("invent", &[Ih, N, V, Eh, N, T], 1),
        lex("invention", &[Ih, N, V, Eh, N, Sh, Schwa, N], 1),
        lex2("inventory", &[Ih, N, V, Schwa, N, T, Aw, R, Ee], 0, 2),
        lex2("inverse", &[Ih, N, V, Er, S], 0, 1),
        lex("invert", &[Ih, N, V, Er, T], 1),
        lex("invest", &[Ih, N, V, Eh, S, T], 1),
        lex2(
            "investigate",
            &[Ih, N, V, Eh, S, T, Schwa, G, Eh, Ee, T],
            1,
            3,
        ),
        lex("invisible", &[Ih, N, V, Ih, Z, Schwa, B, Schwa, L], 1),
        lex("invite", &[Ih, N, V, Ah, Ee, T], 1),
        lex("invoke", &[Ih, N, V, Oh, Uu, K], 1),
        lex("involve", &[Ih, N, V, Ah, L, V], 1),
        lex("inward", &[Ih, N, W, Er, D], 0),
        lex("ion", &[Ah, Ee, Ah, N], 0),
        lex("iris", &[Ah, Ee, R, Ih, S], 0),
        lex("iron", &[Ah, Ee, Er, N], 0),
        lex("irony", &[Ah, Ee, Er, N, Ee], 0),
        lex("irregular", &[Ih, R, Eh, G, Y, Schwa, L, Er], 1),
        lex("is", &[Ih, Z], 0),
        lex2("isabella", &[Ih, Z, Schwa, B, Eh, L, Schwa], 2, 0),
        lex("island", &[Ah, Ee, L, Schwa, N, D], 0),
        lex("isn't", &[Ih, Z, Schwa, N, T], 0),
        lex2("isolate", &[Ah, Ee, S, Schwa, L, Eh, Ee, T], 0, 3),
        lex("issue", &[Ih, Sh, Oo], 0),
        lex("it", &[Ih, T], 0),
        lex("it'd", &[Ih, T, Schwa, D], 0),
        lex("it'll", &[Ih, T, Schwa, L], 0),
        lex("it's", &[Ih, T, S], 0),
        lex("italian", &[Ih, T, Ae, L, Y, Schwa, N], 1),
        lex("italy", &[Ih, T, Schwa, L, Ee], 0),
        lex("itch", &[Ih, T, Sh], 0),
        lex("item", &[Ah, Ee, T, Schwa, M], 0),
        lex2("iterate", &[Ih, T, Er, Eh, Ee, T], 0, 2),
        lex("its", &[Ih, T, S], 0),
        lex("itself", &[Ih, T, S, Eh, L, F], 1),
        lex("ivory", &[Ah, Ee, V, Er, Ee], 0),
        lex("ivy", &[Ah, Ee, V, Ee], 0),
    ];

    const LEX_J: &[LexEntry] = &[
        lex("jab", &[D, Zh, Ae, B], 0),
        lex("jack", &[D, Zh, Ae, K], 0),
        lex("jacket", &[D, Zh, Ae, K, Ih, T], 0),
        lex("jacob", &[D, Zh, Eh, Ee, K, Schwa, B], 0),
        lex("jade", &[D, Zh, Eh, Ee, D], 0),
        lex("jail", &[D, Zh, Eh, Ee, L], 0),
        lex("jam", &[D, Zh, Ae, M], 0),
        lex("james", &[D, Zh, Eh, Ee, M, Z], 0),
        lex("jane", &[D, Zh, Eh, Ee, N], 0),
        lex2("january", &[D, Zh, Ae, N, Y, Oo, Eh, R, Ee], 0, 2),
        lex("japan", &[D, Zh, Schwa, P, Ae, N], 1),
        lex2("japanese", &[D, Zh, Ae, P, Schwa, N, Ee, Z], 2, 0),
        lex("jar", &[D, Zh, Ah, R], 0),
        lex("jargon", &[D, Zh, Ah, R, G, Schwa, N], 0),
        lex("jason", &[D, Zh, Eh, Ee, S, Schwa, N], 0),
        lex("jaw", &[D, Zh, Aw], 0),
        lex("jazz", &[D, Zh, Ae, Z], 0),
        lex("jealous", &[D, Zh, Eh, L, Schwa, S], 0),
        lex("jeans", &[D, Zh, Ee, N, Z], 0),
        lex("jeep", &[D, Zh, Ee, P], 0),
        lex("jelly", &[D, Zh, Eh, L, Ee], 0),
        lex("jennifer", &[D, Zh, Eh, N, Schwa, F, Er], 0),
        lex("jeopardy", &[D, Zh, Eh, P, Er, D, Ee], 0),
        lex("jerk", &[D, Zh, Er, K], 0),
        lex("jersey", &[D, Zh, Er, Z, Ee], 0),
        lex("jessica", &[D, Zh, Eh, S, Ih, K, Schwa], 0),
        lex("jest", &[D, Zh, Eh, S, T], 0),
        lex("jet", &[D, Zh, Eh, T], 0),
        lex("jewel", &[D, Zh, Oo, Schwa, L], 0),
        lex("jewelry", &[D, Zh, Oo, Schwa, L, R, Ee], 0),
        lex("jig", &[D, Zh, Ih, G], 0),
        lex2("jigsaw", &[D, Zh, Ih, G, S, Aw], 0, 1),
        lex("jingle", &[D, Zh, Ih, Ng, G, Schwa, L], 0),
        lex("jitter", &[D, Zh, Ih, T, Er], 0),
        lex("job", &[D, Zh, Ah, B], 0),
        lex("jockey", &[D, Zh, Ah, K, Ee], 0),
        lex("jog", &[D, Zh, Ah, G], 0),
        lex("john", &[D, Zh, Ah, N], 0),
        lex("join", &[D, Zh, Aw, Ee, N], 0),
        lex("joint", &[D, Zh, Aw, Ee, N, T], 0),
        lex("joke", &[D, Zh, Oh, Uu, K], 0),
        lex("jolly", &[D, Zh, Ah, L, Ee], 0),
        lex("jolt", &[D, Zh, Oh, Uu, L, T], 0),
        lex("jonathan", &[D, Zh, Ah, N, Schwa, Th, Schwa, N], 0),
        lex("joseph", &[D, Zh, Oh, Uu, S, Schwa, F], 0),
        lex("joshua", &[D, Zh, Ah, Sh, Oo, Schwa], 0),
        lex("journal", &[D, Zh, Er, N, Schwa, L], 0),
        lex("journalist", &[D, Zh, Er, N, Schwa, L, Ih, S, T], 0),
        lex("journey", &[D, Zh, Er, N, Ee], 0),
        lex("joy", &[D, Zh, Aw, Ee], 0),
        lex("joyful", &[D, Zh, Aw, Ee, F, Schwa, L], 0),
        lex("judge", &[D, Zh, Uh, D, Zh], 0),
        lex("judgment", &[D, Zh, Uh, D, Zh, M, Schwa, N, T], 0),
        lex("judicial", &[D, Zh, Oo, D, Ih, Sh, Schwa, L], 1),
        lex("jug", &[D, Zh, Uh, G], 0),
        lex("juggle", &[D, Zh, Uh, G, Schwa, L], 0),
        lex("juice", &[D, Zh, Oo, S], 0),
        lex("juicy", &[D, Zh, Oo, S, Ee], 0),
        lex("julia", &[D, Zh, Oo, L, Y, Schwa], 0),
        lex("julian", &[D, Zh, Oo, L, Ee, Schwa, N], 0),
        lex("july", &[D, Zh, Oo, L, Ah, Ee], 1),
        lex("jump", &[D, Zh, Uh, M, P], 0),
        lex("junction", &[D, Zh, Uh, Ng, K, Sh, Schwa, N], 0),
        lex("june", &[D, Zh, Oo, N], 0),
        lex("jungle", &[D, Zh, Uh, Ng, G, Schwa, L], 0),
        lex("junior", &[D, Zh, Oo, N, Y, Er], 0),
        lex("junk", &[D, Zh, Uh, Ng, K], 0),
        lex("jupiter", &[D, Zh, Oo, P, Schwa, T, Er], 0),
        lex("jury", &[D, Zh, Uu, R, Ee], 0),
        lex("just", &[D, Zh, Uh, S, T], 0),
        lex("justice", &[D, Zh, Uh, S, T, Ih, S], 0),
        lex2("justify", &[D, Zh, Uh, S, T, Schwa, F, Ah, Ee], 0, 2),
        lex2("juvenile", &[D, Zh, Oo, V, Schwa, N, Ah, Ee, L], 0, 2),
    ];

    const LEX_K: &[LexEntry] = &[
        lex2(
            "kaleidoscope",
            &[K, Schwa, L, Ah, Ee, D, Schwa, S, K, Oh, Uu, P],
            1,
            4,
        ),
        lex2("kangaroo", &[K, Ae, Ng, G, Er, Oo], 2, 0),
        lex2("karaoke", &[K, Eh, R, Ee, Oh, Uu, K, Ee], 2, 0),
        lex("karate", &[K, Er, Ah, T, Ee], 1),
        lex("karen", &[K, Eh, R, Schwa, N], 0),
        lex("karma", &[K, Ah, R, M, Schwa], 0),
        lex("kate", &[K, Eh, Ee, T], 0),
        lex("katherine", &[K, Ae, Th, Er, Ih, N], 0),
        lex2("kayak", &[K, Ah, Ee, Ae, K], 0, 2),
        lex("keel", &[K, Ee, L], 0),
        lex("keen", &[K, Ee, N], 0),
        lex("keep", &[K, Ee, P], 0),
        lex("keeper", &[K, Ee, P, Er], 0),
        lex("keg", &[K, Eh, G], 0),
        lex("kelp", &[K, Eh, L, P], 0),
        lex("kennel", &[K, Eh, N, Schwa, L], 0),
        lex("kept", &[K, Eh, P, T], 0),
        lex("kernel", &[K, Er, N, Schwa, L], 0),
        lex("ketchup", &[K, Eh, T, Sh, Schwa, P], 0),
        lex("kettle", &[K, Eh, T, Schwa, L], 0),
        lex("kevin", &[K, Eh, V, Ih, N], 0),
        lex("key", &[K, Ee], 0),
        lex2("keyboard", &[K, Ee, B, Aw, R, D], 0, 1),
        lex2("keynote", &[K, Ee, N, Oh, Uu, T], 0, 1),
        lex("kick", &[K, Ih, K], 0),
        lex("kid", &[K, Ih, D], 0),
        lex2("kidnap", &[K, Ih, D, N, Ae, P], 0, 1),
        lex("kidney", &[K, Ih, D, N, Ee], 0),
        lex("kill", &[K, Ih, L], 0),
        lex("kilo", &[K, Ee, L, Oh, Uu], 0),
        lex2("kilogram", &[K, Ih, L, Schwa, G, R, Ae, M], 0, 2),
        lex("kilometer", &[K, Ih, L, Ah, M, Schwa, T, Er], 1),
        lex("kin", &[K, Ih, N], 0),
        lex("kind", &[K, Ah, Ee, N, D], 0),
        lex("kinda", &[K, Ah, Ee, N, D, Schwa], 0),
        lex2(
            "kindergarten",
            &[K, Ih, N, D, Er, G, Ah, R, T, Schwa, N],
            0,
            2,
        ),
        lex("kindle", &[K, Ih, N, D, Schwa, L], 0),
        lex("kindly", &[K, Ah, Ee, N, D, L, Ee], 0),
        lex("kindness", &[K, Ah, Ee, N, D, N, Schwa, S], 0),
        lex("kinetic", &[K, Ih, N, Eh, T, Ih, K], 1),
        lex("king", &[K, Ih, Ng], 0),
        lex("kingdom", &[K, Ih, Ng, D, Schwa, M], 0),
        lex2("kiosk", &[K, Ee, Ah, S, K], 0, 1),
        lex("kiss", &[K, Ih, S], 0),
        lex("kit", &[K, Ih, T], 0),
        lex("kitchen", &[K, Ih, T, Sh, Schwa, N], 0),
        lex("kite", &[K, Ah, Ee, T], 0),
        lex("kitten", &[K, Ih, T, Schwa, N], 0),
        lex("kiwi", &[K, Ee, W, Ee], 0),
        lex("knack", &[N, Ae, K], 0),
        lex("knead", &[N, Ee, D], 0),
        lex("knee", &[N, Ee], 0),
        lex("kneel", &[N, Ee, L], 0),
        lex("knelt", &[N, Eh, L, T], 0),
        lex("knew", &[N, Oo], 0),
        lex("knife", &[N, Ah, Ee, F], 0),
        lex("knight", &[N, Ah, Ee, T], 0),
        lex("knit", &[N, Ih, T], 0),
        lex("knives", &[N, Ah, Ee, V, Z], 0),
        lex("knob", &[N, Ah, B], 0),
        lex("knock", &[N, Ah, K], 0),
        lex("knot", &[N, Ah, T], 0),
        lex("know", &[N, Oh, Uu], 0),
        lex("knowledge", &[N, Ah, L, Ih, D, Zh], 0),
        lex("known", &[N, Oh, Uu, N], 0),
        lex("knuckle", &[N, Uh, K, Schwa, L], 0),
        lex("koala", &[K, Oh, Uu, Ah, L, Schwa], 2),
    ];

    const LEX_L: &[LexEntry] = &[
        lex("lab", &[L, Ae, B], 0),
        lex("label", &[L, Eh, Ee, B, Schwa, L], 0),
        lex("labor", &[L, Eh, Ee, B, Er], 0),
        lex2("laboratory", &[L, Ae, B, R, Schwa, T, Aw, R, Ee], 0, 2),
        lex("labyrinth", &[L, Ae, B, Er, Ih, N, Th], 0),
        lex("lace", &[L, Eh, Ee, S], 0),
        lex("lack", &[L, Ae, K], 0),
        lex("lad", &[L, Ae, D], 0),
        lex("ladder", &[L, Ae, D, Er], 0),
        lex("lady", &[L, Eh, Ee, D, Ee], 0),
        lex("lag", &[L, Ae, G], 0),
        lex("lagoon", &[L, Schwa, G, Oo, N], 1),
        lex("laid", &[L, Eh, Ee, D], 0),
        lex("lain", &[L, Eh, Ee, N], 0),
        lex("lair", &[L, Eh, R], 0),
        lex("lake", &[L, Eh, Ee, K], 0),
        lex("lamb", &[L, Ae, M], 0),
        lex("lame", &[L, Eh, Ee, M], 0),
        lex("lament", &[L, Schwa, M, Eh, N, T], 1),
        lex("lamp", &[L, Ae, M, P], 0),
        lex("lance", &[L, Ae, N, S], 0),
        lex("land", &[L, Ae, N, D], 0),
        lex("landing", &[L, Ae, N, D, Ih, Ng], 0),
        lex2("landmark", &[L, Ae, N, D, M, Ah, R, K], 0, 1),
        lex2("landscape", &[L, Ae, N, D, S, K, Eh, Ee, P], 0, 1),
        lex("lane", &[L, Eh, Ee, N], 0),
        lex("language", &[L, Ae, Ng, G, W, Ih, D, Zh], 0),
        lex("lantern", &[L, Ae, N, T, Er, N], 0),
        lex("lap", &[L, Ae, P], 0),
        lex("lapel", &[L, Schwa, P, Eh, L], 1),
        lex("lapse", &[L, Ae, P, S], 0),
        lex2("laptop", &[L, Ae, P, T, Ah, P], 0, 1),
        lex("large", &[L, Ah, R, D, Zh], 0),
        lex("largely", &[L, Ah, R, D, Zh, L, Ee], 0),
        lex("lark", &[L, Ah, R, K], 0),
        lex("larva", &[L, Ah, R, V, Schwa], 0),
        lex("laryngeal", &[L, Er, Ih, N, D, Zh, Ee, Schwa, L], 1),
        lex("larynx", &[L, Eh, R, Ih, Ng, K, S], 0),
        lex("laser", &[L, Eh, Ee, Z, Er], 0),
        lex("lash", &[L, Ae, Sh], 0),
        lex("lasso", &[L, Ae, S, Oh, Uu], 0),
        lex("last", &[L, Ae, S, T], 0),
        lex("latch", &[L, Ae, T, Sh], 0),
        lex("late", &[L, Eh, Ee, T], 0),
        lex("lately", &[L, Eh, Ee, T, L, Ee], 0),
        lex("latency", &[L, Eh, Ee, T, Schwa, N, S, Ee], 0),
        lex("later", &[L, Eh, Ee, T, Er], 0),
        lex("lateral", &[L, Ae, T, Er, Schwa, L], 0),
        lex("latest", &[L, Eh, Ee, T, Ih, S, T], 0),
        lex("latin", &[L, Ae, T, Schwa, N], 0),
        lex2("latitude", &[L, Ae, T, Schwa, T, Oo, D], 0, 2),
        lex("latter", &[L, Ae, T, Er], 0),
        lex("lattice", &[L, Ae, T, Ih, S], 0),
        lex("laugh", &[L, Ae, F], 0),
        lex("laughter", &[L, Ae, F, T, Er], 0),
        lex("launch", &[L, Aw, N, T, Sh], 0),
        lex("laundry", &[L, Aw, N, D, R, Ee], 0),
        lex("laura", &[L, Aw, R, Schwa], 0),
        lex("laurel", &[L, Aw, R, Schwa, L], 0),
        lex("lauren", &[L, Aw, R, Schwa, N], 0),
        lex("lava", &[L, Ah, V, Schwa], 0),
        lex("lavender", &[L, Ae, V, Schwa, N, D, Er], 0),
        lex("lavish", &[L, Ae, V, Ih, Sh], 0),
        lex("law", &[L, Aw], 0),
        lex("lawn", &[L, Aw, N], 0),
        lex2("lawsuit", &[L, Aw, S, Oo, T], 0, 1),
        lex("lawyer", &[L, Aw, Y, Er], 0),
        lex("lax", &[L, Ae, K, S], 0),
        lex("lay", &[L, Eh, Ee], 0),
        lex("layer", &[L, Eh, Ee, Er], 0),
        lex2("layout", &[L, Eh, Ee, Ah, Oo, T], 0, 2),
        lex("lazy", &[L, Eh, Ee, Z, Ee], 0),
        lex("lead", &[L, Ee, D], 0),
        lex("leader", &[L, Ee, D, Er], 0),
        lex2("leadership", &[L, Ee, D, Er, Sh, Ih, P], 0, 2),
        lex("leading", &[L, Ee, D, Ih, Ng], 0),
        lex("leaf", &[L, Ee, F], 0),
        lex("league", &[L, Ee, G], 0),
        lex("leak", &[L, Ee, K], 0),
        lex("lean", &[L, Ee, N], 0),
        lex("leap", &[L, Ee, P], 0),
        lex("leapt", &[L, Eh, P, T], 0),
        lex("learn", &[L, Er, N], 0),
        lex("learner", &[L, Er, N, Er], 0),
        lex("learning", &[L, Er, N, Ih, Ng], 0),
        lex("lease", &[L, Ee, S], 0),
        lex("leash", &[L, Ee, Sh], 0),
        lex("least", &[L, Ee, S, T], 0),
        lex("leather", &[L, Eh, Dh, Er], 0),
        lex("leave", &[L, Ee, V], 0),
        lex("leaves", &[L, Ee, V, Z], 0),
        lex("leaving", &[L, Ee, V, Ih, Ng], 0),
        lex("lecture", &[L, Eh, K, T, Sh, Er], 0),
        lex("led", &[L, Eh, D], 0),
        lex("ledge", &[L, Eh, D, Zh], 0),
        lex("ledger", &[L, Eh, D, Zh, Er], 0),
        lex("left", &[L, Eh, F, T], 0),
        lex("legacy", &[L, Eh, G, Schwa, S, Ee], 0),
        lex("legal", &[L, Ee, G, Schwa, L], 0),
        lex("legend", &[L, Eh, D, Zh, Schwa, N, D], 0),
        lex2("legendary", &[L, Eh, D, Zh, Schwa, N, D, Eh, R, Ee], 0, 2),
        lex("legible", &[L, Eh, D, Zh, Schwa, B, Schwa, L], 0),
        lex("legion", &[L, Ee, D, Zh, Schwa, N], 0),
        lex2(
            "legislation",
            &[L, Eh, D, Zh, Ih, S, L, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex(
            "legitimate",
            &[L, Schwa, D, Zh, Ih, T, Schwa, M, Schwa, T],
            1,
        ),
        lex("leisure", &[L, Ee, Zh, Er], 0),
        lex("lemme", &[L, Eh, M, Ee], 0),
        lex("lemon", &[L, Eh, M, Schwa, N], 0),
        lex("lend", &[L, Eh, N, D], 0),
        lex("length", &[L, Eh, Ng, K, Th], 0),
        lex("lens", &[L, Eh, N, Z], 0),
        lex("lent", &[L, Eh, N, T], 0),
        lex("leo", &[L, Ee, Oh, Uu], 0),
        lex("leopard", &[L, Eh, P, Er, D], 0),
        lex("less", &[L, Eh, S], 0),
        lex("lessen", &[L, Eh, S, Schwa, N], 0),
        lex("lesser", &[L, Eh, S, Er], 0),
        lex("lesson", &[L, Eh, S, Schwa, N], 0),
        lex("let", &[L, Eh, T], 0),
        lex("let's", &[L, Eh, T, S], 0),
        lex("lethal", &[L, Ee, Th, Schwa, L], 0),
        lex("letter", &[L, Eh, T, Er], 0),
        lex("lettuce", &[L, Eh, T, Ih, S], 0),
        lex("level", &[L, Eh, V, Schwa, L], 0),
        lex("lever", &[L, Eh, V, Er], 0),
        lex("leverage", &[L, Eh, V, Er, Ih, D, Zh], 0),
        lex("levy", &[L, Eh, V, Ee], 0),
        lex("liable", &[L, Ah, Ee, Schwa, B, Schwa, L], 0),
        lex("liam", &[L, Ee, Schwa, M], 0),
        lex("liar", &[L, Ah, Ee, Er], 0),
        lex("liberal", &[L, Ih, B, Er, Schwa, L], 0),
        lex2("liberate", &[L, Ih, B, Er, Eh, Ee, T], 0, 2),
        lex("liberty", &[L, Ih, B, Er, T, Ee], 0),
        lex2("library", &[L, Ah, Ee, B, R, Eh, R, Ee], 0, 2),
        lex("license", &[L, Ah, Ee, S, Schwa, N, S], 0),
        lex("lick", &[L, Ih, K], 0),
        lex("lid", &[L, Ih, D], 0),
        lex("lie", &[L, Ah, Ee], 0),
        lex("life", &[L, Ah, Ee, F], 0),
        lex("life's", &[L, Ah, Ee, F, S], 0),
        lex2("lifestyle", &[L, Ah, Ee, F, S, T, Ah, Ee, L], 0, 2),
        lex2("lifetime", &[L, Ah, Ee, F, T, Ah, Ee, M], 0, 2),
        lex("lift", &[L, Ih, F, T], 0),
        lex("light", &[L, Ah, Ee, T], 0),
        lex("lightning", &[L, Ah, Ee, T, N, Ih, Ng], 0),
        lex("like", &[L, Ah, Ee, K], 0),
        lex("likely", &[L, Ah, Ee, K, L, Ee], 0),
        lex2("likewise", &[L, Ah, Ee, K, W, Ah, Ee, Z], 0, 2),
        lex2("lilac", &[L, Ah, Ee, L, Ae, K], 0, 2),
        lex("lily", &[L, Ih, L, Ee], 0),
        lex("limb", &[L, Ih, M], 0),
        lex("lime", &[L, Ah, Ee, M], 0),
        lex2("limestone", &[L, Ah, Ee, M, S, T, Oh, Uu, N], 0, 2),
        lex("limit", &[L, Ih, M, Ih, T], 0),
        lex("limp", &[L, Ih, M, P], 0),
        lex("line", &[L, Ah, Ee, N], 0),
        lex("linear", &[L, Ih, N, Ee, Er], 0),
        lex("linen", &[L, Ih, N, Schwa, N], 0),
        lex("liner", &[L, Ah, Ee, N, Er], 0),
        lex("linger", &[L, Ih, Ng, G, Er], 0),
        lex("linguistic", &[L, Ih, Ng, G, W, Ih, S, T, Ih, K], 1),
        lex("link", &[L, Ih, Ng, K], 0),
        lex("linux", &[L, Ih, N, Schwa, K, S], 0),
        lex("lion", &[L, Ah, Ee, Schwa, N], 0),
        lex("lip", &[L, Ih, P], 0),
        lex("lips", &[L, Ih, P, S], 0),
        lex("liquid", &[L, Ih, K, W, Ih, D], 0),
        lex("liquor", &[L, Ih, K, Er], 0),
        lex("lisa", &[L, Ee, S, Schwa], 0),
        lex("lisp", &[L, Ih, S, P], 0),
        lex("list", &[L, Ih, S, T], 0),
        lex("listen", &[L, Ih, S, Schwa, N], 0),
        lex("listener", &[L, Ih, S, Schwa, N, Er], 0),
        lex("listeners", &[L, Ih, S, Schwa, N, Er, Z], 0),
        lex("listening", &[L, Ih, S, Schwa, N, Ih, Ng], 0),
        lex("lit", &[L, Ih, T], 0),
        lex("liter", &[L, Ee, T, Er], 0),
        lex("literal", &[L, Ih, T, Er, Schwa, L], 0),
        lex("literally", &[L, Ih, T, Er, Schwa, L, Ee], 0),
        lex2("literary", &[L, Ih, T, Er, Eh, R, Ee], 0, 2),
        lex("literature", &[L, Ih, T, Er, Schwa, T, Sh, Er], 0),
        lex("litter", &[L, Ih, T, Er], 0),
        lex("little", &[L, Ih, T, Schwa, L], 0),
        lex("live", &[L, Ih, V], 0),
        lex("lively", &[L, Ah, Ee, V, L, Ee], 0),
        lex("liver", &[L, Ih, V, Er], 0),
        lex("lives", &[L, Ah, Ee, V, Z], 0),
        lex("living", &[L, Ih, V, Ih, Ng], 0),
        lex("lizard", &[L, Ih, Z, Er, D], 0),
        lex("load", &[L, Oh, Uu, D], 0),
        lex("loaf", &[L, Oh, Uu, F], 0),
        lex("loan", &[L, Oh, Uu, N], 0),
        lex("lobby", &[L, Ah, B, Ee], 0),
        lex("lobster", &[L, Ah, B, S, T, Er], 0),
        lex("local", &[L, Oh, Uu, K, Schwa, L], 0),
        lex2("locate", &[L, Oh, Uu, K, Eh, Ee, T], 0, 2),
        lex("location", &[L, Oh, Uu, K, Eh, Ee, Sh, Schwa, N], 2),
        lex("lock", &[L, Ah, K], 0),
        lex("locker", &[L, Ah, K, Er], 0),
        lex2(
            "locomotive",
            &[L, Oh, Uu, K, Schwa, M, Oh, Uu, T, Ih, V],
            3,
            0,
        ),
        lex("lodge", &[L, Ah, D, Zh], 0),
        lex("loft", &[L, Aw, F, T], 0),
        lex("lofty", &[L, Aw, F, T, Ee], 0),
        lex("log", &[L, Aw, G], 0),
        lex("logic", &[L, Ah, D, Zh, Ih, K], 0),
        lex("logical", &[L, Ah, D, Zh, Ih, K, Schwa, L], 0),
        lex("logo", &[L, Oh, Uu, G, Oh, Uu], 0),
        lex("lone", &[L, Oh, Uu, N], 0),
        lex("lonely", &[L, Oh, Uu, N, L, Ee], 0),
        lex("long", &[L, Aw, Ng], 0),
        lex2("longitude", &[L, Ah, N, D, Zh, Schwa, T, Oo, D], 0, 2),
        lex("look", &[L, Uu, K], 0),
        lex("looking", &[L, Uu, K, Ih, Ng], 0),
        lex("loop", &[L, Oo, P], 0),
        lex("loose", &[L, Oo, S], 0),
        lex("loosen", &[L, Oo, S, Schwa, N], 0),
        lex("loot", &[L, Oo, T], 0),
        lex("lord", &[L, Aw, R, D], 0),
        lex("lore", &[L, Aw, R], 0),
        lex("lose", &[L, Oo, Z], 0),
        lex("loser", &[L, Oo, Z, Er], 0),
        lex("loss", &[L, Aw, S], 0),
        lex("lost", &[L, Aw, S, T], 0),
        lex("lot", &[L, Ah, T], 0),
        lex("lotion", &[L, Oh, Uu, Sh, Schwa, N], 0),
        lex("lottery", &[L, Ah, T, Er, Ee], 0),
        lex("lotus", &[L, Oh, Uu, T, Schwa, S], 0),
        lex("loud", &[L, Ah, Oo, D], 0),
        lex("lounge", &[L, Ah, Oo, N, D, Zh], 0),
        lex("love", &[L, Uh, V], 0),
        lex("lovely", &[L, Uh, V, L, Ee], 0),
        lex("lover", &[L, Uh, V, Er], 0),
        lex("low", &[L, Oh, Uu], 0),
        lex("lower", &[L, Oh, Uu, Er], 0),
        lex("loyal", &[L, Aw, Ee, Schwa, L], 0),
        lex("loyalty", &[L, Aw, Ee, Schwa, L, T, Ee], 0),
        lex("lucas", &[L, Oo, K, Schwa, S], 0),
        lex("lucid", &[L, Oo, S, Ih, D], 0),
        lex("luck", &[L, Uh, K], 0),
        lex("lucky", &[L, Uh, K, Ee], 0),
        lex("lucy", &[L, Oo, S, Ee], 0),
        lex("luggage", &[L, Uh, G, Ih, D, Zh], 0),
        lex("luke", &[L, Oo, K], 0),
        lex("lull", &[L, Uh, L], 0),
        lex2("lullaby", &[L, Uh, L, Schwa, B, Ah, Ee], 0, 2),
        lex("lumber", &[L, Uh, M, B, Er], 0),
        lex("luminous", &[L, Oo, M, Schwa, N, Schwa, S], 0),
        lex("lump", &[L, Uh, M, P], 0),
        lex("lunar", &[L, Oo, N, Er], 0),
        lex("lunch", &[L, Uh, N, T, Sh], 0),
        lex("lung", &[L, Uh, Ng], 0),
        lex("lunge", &[L, Uh, N, D, Zh], 0),
        lex("lungs", &[L, Uh, Ng, Z], 0),
        lex("lure", &[L, Uu, R], 0),
        lex("lurk", &[L, Er, K], 0),
        lex("lush", &[L, Uh, Sh], 0),
        lex("luster", &[L, Uh, S, T, Er], 0),
        lex("lute", &[L, Oo, T], 0),
        lex("luxury", &[L, Uh, G, Zh, Er, Ee], 0),
        lex("lying", &[L, Ah, Ee, Ih, Ng], 0),
        lex("lynx", &[L, Ih, Ng, K, S], 0),
        lex("lyric", &[L, Ih, R, Ih, K], 0),
        lex("lyrics", &[L, Ih, R, Ih, K, S], 0),
    ];

    const LEX_M: &[LexEntry] = &[
        lex("ma'am", &[M, Ae, M], 0),
        lex("machine", &[M, Schwa, Sh, Ee, N], 1),
        lex("macro", &[M, Ae, K, R, Oh, Uu], 0),
        lex("mad", &[M, Ae, D], 0),
        lex("madam", &[M, Ae, D, Schwa, M], 0),
        lex("made", &[M, Eh, Ee, D], 0),
        lex2("magazine", &[M, Ae, G, Schwa, Z, Ee, N], 2, 0),
        lex("magenta", &[M, Schwa, D, Zh, Eh, N, T, Schwa], 1),
        lex("magic", &[M, Ae, D, Zh, Ih, K], 0),
        lex("magical", &[M, Ae, D, Zh, Ih, K, Schwa, L], 0),
        lex("magician", &[M, Schwa, D, Zh, Ih, Sh, Schwa, N], 1),
        lex("magnet", &[M, Ae, G, N, Ih, T], 0),
        lex("magnetic", &[M, Ae, G, N, Eh, T, Ih, K], 1),
        lex(
            "magnificent",
            &[M, Ae, G, N, Ih, F, Schwa, S, Schwa, N, T],
            1,
        ),
        lex2("magnify", &[M, Ae, G, N, Schwa, F, Ah, Ee], 0, 2),
        lex2("magnitude", &[M, Ae, G, N, Schwa, T, Oo, D], 0, 2),
        lex("maid", &[M, Eh, Ee, D], 0),
        lex("maiden", &[M, Eh, Ee, D, Schwa, N], 0),
        lex("mail", &[M, Eh, Ee, L], 0),
        lex("main", &[M, Eh, Ee, N], 0),
        lex2("mainland", &[M, Eh, Ee, N, L, Ae, N, D], 0, 2),
        lex("mainly", &[M, Eh, Ee, N, L, Ee], 0),
        lex2("mainstream", &[M, Eh, Ee, N, S, T, R, Ee, M], 0, 2),
        lex("maintain", &[M, Eh, Ee, N, T, Eh, Ee, N], 2),
        lex("maintenance", &[M, Eh, Ee, N, T, Schwa, N, Schwa, N, S], 0),
        lex("majestic", &[M, Schwa, D, Zh, Eh, S, T, Ih, K], 1),
        lex("majesty", &[M, Ae, D, Zh, Schwa, S, T, Ee], 0),
        lex("major", &[M, Eh, Ee, D, Zh, Er], 0),
        lex("majority", &[M, Schwa, D, Zh, Aw, R, Schwa, T, Ee], 1),
        lex("make", &[M, Eh, Ee, K], 0),
        lex("maker", &[M, Eh, Ee, K, Er], 0),
        lex2("makeup", &[M, Eh, Ee, K, Uh, P], 0, 2),
        lex("male", &[M, Eh, Ee, L], 0),
        lex("malice", &[M, Ae, L, Ih, S], 0),
        lex("mall", &[M, Aw, L], 0),
        lex("mammal", &[M, Ae, M, Schwa, L], 0),
        lex("mammoth", &[M, Ae, M, Schwa, Th], 0),
        lex("man", &[M, Ae, N], 0),
        lex("manage", &[M, Ae, N, Ih, D, Zh], 0),
        lex("management", &[M, Ae, N, Ih, D, Zh, M, Schwa, N, T], 0),
        lex("manager", &[M, Ae, N, Ih, D, Zh, Er], 0),
        lex2("mandate", &[M, Ae, N, D, Eh, Ee, T], 0, 1),
        lex("mane", &[M, Eh, Ee, N], 0),
        lex("maneuver", &[M, Schwa, N, Oo, V, Er], 1),
        lex("mango", &[M, Ae, Ng, G, Oh, Uu], 0),
        lex2("manifest", &[M, Ae, N, Schwa, F, Eh, S, T], 0, 2),
        lex2(
            "manipulate",
            &[M, Schwa, N, Ih, P, Y, Schwa, L, Eh, Ee, T],
            1,
            3,
        ),
        lex2("mankind", &[M, Ae, N, K, Ah, Ee, N, D], 1, 0),
        lex("manner", &[M, Ae, N, Er], 0),
        lex("manor", &[M, Ae, N, Er], 0),
        lex("mansion", &[M, Ae, N, Sh, Schwa, N], 0),
        lex("mantle", &[M, Ae, N, T, Schwa, L], 0),
        lex("manual", &[M, Ae, N, Y, Oo, Schwa, L], 0),
        lex2(
            "manufacture",
            &[M, Ae, N, Y, Schwa, F, Ae, K, T, Sh, Er],
            2,
            0,
        ),
        lex2("manuscript", &[M, Ae, N, Y, Schwa, S, K, R, Ih, P, T], 0, 2),
        lex("many", &[M, Eh, N, Ee], 0),
        lex("map", &[M, Ae, P], 0),
        lex("maple", &[M, Eh, Ee, P, Schwa, L], 0),
        lex2("marathon", &[M, Eh, R, Schwa, Th, Ah, N], 0, 2),
        lex("marble", &[M, Ah, R, B, Schwa, L], 0),
        lex("march", &[M, Ah, R, T, Sh], 0),
        lex("marcus", &[M, Ah, R, K, Schwa, S], 0),
        lex("mare", &[M, Eh, R], 0),
        lex("margin", &[M, Ah, R, D, Zh, Ih, N], 0),
        lex("maria", &[M, Er, Ee, Schwa], 1),
        lex("marine", &[M, Er, Ee, N], 1),
        lex2("maritime", &[M, Eh, R, Schwa, T, Ah, Ee, M], 0, 2),
        lex("mark", &[M, Ah, R, K], 0),
        lex("marker", &[M, Ah, R, K, Er], 0),
        lex("market", &[M, Ah, R, K, Ih, T], 0),
        lex("marriage", &[M, Eh, R, Ih, D, Zh], 0),
        lex("married", &[M, Eh, R, Ee, D], 0),
        lex("marrow", &[M, Eh, R, Oh, Uu], 0),
        lex("marry", &[M, Eh, R, Ee], 0),
        lex("mars", &[M, Ah, R, Z], 0),
        lex("marsh", &[M, Ah, R, Sh], 0),
        lex("marshal", &[M, Ah, R, Sh, Schwa, L], 0),
        lex("marta", &[M, Ah, R, T, Schwa], 0),
        lex("martial", &[M, Ah, R, Sh, Schwa, L], 0),
        lex("martin", &[M, Ah, R, T, Schwa, N], 0),
        lex("marvel", &[M, Ah, R, V, Schwa, L], 0),
        lex("marvelous", &[M, Ah, R, V, Schwa, L, Schwa, S], 0),
        lex("mary", &[M, Eh, R, Ee], 0),
        lex2("mascot", &[M, Ae, S, K, Ah, T], 0, 1),
        lex("masculine", &[M, Ae, S, K, Y, Schwa, L, Ih, N], 0),
        lex("mash", &[M, Ae, Sh], 0),
        lex("mask", &[M, Ae, S, K], 0),
        lex("mason", &[M, Eh, Ee, S, Schwa, N], 0),
        lex("mass", &[M, Ae, S], 0),
        lex("massage", &[M, Schwa, S, Ah, Zh], 1),
        lex("massive", &[M, Ae, S, Ih, V], 0),
        lex("mast", &[M, Ae, S, T], 0),
        lex("master", &[M, Ae, S, T, Er], 0),
        lex("mat", &[M, Ae, T], 0),
        lex("match", &[M, Ae, T, Sh], 0),
        lex("mate", &[M, Eh, Ee, T], 0),
        lex("material", &[M, Schwa, T, Ih, R, Ee, Schwa, L], 1),
        lex("maternal", &[M, Schwa, T, Er, N, Schwa, L], 1),
        lex("math", &[M, Ae, Th], 0),
        lex2("mathematics", &[M, Ae, Th, Schwa, M, Ae, T, Ih, K, S], 2, 0),
        lex2("matriarch", &[M, Eh, Ee, T, R, Ee, Ah, R, K], 0, 3),
        lex("matrix", &[M, Eh, Ee, T, R, Ih, K, S], 0),
        lex("matter", &[M, Ae, T, Er], 0),
        lex("matthew", &[M, Ae, Th, Y, Oo], 0),
        lex("mattress", &[M, Ae, T, R, Ih, S], 0),
        lex("mature", &[M, Schwa, T, Sh, Uu, R], 1),
        lex("maximum", &[M, Ae, K, S, Schwa, M, Schwa, M], 0),
        lex("may", &[M, Eh, Ee], 0),
        lex("maya", &[M, Ah, Y, Schwa], 0),
        lex("maybe", &[M, Eh, Ee, B, Ee], 0),
        lex("mayor", &[M, Eh, Ee, Er], 0),
        lex("maze", &[M, Eh, Ee, Z], 0),
        lex("me", &[M, Ee], 0),
        lex("meadow", &[M, Eh, D, Oh, Uu], 0),
        lex("meager", &[M, Ee, G, Er], 0),
        lex("meal", &[M, Ee, L], 0),
        lex("mean", &[M, Ee, N], 0),
        lex("meaning", &[M, Ee, N, Ih, Ng], 0),
        lex("means", &[M, Ee, N, Z], 0),
        lex("meant", &[M, Eh, N, T], 0),
        lex2("meantime", &[M, Ee, N, T, Ah, Ee, M], 0, 1),
        lex2("meanwhile", &[M, Ee, N, W, Ah, Ee, L], 0, 1),
        lex("measure", &[M, Eh, Zh, Er], 0),
        lex("meat", &[M, Ee, T], 0),
        lex("mechanic", &[M, Schwa, K, Ae, N, Ih, K], 1),
        lex("mechanical", &[M, Schwa, K, Ae, N, Ih, K, Schwa, L], 1),
        lex2("mechanism", &[M, Eh, K, Schwa, N, Ih, Z, Schwa, M], 0, 2),
        lex("medal", &[M, Eh, D, Schwa, L], 0),
        lex("media", &[M, Ee, D, Ee, Schwa], 0),
        lex("median", &[M, Ee, D, Ee, Schwa, N], 0),
        lex2("mediate", &[M, Ee, D, Ee, Eh, Ee, T], 0, 2),
        lex("medical", &[M, Eh, D, Ih, K, Schwa, L], 0),
        lex("medicine", &[M, Eh, D, Schwa, S, Schwa, N], 0),
        lex2("medieval", &[M, Eh, D, Ee, Ee, V, Schwa, L], 2, 0),
        lex2("mediocre", &[M, Ee, D, Ee, Oh, Uu, K, Er], 2, 0),
        lex2("meditate", &[M, Eh, D, Schwa, T, Eh, Ee, T], 0, 2),
        lex("medium", &[M, Ee, D, Ee, Schwa, M], 0),
        lex("meet", &[M, Ee, T], 0),
        lex("meeting", &[M, Ee, T, Ih, Ng], 0),
        lex("mega", &[M, Eh, G, Schwa], 0),
        lex("megan", &[M, Eh, G, Schwa, N], 0),
        lex2("melancholy", &[M, Eh, L, Schwa, N, K, Ah, L, Ee], 0, 2),
        lex("mellow", &[M, Eh, L, Oh, Uu], 0),
        lex("melodic", &[M, Schwa, L, Ah, D, Ih, K], 1),
        lex("melody", &[M, Eh, L, Schwa, D, Ee], 0),
        lex("melon", &[M, Eh, L, Schwa, N], 0),
        lex("melt", &[M, Eh, L, T], 0),
        lex("member", &[M, Eh, M, B, Er], 0),
        lex2("membrane", &[M, Eh, M, B, R, Eh, Ee, N], 0, 1),
        lex("memo", &[M, Eh, M, Oh, Uu], 0),
        lex2("memoir", &[M, Eh, M, W, Ah, R], 0, 1),
        lex("memorable", &[M, Eh, M, Er, Schwa, B, Schwa, L], 0),
        lex("memorial", &[M, Schwa, M, Aw, R, Ee, Schwa, L], 1),
        lex2("memorize", &[M, Eh, M, Er, Ah, Ee, Z], 0, 2),
        lex("memory", &[M, Eh, M, Er, Ee], 0),
        lex("men", &[M, Eh, N], 0),
        lex("menace", &[M, Eh, N, Ih, S], 0),
        lex("mend", &[M, Eh, N, D], 0),
        lex("mental", &[M, Eh, N, T, Schwa, L], 0),
        lex("mention", &[M, Eh, N, Sh, Schwa, N], 0),
        lex2("mentor", &[M, Eh, N, T, Aw, R], 0, 1),
        lex("menu", &[M, Eh, N, Y, Oo], 0),
        lex("merchant", &[M, Er, T, Sh, Schwa, N, T], 0),
        lex("mercury", &[M, Er, K, Y, Er, Ee], 0),
        lex("mercy", &[M, Er, S, Ee], 0),
        lex("mere", &[M, Ih, R], 0),
        lex("merely", &[M, Ih, R, L, Ee], 0),
        lex("merge", &[M, Er, D, Zh], 0),
        lex("meridian", &[M, Er, Ih, D, Ee, Schwa, N], 1),
        lex("merit", &[M, Eh, R, Ih, T], 0),
        lex("merry", &[M, Eh, R, Ee], 0),
        lex("mesh", &[M, Eh, Sh], 0),
        lex("mess", &[M, Eh, S], 0),
        lex("message", &[M, Eh, S, Ih, D, Zh], 0),
        lex("messenger", &[M, Eh, S, Schwa, N, D, Zh, Er], 0),
        lex("met", &[M, Eh, T], 0),
        lex("meta", &[M, Eh, T, Schwa], 0),
        lex2(
            "metabolism",
            &[M, Schwa, T, Ae, B, Schwa, L, Ih, Z, Schwa, M],
            1,
            3,
        ),
        lex("metal", &[M, Eh, T, Schwa, L], 0),
        lex("metallic", &[M, Schwa, T, Ae, L, Ih, K], 1),
        lex2(
            "metamaterial",
            &[M, Eh, T, Schwa, M, Schwa, T, Ih, R, Ee, Schwa, L],
            3,
            0,
        ),
        lex2("metaphor", &[M, Eh, T, Schwa, F, Aw, R], 0, 2),
        lex("meteor", &[M, Ee, T, Ee, Er], 0),
        lex("meter", &[M, Ee, T, Er], 0),
        lex("method", &[M, Eh, Th, Schwa, D], 0),
        lex("metric", &[M, Eh, T, R, Ih, K], 0),
        lex("metro", &[M, Eh, T, R, Oh, Uu], 0),
        lex2(
            "metropolitan",
            &[M, Eh, T, R, Schwa, P, Ah, L, Schwa, T, Schwa, N],
            2,
            0,
        ),
        lex("mezzo", &[M, Eh, T, S, Oh, Uu], 0),
        lex("mia", &[M, Ee, Schwa], 0),
        lex("mic", &[M, Ah, Ee, K], 0),
        lex("mice", &[M, Ah, Ee, S], 0),
        lex("michael", &[M, Ah, Ee, K, Schwa, L], 0),
        lex("michelle", &[M, Ih, Sh, Eh, L], 1),
        lex("micro", &[M, Ah, Ee, K, R, Oh, Uu], 0),
        lex2("microphone", &[M, Ah, Ee, K, R, Schwa, F, Oh, Uu, N], 0, 3),
        lex2(
            "microscope",
            &[M, Ah, Ee, K, R, Schwa, S, K, Oh, Uu, P],
            0,
            3,
        ),
        lex2("microwave", &[M, Ah, Ee, K, R, Schwa, W, Eh, Ee, V], 0, 3),
        lex("mid", &[M, Ih, D], 0),
        lex("middle", &[M, Ih, D, Schwa, L], 0),
        lex2("midnight", &[M, Ih, D, N, Ah, Ee, T], 0, 1),
        lex("midst", &[M, Ih, D, S, T], 0),
        lex2("midway", &[M, Ih, D, W, Eh, Ee], 0, 1),
        lex("might", &[M, Ah, Ee, T], 0),
        lex("mightn't", &[M, Ah, Ee, T, Schwa, N, T], 0),
        lex("mighty", &[M, Ah, Ee, T, Ee], 0),
        lex2("migrate", &[M, Ah, Ee, G, R, Eh, Ee, T], 0, 2),
        lex("mild", &[M, Ah, Ee, L, D], 0),
        lex("mile", &[M, Ah, Ee, L], 0),
        lex("miles", &[M, Ah, Ee, L, Z], 0),
        lex2("milestone", &[M, Ah, Ee, L, S, T, Oh, Uu, N], 0, 2),
        lex2("military", &[M, Ih, L, Schwa, T, Eh, R, Ee], 0, 2),
        lex("milk", &[M, Ih, L, K], 0),
        lex("mill", &[M, Ih, L], 0),
        lex("millennium", &[M, Ih, L, Eh, N, Ee, Schwa, M], 1),
        lex("million", &[M, Ih, L, Y, Schwa, N], 0),
        lex("mime", &[M, Ah, Ee, M], 0),
        lex("mimic", &[M, Ih, M, Ih, K], 0),
        lex("mind", &[M, Ah, Ee, N, D], 0),
        lex("mine", &[M, Ah, Ee, N], 0),
        lex("mineral", &[M, Ih, N, Er, Schwa, L], 0),
        lex("mingle", &[M, Ih, Ng, G, Schwa, L], 0),
        lex("mini", &[M, Ih, N, Ee], 0),
        lex("miniature", &[M, Ih, N, Ee, Schwa, T, Sh, Er], 0),
        lex("minimal", &[M, Ih, N, Schwa, M, Schwa, L], 0),
        lex("minimum", &[M, Ih, N, Schwa, M, Schwa, M], 0),
        lex("mining", &[M, Ah, Ee, N, Ih, Ng], 0),
        lex("minister", &[M, Ih, N, Schwa, S, T, Er], 0),
        lex("minor", &[M, Ah, Ee, N, Er], 0),
        lex("minority", &[M, Schwa, N, Aw, R, Schwa, T, Ee], 1),
        lex("mint", &[M, Ih, N, T], 0),
        lex("minus", &[M, Ah, Ee, N, Schwa, S], 0),
        lex("minute", &[M, Ih, N, Schwa, T], 0),
        lex("miracle", &[M, Ih, R, Schwa, K, Schwa, L], 0),
        lex("mirage", &[M, Ih, R, Ah, Zh], 1),
        lex("mirror", &[M, Ih, R, Er], 0),
        lex("mirth", &[M, Er, Th], 0),
        lex("mischief", &[M, Ih, S, T, Sh, Ih, F], 0),
        lex("misery", &[M, Ih, Z, Er, Ee], 0),
        lex("misfortune", &[M, Ih, S, F, Aw, R, T, Sh, Schwa, N], 1),
        lex("miss", &[M, Ih, S], 0),
        lex("missile", &[M, Ih, S, Schwa, L], 0),
        lex("mission", &[M, Ih, Sh, Schwa, N], 0),
        lex("mist", &[M, Ih, S, T], 0),
        lex("mistake", &[M, Ih, S, T, Eh, Ee, K], 1),
        lex("mister", &[M, Ih, S, T, Er], 0),
        lex("mistress", &[M, Ih, S, T, R, Ih, S], 0),
        lex("misty", &[M, Ih, S, T, Ee], 0),
        lex("mitten", &[M, Ih, T, Schwa, N], 0),
        lex("mix", &[M, Ih, K, S], 0),
        lex("mixture", &[M, Ih, K, S, T, Sh, Er], 0),
        lex("moan", &[M, Oh, Uu, N], 0),
        lex("moat", &[M, Oh, Uu, T], 0),
        lex("mob", &[M, Ah, B], 0),
        lex("mobile", &[M, Oh, Uu, B, Schwa, L], 0),
        lex("mock", &[M, Ah, K], 0),
        lex("modal", &[M, Oh, Uu, D, Schwa, L], 0),
        lex("mode", &[M, Oh, Uu, D], 0),
        lex("model", &[M, Ah, D, Schwa, L], 0),
        lex("moderate", &[M, Ah, D, Er, Schwa, T], 0),
        lex("modern", &[M, Ah, D, Er, N], 0),
        lex("modest", &[M, Ah, D, Ih, S, T], 0),
        lex2("modify", &[M, Ah, D, Schwa, F, Ah, Ee], 0, 2),
        lex("modular", &[M, Ah, D, Zh, Schwa, L, Er], 0),
        lex2("modulate", &[M, Ah, D, Zh, Schwa, L, Eh, Ee, T], 0, 2),
        lex("module", &[M, Ah, D, Zh, Oo, L], 0),
        lex("moist", &[M, Aw, Ee, S, T], 0),
        lex("moisture", &[M, Aw, Ee, S, T, Sh, Er], 0),
        lex("mold", &[M, Oh, Uu, L, D], 0),
        lex("mole", &[M, Oh, Uu, L], 0),
        lex2("molecule", &[M, Ah, L, Schwa, K, Y, Oo, L], 0, 2),
        lex("moment", &[M, Oh, Uu, M, Schwa, N, T], 0),
        lex("momentum", &[M, Oh, Uu, M, Eh, N, T, Schwa, M], 2),
        lex2("monarch", &[M, Ah, N, Ah, R, K], 0, 1),
        lex2("monastery", &[M, Ah, N, Schwa, S, T, Eh, R, Ee], 0, 2),
        lex2("monday", &[M, Uh, N, D, Eh, Ee], 0, 1),
        lex("money", &[M, Uh, N, Ee], 0),
        lex("monitor", &[M, Ah, N, Schwa, T, Er], 0),
        lex("monk", &[M, Uh, Ng, K], 0),
        lex("monkey", &[M, Uh, Ng, K, Ee], 0),
        lex("mono", &[M, Ah, N, Oh, Uu], 0),
        lex2("monologue", &[M, Ah, N, Schwa, L, Aw, G], 0, 2),
        lex("monopoly", &[M, Schwa, N, Ah, P, Schwa, L, Ee], 1),
        lex("monsoon", &[M, Ah, N, S, Oo, N], 1),
        lex("monster", &[M, Ah, N, S, T, Er], 0),
        lex("month", &[M, Uh, N, Th], 0),
        lex("monthly", &[M, Uh, N, Th, L, Ee], 0),
        lex("monument", &[M, Ah, N, Y, Schwa, M, Schwa, N, T], 0),
        lex("mood", &[M, Oo, D], 0),
        lex("moon", &[M, Oo, N], 0),
        lex2("moonlight", &[M, Oo, N, L, Ah, Ee, T], 0, 1),
        lex("moor", &[M, Uu, R], 0),
        lex("moose", &[M, Oo, S], 0),
        lex("mop", &[M, Ah, P], 0),
        lex("moral", &[M, Aw, R, Schwa, L], 0),
        lex("morale", &[M, Er, Ae, L], 1),
        lex("more", &[M, Aw, R], 0),
        lex("moreover", &[M, Aw, R, Oh, Uu, V, Er], 1),
        lex("morning", &[M, Aw, R, N, Ih, Ng], 0),
        lex("mortal", &[M, Aw, R, T, Schwa, L], 0),
        lex("mortar", &[M, Aw, R, T, Er], 0),
        lex("mortgage", &[M, Aw, R, G, Ih, D, Zh], 0),
        lex("mosaic", &[M, Oh, Uu, Z, Eh, Ee, Ih, K], 2),
        lex("mosque", &[M, Ah, S, K], 0),
        lex("mosquito", &[M, Schwa, S, K, Ee, T, Oh, Uu], 1),
        lex("moss", &[M, Aw, S], 0),
        lex("most", &[M, Oh, Uu, S, T], 0),
        lex("mostly", &[M, Oh, Uu, S, T, L, Ee], 0),
        lex("motel", &[M, Oh, Uu, T, Eh, L], 2),
        lex("moth", &[M, Aw, Th], 0),
        lex("mother", &[M, Uh, Dh, Er], 0),
        lex("motif", &[M, Oh, Uu, T, Ee, F], 2),
        lex("motion", &[M, Oh, Uu, Sh, Schwa, N], 0),
        lex("motive", &[M, Oh, Uu, T, Ih, V], 0),
        lex("motor", &[M, Oh, Uu, T, Er], 0),
        lex("motto", &[M, Ah, T, Oh, Uu], 0),
        lex("mound", &[M, Ah, Oo, N, D], 0),
        lex("mount", &[M, Ah, Oo, N, T], 0),
        lex("mountain", &[M, Ah, Oo, N, T, Schwa, N], 0),
        lex("mountains", &[M, Ah, Oo, N, T, Schwa, N, Z], 0),
        lex("mourn", &[M, Aw, R, N], 0),
        lex("mouse", &[M, Ah, Oo, S], 0),
        lex("mouth", &[M, Ah, Oo, Th], 0),
        lex("move", &[M, Oo, V], 0),
        lex("moving", &[M, Oo, V, Ih, Ng], 0),
        lex("mow", &[M, Oh, Uu], 0),
        lex("much", &[M, Uh, T, Sh], 0),
        lex("mucosa", &[M, Y, Oo, K, Oh, Uu, S, Schwa], 1),
        lex("mud", &[M, Uh, D], 0),
        lex("muddy", &[M, Uh, D, Ee], 0),
        lex("muffin", &[M, Uh, F, Ih, N], 0),
        lex("muffle", &[M, Uh, F, Schwa, L], 0),
        lex("mug", &[M, Uh, G], 0),
        lex("mule", &[M, Y, Oo, L], 0),
        lex("multiple", &[M, Uh, L, T, Schwa, P, Schwa, L], 0),
        lex2("multiply", &[M, Uh, L, T, Schwa, P, L, Ah, Ee], 0, 2),
        lex2("multitude", &[M, Uh, L, T, Schwa, T, Oo, D], 0, 2),
        lex("mumble", &[M, Uh, M, B, Schwa, L], 0),
        lex("mummy", &[M, Uh, M, Ee], 0),
        lex("munch", &[M, Uh, N, T, Sh], 0),
        lex("municipal", &[M, Y, Oo, N, Ih, S, Schwa, P, Schwa, L], 1),
        lex("mural", &[M, Y, Uu, R, Schwa, L], 0),
        lex("murder", &[M, Er, D, Er], 0),
        lex("murmur", &[M, Er, M, Er], 0),
        lex("muscle", &[M, Uh, S, Schwa, L], 0),
        lex("muse", &[M, Y, Oo, Z], 0),
        lex("museum", &[M, Y, Oo, Z, Ee, Schwa, M], 1),
        lex2("mushroom", &[M, Uh, Sh, R, Oo, M], 0, 1),
        lex("music", &[M, Y, Oo, Z, Ih, K], 0),
        lex("musical", &[M, Y, Oo, Z, Ih, K, Schwa, L], 0),
        lex("musician", &[M, Y, Oo, Z, Ih, Sh, Schwa, N], 1),
        lex("musk", &[M, Uh, S, K], 0),
        lex("must", &[M, Uh, S, T], 0),
        lex("mustard", &[M, Uh, S, T, Er, D], 0),
        lex("muster", &[M, Uh, S, T, Er], 0),
        lex("mustn't", &[M, Uh, S, Schwa, N, T], 0),
        lex("mutant", &[M, Y, Oo, T, Schwa, N, T], 0),
        lex2("mutate", &[M, Y, Oo, T, Eh, Ee, T], 0, 1),
        lex("mute", &[M, Y, Oo, T], 0),
        lex("mutiny", &[M, Y, Oo, T, Schwa, N, Ee], 0),
        lex("mutter", &[M, Uh, T, Er], 0),
        lex("mutual", &[M, Y, Oo, T, Sh, Oo, Schwa, L], 0),
        lex("muzzle", &[M, Uh, Z, Schwa, L], 0),
        lex("my", &[M, Ah, Ee], 0),
        lex2("myself", &[M, Ah, Ee, S, Eh, L, F], 2, 0),
        lex("mysterious", &[M, Ih, S, T, Ih, R, Ee, Schwa, S], 1),
        lex("mystery", &[M, Ih, S, T, Er, Ee], 0),
        lex("mystic", &[M, Ih, S, T, Ih, K], 0),
        lex("mystique", &[M, Ih, S, T, Ee, K], 1),
        lex("myth", &[M, Ih, Th], 0),
        lex("mythology", &[M, Ih, Th, Ah, L, Schwa, D, Zh, Ee], 1),
    ];

    const LEX_N: &[LexEntry] = &[
        lex("nadia", &[N, Ah, D, Ee, Schwa], 0),
        lex("nag", &[N, Ae, G], 0),
        lex("nail", &[N, Eh, Ee, L], 0),
        lex("naive", &[N, Ah, Ee, V], 1),
        lex("naked", &[N, Eh, Ee, K, Ih, D], 0),
        lex("name", &[N, Eh, Ee, M], 0),
        lex("name's", &[N, Eh, Ee, M, Z], 0),
        lex("namely", &[N, Eh, Ee, M, L, Ee], 0),
        lex("nano", &[N, Ae, N, Oh, Uu], 0),
        lex("nap", &[N, Ae, P], 0),
        lex("napkin", &[N, Ae, P, K, Ih, N], 0),
        lex2("narrate", &[N, Eh, R, Eh, Ee, T], 0, 1),
        lex("narration", &[N, Eh, R, Eh, Ee, Sh, Schwa, N], 1),
        lex("narrative", &[N, Eh, R, Schwa, T, Ih, V], 0),
        lex2("narrator", &[N, Eh, R, Eh, Ee, T, Er], 0, 1),
        lex("narrow", &[N, Eh, R, Oh, Uu], 0),
        lex("nasal", &[N, Eh, Ee, Z, Schwa, L], 0),
        lex("nasty", &[N, Ae, S, T, Ee], 0),
        lex("nathan", &[N, Eh, Ee, Th, Schwa, N], 0),
        lex("nation", &[N, Eh, Ee, Sh, Schwa, N], 0),
        lex("national", &[N, Ae, Sh, Schwa, N, Schwa, L], 0),
        lex("native", &[N, Eh, Ee, T, Ih, V], 0),
        lex("natural", &[N, Ae, T, Sh, Er, Schwa, L], 0),
        lex("naturally", &[N, Ae, T, Sh, Er, Schwa, L, Ee], 0),
        lex("nature", &[N, Eh, Ee, T, Sh, Er], 0),
        lex("naughty", &[N, Aw, T, Ee], 0),
        lex("nautical", &[N, Aw, T, Ih, K, Schwa, L], 0),
        lex("naval", &[N, Eh, Ee, V, Schwa, L], 0),
        lex2("navigate", &[N, Ae, V, Schwa, G, Eh, Ee, T], 0, 2),
        lex("navy", &[N, Eh, Ee, V, Ee], 0),
        lex("near", &[N, Ih, R], 0),
        lex2("nearby", &[N, Ih, R, B, Ah, Ee], 1, 0),
        lex("nearly", &[N, Ih, R, L, Ee], 0),
        lex("neat", &[N, Ee, T], 0),
        lex("nebula", &[N, Eh, B, Y, Schwa, L, Schwa], 0),
        lex2("necessary", &[N, Eh, S, Schwa, S, Eh, R, Ee], 0, 2),
        lex("neck", &[N, Eh, K], 0),
        lex("necklace", &[N, Eh, K, L, Ih, S], 0),
        lex("nectar", &[N, Eh, K, T, Er], 0),
        lex("need", &[N, Ee, D], 0),
        lex("needle", &[N, Ee, D, Schwa, L], 0),
        lex("needn't", &[N, Ee, D, Schwa, N, T], 0),
        lex("negative", &[N, Eh, G, Schwa, T, Ih, V], 0),
        lex("neglect", &[N, Ih, G, L, Eh, K, T], 1),
        lex2("negotiate", &[N, Ih, G, Oh, Uu, Sh, Ee, Eh, Ee, T], 1, 4),
        lex("neighbor", &[N, Eh, Ee, B, Er], 0),
        lex2("neighborhood", &[N, Eh, Ee, B, Er, H, Uu, D], 0, 3),
        lex("neither", &[N, Ee, Dh, Er], 0),
        lex2("neon", &[N, Ee, Ah, N], 0, 1),
        lex("nephew", &[N, Eh, F, Y, Oo], 0),
        lex2("neptune", &[N, Eh, P, T, Oo, N], 0, 1),
        lex("nerve", &[N, Er, V], 0),
        lex("nervous", &[N, Er, V, Schwa, S], 0),
        lex("nest", &[N, Eh, S, T], 0),
        lex("nestle", &[N, Eh, S, Schwa, L], 0),
        lex("net", &[N, Eh, T], 0),
        lex2("network", &[N, Eh, T, W, Er, K], 0, 1),
        lex2("networks", &[N, Eh, T, W, Er, K, S], 0, 1),
        lex("neural", &[N, Uu, R, Schwa, L], 0),
        lex2("neuron", &[N, Uu, R, Ah, N], 0, 1),
        lex("neutral", &[N, Oo, T, R, Schwa, L], 0),
        lex2("neutron", &[N, Oo, T, R, Ah, N], 0, 1),
        lex("never", &[N, Eh, V, Er], 0),
        lex2("nevertheless", &[N, Eh, V, Er, Dh, Schwa, L, Eh, S], 3, 0),
        lex("new", &[N, Oo], 0),
        lex2("newborn", &[N, Oo, B, Aw, R, N], 0, 1),
        lex("newly", &[N, Oo, L, Ee], 0),
        lex("news", &[N, Oo, Z], 0),
        lex2("newspaper", &[N, Oo, Z, P, Eh, Ee, P, Er], 0, 1),
        lex("newton", &[N, Oo, T, Schwa, N], 0),
        lex("next", &[N, Eh, K, S, T], 0),
        lex("nibble", &[N, Ih, B, Schwa, L], 0),
        lex("nice", &[N, Ah, Ee, S], 0),
        lex("niche", &[N, Ee, Sh], 0),
        lex("nicholas", &[N, Ih, K, Schwa, L, Schwa, S], 0),
        lex("nickel", &[N, Ih, K, Schwa, L], 0),
        lex2("nickname", &[N, Ih, K, N, Eh, Ee, M], 0, 1),
        lex("nicole", &[N, Ih, K, Oh, Uu, L], 1),
        lex("niece", &[N, Ee, S], 0),
        lex("night", &[N, Ah, Ee, T], 0),
        lex2("nightmare", &[N, Ah, Ee, T, M, Eh, R], 0, 2),
        lex("nights", &[N, Ah, Ee, T, S], 0),
        lex("nimble", &[N, Ih, M, B, Schwa, L], 0),
        lex("nine", &[N, Ah, Ee, N], 0),
        lex2("nineteen", &[N, Ah, Ee, N, T, Ee, N], 2, 0),
        lex2("nineteenth", &[N, Ah, Ee, N, T, Ee, N, Th], 2, 0),
        lex("ninetieth", &[N, Ah, Ee, N, T, Ee, Schwa, Th], 0),
        lex("ninety", &[N, Ah, Ee, N, T, Ee], 0),
        lex("ninth", &[N, Ah, Ee, N, Th], 0),
        lex("nitrogen", &[N, Ah, Ee, T, R, Schwa, D, Zh, Schwa, N], 0),
        lex("no", &[N, Oh, Uu], 0),
        lex("noah", &[N, Oh, Uu, Schwa], 0),
        lex("noble", &[N, Oh, Uu, B, Schwa, L], 0),
        lex2("nobody", &[N, Oh, Uu, B, Ah, D, Ee], 0, 2),
        lex2("nobody's", &[N, Oh, Uu, B, Ah, D, Ee, Z], 0, 2),
        lex("nocturnal", &[N, Ah, K, T, Er, N, Schwa, L], 1),
        lex("nod", &[N, Ah, D], 0),
        lex("node", &[N, Oh, Uu, D], 0),
        lex("noise", &[N, Aw, Ee, Z], 0),
        lex("noisy", &[N, Aw, Ee, Z, Ee], 0),
        lex2("nomad", &[N, Oh, Uu, M, Ae, D], 0, 2),
        lex("nominal", &[N, Ah, M, Schwa, N, Schwa, L], 0),
        lex2("nominate", &[N, Ah, M, Schwa, N, Eh, Ee, T], 0, 2),
        lex("none", &[N, Uh, N], 0),
        lex2("nonetheless", &[N, Uh, N, Dh, Schwa, L, Eh, S], 2, 0),
        lex("nonsense", &[N, Ah, N, S, Eh, N, S], 0),
        lex("noodle", &[N, Oo, D, Schwa, L], 0),
        lex("noon", &[N, Oo, N], 0),
        lex("nope", &[N, Oh, Uu, P], 0),
        lex("nor", &[N, Aw, R], 0),
        lex("norm", &[N, Aw, R, M], 0),
        lex("normal", &[N, Aw, R, M, Schwa, L], 0),
        lex("normally", &[N, Aw, R, M, Schwa, L, Ee], 0),
        lex("north", &[N, Aw, R, Th], 0),
        lex("northern", &[N, Aw, R, Dh, Er, N], 0),
        lex("nose", &[N, Oh, Uu, Z], 0),
        lex("nostalgia", &[N, Ah, S, T, Ae, L, D, Zh, Schwa], 1),
        lex("nostril", &[N, Ah, S, T, R, Schwa, L], 0),
        lex("not", &[N, Ah, T], 0),
        lex("notable", &[N, Oh, Uu, T, Schwa, B, Schwa, L], 0),
        lex("notch", &[N, Ah, T, Sh], 0),
        lex("note", &[N, Oh, Uu, T], 0),
        lex2("notebook", &[N, Oh, Uu, T, B, Uu, K], 0, 2),
        lex("nothing", &[N, Uh, Th, Ih, Ng], 0),
        lex("notice", &[N, Oh, Uu, T, Ih, S], 0),
        lex2("notify", &[N, Oh, Uu, T, Schwa, F, Ah, Ee], 0, 3),
        lex("notion", &[N, Oh, Uu, Sh, Schwa, N], 0),
        lex("notorious", &[N, Oh, Uu, T, Aw, R, Ee, Schwa, S], 2),
        lex("noun", &[N, Ah, Oo, N], 0),
        lex("nourish", &[N, Er, Ih, Sh], 0),
        lex("novel", &[N, Ah, V, Schwa, L], 0),
        lex("novelty", &[N, Ah, V, Schwa, L, T, Ee], 0),
        lex("november", &[N, Oh, Uu, V, Eh, M, B, Er], 2),
        lex("novice", &[N, Ah, V, Ih, S], 0),
        lex("now", &[N, Ah, Oo], 0),
        lex2("nowadays", &[N, Ah, Oo, Schwa, D, Eh, Ee, Z], 0, 3),
        lex2("nowhere", &[N, Oh, Uu, W, Eh, R], 0, 2),
        lex("nozzle", &[N, Ah, Z, Schwa, L], 0),
        lex2("nuance", &[N, Oo, Ah, N, S], 0, 1),
        lex2("nuanced", &[N, Oo, Ah, N, S, T], 0, 1),
        lex("nuclear", &[N, Oo, K, L, Ee, Er], 0),
        lex("nucleus", &[N, Oo, K, L, Ee, Schwa, S], 0),
        lex("nude", &[N, Oo, D], 0),
        lex("nudge", &[N, Uh, D, Zh], 0),
        lex("nuisance", &[N, Oo, S, Schwa, N, S], 0),
        lex("null", &[N, Uh, L], 0),
        lex("numb", &[N, Uh, M], 0),
        lex("number", &[N, Uh, M, B, Er], 0),
        lex("numeric", &[N, Oo, M, Eh, R, Ih, K], 1),
        lex("numerous", &[N, Oo, M, Er, Schwa, S], 0),
        lex("nun", &[N, Uh, N], 0),
        lex("nurse", &[N, Er, S], 0),
        lex("nursery", &[N, Er, S, Er, Ee], 0),
        lex("nurture", &[N, Er, T, Sh, Er], 0),
        lex("nut", &[N, Uh, T], 0),
        lex("nutrition", &[N, Oo, T, R, Ih, Sh, Schwa, N], 1),
        lex2("nylon", &[N, Ah, Ee, L, Ah, N], 0, 2),
    ];

    const LEX_O: &[LexEntry] = &[
        lex("o'clock", &[Schwa, K, L, Ah, K], 1),
        lex("oak", &[Oh, Uu, K], 0),
        lex("oar", &[Aw, R], 0),
        lex("oasis", &[Oh, Uu, Eh, Ee, S, Ih, S], 2),
        lex("oat", &[Oh, Uu, T], 0),
        lex("oath", &[Oh, Uu, Th], 0),
        lex("obedient", &[Oh, Uu, B, Ee, D, Ee, Schwa, N, T], 2),
        lex("obey", &[Oh, Uu, B, Eh, Ee], 2),
        lex("object", &[Ah, B, D, Zh, Eh, K, T], 0),
        lex("objective", &[Schwa, B, D, Zh, Eh, K, T, Ih, V], 1),
        lex("oblige", &[Schwa, B, L, Ah, Ee, D, Zh], 1),
        lex("obscure", &[Schwa, B, S, K, Y, Uu, R], 1),
        lex("observe", &[Schwa, B, Z, Er, V], 1),
        lex("obsess", &[Schwa, B, S, Eh, S], 1),
        lex("obstacle", &[Ah, B, S, T, Schwa, K, Schwa, L], 0),
        lex("obtain", &[Schwa, B, T, Eh, Ee, N], 1),
        lex("obvious", &[Ah, B, V, Ee, Schwa, S], 0),
        lex("obviously", &[Ah, B, V, Ee, Schwa, S, L, Ee], 0),
        lex("occasion", &[Schwa, K, Eh, Ee, Zh, Schwa, N], 1),
        lex("occasional", &[Schwa, K, Eh, Ee, Zh, Schwa, N, Schwa, L], 1),
        lex2("occupy", &[Ah, K, Y, Schwa, P, Ah, Ee], 0, 2),
        lex("occur", &[Schwa, K, Er], 1),
        lex("ocean", &[Oh, Uu, Sh, Schwa, N], 0),
        lex("octave", &[Ah, K, T, Ih, V], 0),
        lex("october", &[Ah, K, T, Oh, Uu, B, Er], 1),
        lex("octopus", &[Ah, K, T, Schwa, P, Schwa, S], 0),
        lex("odd", &[Ah, D], 0),
        lex("odds", &[Ah, D, Z], 0),
        lex("ode", &[Oh, Uu, D], 0),
        lex("odor", &[Oh, Uu, D, Er], 0),
        lex("of", &[Uh, V], 0),
        lex("off", &[Aw, F], 0),
        lex("offend", &[Schwa, F, Eh, N, D], 1),
        lex("offense", &[Schwa, F, Eh, N, S], 1),
        lex("offer", &[Aw, F, Er], 0),
        lex("office", &[Aw, F, Ih, S], 0),
        lex("officer", &[Aw, F, Ih, S, Er], 0),
        lex("official", &[Schwa, F, Ih, Sh, Schwa, L], 1),
        lex2("offline", &[Aw, F, L, Ah, Ee, N], 0, 1),
        lex2("offset", &[Aw, F, S, Eh, T], 0, 1),
        lex("often", &[Aw, F, Schwa, N], 0),
        lex("oh", &[Oh, Uu], 0),
        lex("oil", &[Aw, Ee, L], 0),
        lex("ointment", &[Aw, Ee, N, T, M, Schwa, N, T], 0),
        lex2("ok", &[Oh, Uu, K, Eh, Ee], 2, 0),
        lex2("okay", &[Oh, Uu, K, Eh, Ee], 2, 0),
        lex("old", &[Oh, Uu, L, D], 0),
        lex("olive", &[Ah, L, Ih, V], 0),
        lex("oliver", &[Ah, L, Schwa, V, Er], 0),
        lex("olivia", &[Schwa, L, Ih, V, Ee, Schwa], 1),
        lex("olympic", &[Schwa, L, Ih, M, P, Ih, K], 1),
        lex("omega", &[Oh, Uu, M, Eh, G, Schwa], 2),
        lex("omen", &[Oh, Uu, M, Schwa, N], 0),
        lex("omit", &[Oh, Uu, M, Ih, T], 2),
        lex("on", &[Ah, N], 0),
        lex("once", &[W, Uh, N, S], 0),
        lex("one", &[W, Uh, N], 0),
        lex("one's", &[W, Uh, N, Z], 0),
        lex2("ongoing", &[Ah, N, G, Oh, Uu, Ih, Ng], 0, 1),
        lex("onion", &[Uh, N, Y, Schwa, N], 0),
        lex2("online", &[Ah, N, L, Ah, Ee, N], 0, 1),
        lex("only", &[Oh, Uu, N, L, Ee], 0),
        lex2("onset", &[Ah, N, S, Eh, T], 0, 1),
        lex("onto", &[Ah, N, T, Oo], 0),
        lex("onward", &[Ah, N, W, Er, D], 0),
        lex("oo", &[Oo], 0),
        lex("ooh", &[Oo], 0),
        lex("ooo", &[Oo], 0),
        lex("oooo", &[Oo], 0),
        lex("oops", &[Oo, P, S], 0),
        lex("ooze", &[Oo, Z], 0),
        lex("opal", &[Oh, Uu, P, Schwa, L], 0),
        lex("opaque", &[Oh, Uu, P, Eh, Ee, K], 2),
        lex("open", &[Oh, Uu, P, Schwa, N], 0),
        lex("opera", &[Ah, P, Er, Schwa], 0),
        lex2("operate", &[Ah, P, Er, Eh, Ee, T], 0, 2),
        lex2("operation", &[Ah, P, Er, Eh, Ee, Sh, Schwa, N], 2, 0),
        lex2("operator", &[Ah, P, Er, Eh, Ee, T, Er], 0, 2),
        lex("opinion", &[Schwa, P, Ih, N, Y, Schwa, N], 1),
        lex("opponent", &[Schwa, P, Oh, Uu, N, Schwa, N, T], 1),
        lex2("opportunity", &[Ah, P, Er, T, Oo, N, Schwa, T, Ee], 2, 0),
        lex("oppose", &[Schwa, P, Oh, Uu, Z], 1),
        lex("opposite", &[Ah, P, Schwa, Z, Ih, T], 0),
        lex("opt", &[Ah, P, T], 0),
        lex("optic", &[Ah, P, T, Ih, K], 0),
        lex("optical", &[Ah, P, T, Ih, K, Schwa, L], 0),
        lex("optimal", &[Ah, P, T, Schwa, M, Schwa, L], 0),
        lex2("optimism", &[Ah, P, T, Schwa, M, Ih, Z, Schwa, M], 0, 2),
        lex("optimist", &[Ah, P, T, Schwa, M, Ih, S, T], 0),
        lex2("optimize", &[Ah, P, T, Schwa, M, Ah, Ee, Z], 0, 2),
        lex("option", &[Ah, P, Sh, Schwa, N], 0),
        lex("optional", &[Ah, P, Sh, Schwa, N, Schwa, L], 0),
        lex("or", &[Aw, R], 0),
        lex("oracle", &[Aw, R, Schwa, K, Schwa, L], 0),
        lex("oral", &[Aw, R, Schwa, L], 0),
        lex("orange", &[Aw, R, Ih, N, D, Zh], 0),
        lex("orbit", &[Aw, R, B, Ih, T], 0),
        lex("orchard", &[Aw, R, T, Sh, Er, D], 0),
        lex("orchestra", &[Aw, R, K, Schwa, S, T, R, Schwa], 0),
        lex("orchid", &[Aw, R, K, Ih, D], 0),
        lex("ordeal", &[Aw, R, D, Ee, L], 1),
        lex("order", &[Aw, R, D, Er], 0),
        lex2("ordinary", &[Aw, R, D, Schwa, N, Eh, R, Ee], 0, 2),
        lex("ore", &[Aw, R], 0),
        lex("organ", &[Aw, R, G, Schwa, N], 0),
        lex("organic", &[Aw, R, G, Ae, N, Ih, K], 1),
        lex2("organism", &[Aw, R, G, Schwa, N, Ih, Z, Schwa, M], 0, 2),
        lex2("organize", &[Aw, R, G, Schwa, N, Ah, Ee, Z], 0, 2),
        lex("orient", &[Aw, R, Ee, Schwa, N, T], 0),
        lex("origin", &[Aw, R, Schwa, D, Zh, Ih, N], 0),
        lex("original", &[Er, Ih, D, Zh, Schwa, N, Schwa, L], 1),
        lex("ornament", &[Aw, R, N, Schwa, M, Schwa, N, T], 0),
        lex("orphan", &[Aw, R, F, Schwa, N], 0),
        lex2("oscillate", &[Ah, S, Schwa, L, Eh, Ee, T], 0, 2),
        lex("other", &[Uh, Dh, Er], 0),
        lex2("otherwise", &[Uh, Dh, Er, W, Ah, Ee, Z], 0, 2),
        lex("otter", &[Ah, T, Er], 0),
        lex("ought", &[Aw, T], 0),
        lex("ounce", &[Ah, Oo, N, S], 0),
        lex("our", &[Ah, Oo, Er], 0),
        lex("ours", &[Ah, Oo, Er, Z], 0),
        lex2("ourselves", &[Ah, Oo, Er, S, Eh, L, V, Z], 3, 0),
        lex("out", &[Ah, Oo, T], 0),
        lex2("outcome", &[Ah, Oo, T, K, Uh, M], 0, 2),
        lex2("outdoor", &[Ah, Oo, T, D, Aw, R], 0, 2),
        lex("outer", &[Ah, Oo, T, Er], 0),
        lex2("outfit", &[Ah, Oo, T, F, Ih, T], 0, 2),
        lex2("outlaw", &[Ah, Oo, T, L, Aw], 0, 2),
        lex2("outlet", &[Ah, Oo, T, L, Eh, T], 0, 2),
        lex2("outline", &[Ah, Oo, T, L, Ah, Ee, N], 0, 2),
        lex2("outlook", &[Ah, Oo, T, L, Uu, K], 0, 2),
        lex2("output", &[Ah, Oo, T, P, Uu, T], 0, 2),
        lex2("outrage", &[Ah, Oo, T, R, Eh, Ee, D, Zh], 0, 2),
        lex2("outset", &[Ah, Oo, T, S, Eh, T], 0, 2),
        lex2("outside", &[Ah, Oo, T, S, Ah, Ee, D], 0, 2),
        lex("outta", &[Ah, Oo, T, Schwa], 0),
        lex("oval", &[Oh, Uu, V, Schwa, L], 0),
        lex("oven", &[Uh, V, Schwa, N], 0),
        lex("over", &[Oh, Uu, V, Er], 0),
        lex2("overall", &[Oh, Uu, V, Er, Aw, L], 3, 0),
        lex2("overcoat", &[Oh, Uu, V, Er, K, Oh, Uu, T], 0, 3),
        lex2("overhead", &[Oh, Uu, V, Er, H, Eh, D], 3, 0),
        lex2("overlap", &[Oh, Uu, V, Er, L, Ae, P], 3, 0),
        lex2("overlook", &[Oh, Uu, V, Er, L, Uu, K], 3, 0),
        lex2("overnight", &[Oh, Uu, V, Er, N, Ah, Ee, T], 3, 0),
        lex2("override", &[Oh, Uu, V, Er, R, Ah, Ee, D], 3, 0),
        lex2("overseas", &[Oh, Uu, V, Er, S, Ee, Z], 3, 0),
        lex2("overtone", &[Oh, Uu, V, Er, T, Oh, Uu, N], 0, 3),
        lex("overture", &[Oh, Uu, V, Er, T, Sh, Er], 0),
        lex2("overwhelm", &[Oh, Uu, V, Er, W, Eh, L, M], 3, 0),
        lex("owe", &[Oh, Uu], 0),
        lex("owen", &[Oh, Uu, Schwa, N], 0),
        lex("owl", &[Ah, Oo, L], 0),
        lex("own", &[Oh, Uu, N], 0),
        lex("owner", &[Oh, Uu, N, Er], 0),
        lex("ox", &[Ah, K, S], 0),
        lex("oxygen", &[Ah, K, S, Schwa, D, Zh, Schwa, N], 0),
        lex("oyster", &[Aw, Ee, S, T, Er], 0),
        lex2("ozone", &[Oh, Uu, Z, Oh, Uu, N], 0, 2),
    ];

    const LEX_P: &[LexEntry] = &[
        lex("pace", &[P, Eh, Ee, S], 0),
        lex("pacific", &[P, Schwa, S, Ih, F, Ih, K], 1),
        lex("pack", &[P, Ae, K], 0),
        lex("package", &[P, Ae, K, Ih, D, Zh], 0),
        lex("packet", &[P, Ae, K, Ih, T], 0),
        lex("pact", &[P, Ae, K, T], 0),
        lex("pad", &[P, Ae, D], 0),
        lex("paddle", &[P, Ae, D, Schwa, L], 0),
        lex("page", &[P, Eh, Ee, D, Zh], 0),
        lex("paid", &[P, Eh, Ee, D], 0),
        lex("pail", &[P, Eh, Ee, L], 0),
        lex("pain", &[P, Eh, Ee, N], 0),
        lex("painful", &[P, Eh, Ee, N, F, Schwa, L], 0),
        lex("paint", &[P, Eh, Ee, N, T], 0),
        lex("painter", &[P, Eh, Ee, N, T, Er], 0),
        lex("painting", &[P, Eh, Ee, N, T, Ih, Ng], 0),
        lex("pair", &[P, Eh, R], 0),
        lex("pal", &[P, Ae, L], 0),
        lex("palace", &[P, Ae, L, Ih, S], 0),
        lex("palatal", &[P, Ae, L, Schwa, T, Schwa, L], 0),
        lex("palate", &[P, Ae, L, Schwa, T], 0),
        lex("pale", &[P, Eh, Ee, L], 0),
        lex("palette", &[P, Ae, L, Ih, T], 0),
        lex("palm", &[P, Ah, M], 0),
        lex("pan", &[P, Ae, N], 0),
        lex2("pancake", &[P, Ae, N, K, Eh, Ee, K], 0, 1),
        lex("panda", &[P, Ae, N, D, Schwa], 0),
        lex("panel", &[P, Ae, N, Schwa, L], 0),
        lex("panic", &[P, Ae, N, Ih, K], 0),
        lex2("panorama", &[P, Ae, N, Er, Ae, M, Schwa], 2, 0),
        lex("panther", &[P, Ae, N, Th, Er], 0),
        lex("pantry", &[P, Ae, N, T, R, Ee], 0),
        lex("pants", &[P, Ae, N, T, S], 0),
        lex("papa", &[P, Ah, P, Schwa], 0),
        lex("paper", &[P, Eh, Ee, P, Er], 0),
        lex("par", &[P, Ah, R], 0),
        lex("parade", &[P, Er, Eh, Ee, D], 1),
        lex2("paradigm", &[P, Eh, R, Schwa, D, Ah, Ee, M], 0, 2),
        lex2("paradise", &[P, Eh, R, Schwa, D, Ah, Ee, S], 0, 2),
        lex2("paradox", &[P, Eh, R, Schwa, D, Ah, K, S], 0, 2),
        lex2("paragraph", &[P, Eh, R, Schwa, G, R, Ae, F], 0, 2),
        lex2("parallel", &[P, Eh, R, Schwa, L, Eh, L], 0, 2),
        lex2("paralyze", &[P, Eh, R, Schwa, L, Ah, Ee, Z], 0, 2),
        lex("parameter", &[P, Er, Ae, M, Schwa, T, Er], 1),
        lex("parcel", &[P, Ah, R, S, Schwa, L], 0),
        lex("pardon", &[P, Ah, R, D, Schwa, N], 0),
        lex("parent", &[P, Eh, R, Schwa, N, T], 0),
        lex("paris", &[P, Eh, R, Ih, S], 0),
        lex("parish", &[P, Eh, R, Ih, Sh], 0),
        lex("park", &[P, Ah, R, K], 0),
        lex("parliament", &[P, Ah, R, L, Schwa, M, Schwa, N, T], 0),
        lex("parlor", &[P, Ah, R, L, Er], 0),
        lex("parrot", &[P, Eh, R, Schwa, T], 0),
        lex("parse", &[P, Ah, R, S], 0),
        lex("parser", &[P, Ah, R, S, Er], 0),
        lex("part", &[P, Ah, R, T], 0),
        lex("partial", &[P, Ah, R, Sh, Schwa, L], 0),
        lex(
            "participant",
            &[P, Ah, R, T, Ih, S, Schwa, P, Schwa, N, T],
            1,
        ),
        lex2(
            "participate",
            &[P, Ah, R, T, Ih, S, Schwa, P, Eh, Ee, T],
            1,
            3,
        ),
        lex("particle", &[P, Ah, R, T, Ih, K, Schwa, L], 0),
        lex("particular", &[P, Er, T, Ih, K, Y, Schwa, L, Er], 1),
        lex("partly", &[P, Ah, R, T, L, Ee], 0),
        lex("partner", &[P, Ah, R, T, N, Er], 0),
        lex("party", &[P, Ah, R, T, Ee], 0),
        lex("pass", &[P, Ae, S], 0),
        lex("passage", &[P, Ae, S, Ih, D, Zh], 0),
        lex("passenger", &[P, Ae, S, Schwa, N, D, Zh, Er], 0),
        lex("passion", &[P, Ae, Sh, Schwa, N], 0),
        lex("passive", &[P, Ae, S, Ih, V], 0),
        lex2("passport", &[P, Ae, S, P, Aw, R, T], 0, 1),
        lex2("password", &[P, Ae, S, W, Er, D], 0, 1),
        lex("past", &[P, Ae, S, T], 0),
        lex("pasta", &[P, Ah, S, T, Schwa], 0),
        lex("paste", &[P, Eh, Ee, S, T], 0),
        lex("pastel", &[P, Ae, S, T, Eh, L], 1),
        lex("pastor", &[P, Ae, S, T, Er], 0),
        lex("pastry", &[P, Eh, Ee, S, T, R, Ee], 0),
        lex("pasture", &[P, Ae, S, T, Sh, Er], 0),
        lex("pat", &[P, Ae, T], 0),
        lex("patch", &[P, Ae, T, Sh], 0),
        lex("patent", &[P, Ae, T, Schwa, N, T], 0),
        lex("path", &[P, Ae, Th], 0),
        lex2("pathway", &[P, Ae, Th, W, Eh, Ee], 0, 1),
        lex("patience", &[P, Eh, Ee, Sh, Schwa, N, S], 0),
        lex("patient", &[P, Eh, Ee, Sh, Schwa, N, T], 0),
        lex("patio", &[P, Ae, T, Ee, Oh, Uu], 0),
        lex2("patriarch", &[P, Eh, Ee, T, R, Ee, Ah, R, K], 0, 3),
        lex("patricia", &[P, Schwa, T, R, Ih, Sh, Schwa], 1),
        lex("patriot", &[P, Eh, Ee, T, R, Ee, Schwa, T], 0),
        lex("patrol", &[P, Schwa, T, R, Oh, Uu, L], 1),
        lex("patron", &[P, Eh, Ee, T, R, Schwa, N], 0),
        lex("pattern", &[P, Ae, T, Er, N], 0),
        lex("paul", &[P, Aw, L], 0),
        lex("pause", &[P, Aw, Z], 0),
        lex("pave", &[P, Eh, Ee, V], 0),
        lex("pavement", &[P, Eh, Ee, V, M, Schwa, N, T], 0),
        lex("pavilion", &[P, Schwa, V, Ih, L, Y, Schwa, N], 1),
        lex("paw", &[P, Aw], 0),
        lex("pawn", &[P, Aw, N], 0),
        lex("pay", &[P, Eh, Ee], 0),
        lex("payment", &[P, Eh, Ee, M, Schwa, N, T], 0),
        lex("pea", &[P, Ee], 0),
        lex("peace", &[P, Ee, S], 0),
        lex("peaceful", &[P, Ee, S, F, Schwa, L], 0),
        lex("peach", &[P, Ee, T, Sh], 0),
        lex2("peacock", &[P, Ee, K, Ah, K], 0, 1),
        lex("peak", &[P, Ee, K], 0),
        lex2("peanut", &[P, Ee, N, Uh, T], 0, 1),
        lex("pear", &[P, Eh, R], 0),
        lex("pearl", &[P, Er, L], 0),
        lex("peasant", &[P, Eh, Z, Schwa, N, T], 0),
        lex("pebble", &[P, Eh, B, Schwa, L], 0),
        lex("peculiar", &[P, Ih, K, Y, Oo, L, Y, Er], 1),
        lex("pedal", &[P, Eh, D, Schwa, L], 0),
        lex("pedestrian", &[P, Schwa, D, Eh, S, T, R, Ee, Schwa, N], 1),
        lex("peek", &[P, Ee, K], 0),
        lex("peel", &[P, Ee, L], 0),
        lex("peer", &[P, Ih, R], 0),
        lex("peg", &[P, Eh, G], 0),
        lex("pelican", &[P, Eh, L, Ih, K, Schwa, N], 0),
        lex("pellet", &[P, Eh, L, Ih, T], 0),
        lex("pen", &[P, Eh, N], 0),
        lex("penalty", &[P, Eh, N, Schwa, L, T, Ee], 0),
        lex("pencil", &[P, Eh, N, S, Schwa, L], 0),
        lex("pendant", &[P, Eh, N, D, Schwa, N, T], 0),
        lex("pending", &[P, Eh, N, D, Ih, Ng], 0),
        lex("pendulum", &[P, Eh, N, D, Zh, Schwa, L, Schwa, M], 0),
        lex2("penetrate", &[P, Eh, N, Schwa, T, R, Eh, Ee, T], 0, 2),
        lex("penguin", &[P, Eh, Ng, G, W, Ih, N], 0),
        lex("peninsula", &[P, Schwa, N, Ih, N, S, Schwa, L, Schwa], 1),
        lex("penny", &[P, Eh, N, Ee], 0),
        lex("pension", &[P, Eh, N, Sh, Schwa, N], 0),
        lex2("pentagon", &[P, Eh, N, T, Schwa, G, Ah, N], 0, 2),
        lex("people", &[P, Ee, P, Schwa, L], 0),
        lex("pepper", &[P, Eh, P, Er], 0),
        lex("per", &[P, Er], 0),
        lex("perceive", &[P, Er, S, Ee, V], 1),
        lex("percent", &[P, Er, S, Eh, N, T], 1),
        lex("percentage", &[P, Er, S, Eh, N, T, Ih, D, Zh], 1),
        lex("perception", &[P, Er, S, Eh, P, Sh, Schwa, N], 1),
        lex("perch", &[P, Er, T, Sh], 0),
        lex("percussion", &[P, Er, K, Uh, Sh, Schwa, N], 1),
        lex("perfect", &[P, Er, F, Ih, K, T], 0),
        lex("perform", &[P, Er, F, Aw, R, M], 1),
        lex("performance", &[P, Er, F, Aw, R, M, Schwa, N, S], 1),
        lex2("perfume", &[P, Er, F, Y, Oo, M], 0, 1),
        lex("perhaps", &[P, Er, H, Ae, P, S], 1),
        lex("peril", &[P, Eh, R, Schwa, L], 0),
        lex("perimeter", &[P, Er, Ih, M, Schwa, T, Er], 1),
        lex("period", &[P, Ih, R, Ee, Schwa, D], 0),
        lex2("periodic", &[P, Ih, R, Ee, Ah, D, Ih, K], 2, 0),
        lex("peripheral", &[P, Er, Ih, F, Er, Schwa, L], 1),
        lex("perish", &[P, Eh, R, Ih, Sh], 0),
        lex("permanent", &[P, Er, M, Schwa, N, Schwa, N, T], 0),
        lex("permission", &[P, Er, M, Ih, Sh, Schwa, N], 1),
        lex("permit", &[P, Er, M, Ih, T], 1),
        lex("perpetual", &[P, Er, P, Eh, T, Sh, Oo, Schwa, L], 1),
        lex("persist", &[P, Er, S, Ih, S, T], 1),
        lex("person", &[P, Er, S, Schwa, N], 0),
        lex("personal", &[P, Er, S, Schwa, N, Schwa, L], 0),
        lex2(
            "personality",
            &[P, Er, S, Schwa, N, Ae, L, Schwa, T, Ee],
            2,
            0,
        ),
        lex2("personnel", &[P, Er, S, Schwa, N, Eh, L], 2, 0),
        lex("perspective", &[P, Er, S, P, Eh, K, T, Ih, V], 1),
        lex("persuade", &[P, Er, S, W, Eh, Ee, D], 1),
        lex("pertain", &[P, Er, T, Eh, Ee, N], 1),
        lex("pest", &[P, Eh, S, T], 0),
        lex("pet", &[P, Eh, T], 0),
        lex("petal", &[P, Eh, T, Schwa, L], 0),
        lex("peter", &[P, Ee, T, Er], 0),
        lex("petition", &[P, Schwa, T, Ih, Sh, Schwa, N], 1),
        lex("petrol", &[P, Eh, T, R, Schwa, L], 0),
        lex("petroleum", &[P, Schwa, T, R, Oh, Uu, L, Ee, Schwa, M], 1),
        lex("petty", &[P, Eh, T, Ee], 0),
        lex("phantom", &[F, Ae, N, T, Schwa, M], 0),
        lex("pharmacy", &[F, Ah, R, M, Schwa, S, Ee], 0),
        lex("pharyngeal", &[F, Er, Ih, N, D, Zh, Ee, Schwa, L], 1),
        lex("pharynx", &[F, Eh, R, Ih, Ng, K, S], 0),
        lex("phase", &[F, Eh, Ee, Z], 0),
        lex2("phenomenon", &[F, Schwa, N, Ah, M, Schwa, N, Ah, N], 1, 3),
        lex("philosophy", &[F, Schwa, L, Ah, S, Schwa, F, Ee], 1),
        lex("phonation", &[F, Oh, Uu, N, Eh, Ee, Sh, Schwa, N], 2),
        lex("phone", &[F, Oh, Uu, N], 0),
        lex2("phoneme", &[F, Oh, Uu, N, Ee, M], 0, 2),
        lex("phonetic", &[F, Schwa, N, Eh, T, Ih, K], 1),
        lex("phonetics", &[F, Schwa, N, Eh, T, Ih, K, S], 1),
        lex("photo", &[F, Oh, Uu, T, Oh, Uu], 0),
        lex2("photograph", &[F, Oh, Uu, T, Schwa, G, R, Ae, F], 0, 3),
        lex("photography", &[F, Schwa, T, Ah, G, R, Schwa, F, Ee], 1),
        lex2("photon", &[F, Oh, Uu, T, Ah, N], 0, 2),
        lex("phrase", &[F, R, Eh, Ee, Z], 0),
        lex("phrases", &[F, R, Eh, Ee, Z, Ih, Z], 0),
        lex("phrasing", &[F, R, Eh, Ee, Z, Ih, Ng], 0),
        lex("physical", &[F, Ih, Z, Ih, K, Schwa, L], 0),
        lex("physician", &[F, Schwa, Z, Ih, Sh, Schwa, N], 1),
        lex("physicist", &[F, Ih, Z, Ih, S, Ih, S, T], 0),
        lex("physics", &[F, Ih, Z, Ih, K, S], 0),
        lex("physique", &[F, Ih, Z, Ee, K], 1),
        lex("piano", &[P, Ee, Ae, N, Oh, Uu], 1),
        lex("pick", &[P, Ih, K], 0),
        lex("pickle", &[P, Ih, K, Schwa, L], 0),
        lex2("pickup", &[P, Ih, K, Uh, P], 0, 1),
        lex("picnic", &[P, Ih, K, N, Ih, K], 0),
        lex("picture", &[P, Ih, K, T, Sh, Er], 0),
        lex("pie", &[P, Ah, Ee], 0),
        lex("piece", &[P, Ee, S], 0),
        lex("pier", &[P, Ih, R], 0),
        lex("pierce", &[P, Ih, R, S], 0),
        lex("pig", &[P, Ih, G], 0),
        lex("pigeon", &[P, Ih, D, Zh, Schwa, N], 0),
        lex("pigment", &[P, Ih, G, M, Schwa, N, T], 0),
        lex("pike", &[P, Ah, Ee, K], 0),
        lex("pile", &[P, Ah, Ee, L], 0),
        lex("pilgrim", &[P, Ih, L, G, R, Ih, M], 0),
        lex("pill", &[P, Ih, L], 0),
        lex("pillar", &[P, Ih, L, Er], 0),
        lex("pillow", &[P, Ih, L, Oh, Uu], 0),
        lex("pilot", &[P, Ah, Ee, L, Schwa, T], 0),
        lex("pin", &[P, Ih, N], 0),
        lex("pinch", &[P, Ih, N, T, Sh], 0),
        lex("pine", &[P, Ah, Ee, N], 0),
        lex2("pineapple", &[P, Ah, Ee, N, Ae, P, Schwa, L], 0, 2),
        lex("pink", &[P, Ih, Ng, K], 0),
        lex("pinnacle", &[P, Ih, N, Schwa, K, Schwa, L], 0),
        lex("pint", &[P, Ah, Ee, N, T], 0),
        lex2("pioneer", &[P, Ah, Ee, Schwa, N, Ih, R], 3, 0),
        lex("pious", &[P, Ah, Ee, Schwa, S], 0),
        lex("pipe", &[P, Ah, Ee, P], 0),
        lex2("pipeline", &[P, Ah, Ee, P, L, Ah, Ee, N], 0, 2),
        lex("pirate", &[P, Ah, Ee, R, Schwa, T], 0),
        lex("pistol", &[P, Ih, S, T, Schwa, L], 0),
        lex("piston", &[P, Ih, S, T, Schwa, N], 0),
        lex("pit", &[P, Ih, T], 0),
        lex("pitch", &[P, Ih, T, Sh], 0),
        lex("pitcher", &[P, Ih, T, Sh, Er], 0),
        lex("pity", &[P, Ih, T, Ee], 0),
        lex("pivot", &[P, Ih, V, Schwa, T], 0),
        lex("pixel", &[P, Ih, K, S, Schwa, L], 0),
        lex("pizza", &[P, Ee, T, S, Schwa], 0),
        lex("place", &[P, L, Eh, Ee, S], 0),
        lex("plague", &[P, L, Eh, Ee, G], 0),
        lex("plain", &[P, L, Eh, Ee, N], 0),
        lex("plan", &[P, L, Ae, N], 0),
        lex("planet", &[P, L, Ae, N, Ih, T], 0),
        lex("plank", &[P, L, Ae, Ng, K], 0),
        lex("plant", &[P, L, Ae, N, T], 0),
        lex("plaque", &[P, L, Ae, K], 0),
        lex("plasma", &[P, L, Ae, Z, M, Schwa], 0),
        lex("plaster", &[P, L, Ae, S, T, Er], 0),
        lex("plastic", &[P, L, Ae, S, T, Ih, K], 0),
        lex("plate", &[P, L, Eh, Ee, T], 0),
        lex("plateau", &[P, L, Ae, T, Oh, Uu], 1),
        lex2("platform", &[P, L, Ae, T, F, Aw, R, M], 0, 1),
        lex("platinum", &[P, L, Ae, T, Schwa, N, Schwa, M], 0),
        lex("plausible", &[P, L, Aw, Z, Schwa, B, Schwa, L], 0),
        lex("play", &[P, L, Eh, Ee], 0),
        lex("player", &[P, L, Eh, Ee, Er], 0),
        lex2("playground", &[P, L, Eh, Ee, G, R, Ah, Oo, N, D], 0, 2),
        lex("plaza", &[P, L, Ah, Z, Schwa], 0),
        lex("plea", &[P, L, Ee], 0),
        lex("plead", &[P, L, Ee, D], 0),
        lex("pleasant", &[P, L, Eh, Z, Schwa, N, T], 0),
        lex("please", &[P, L, Ee, Z], 0),
        lex("pleasure", &[P, L, Eh, Zh, Er], 0),
        lex("pledge", &[P, L, Eh, D, Zh], 0),
        lex("plenty", &[P, L, Eh, N, T, Ee], 0),
        lex("pliers", &[P, L, Ah, Ee, Er, Z], 0),
        lex("plight", &[P, L, Ah, Ee, T], 0),
        lex("plosive", &[P, L, Oh, Uu, S, Ih, V], 0),
        lex("plot", &[P, L, Ah, T], 0),
        lex("plough", &[P, L, Ah, Oo], 0),
        lex("plow", &[P, L, Ah, Oo], 0),
        lex("pluck", &[P, L, Uh, K], 0),
        lex("plug", &[P, L, Uh, G], 0),
        lex2("plugin", &[P, L, Uh, G, Ih, N], 0, 1),
        lex("plum", &[P, L, Uh, M], 0),
        lex("plumb", &[P, L, Uh, M], 0),
        lex("plumber", &[P, L, Uh, M, Er], 0),
        lex("plume", &[P, L, Oo, M], 0),
        lex("plump", &[P, L, Uh, M, P], 0),
        lex("plunge", &[P, L, Uh, N, D, Zh], 0),
        lex("plural", &[P, L, Uu, R, Schwa, L], 0),
        lex("plus", &[P, L, Uh, S], 0),
        lex("plush", &[P, L, Uh, Sh], 0),
        lex("pneumonia", &[N, Oo, M, Oh, Uu, N, Y, Schwa], 1),
        lex("pocket", &[P, Ah, K, Ih, T], 0),
        lex("pod", &[P, Ah, D], 0),
        lex2("podcast", &[P, Ah, D, K, Ae, S, T], 0, 1),
        lex2("podcasts", &[P, Ah, D, K, Ae, S, T, S], 0, 1),
        lex("poem", &[P, Oh, Uu, Schwa, M], 0),
        lex("poet", &[P, Oh, Uu, Schwa, T], 0),
        lex("poetic", &[P, Oh, Uu, Eh, T, Ih, K], 2),
        lex("poetry", &[P, Oh, Uu, Schwa, T, R, Ee], 0),
        lex("point", &[P, Aw, Ee, N, T], 0),
        lex("poise", &[P, Aw, Ee, Z], 0),
        lex("poised", &[P, Aw, Ee, Z, D], 0),
        lex("poison", &[P, Aw, Ee, Z, Schwa, N], 0),
        lex("poke", &[P, Oh, Uu, K], 0),
        lex("polar", &[P, Oh, Uu, L, Er], 0),
        lex("pole", &[P, Oh, Uu, L], 0),
        lex("police", &[P, Schwa, L, Ee, S], 1),
        lex("policy", &[P, Ah, L, Schwa, S, Ee], 0),
        lex("polish", &[P, Ah, L, Ih, Sh], 0),
        lex("polite", &[P, Schwa, L, Ah, Ee, T], 1),
        lex("political", &[P, Schwa, L, Ih, T, Ih, K, Schwa, L], 1),
        lex("politics", &[P, Ah, L, Schwa, T, Ih, K, S], 0),
        lex("poll", &[P, Oh, Uu, L], 0),
        lex("pollen", &[P, Ah, L, Schwa, N], 0),
        lex("pollute", &[P, Schwa, L, Oo, T], 1),
        lex("pollution", &[P, Schwa, L, Oo, Sh, Schwa, N], 1),
        lex("polo", &[P, Oh, Uu, L, Oh, Uu], 0),
        lex2("polygon", &[P, Ah, L, Ee, G, Ah, N], 0, 2),
        lex("polymer", &[P, Ah, L, Schwa, M, Er], 0),
        lex("pond", &[P, Ah, N, D], 0),
        lex("ponder", &[P, Ah, N, D, Er], 0),
        lex("pony", &[P, Oh, Uu, N, Ee], 0),
        lex("pool", &[P, Oo, L], 0),
        lex("poor", &[P, Uu, R], 0),
        lex("pop", &[P, Ah, P], 0),
        lex2("popcorn", &[P, Ah, P, K, Aw, R, N], 0, 1),
        lex("pope", &[P, Oh, Uu, P], 0),
        lex("popular", &[P, Ah, P, Y, Schwa, L, Er], 0),
        lex2(
            "population",
            &[P, Ah, P, Y, Schwa, L, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("porcelain", &[P, Aw, R, S, Schwa, L, Ih, N], 0),
        lex("porch", &[P, Aw, R, T, Sh], 0),
        lex("pore", &[P, Aw, R], 0),
        lex("pork", &[P, Aw, R, K], 0),
        lex("port", &[P, Aw, R, T], 0),
        lex("portable", &[P, Aw, R, T, Schwa, B, Schwa, L], 0),
        lex("portal", &[P, Aw, R, T, Schwa, L], 0),
        lex("porter", &[P, Aw, R, T, Er], 0),
        lex("portfolio", &[P, Aw, R, T, F, Oh, Uu, L, Ee, Oh, Uu], 1),
        lex("portion", &[P, Aw, R, Sh, Schwa, N], 0),
        lex("portrait", &[P, Aw, R, T, R, Ih, T], 0),
        lex("portray", &[P, Aw, R, T, R, Eh, Ee], 1),
        lex("pose", &[P, Oh, Uu, Z], 0),
        lex("position", &[P, Schwa, Z, Ih, Sh, Schwa, N], 1),
        lex("positive", &[P, Ah, Z, Schwa, T, Ih, V], 0),
        lex("possess", &[P, Schwa, Z, Eh, S], 1),
        lex2(
            "possibility",
            &[P, Ah, S, Schwa, B, Ih, L, Schwa, T, Ee],
            2,
            0,
        ),
        lex("possible", &[P, Ah, S, Schwa, B, Schwa, L], 0),
        lex("possibly", &[P, Ah, S, Schwa, B, L, Ee], 0),
        lex("post", &[P, Oh, Uu, S, T], 0),
        lex("postage", &[P, Oh, Uu, S, T, Ih, D, Zh], 0),
        lex("postal", &[P, Oh, Uu, S, T, Schwa, L], 0),
        lex("poster", &[P, Oh, Uu, S, T, Er], 0),
        lex("postpone", &[P, Oh, Uu, S, T, P, Oh, Uu, N], 2),
        lex("posture", &[P, Ah, S, T, Sh, Er], 0),
        lex("pot", &[P, Ah, T], 0),
        lex("potato", &[P, Schwa, T, Eh, Ee, T, Oh, Uu], 1),
        lex("potent", &[P, Oh, Uu, T, Schwa, N, T], 0),
        lex("potential", &[P, Schwa, T, Eh, N, Sh, Schwa, L], 1),
        lex("pottery", &[P, Ah, T, Er, Ee], 0),
        lex("pouch", &[P, Ah, Oo, T, Sh], 0),
        lex("poultry", &[P, Oh, Uu, L, T, R, Ee], 0),
        lex("pounce", &[P, Ah, Oo, N, S], 0),
        lex("pound", &[P, Ah, Oo, N, D], 0),
        lex("pour", &[P, Aw, R], 0),
        lex("poverty", &[P, Ah, V, Er, T, Ee], 0),
        lex("powder", &[P, Ah, Oo, D, Er], 0),
        lex("power", &[P, Ah, Oo, Er], 0),
        lex("powerful", &[P, Ah, Oo, Er, F, Schwa, L], 0),
        lex("practical", &[P, R, Ae, K, T, Ih, K, Schwa, L], 0),
        lex("practice", &[P, R, Ae, K, T, Ih, S], 0),
        lex("prairie", &[P, R, Eh, R, Ee], 0),
        lex("praise", &[P, R, Eh, Ee, Z], 0),
        lex("pray", &[P, R, Eh, Ee], 0),
        lex("prayer", &[P, R, Eh, R], 0),
        lex("preach", &[P, R, Ee, T, Sh], 0),
        lex("precaution", &[P, R, Ih, K, Aw, Sh, Schwa, N], 1),
        lex("precede", &[P, R, Ih, S, Ee, D], 1),
        lex("precious", &[P, R, Eh, Sh, Schwa, S], 0),
        lex("precise", &[P, R, Ih, S, Ah, Ee, S], 1),
        lex("precisely", &[P, R, Ih, S, Ah, Ee, S, L, Ee], 1),
        lex("precision", &[P, R, Ih, S, Ih, Zh, Schwa, N], 1),
        lex("predator", &[P, R, Eh, D, Schwa, T, Er], 0),
        lex("predict", &[P, R, Ih, D, Ih, K, T], 1),
        lex("preface", &[P, R, Eh, F, Ih, S], 0),
        lex("prefer", &[P, R, Ih, F, Er], 1),
        lex("preference", &[P, R, Eh, F, Er, Schwa, N, S], 0),
        lex2("prefix", &[P, R, Ee, F, Ih, K, S], 0, 1),
        lex("pregnant", &[P, R, Eh, G, N, Schwa, N, T], 0),
        lex("prejudice", &[P, R, Eh, D, Zh, Schwa, D, Ih, S], 0),
        lex2(
            "preliminary",
            &[P, R, Ih, L, Ih, M, Schwa, N, Eh, R, Ee],
            1,
            3,
        ),
        lex2("prelude", &[P, R, Eh, L, Y, Oo, D], 0, 1),
        lex("premier", &[P, R, Ih, M, Ih, R], 1),
        lex("premiere", &[P, R, Ih, M, Ih, R], 1),
        lex("premise", &[P, R, Eh, M, Ih, S], 0),
        lex("premium", &[P, R, Ee, M, Ee, Schwa, M], 0),
        lex("prepare", &[P, R, Ih, P, Eh, R], 1),
        lex("prescribe", &[P, R, Ih, S, K, R, Ah, Ee, B], 1),
        lex("presence", &[P, R, Eh, Z, Schwa, N, S], 0),
        lex("present", &[P, R, Eh, Z, Schwa, N, T], 0),
        lex2(
            "presentation",
            &[P, R, Eh, Z, Schwa, N, T, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("presenter", &[P, R, Ih, Z, Eh, N, T, Er], 1),
        lex("preserve", &[P, R, Ih, Z, Er, V], 1),
        lex2("preset", &[P, R, Ee, S, Eh, T], 0, 1),
        lex("preside", &[P, R, Ih, Z, Ah, Ee, D], 1),
        lex("president", &[P, R, Eh, Z, Schwa, D, Schwa, N, T], 0),
        lex("press", &[P, R, Eh, S], 0),
        lex("pressed", &[P, R, Eh, S, T], 0),
        lex("pressure", &[P, R, Eh, Sh, Er], 0),
        lex("prestige", &[P, R, Eh, S, T, Ee, Zh], 1),
        lex("presume", &[P, R, Ih, Z, Oo, M], 1),
        lex("pretend", &[P, R, Ih, T, Eh, N, D], 1),
        lex("pretty", &[P, R, Ih, T, Ee], 0),
        lex("prevail", &[P, R, Ih, V, Eh, Ee, L], 1),
        lex("prevent", &[P, R, Ih, V, Eh, N, T], 1),
        lex2("preview", &[P, R, Ee, V, Y, Oo], 0, 1),
        lex("previous", &[P, R, Ee, V, Ee, Schwa, S], 0),
        lex("prey", &[P, R, Eh, Ee], 0),
        lex("price", &[P, R, Ah, Ee, S], 0),
        lex("pride", &[P, R, Ah, Ee, D], 0),
        lex("priest", &[P, R, Ee, S, T], 0),
        lex("primarily", &[P, R, Ah, Ee, M, Eh, R, Schwa, L, Ee], 2),
        lex2("primary", &[P, R, Ah, Ee, M, Eh, R, Ee], 0, 2),
        lex("prime", &[P, R, Ah, Ee, M], 0),
        lex("primitive", &[P, R, Ih, M, Schwa, T, Ih, V], 0),
        lex("prince", &[P, R, Ih, N, S], 0),
        lex("princess", &[P, R, Ih, N, S, Eh, S], 0),
        lex("principal", &[P, R, Ih, N, S, Schwa, P, Schwa, L], 0),
        lex("principle", &[P, R, Ih, N, S, Schwa, P, Schwa, L], 0),
        lex("print", &[P, R, Ih, N, T], 0),
        lex("printer", &[P, R, Ih, N, T, Er], 0),
        lex("prior", &[P, R, Ah, Ee, Er], 0),
        lex("priority", &[P, R, Ah, Ee, Aw, R, Schwa, T, Ee], 2),
        lex("prism", &[P, R, Ih, Z, Schwa, M], 0),
        lex("prison", &[P, R, Ih, Z, Schwa, N], 0),
        lex("prisoner", &[P, R, Ih, Z, Schwa, N, Er], 0),
        lex("privacy", &[P, R, Ah, Ee, V, Schwa, S, Ee], 0),
        lex("private", &[P, R, Ah, Ee, V, Schwa, T], 0),
        lex("privilege", &[P, R, Ih, V, Schwa, L, Ih, D, Zh], 0),
        lex("prize", &[P, R, Ah, Ee, Z], 0),
        lex2(
            "probability",
            &[P, R, Ah, B, Schwa, B, Ih, L, Schwa, T, Ee],
            2,
            0,
        ),
        lex("probable", &[P, R, Ah, B, Schwa, B, Schwa, L], 0),
        lex("probably", &[P, R, Ah, B, Schwa, B, L, Ee], 0),
        lex("probe", &[P, R, Oh, Uu, B], 0),
        lex("problem", &[P, R, Ah, B, L, Schwa, M], 0),
        lex("procedure", &[P, R, Schwa, S, Ee, D, Zh, Er], 1),
        lex("proceed", &[P, R, Schwa, S, Ee, D], 1),
        lex("process", &[P, R, Ah, S, Eh, S], 0),
        lex("processor", &[P, R, Ah, S, Eh, S, Er], 0),
        lex("proclaim", &[P, R, Oh, Uu, K, L, Eh, Ee, M], 2),
        lex("produce", &[P, R, Schwa, D, Oo, S], 1),
        lex("producer", &[P, R, Schwa, D, Oo, S, Er], 1),
        lex("product", &[P, R, Ah, D, Uh, K, T], 0),
        lex("production", &[P, R, Schwa, D, Uh, K, Sh, Schwa, N], 1),
        lex("profession", &[P, R, Schwa, F, Eh, Sh, Schwa, N], 1),
        lex(
            "professional",
            &[P, R, Schwa, F, Eh, Sh, Schwa, N, Schwa, L],
            1,
        ),
        lex("professor", &[P, R, Schwa, F, Eh, S, Er], 1),
        lex2("profile", &[P, R, Oh, Uu, F, Ah, Ee, L], 0, 2),
        lex("profit", &[P, R, Ah, F, Ih, T], 0),
        lex("profound", &[P, R, Schwa, F, Ah, Oo, N, D], 1),
        lex("program", &[P, R, Oh, Uu, G, R, Ae, M], 0),
        lex("progress", &[P, R, Ah, G, R, Eh, S], 0),
        lex("prohibit", &[P, R, Oh, Uu, H, Ih, B, Ih, T], 2),
        lex("project", &[P, R, Ah, D, Zh, Eh, K, T], 0),
        lex("projection", &[P, R, Schwa, D, Zh, Eh, K, Sh, Schwa, N], 1),
        lex2("prologue", &[P, R, Oh, Uu, L, Aw, G], 0, 2),
        lex("prominent", &[P, R, Ah, M, Schwa, N, Schwa, N, T], 0),
        lex("promise", &[P, R, Ah, M, Ih, S], 0),
        lex("promote", &[P, R, Schwa, M, Oh, Uu, T], 1),
        lex("prompt", &[P, R, Ah, M, P, T], 0),
        lex("prone", &[P, R, Oh, Uu, N], 0),
        lex("pronounce", &[P, R, Schwa, N, Ah, Oo, N, S], 1),
        lex2(
            "pronunciation",
            &[P, R, Schwa, N, Uh, N, S, Ee, Eh, Ee, Sh, Schwa, N],
            3,
            1,
        ),
        lex("proof", &[P, R, Oo, F], 0),
        lex("prop", &[P, R, Ah, P], 0),
        lex2(
            "propaganda",
            &[P, R, Ah, P, Schwa, G, Ae, N, D, Schwa],
            2,
            0,
        ),
        lex2("propagate", &[P, R, Ah, P, Schwa, G, Eh, Ee, T], 0, 2),
        lex("propel", &[P, R, Schwa, P, Eh, L], 1),
        lex("proper", &[P, R, Ah, P, Er], 0),
        lex("property", &[P, R, Ah, P, Er, T, Ee], 0),
        lex("prophecy", &[P, R, Ah, F, Schwa, S, Ee], 0),
        lex("prophet", &[P, R, Ah, F, Ih, T], 0),
        lex("proportion", &[P, R, Schwa, P, Aw, R, Sh, Schwa, N], 1),
        lex("proposal", &[P, R, Schwa, P, Oh, Uu, Z, Schwa, L], 1),
        lex("propose", &[P, R, Schwa, P, Oh, Uu, Z], 1),
        lex("prose", &[P, R, Oh, Uu, Z], 0),
        lex("prosody", &[P, R, Ah, S, Schwa, D, Ee], 0),
        lex("prospect", &[P, R, Ah, S, P, Eh, K, T], 0),
        lex("prosper", &[P, R, Ah, S, P, Er], 0),
        lex("protect", &[P, R, Schwa, T, Eh, K, T], 1),
        lex2("protein", &[P, R, Oh, Uu, T, Ee, N], 0, 2),
        lex("protest", &[P, R, Oh, Uu, T, Eh, S, T], 0),
        lex2("protocol", &[P, R, Oh, Uu, T, Schwa, K, Aw, L], 0, 3),
        lex2("proton", &[P, R, Oh, Uu, T, Ah, N], 0, 2),
        lex2("prototype", &[P, R, Oh, Uu, T, Schwa, T, Ah, Ee, P], 0, 3),
        lex("proud", &[P, R, Ah, Oo, D], 0),
        lex("prove", &[P, R, Oo, V], 0),
        lex("proven", &[P, R, Oo, V, Schwa, N], 0),
        lex2("proverb", &[P, R, Ah, V, Er, B], 0, 1),
        lex("provide", &[P, R, Schwa, V, Ah, Ee, D], 1),
        lex("province", &[P, R, Ah, V, Ih, N, S], 0),
        lex("provision", &[P, R, Schwa, V, Ih, Zh, Schwa, N], 1),
        lex("provoke", &[P, R, Schwa, V, Oh, Uu, K], 1),
        lex("prow", &[P, R, Ah, Oo], 0),
        lex("prowl", &[P, R, Ah, Oo, L], 0),
        lex("proximity", &[P, R, Ah, K, S, Ih, M, Schwa, T, Ee], 1),
        lex("proxy", &[P, R, Ah, K, S, Ee], 0),
        lex("prudent", &[P, R, Oo, D, Schwa, N, T], 0),
        lex("prune", &[P, R, Oo, N], 0),
        lex("psalm", &[S, Ah, M], 0),
        lex("pseudo", &[S, Oo, D, Oh, Uu], 0),
        lex("psych", &[S, Ah, Ee, K], 0),
        lex("psyche", &[S, Ah, Ee, K, Ee], 0),
        lex("psychic", &[S, Ah, Ee, K, Ih, K], 0),
        lex2(
            "psychological",
            &[S, Ah, Ee, K, Schwa, L, Ah, D, Zh, Ih, K, Schwa, L],
            3,
            0,
        ),
        lex2("psychology", &[S, Ah, Ee, K, Ah, L, Schwa, D, Zh, Ee], 2, 0),
        lex("pub", &[P, Uh, B], 0),
        lex("public", &[P, Uh, B, L, Ih, K], 0),
        lex2(
            "publication",
            &[P, Uh, B, L, Schwa, K, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("publicity", &[P, Uh, B, L, Ih, S, Schwa, T, Ee], 1),
        lex("publish", &[P, Uh, B, L, Ih, Sh], 0),
        lex("pudding", &[P, Uu, D, Ih, Ng], 0),
        lex("puddle", &[P, Uh, D, Schwa, L], 0),
        lex("puff", &[P, Uh, F], 0),
        lex("pull", &[P, Uu, L], 0),
        lex("pulley", &[P, Uu, L, Ee], 0),
        lex("pulp", &[P, Uh, L, P], 0),
        lex("pulse", &[P, Uh, L, S], 0),
        lex("pump", &[P, Uh, M, P], 0),
        lex("pumpkin", &[P, Uh, M, P, K, Ih, N], 0),
        lex("pun", &[P, Uh, N], 0),
        lex("punch", &[P, Uh, N, T, Sh], 0),
        lex("punctual", &[P, Uh, Ng, K, T, Sh, Oo, Schwa, L], 0),
        lex2(
            "punctuation",
            &[P, Uh, Ng, K, T, Sh, Oo, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("punish", &[P, Uh, N, Ih, Sh], 0),
        lex("pupil", &[P, Y, Oo, P, Schwa, L], 0),
        lex("puppet", &[P, Uh, P, Ih, T], 0),
        lex("puppy", &[P, Uh, P, Ee], 0),
        lex("purchase", &[P, Er, T, Sh, Ih, S], 0),
        lex("pure", &[P, Y, Uu, R], 0),
        lex("purely", &[P, Y, Uu, R, L, Ee], 0),
        lex2("purify", &[P, Y, Uu, R, Schwa, F, Ah, Ee], 0, 2),
        lex("purity", &[P, Y, Uu, R, Schwa, T, Ee], 0),
        lex("purple", &[P, Er, P, Schwa, L], 0),
        lex("purpose", &[P, Er, P, Schwa, S], 0),
        lex("purse", &[P, Er, S], 0),
        lex("pursue", &[P, Er, S, Oo], 1),
        lex("pursuit", &[P, Er, S, Oo, T], 1),
        lex("push", &[P, Uu, Sh], 0),
        lex("put", &[P, Uu, T], 0),
        lex("puzzle", &[P, Uh, Z, Schwa, L], 0),
        lex("pyramid", &[P, Ih, R, Schwa, M, Ih, D], 0),
        lex2("python", &[P, Ah, Ee, Th, Ah, N], 0, 2),
    ];

    const LEX_Q: &[LexEntry] = &[
        lex("quad", &[K, W, Ah, D], 0),
        lex("quail", &[K, W, Eh, Ee, L], 0),
        lex("quaint", &[K, W, Eh, Ee, N, T], 0),
        lex("quake", &[K, W, Eh, Ee, K], 0),
        lex2("qualify", &[K, W, Ah, L, Schwa, F, Ah, Ee], 0, 2),
        lex("quality", &[K, W, Ah, L, Schwa, T, Ee], 0),
        lex2("quantify", &[K, W, Ah, N, T, Schwa, F, Ah, Ee], 0, 2),
        lex("quantity", &[K, W, Ah, N, T, Schwa, T, Ee], 0),
        lex("quantum", &[K, W, Ah, N, T, Schwa, M], 0),
        lex2("quarantine", &[K, W, Aw, R, Schwa, N, T, Ee, N], 0, 2),
        lex("quarrel", &[K, W, Aw, R, Schwa, L], 0),
        lex("quarry", &[K, W, Aw, R, Ee], 0),
        lex("quart", &[K, W, Aw, R, T], 0),
        lex("quarter", &[K, W, Aw, R, T, Er], 0),
        lex("quartet", &[K, W, Aw, R, T, Eh, T], 1),
        lex("quartz", &[K, W, Aw, R, T, S], 0),
        lex("queen", &[K, W, Ee, N], 0),
        lex("quench", &[K, W, Eh, N, T, Sh], 0),
        lex("query", &[K, W, Ih, R, Ee], 0),
        lex("quest", &[K, W, Eh, S, T], 0),
        lex("question", &[K, W, Eh, S, T, Sh, Schwa, N], 0),
        lex("queue", &[K, Y, Oo], 0),
        lex("quick", &[K, W, Ih, K], 0),
        lex("quickly", &[K, W, Ih, K, L, Ee], 0),
        lex("quiet", &[K, W, Ah, Ee, Schwa, T], 0),
        lex("quietly", &[K, W, Ah, Ee, Schwa, T, L, Ee], 0),
        lex("quill", &[K, W, Ih, L], 0),
        lex("quilt", &[K, W, Ih, L, T], 0),
        lex("quintet", &[K, W, Ih, N, T, Eh, T], 1),
        lex("quirk", &[K, W, Er, K], 0),
        lex("quit", &[K, W, Ih, T], 0),
        lex("quite", &[K, W, Ah, Ee, T], 0),
        lex("quiver", &[K, W, Ih, V, Er], 0),
        lex("quiz", &[K, W, Ih, Z], 0),
        lex("quota", &[K, W, Oh, Uu, T, Schwa], 0),
        lex("quote", &[K, W, Oh, Uu, T], 0),
    ];

    const LEX_R: &[LexEntry] = &[
        lex("rabbit", &[R, Ae, B, Ih, T], 0),
        lex("race", &[R, Eh, Ee, S], 0),
        lex("rachel", &[R, Eh, Ee, T, Sh, Schwa, L], 0),
        lex("racial", &[R, Eh, Ee, Sh, Schwa, L], 0),
        lex("rack", &[R, Ae, K], 0),
        lex2("radar", &[R, Eh, Ee, D, Ah, R], 0, 2),
        lex("radial", &[R, Eh, Ee, D, Ee, Schwa, L], 0),
        lex("radiant", &[R, Eh, Ee, D, Ee, Schwa, N, T], 0),
        lex2("radiate", &[R, Eh, Ee, D, Ee, Eh, Ee, T], 0, 3),
        lex2("radiation", &[R, Eh, Ee, D, Ee, Eh, Ee, Sh, Schwa, N], 3, 0),
        lex("radical", &[R, Ae, D, Ih, K, Schwa, L], 0),
        lex("radio", &[R, Eh, Ee, D, Ee, Oh, Uu], 0),
        lex("radius", &[R, Eh, Ee, D, Ee, Schwa, S], 0),
        lex("raffle", &[R, Ae, F, Schwa, L], 0),
        lex("raft", &[R, Ae, F, T], 0),
        lex("rag", &[R, Ae, G], 0),
        lex("rage", &[R, Eh, Ee, D, Zh], 0),
        lex("raid", &[R, Eh, Ee, D], 0),
        lex("rail", &[R, Eh, Ee, L], 0),
        lex2("railroad", &[R, Eh, Ee, L, R, Oh, Uu, D], 0, 2),
        lex2("railway", &[R, Eh, Ee, L, W, Eh, Ee], 0, 2),
        lex("rain", &[R, Eh, Ee, N], 0),
        lex2("rainbow", &[R, Eh, Ee, N, B, Oh, Uu], 0, 2),
        lex("rainy", &[R, Eh, Ee, N, Ee], 0),
        lex("raise", &[R, Eh, Ee, Z], 0),
        lex("raisin", &[R, Eh, Ee, Z, Schwa, N], 0),
        lex("rake", &[R, Eh, Ee, K], 0),
        lex("rally", &[R, Ae, L, Ee], 0),
        lex("ram", &[R, Ae, M], 0),
        lex("ramble", &[R, Ae, M, B, Schwa, L], 0),
        lex("ramp", &[R, Ae, M, P], 0),
        lex("ran", &[R, Ae, N], 0),
        lex("ranch", &[R, Ae, N, T, Sh], 0),
        lex("random", &[R, Ae, N, D, Schwa, M], 0),
        lex("rang", &[R, Ae, Ng], 0),
        lex("range", &[R, Eh, Ee, N, D, Zh], 0),
        lex("ranger", &[R, Eh, Ee, N, D, Zh, Er], 0),
        lex("rank", &[R, Ae, Ng, K], 0),
        lex("ransom", &[R, Ae, N, S, Schwa, M], 0),
        lex("rap", &[R, Ae, P], 0),
        lex("rapid", &[R, Ae, P, Ih, D], 0),
        lex("rapidly", &[R, Ae, P, Ih, D, L, Ee], 0),
        lex("rapture", &[R, Ae, P, T, Sh, Er], 0),
        lex("rare", &[R, Eh, R], 0),
        lex("rarely", &[R, Eh, R, L, Ee], 0),
        lex("rash", &[R, Ae, Sh], 0),
        lex2("raspberry", &[R, Ae, Z, B, Eh, R, Ee], 0, 1),
        lex("rat", &[R, Ae, T], 0),
        lex("rate", &[R, Eh, Ee, T], 0),
        lex("rather", &[R, Ae, Dh, Er], 0),
        lex("ratio", &[R, Eh, Ee, Sh, Ee, Oh, Uu], 0),
        lex("rational", &[R, Ae, Sh, Schwa, N, Schwa, L], 0),
        lex("rattle", &[R, Ae, T, Schwa, L], 0),
        lex("rave", &[R, Eh, Ee, V], 0),
        lex("raven", &[R, Eh, Ee, V, Schwa, N], 0),
        lex("ravine", &[R, Schwa, V, Ee, N], 1),
        lex("raw", &[R, Aw], 0),
        lex("ray", &[R, Eh, Ee], 0),
        lex("razor", &[R, Eh, Ee, Z, Er], 0),
        lex("reach", &[R, Ee, T, Sh], 0),
        lex("react", &[R, Ee, Ae, K, T], 1),
        lex("reaction", &[R, Ee, Ae, K, Sh, Schwa, N], 1),
        lex("reactor", &[R, Ee, Ae, K, T, Er], 1),
        lex("read", &[R, Ee, D], 0),
        lex("reader", &[R, Ee, D, Er], 0),
        lex("reading", &[R, Ee, D, Ih, Ng], 0),
        lex("ready", &[R, Eh, D, Ee], 0),
        lex("real", &[R, Ee, Schwa, L], 0),
        lex2("realize", &[R, Ee, Schwa, L, Ah, Ee, Z], 0, 2),
        lex("really", &[R, Ih, L, Ee], 0),
        lex("realm", &[R, Eh, L, M], 0),
        lex("reap", &[R, Ee, P], 0),
        lex("rear", &[R, Ih, R], 0),
        lex("reason", &[R, Ee, Z, Schwa, N], 0),
        lex("reasonable", &[R, Ee, Z, Schwa, N, Schwa, B, Schwa, L], 0),
        lex("rebecca", &[R, Ih, B, Eh, K, Schwa], 1),
        lex("rebel", &[R, Eh, B, Schwa, L], 0),
        lex("recall", &[R, Ih, K, Aw, L], 1),
        lex("receipt", &[R, Ih, S, Ee, T], 1),
        lex("receive", &[R, Ih, S, Ee, V], 1),
        lex("recent", &[R, Ee, S, Schwa, N, T], 0),
        lex("recently", &[R, Ee, S, Schwa, N, T, L, Ee], 0),
        lex("reception", &[R, Ih, S, Eh, P, Sh, Schwa, N], 1),
        lex("recess", &[R, Ee, S, Eh, S], 0),
        lex("recipe", &[R, Eh, S, Schwa, P, Ee], 0),
        lex("recite", &[R, Ih, S, Ah, Ee, T], 1),
        lex("reckless", &[R, Eh, K, L, Schwa, S], 0),
        lex("reckon", &[R, Eh, K, Schwa, N], 0),
        lex("reclaim", &[R, Ih, K, L, Eh, Ee, M], 1),
        lex2("recognize", &[R, Eh, K, Schwa, G, N, Ah, Ee, Z], 0, 2),
        lex2("recommend", &[R, Eh, K, Schwa, M, Eh, N, D], 2, 0),
        lex2("reconcile", &[R, Eh, K, Schwa, N, S, Ah, Ee, L], 0, 2),
        lex("record", &[R, Eh, K, Er, D], 0),
        lex("recover", &[R, Ih, K, Uh, V, Er], 1),
        lex("recovery", &[R, Ih, K, Uh, V, Er, Ee], 1),
        lex2("recreation", &[R, Eh, K, R, Ee, Eh, Ee, Sh, Schwa, N], 2, 0),
        lex("recruit", &[R, Ih, K, R, Oo, T], 1),
        lex2("rectangle", &[R, Eh, K, T, Ae, Ng, G, Schwa, L], 0, 1),
        lex2("rectify", &[R, Eh, K, T, Schwa, F, Ah, Ee], 0, 2),
        lex("recur", &[R, Ih, K, Er], 1),
        lex("recycle", &[R, Ee, S, Ah, Ee, K, Schwa, L], 1),
        lex("red", &[R, Eh, D], 0),
        lex("redeem", &[R, Ih, D, Ee, M], 1),
        lex2("redirect", &[R, Ee, D, Er, Eh, K, T], 2, 0),
        lex("reduce", &[R, Ih, D, Oo, S], 1),
        lex("reduction", &[R, Ih, D, Uh, K, Sh, Schwa, N], 1),
        lex("reed", &[R, Ee, D], 0),
        lex("reef", &[R, Ee, F], 0),
        lex("reel", &[R, Ee, L], 0),
        lex("refer", &[R, Ih, F, Er], 1),
        lex2("referee", &[R, Eh, F, Er, Ee], 2, 0),
        lex("reference", &[R, Eh, F, Er, Schwa, N, S], 0),
        lex("refine", &[R, Ih, F, Ah, Ee, N], 1),
        lex("refined", &[R, Ih, F, Ah, Ee, N, D], 1),
        lex("reflect", &[R, Ih, F, L, Eh, K, T], 1),
        lex("reflection", &[R, Ih, F, L, Eh, K, Sh, Schwa, N], 1),
        lex2("reflex", &[R, Ee, F, L, Eh, K, S], 0, 1),
        lex("reform", &[R, Ih, F, Aw, R, M], 1),
        lex("refrain", &[R, Ih, F, R, Eh, Ee, N], 1),
        lex("refresh", &[R, Ih, F, R, Eh, Sh], 1),
        lex2("refuge", &[R, Eh, F, Y, Oo, D, Zh], 0, 1),
        lex2("refugee", &[R, Eh, F, Y, Oo, D, Zh, Ee], 2, 0),
        lex2("refund", &[R, Ee, F, Uh, N, D], 0, 1),
        lex("refusal", &[R, Ih, F, Y, Oo, Z, Schwa, L], 1),
        lex("refuse", &[R, Ih, F, Y, Oo, Z], 1),
        lex("regain", &[R, Ih, G, Eh, Ee, N], 1),
        lex("regard", &[R, Ih, G, Ah, R, D], 1),
        lex("regime", &[R, Schwa, Zh, Ee, M], 1),
        lex("region", &[R, Ee, D, Zh, Schwa, N], 0),
        lex("regional", &[R, Ee, D, Zh, Schwa, N, Schwa, L], 0),
        lex("register", &[R, Eh, D, Zh, Ih, S, T, Er], 0),
        lex("regret", &[R, Ih, G, R, Eh, T], 1),
        lex("regular", &[R, Eh, G, Y, Schwa, L, Er], 0),
        lex2("regulate", &[R, Eh, G, Y, Schwa, L, Eh, Ee, T], 0, 2),
        lex("rehearse", &[R, Ih, H, Er, S], 1),
        lex("reign", &[R, Eh, Ee, N], 0),
        lex("rein", &[R, Eh, Ee, N], 0),
        lex2("reinforce", &[R, Ee, Ih, N, F, Aw, R, S], 2, 0),
        lex("reject", &[R, Ih, D, Zh, Eh, K, T], 1),
        lex("rejoice", &[R, Ih, D, Zh, Aw, Ee, S], 1),
        lex("relate", &[R, Ih, L, Eh, Ee, T], 1),
        lex("relation", &[R, Ih, L, Eh, Ee, Sh, Schwa, N], 1),
        lex2(
            "relationship",
            &[R, Ih, L, Eh, Ee, Sh, Schwa, N, Sh, Ih, P],
            1,
            4,
        ),
        lex("relative", &[R, Eh, L, Schwa, T, Ih, V], 0),
        lex("relax", &[R, Ih, L, Ae, K, S], 1),
        lex("relaxed", &[R, Ih, L, Ae, K, S, T], 1),
        lex2("relay", &[R, Ee, L, Eh, Ee], 0, 1),
        lex("release", &[R, Ih, L, Ee, S], 1),
        lex("relevant", &[R, Eh, L, Schwa, V, Schwa, N, T], 0),
        lex("reliable", &[R, Ih, L, Ah, Ee, Schwa, B, Schwa, L], 1),
        lex("relic", &[R, Eh, L, Ih, K], 0),
        lex("relief", &[R, Ih, L, Ee, F], 1),
        lex("relieve", &[R, Ih, L, Ee, V], 1),
        lex("religion", &[R, Ih, L, Ih, D, Zh, Schwa, N], 1),
        lex("religious", &[R, Ih, L, Ih, D, Zh, Schwa, S], 1),
        lex("reluctant", &[R, Ih, L, Uh, K, T, Schwa, N, T], 1),
        lex("rely", &[R, Ih, L, Ah, Ee], 1),
        lex("remain", &[R, Ih, M, Eh, Ee, N], 1),
        lex("remainder", &[R, Ih, M, Eh, Ee, N, D, Er], 1),
        lex("remark", &[R, Ih, M, Ah, R, K], 1),
        lex("remarkable", &[R, Ih, M, Ah, R, K, Schwa, B, Schwa, L], 1),
        lex("remedy", &[R, Eh, M, Schwa, D, Ee], 0),
        lex("remember", &[R, Ih, M, Eh, M, B, Er], 1),
        lex("remembers", &[R, Ih, M, Eh, M, B, Er, Z], 1),
        lex("remind", &[R, Ih, M, Ah, Ee, N, D], 1),
        lex("reminder", &[R, Ih, M, Ah, Ee, N, D, Er], 1),
        lex("remnant", &[R, Eh, M, N, Schwa, N, T], 0),
        lex("remote", &[R, Ih, M, Oh, Uu, T], 1),
        lex("removal", &[R, Ih, M, Oo, V, Schwa, L], 1),
        lex("remove", &[R, Ih, M, Oo, V], 1),
        lex2("renaissance", &[R, Eh, N, Schwa, S, Ah, N, S], 0, 2),
        lex("render", &[R, Eh, N, D, Er], 0),
        lex2("rendezvous", &[R, Ah, N, D, Eh, Ee, V, Oo], 0, 3),
        lex("renew", &[R, Ih, N, Oo], 1),
        lex("renown", &[R, Ih, N, Ah, Oo, N], 1),
        lex("rent", &[R, Eh, N, T], 0),
        lex("repair", &[R, Ih, P, Eh, R], 1),
        lex("repeat", &[R, Ih, P, Ee, T], 1),
        lex("repel", &[R, Ih, P, Eh, L], 1),
        lex2("repertoire", &[R, Eh, P, Er, T, W, Ah, R], 0, 2),
        lex("replace", &[R, Ih, P, L, Eh, Ee, S], 1),
        lex2("replay", &[R, Ee, P, L, Eh, Ee], 0, 1),
        lex("replica", &[R, Eh, P, L, Ih, K, Schwa], 0),
        lex("reply", &[R, Ih, P, L, Ah, Ee], 1),
        lex("report", &[R, Ih, P, Aw, R, T], 1),
        lex("reporter", &[R, Ih, P, Aw, R, T, Er], 1),
        lex2("represent", &[R, Eh, P, R, Ih, Z, Eh, N, T], 2, 0),
        lex2("reproduce", &[R, Ee, P, R, Schwa, D, Oo, S], 2, 0),
        lex2("reptile", &[R, Eh, P, T, Ah, Ee, L], 0, 1),
        lex("republic", &[R, Ih, P, Uh, B, L, Ih, K], 1),
        lex2(
            "reputation",
            &[R, Eh, P, Y, Schwa, T, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex("request", &[R, Ih, K, W, Eh, S, T], 1),
        lex("require", &[R, Ih, K, W, Ah, Ee, Er], 1),
        lex("rescue", &[R, Eh, S, K, Y, Oo], 0),
        lex("research", &[R, Ih, S, Er, T, Sh], 1),
        lex("resemble", &[R, Ih, Z, Eh, M, B, Schwa, L], 1),
        lex("resent", &[R, Ih, Z, Eh, N, T], 1),
        lex("reserve", &[R, Ih, Z, Er, V], 1),
        lex2("reservoir", &[R, Eh, Z, Er, V, W, Ah, R], 0, 2),
        lex("reside", &[R, Ih, Z, Ah, Ee, D], 1),
        lex("resident", &[R, Eh, Z, Ih, D, Schwa, N, T], 0),
        lex2("residue", &[R, Eh, Z, Schwa, D, Oo], 0, 2),
        lex("resign", &[R, Ih, Z, Ah, Ee, N], 1),
        lex("resilient", &[R, Ih, Z, Ih, L, Y, Schwa, N, T], 1),
        lex("resin", &[R, Eh, Z, Ih, N], 0),
        lex("resist", &[R, Ih, Z, Ih, S, T], 1),
        lex("resistance", &[R, Ih, Z, Ih, S, T, Schwa, N, S], 1),
        lex("resistor", &[R, Ih, Z, Ih, S, T, Er], 1),
        lex2("resolute", &[R, Eh, Z, Schwa, L, Oo, T], 0, 2),
        lex2("resolution", &[R, Eh, Z, Schwa, L, Oo, Sh, Schwa, N], 2, 0),
        lex("resolve", &[R, Ih, Z, Ah, L, V], 1),
        lex("resonance", &[R, Eh, Z, Schwa, N, Schwa, N, S], 0),
        lex("resonant", &[R, Eh, Z, Schwa, N, Schwa, N, T], 0),
        lex2("resonate", &[R, Eh, Z, Schwa, N, Eh, Ee, T], 0, 2),
        lex("resort", &[R, Ih, Z, Aw, R, T], 1),
        lex2("resource", &[R, Ee, S, Aw, R, S], 0, 1),
        lex("respect", &[R, Ih, S, P, Eh, K, T], 1),
        lex2("respiratory", &[R, Eh, S, P, Er, Schwa, T, Aw, R, Ee], 0, 3),
        lex("respond", &[R, Ih, S, P, Ah, N, D], 1),
        lex("response", &[R, Ih, S, P, Ah, N, S], 1),
        lex(
            "responsible",
            &[R, Ih, S, P, Ah, N, S, Schwa, B, Schwa, L],
            1,
        ),
        lex("rest", &[R, Eh, S, T], 0),
        lex2("restaurant", &[R, Eh, S, T, Er, Ah, N, T], 0, 2),
        lex("restore", &[R, Ih, S, T, Aw, R], 1),
        lex("restrain", &[R, Ih, S, T, R, Eh, Ee, N], 1),
        lex("restrict", &[R, Ih, S, T, R, Ih, K, T], 1),
        lex("result", &[R, Ih, Z, Uh, L, T], 1),
        lex("resume", &[R, Ih, Z, Oo, M], 1),
        lex2("retail", &[R, Ee, T, Eh, Ee, L], 0, 1),
        lex("retain", &[R, Ih, T, Eh, Ee, N], 1),
        lex("retire", &[R, Ih, T, Ah, Ee, Er], 1),
        lex("retreat", &[R, Ih, T, R, Ee, T], 1),
        lex("retrieve", &[R, Ih, T, R, Ee, V], 1),
        lex("retro", &[R, Eh, T, R, Oh, Uu], 0),
        lex("return", &[R, Ih, T, Er, N], 1),
        lex("reunion", &[R, Ee, Y, Oo, N, Y, Schwa, N], 1),
        lex("reveal", &[R, Ih, V, Ee, L], 1),
        lex("revenge", &[R, Ih, V, Eh, N, D, Zh], 1),
        lex2("revenue", &[R, Eh, V, Schwa, N, Oo], 0, 2),
        lex2("reverb", &[R, Ee, V, Er, B], 0, 1),
        lex("revere", &[R, Ih, V, Ih, R], 1),
        lex("reverse", &[R, Ih, V, Er, S], 1),
        lex("revert", &[R, Ih, V, Er, T], 1),
        lex("review", &[R, Ih, V, Y, Oo], 1),
        lex("revise", &[R, Ih, V, Ah, Ee, Z], 1),
        lex("revive", &[R, Ih, V, Ah, Ee, V], 1),
        lex("revolt", &[R, Ih, V, Oh, Uu, L, T], 1),
        lex2("revolution", &[R, Eh, V, Schwa, L, Oo, Sh, Schwa, N], 2, 0),
        lex("revolve", &[R, Ih, V, Ah, L, V], 1),
        lex("reward", &[R, Ih, W, Aw, R, D], 1),
        lex("rhetoric", &[R, Eh, T, Er, Ih, K], 0),
        lex("rhino", &[R, Ah, Ee, N, Oh, Uu], 0),
        lex("rhyme", &[R, Ah, Ee, M], 0),
        lex("rhythm", &[R, Ih, Dh, Schwa, M], 0),
        lex("rhythmic", &[R, Ih, Dh, M, Ih, K], 0),
        lex("rib", &[R, Ih, B], 0),
        lex("ribbon", &[R, Ih, B, Schwa, N], 0),
        lex("rice", &[R, Ah, Ee, S], 0),
        lex("rich", &[R, Ih, T, Sh], 0),
        lex("richard", &[R, Ih, T, Sh, Er, D], 0),
        lex("rid", &[R, Ih, D], 0),
        lex("ridden", &[R, Ih, D, Schwa, N], 0),
        lex("riddle", &[R, Ih, D, Schwa, L], 0),
        lex("ride", &[R, Ah, Ee, D], 0),
        lex("rider", &[R, Ah, Ee, D, Er], 0),
        lex("ridge", &[R, Ih, D, Zh], 0),
        lex2("ridicule", &[R, Ih, D, Schwa, K, Y, Oo, L], 0, 2),
        lex("ridiculous", &[R, Ih, D, Ih, K, Y, Schwa, L, Schwa, S], 1),
        lex("rifle", &[R, Ah, Ee, F, Schwa, L], 0),
        lex("rift", &[R, Ih, F, T], 0),
        lex("rig", &[R, Ih, G], 0),
        lex("right", &[R, Ah, Ee, T], 0),
        lex("rigid", &[R, Ih, D, Zh, Ih, D], 0),
        lex("rigor", &[R, Ih, G, Er], 0),
        lex("rim", &[R, Ih, M], 0),
        lex("rind", &[R, Ah, Ee, N, D], 0),
        lex("ring", &[R, Ih, Ng], 0),
        lex("rink", &[R, Ih, Ng, K], 0),
        lex("rinse", &[R, Ih, N, S], 0),
        lex("riot", &[R, Ah, Ee, Schwa, T], 0),
        lex("rip", &[R, Ih, P], 0),
        lex("ripe", &[R, Ah, Ee, P], 0),
        lex("ripple", &[R, Ih, P, Schwa, L], 0),
        lex("rise", &[R, Ah, Ee, Z], 0),
        lex("risen", &[R, Ih, Z, Schwa, N], 0),
        lex("rises", &[R, Ah, Ee, Z, Ih, Z], 0),
        lex("risk", &[R, Ih, S, K], 0),
        lex("risky", &[R, Ih, S, K, Ee], 0),
        lex("rite", &[R, Ah, Ee, T], 0),
        lex("ritual", &[R, Ih, T, Sh, Oo, Schwa, L], 0),
        lex("rival", &[R, Ah, Ee, V, Schwa, L], 0),
        lex("river", &[R, Ih, V, Er], 0),
        lex("road", &[R, Oh, Uu, D], 0),
        lex("roads", &[R, Oh, Uu, D, Z], 0),
        lex("roam", &[R, Oh, Uu, M], 0),
        lex("roar", &[R, Aw, R], 0),
        lex("roast", &[R, Oh, Uu, S, T], 0),
        lex("rob", &[R, Ah, B], 0),
        lex("robe", &[R, Oh, Uu, B], 0),
        lex("robert", &[R, Ah, B, Er, T], 0),
        lex("robin", &[R, Ah, B, Ih, N], 0),
        lex("robot", &[R, Oh, Uu, B, Ah, T], 0),
        lex("robust", &[R, Oh, Uu, B, Uh, S, T], 2),
        lex("rock", &[R, Ah, K], 0),
        lex("rocket", &[R, Ah, K, Ih, T], 0),
        lex("rod", &[R, Ah, D], 0),
        lex("rode", &[R, Oh, Uu, D], 0),
        lex("rodent", &[R, Oh, Uu, D, Schwa, N, T], 0),
        lex("rogue", &[R, Oh, Uu, G], 0),
        lex("role", &[R, Oh, Uu, L], 0),
        lex("roll", &[R, Oh, Uu, L], 0),
        lex("roman", &[R, Oh, Uu, M, Schwa, N], 0),
        lex("romance", &[R, Oh, Uu, M, Ae, N, S], 2),
        lex("romantic", &[R, Oh, Uu, M, Ae, N, T, Ih, K], 2),
        lex("rome", &[R, Oh, Uu, M], 0),
        lex("roof", &[R, Oo, F], 0),
        lex("rook", &[R, Uu, K], 0),
        lex("rookie", &[R, Uu, K, Ee], 0),
        lex("room", &[R, Oo, M], 0),
        lex("roost", &[R, Oo, S, T], 0),
        lex("rooster", &[R, Oo, S, T, Er], 0),
        lex("root", &[R, Oo, T], 0),
        lex("rope", &[R, Oh, Uu, P], 0),
        lex("rose", &[R, Oh, Uu, Z], 0),
        lex2("rosemary", &[R, Oh, Uu, Z, M, Eh, R, Ee], 0, 2),
        lex("roster", &[R, Ah, S, T, Er], 0),
        lex("rosy", &[R, Oh, Uu, Z, Ee], 0),
        lex("rot", &[R, Ah, T], 0),
        lex2("rotate", &[R, Oh, Uu, T, Eh, Ee, T], 0, 2),
        lex("rotten", &[R, Ah, T, Schwa, N], 0),
        lex("rough", &[R, Uh, F], 0),
        lex("roughly", &[R, Uh, F, L, Ee], 0),
        lex("round", &[R, Ah, Oo, N, D], 0),
        lex("route", &[R, Oo, T], 0),
        lex("router", &[R, Ah, Oo, T, Er], 0),
        lex("routine", &[R, Oo, T, Ee, N], 1),
        lex("rove", &[R, Oh, Uu, V], 0),
        lex("row", &[R, Oh, Uu], 0),
        lex("royal", &[R, Aw, Ee, Schwa, L], 0),
        lex("royalty", &[R, Aw, Ee, Schwa, L, T, Ee], 0),
        lex("rub", &[R, Uh, B], 0),
        lex("rubber", &[R, Uh, B, Er], 0),
        lex("rubble", &[R, Uh, B, Schwa, L], 0),
        lex("ruby", &[R, Oo, B, Ee], 0),
        lex("ruckus", &[R, Uh, K, Schwa, S], 0),
        lex("rudder", &[R, Uh, D, Er], 0),
        lex("rude", &[R, Oo, D], 0),
        lex("rug", &[R, Uh, G], 0),
        lex("rugged", &[R, Uh, G, Ih, D], 0),
        lex("ruin", &[R, Oo, Ih, N], 0),
        lex("rule", &[R, Oo, L], 0),
        lex("ruler", &[R, Oo, L, Er], 0),
        lex("rum", &[R, Uh, M], 0),
        lex("rumble", &[R, Uh, M, B, Schwa, L], 0),
        lex("rumor", &[R, Oo, M, Er], 0),
        lex("run", &[R, Uh, N], 0),
        lex("rung", &[R, Uh, Ng], 0),
        lex("runner", &[R, Uh, N, Er], 0),
        lex("running", &[R, Uh, N, Ih, Ng], 0),
        lex2("runtime", &[R, Uh, N, T, Ah, Ee, M], 0, 1),
        lex2("runway", &[R, Uh, N, W, Eh, Ee], 0, 1),
        lex("rupture", &[R, Uh, P, T, Sh, Er], 0),
        lex("rural", &[R, Uu, R, Schwa, L], 0),
        lex("ruse", &[R, Oo, Z], 0),
        lex("rush", &[R, Uh, Sh], 0),
        lex("russia", &[R, Uh, Sh, Schwa], 0),
        lex("russian", &[R, Uh, Sh, Schwa, N], 0),
        lex("rust", &[R, Uh, S, T], 0),
        lex("rustic", &[R, Uh, S, T, Ih, K], 0),
        lex("rustle", &[R, Uh, S, Schwa, L], 0),
        lex("rusty", &[R, Uh, S, T, Ee], 0),
        lex("rut", &[R, Uh, T], 0),
        lex("ruthless", &[R, Oo, Th, L, Schwa, S], 0),
        lex("ryan", &[R, Ah, Ee, Schwa, N], 0),
        lex("rye", &[R, Ah, Ee], 0),
    ];

    const LEX_S: &[LexEntry] = &[
        lex("saber", &[S, Eh, Ee, B, Er], 0),
        lex2("sabotage", &[S, Ae, B, Schwa, T, Ah, Zh], 0, 2),
        lex("sack", &[S, Ae, K], 0),
        lex("sacred", &[S, Eh, Ee, K, R, Ih, D], 0),
        lex2("sacrifice", &[S, Ae, K, R, Schwa, F, Ah, Ee, S], 0, 2),
        lex("sad", &[S, Ae, D], 0),
        lex("saddle", &[S, Ae, D, Schwa, L], 0),
        lex("sadly", &[S, Ae, D, L, Ee], 0),
        lex("safari", &[S, Schwa, F, Ah, R, Ee], 1),
        lex("safe", &[S, Eh, Ee, F], 0),
        lex("safely", &[S, Eh, Ee, F, L, Ee], 0),
        lex("safety", &[S, Eh, Ee, F, T, Ee], 0),
        lex("saffron", &[S, Ae, F, R, Schwa, N], 0),
        lex("saga", &[S, Ah, G, Schwa], 0),
        lex("sage", &[S, Eh, Ee, D, Zh], 0),
        lex("said", &[S, Eh, D], 0),
        lex("sail", &[S, Eh, Ee, L], 0),
        lex("sailor", &[S, Eh, Ee, L, Er], 0),
        lex("saint", &[S, Eh, Ee, N, T], 0),
        lex("sake", &[S, Eh, Ee, K], 0),
        lex("salad", &[S, Ae, L, Schwa, D], 0),
        lex("salary", &[S, Ae, L, Er, Ee], 0),
        lex("sale", &[S, Eh, Ee, L], 0),
        lex("saliva", &[S, Schwa, L, Ah, Ee, V, Schwa], 1),
        lex("salmon", &[S, Ae, M, Schwa, N], 0),
        lex("salon", &[S, Schwa, L, Ah, N], 1),
        lex("saloon", &[S, Schwa, L, Oo, N], 1),
        lex("salt", &[S, Aw, L, T], 0),
        lex("salty", &[S, Aw, L, T, Ee], 0),
        lex("salute", &[S, Schwa, L, Oo, T], 1),
        lex("salvage", &[S, Ae, L, V, Ih, D, Zh], 0),
        lex("salvation", &[S, Ae, L, V, Eh, Ee, Sh, Schwa, N], 1),
        lex("sam", &[S, Ae, M], 0),
        lex("same", &[S, Eh, Ee, M], 0),
        lex("sample", &[S, Ae, M, P, Schwa, L], 0),
        lex("sampler", &[S, Ae, M, P, L, Er], 0),
        lex("samuel", &[S, Ae, M, Y, Oo, Schwa, L], 0),
        lex2("sanctuary", &[S, Ae, Ng, K, T, Sh, Oo, Eh, R, Ee], 0, 2),
        lex("sand", &[S, Ae, N, D], 0),
        lex("sandal", &[S, Ae, N, D, Schwa, L], 0),
        lex("sandra", &[S, Ae, N, D, R, Schwa], 0),
        lex("sandwich", &[S, Ae, N, D, W, Ih, T, Sh], 0),
        lex("sandy", &[S, Ae, N, D, Ee], 0),
        lex("sane", &[S, Eh, Ee, N], 0),
        lex("sang", &[S, Ae, Ng], 0),
        lex("sank", &[S, Ae, Ng, K], 0),
        lex("santa", &[S, Ae, N, T, Schwa], 0),
        lex("sap", &[S, Ae, P], 0),
        lex2("sapphire", &[S, Ae, F, Ah, Ee, Er], 0, 1),
        lex("sara", &[S, Eh, R, Schwa], 0),
        lex("sarah", &[S, Eh, R, Schwa], 0),
        lex2("sarcasm", &[S, Ah, R, K, Ae, Z, Schwa, M], 0, 1),
        lex("sardine", &[S, Ah, R, D, Ee, N], 1),
        lex("sash", &[S, Ae, Sh], 0),
        lex("sat", &[S, Ae, T], 0),
        lex2("satellite", &[S, Ae, T, Schwa, L, Ah, Ee, T], 0, 2),
        lex("satin", &[S, Ae, T, Schwa, N], 0),
        lex2("satire", &[S, Ae, T, Ah, Ee, Er], 0, 1),
        lex2("satisfy", &[S, Ae, T, Ih, S, F, Ah, Ee], 0, 2),
        lex2("saturate", &[S, Ae, T, Sh, Er, Eh, Ee, T], 0, 2),
        lex2("saturday", &[S, Ae, T, Er, D, Eh, Ee], 0, 2),
        lex("saturn", &[S, Ae, T, Er, N], 0),
        lex("sauce", &[S, Aw, S], 0),
        lex("saucer", &[S, Aw, S, Er], 0),
        lex("sauna", &[S, Aw, N, Schwa], 0),
        lex("sausage", &[S, Aw, S, Ih, D, Zh], 0),
        lex("savage", &[S, Ae, V, Ih, D, Zh], 0),
        lex("save", &[S, Eh, Ee, V], 0),
        lex("savings", &[S, Eh, Ee, V, Ih, Ng, Z], 0),
        lex("savior", &[S, Eh, Ee, V, Y, Er], 0),
        lex("savor", &[S, Eh, Ee, V, Er], 0),
        lex("saw", &[S, Aw], 0),
        lex("sawn", &[S, Aw, N], 0),
        lex2("saxophone", &[S, Ae, K, S, Schwa, F, Oh, Uu, N], 0, 2),
        lex("say", &[S, Eh, Ee], 0),
        lex("saying", &[S, Eh, Ee, Ih, Ng], 0),
        lex("says", &[S, Eh, Z], 0),
        lex("scab", &[S, K, Ae, B], 0),
        lex("scaffold", &[S, K, Ae, F, Schwa, L, D], 0),
        lex("scalar", &[S, K, Eh, Ee, L, Er], 0),
        lex("scale", &[S, K, Eh, Ee, L], 0),
        lex("scalp", &[S, K, Ae, L, P], 0),
        lex("scam", &[S, K, Ae, M], 0),
        lex("scan", &[S, K, Ae, N], 0),
        lex("scandal", &[S, K, Ae, N, D, Schwa, L], 0),
        lex("scanner", &[S, K, Ae, N, Er], 0),
        lex("scar", &[S, K, Ah, R], 0),
        lex("scarce", &[S, K, Eh, R, S], 0),
        lex("scare", &[S, K, Eh, R], 0),
        lex("scarf", &[S, K, Ah, R, F], 0),
        lex("scarlet", &[S, K, Ah, R, L, Ih, T], 0),
        lex("scatter", &[S, K, Ae, T, Er], 0),
        lex("scenario", &[S, Schwa, N, Eh, R, Ee, Oh, Uu], 1),
        lex("scene", &[S, Ee, N], 0),
        lex("scenery", &[S, Ee, N, Er, Ee], 0),
        lex("scenes", &[S, Ee, N, Z], 0),
        lex("scent", &[S, Eh, N, T], 0),
        lex("scepter", &[S, Eh, P, T, Er], 0),
        lex("schedule", &[S, K, Eh, D, Zh, Oo, L], 0),
        lex("schema", &[S, K, Ee, M, Schwa], 0),
        lex("scheme", &[S, K, Ee, M], 0),
        lex("scholar", &[S, K, Ah, L, Er], 0),
        lex2("scholarship", &[S, K, Ah, L, Er, Sh, Ih, P], 0, 2),
        lex("school", &[S, K, Oo, L], 0),
        lex("schooner", &[S, K, Oo, N, Er], 0),
        lex("science", &[S, Ah, Ee, Schwa, N, S], 0),
        lex2("scientific", &[S, Ah, Ee, Schwa, N, T, Ih, F, Ih, K], 3, 0),
        lex("scientist", &[S, Ah, Ee, Schwa, N, T, Ih, S, T], 0),
        lex("scissors", &[S, Ih, Z, Er, Z], 0),
        lex("scoff", &[S, K, Aw, F], 0),
        lex("scold", &[S, K, Oh, Uu, L, D], 0),
        lex("scoop", &[S, K, Oo, P], 0),
        lex("scooter", &[S, K, Oo, T, Er], 0),
        lex("scope", &[S, K, Oh, Uu, P], 0),
        lex("scorch", &[S, K, Aw, R, T, Sh], 0),
        lex("score", &[S, K, Aw, R], 0),
        lex("scorn", &[S, K, Aw, R, N], 0),
        lex("scorpion", &[S, K, Aw, R, P, Ee, Schwa, N], 0),
        lex("scotch", &[S, K, Ah, T, Sh], 0),
        lex("scott", &[S, K, Ah, T], 0),
        lex("scout", &[S, K, Ah, Oo, T], 0),
        lex("scowl", &[S, K, Ah, Oo, L], 0),
        lex("scramble", &[S, K, R, Ae, M, B, Schwa, L], 0),
        lex("scrap", &[S, K, R, Ae, P], 0),
        lex("scrape", &[S, K, R, Eh, Ee, P], 0),
        lex("scratch", &[S, K, R, Ae, T, Sh], 0),
        lex("scrawl", &[S, K, R, Aw, L], 0),
        lex("scream", &[S, K, R, Ee, M], 0),
        lex("screech", &[S, K, R, Ee, T, Sh], 0),
        lex("screen", &[S, K, R, Ee, N], 0),
        lex("screw", &[S, K, R, Oo], 0),
        lex("scribble", &[S, K, R, Ih, B, Schwa, L], 0),
        lex("scribe", &[S, K, R, Ah, Ee, B], 0),
        lex("script", &[S, K, R, Ih, P, T], 0),
        lex("scroll", &[S, K, R, Oh, Uu, L], 0),
        lex("scrub", &[S, K, R, Uh, B], 0),
        lex("scrutiny", &[S, K, R, Oo, T, Schwa, N, Ee], 0),
        lex("sculpt", &[S, K, Uh, L, P, T], 0),
        lex("sculpture", &[S, K, Uh, L, P, T, Sh, Er], 0),
        lex("scum", &[S, K, Uh, M], 0),
        lex("scurry", &[S, K, Er, Ee], 0),
        lex("scythe", &[S, Ah, Ee, Dh], 0),
        lex("sea", &[S, Ee], 0),
        lex2("seafood", &[S, Ee, F, Oo, D], 0, 1),
        lex2("seagull", &[S, Ee, G, Uh, L], 0, 1),
        lex("seal", &[S, Ee, L], 0),
        lex("seam", &[S, Ee, M], 0),
        lex("search", &[S, Er, T, Sh], 0),
        lex("season", &[S, Ee, Z, Schwa, N], 0),
        lex("seasons", &[S, Ee, Z, Schwa, N, Z], 0),
        lex("seat", &[S, Ee, T], 0),
        lex("secede", &[S, Ih, S, Ee, D], 1),
        lex("second", &[S, Eh, K, Schwa, N, D], 0),
        lex2("secondary", &[S, Eh, K, Schwa, N, D, Eh, R, Ee], 0, 2),
        lex("secret", &[S, Ee, K, R, Ih, T], 0),
        lex2("secretary", &[S, Eh, K, R, Schwa, T, Eh, R, Ee], 0, 2),
        lex("sect", &[S, Eh, K, T], 0),
        lex("section", &[S, Eh, K, Sh, Schwa, N], 0),
        lex("sector", &[S, Eh, K, T, Er], 0),
        lex("secular", &[S, Eh, K, Y, Schwa, L, Er], 0),
        lex("secure", &[S, Ih, K, Y, Uu, R], 1),
        lex("security", &[S, Ih, K, Y, Uu, R, Schwa, T, Ee], 1),
        lex("sedan", &[S, Ih, D, Ae, N], 1),
        lex("sediment", &[S, Eh, D, Schwa, M, Schwa, N, T], 0),
        lex("seduce", &[S, Ih, D, Oo, S], 1),
        lex("see", &[S, Ee], 0),
        lex("seed", &[S, Ee, D], 0),
        lex("seek", &[S, Ee, K], 0),
        lex("seem", &[S, Ee, M], 0),
        lex("segment", &[S, Eh, G, M, Schwa, N, T], 0),
        lex("seismic", &[S, Ah, Ee, Z, M, Ih, K], 0),
        lex("seize", &[S, Ee, Z], 0),
        lex("seizure", &[S, Ee, Zh, Er], 0),
        lex("seldom", &[S, Eh, L, D, Schwa, M], 0),
        lex("select", &[S, Ih, L, Eh, K, T], 1),
        lex("selection", &[S, Ih, L, Eh, K, Sh, Schwa, N], 1),
        lex("self", &[S, Eh, L, F], 0),
        lex("selfish", &[S, Eh, L, F, Ih, Sh], 0),
        lex("sell", &[S, Eh, L], 0),
        lex("seller", &[S, Eh, L, Er], 0),
        lex("semantic", &[S, Schwa, M, Ae, N, T, Ih, K], 1),
        lex("semester", &[S, Schwa, M, Eh, S, T, Er], 1),
        lex("semi", &[S, Eh, M, Ee], 0),
        lex2("seminar", &[S, Eh, M, Schwa, N, Ah, R], 0, 2),
        lex2("semitone", &[S, Eh, M, Ee, T, Oh, Uu, N], 0, 2),
        lex("senate", &[S, Eh, N, Ih, T], 0),
        lex("senator", &[S, Eh, N, Schwa, T, Er], 0),
        lex("send", &[S, Eh, N, D], 0),
        lex("senior", &[S, Ee, N, Y, Er], 0),
        lex("sensation", &[S, Eh, N, S, Eh, Ee, Sh, Schwa, N], 1),
        lex("sense", &[S, Eh, N, S], 0),
        lex("sensible", &[S, Eh, N, S, Schwa, B, Schwa, L], 0),
        lex("sensitive", &[S, Eh, N, S, Schwa, T, Ih, V], 0),
        lex("sensor", &[S, Eh, N, S, Er], 0),
        lex("sensory", &[S, Eh, N, S, Er, Ee], 0),
        lex("sent", &[S, Eh, N, T], 0),
        lex("sentence", &[S, Eh, N, T, Schwa, N, S], 0),
        lex("sentiment", &[S, Eh, N, T, Schwa, M, Schwa, N, T], 0),
        lex("sentinel", &[S, Eh, N, T, Schwa, N, Schwa, L], 0),
        lex("separate", &[S, Eh, P, Er, Schwa, T], 0),
        lex("september", &[S, Eh, P, T, Eh, M, B, Er], 1),
        lex("sequel", &[S, Ee, K, W, Schwa, L], 0),
        lex("sequence", &[S, Ee, K, W, Schwa, N, S], 0),
        lex("serene", &[S, Er, Ee, N], 1),
        lex("sergeant", &[S, Ah, R, D, Zh, Schwa, N, T], 0),
        lex("serial", &[S, Ih, R, Ee, Schwa, L], 0),
        lex("series", &[S, Ih, R, Ee, Z], 0),
        lex("serious", &[S, Ih, R, Ee, Schwa, S], 0),
        lex("seriously", &[S, Ih, R, Ee, Schwa, S, L, Ee], 0),
        lex("sermon", &[S, Er, M, Schwa, N], 0),
        lex("serpent", &[S, Er, P, Schwa, N, T], 0),
        lex("serum", &[S, Ih, R, Schwa, M], 0),
        lex("servant", &[S, Er, V, Schwa, N, T], 0),
        lex("serve", &[S, Er, V], 0),
        lex("server", &[S, Er, V, Er], 0),
        lex("service", &[S, Er, V, Ih, S], 0),
        lex("session", &[S, Eh, Sh, Schwa, N], 0),
        lex("set", &[S, Eh, T], 0),
        lex("setting", &[S, Eh, T, Ih, Ng], 0),
        lex("settle", &[S, Eh, T, Schwa, L], 0),
        lex("seven", &[S, Eh, V, Schwa, N], 0),
        lex2("seventeen", &[S, Eh, V, Schwa, N, T, Ee, N], 2, 0),
        lex2("seventeenth", &[S, Eh, V, Schwa, N, T, Ee, N, Th], 2, 0),
        lex("seventh", &[S, Eh, V, Schwa, N, Th], 0),
        lex("seventieth", &[S, Eh, V, Schwa, N, T, Ee, Schwa, Th], 0),
        lex("seventy", &[S, Eh, V, Schwa, N, T, Ee], 0),
        lex("several", &[S, Eh, V, Er, Schwa, L], 0),
        lex("severe", &[S, Schwa, V, Ih, R], 1),
        lex("sew", &[S, Oh, Uu], 0),
        lex("sewer", &[S, Oo, Er], 0),
        lex("sewn", &[S, Oh, Uu, N], 0),
        lex("shabby", &[Sh, Ae, B, Ee], 0),
        lex("shack", &[Sh, Ae, K], 0),
        lex("shackle", &[Sh, Ae, K, Schwa, L], 0),
        lex("shade", &[Sh, Eh, Ee, D], 0),
        lex("shader", &[Sh, Eh, Ee, D, Er], 0),
        lex("shadow", &[Sh, Ae, D, Oh, Uu], 0),
        lex("shadows", &[Sh, Ae, D, Oh, Uu, Z], 0),
        lex("shaft", &[Sh, Ae, F, T], 0),
        lex("shaggy", &[Sh, Ae, G, Ee], 0),
        lex("shake", &[Sh, Eh, Ee, K], 0),
        lex("shaken", &[Sh, Eh, Ee, K, Schwa, N], 0),
        lex("shaky", &[Sh, Eh, Ee, K, Ee], 0),
        lex("shale", &[Sh, Eh, Ee, L], 0),
        lex("shall", &[Sh, Ae, L], 0),
        lex("shallow", &[Sh, Ae, L, Oh, Uu], 0),
        lex("sham", &[Sh, Ae, M], 0),
        lex("shame", &[Sh, Eh, Ee, M], 0),
        lex("shampoo", &[Sh, Ae, M, P, Oo], 1),
        lex("shan't", &[Sh, Ae, N, T], 0),
        lex("shape", &[Sh, Eh, Ee, P], 0),
        lex("shard", &[Sh, Ah, R, D], 0),
        lex("share", &[Sh, Eh, R], 0),
        lex("shark", &[Sh, Ah, R, K], 0),
        lex("sharp", &[Sh, Ah, R, P], 0),
        lex("shatter", &[Sh, Ae, T, Er], 0),
        lex("shave", &[Sh, Eh, Ee, V], 0),
        lex("shawl", &[Sh, Aw, L], 0),
        lex("she", &[Sh, Ee], 0),
        lex("she'd", &[Sh, Ee, D], 0),
        lex("she'll", &[Sh, Ee, L], 0),
        lex("she's", &[Sh, Ee, Z], 0),
        lex("shear", &[Sh, Ih, R], 0),
        lex("sheath", &[Sh, Ee, Th], 0),
        lex("shed", &[Sh, Eh, D], 0),
        lex("sheen", &[Sh, Ee, N], 0),
        lex("sheep", &[Sh, Ee, P], 0),
        lex("sheer", &[Sh, Ih, R], 0),
        lex("sheet", &[Sh, Ee, T], 0),
        lex("shelf", &[Sh, Eh, L, F], 0),
        lex("shell", &[Sh, Eh, L], 0),
        lex("shelter", &[Sh, Eh, L, T, Er], 0),
        lex("shelves", &[Sh, Eh, L, V, Z], 0),
        lex("shepherd", &[Sh, Eh, P, Er, D], 0),
        lex("sheriff", &[Sh, Eh, R, Ih, F], 0),
        lex("sherry", &[Sh, Eh, R, Ee], 0),
        lex("shield", &[Sh, Ee, L, D], 0),
        lex("shift", &[Sh, Ih, F, T], 0),
        lex("shifts", &[Sh, Ih, F, T, S], 0),
        lex("shimmer", &[Sh, Ih, M, Er], 0),
        lex("shin", &[Sh, Ih, N], 0),
        lex("shine", &[Sh, Ah, Ee, N], 0),
        lex("shingle", &[Sh, Ih, Ng, G, Schwa, L], 0),
        lex("shiny", &[Sh, Ah, Ee, N, Ee], 0),
        lex("ship", &[Sh, Ih, P], 0),
        lex("shipment", &[Sh, Ih, P, M, Schwa, N, T], 0),
        lex("shire", &[Sh, Ah, Ee, Er], 0),
        lex("shirt", &[Sh, Er, T], 0),
        lex("shiver", &[Sh, Ih, V, Er], 0),
        lex("shoal", &[Sh, Oh, Uu, L], 0),
        lex("shock", &[Sh, Ah, K], 0),
        lex("shoe", &[Sh, Oo], 0),
        lex("shoes", &[Sh, Oo, Z], 0),
        lex("shone", &[Sh, Oh, Uu, N], 0),
        lex("shook", &[Sh, Uu, K], 0),
        lex("shoot", &[Sh, Oo, T], 0),
        lex("shop", &[Sh, Ah, P], 0),
        lex("shore", &[Sh, Aw, R], 0),
        lex("short", &[Sh, Aw, R, T], 0),
        lex("shortage", &[Sh, Aw, R, T, Ih, D, Zh], 0),
        lex("shortly", &[Sh, Aw, R, T, L, Ee], 0),
        lex("shot", &[Sh, Ah, T], 0),
        lex("should", &[Sh, Uu, D], 0),
        lex("shoulder", &[Sh, Oh, Uu, L, D, Er], 0),
        lex("shouldn't", &[Sh, Uu, D, Schwa, N, T], 0),
        lex("shout", &[Sh, Ah, Oo, T], 0),
        lex("shouting", &[Sh, Ah, Oo, T, Ih, Ng], 0),
        lex("shove", &[Sh, Uh, V], 0),
        lex("shovel", &[Sh, Uh, V, Schwa, L], 0),
        lex("show", &[Sh, Oh, Uu], 0),
        lex("showed", &[Sh, Oh, Uu, D], 0),
        lex("shower", &[Sh, Ah, Oo, Er], 0),
        lex("shown", &[Sh, Oh, Uu, N], 0),
        lex("shrank", &[Sh, R, Ae, Ng, K], 0),
        lex("shred", &[Sh, R, Eh, D], 0),
        lex("shrewd", &[Sh, R, Oo, D], 0),
        lex("shriek", &[Sh, R, Ee, K], 0),
        lex("shrill", &[Sh, R, Ih, L], 0),
        lex("shrimp", &[Sh, R, Ih, M, P], 0),
        lex("shrine", &[Sh, R, Ah, Ee, N], 0),
        lex("shrink", &[Sh, R, Ih, Ng, K], 0),
        lex("shroud", &[Sh, R, Ah, Oo, D], 0),
        lex("shrub", &[Sh, R, Uh, B], 0),
        lex("shrug", &[Sh, R, Uh, G], 0),
        lex("shrunk", &[Sh, R, Uh, Ng, K], 0),
        lex("shudder", &[Sh, Uh, D, Er], 0),
        lex("shuffle", &[Sh, Uh, F, Schwa, L], 0),
        lex("shun", &[Sh, Uh, N], 0),
        lex("shut", &[Sh, Uh, T], 0),
        lex("shutter", &[Sh, Uh, T, Er], 0),
        lex("shuttle", &[Sh, Uh, T, Schwa, L], 0),
        lex("shy", &[Sh, Ah, Ee], 0),
        lex("sibilant", &[S, Ih, B, Schwa, L, Schwa, N, T], 0),
        lex("sibling", &[S, Ih, B, L, Ih, Ng], 0),
        lex("sick", &[S, Ih, K], 0),
        lex("side", &[S, Ah, Ee, D], 0),
        lex2("sidewalk", &[S, Ah, Ee, D, W, Aw, K], 0, 2),
        lex("siege", &[S, Ee, D, Zh], 0),
        lex("sieve", &[S, Ih, V], 0),
        lex("sift", &[S, Ih, F, T], 0),
        lex("sigh", &[S, Ah, Ee], 0),
        lex("sight", &[S, Ah, Ee, T], 0),
        lex("sign", &[S, Ah, Ee, N], 0),
        lex("signal", &[S, Ih, G, N, Schwa, L], 0),
        lex("signature", &[S, Ih, G, N, Schwa, T, Sh, Er], 0),
        lex(
            "significant",
            &[S, Ih, G, N, Ih, F, Schwa, K, Schwa, N, T],
            1,
        ),
        lex2("signify", &[S, Ih, G, N, Schwa, F, Ah, Ee], 0, 2),
        lex("silence", &[S, Ah, Ee, L, Schwa, N, S], 0),
        lex("silent", &[S, Ah, Ee, L, Schwa, N, T], 0),
        lex2("silhouette", &[S, Ih, L, Oo, Eh, T], 2, 0),
        lex("silica", &[S, Ih, L, Ih, K, Schwa], 0),
        lex2("silicon", &[S, Ih, L, Ih, K, Ah, N], 0, 2),
        lex("silk", &[S, Ih, L, K], 0),
        lex("silky", &[S, Ih, L, K, Ee], 0),
        lex("sill", &[S, Ih, L], 0),
        lex("silly", &[S, Ih, L, Ee], 0),
        lex("silo", &[S, Ah, Ee, L, Oh, Uu], 0),
        lex("silt", &[S, Ih, L, T], 0),
        lex("silver", &[S, Ih, L, V, Er], 0),
        lex("similar", &[S, Ih, M, Schwa, L, Er], 0),
        lex("simmer", &[S, Ih, M, Er], 0),
        lex("simone", &[S, Ih, M, Oh, Uu, N], 1),
        lex("simple", &[S, Ih, M, P, Schwa, L], 0),
        lex2("simplify", &[S, Ih, M, P, L, Schwa, F, Ah, Ee], 0, 2),
        lex("simply", &[S, Ih, M, P, L, Ee], 0),
        lex2("simulate", &[S, Ih, M, Y, Schwa, L, Eh, Ee, T], 0, 2),
        lex2(
            "simulation",
            &[S, Ih, M, Y, Schwa, L, Eh, Ee, Sh, Schwa, N],
            2,
            0,
        ),
        lex2(
            "simultaneous",
            &[S, Ah, Ee, M, Schwa, L, T, Eh, Ee, N, Ee, Schwa, S],
            3,
            0,
        ),
        lex("sin", &[S, Ih, N], 0),
        lex("since", &[S, Ih, N, S], 0),
        lex("sincere", &[S, Ih, N, S, Ih, R], 1),
        lex("sine", &[S, Ah, Ee, N], 0),
        lex("sing", &[S, Ih, Ng], 0),
        lex("singer", &[S, Ih, Ng, Er], 0),
        lex("singing", &[S, Ih, Ng, Ih, Ng], 0),
        lex("single", &[S, Ih, Ng, G, Schwa, L], 0),
        lex("singular", &[S, Ih, Ng, G, Y, Schwa, L, Er], 0),
        lex("sinister", &[S, Ih, N, Ih, S, T, Er], 0),
        lex("sink", &[S, Ih, Ng, K], 0),
        lex("sinus", &[S, Ah, Ee, N, Schwa, S], 0),
        lex("sip", &[S, Ih, P], 0),
        lex("siphon", &[S, Ah, Ee, F, Schwa, N], 0),
        lex("sir", &[S, Er], 0),
        lex2("sircaa", &[S, Er, K, Ah], 0, 1),
        lex("siren", &[S, Ah, Ee, R, Schwa, N], 0),
        lex2("sirloin", &[S, Er, L, Aw, Ee, N], 0, 1),
        lex("sister", &[S, Ih, S, T, Er], 0),
        lex("sit", &[S, Ih, T], 0),
        lex("site", &[S, Ah, Ee, T], 0),
        lex("sitting", &[S, Ih, T, Ih, Ng], 0),
        lex2("situate", &[S, Ih, T, Sh, Oo, Eh, Ee, T], 0, 2),
        lex2("situation", &[S, Ih, T, Sh, Oo, Eh, Ee, Sh, Schwa, N], 2, 0),
        lex("six", &[S, Ih, K, S], 0),
        lex2("sixteen", &[S, Ih, K, S, T, Ee, N], 1, 0),
        lex2("sixteenth", &[S, Ih, K, S, T, Ee, N, Th], 1, 0),
        lex("sixth", &[S, Ih, K, S, Th], 0),
        lex("sixtieth", &[S, Ih, K, S, T, Ee, Schwa, Th], 0),
        lex("sixty", &[S, Ih, K, S, T, Ee], 0),
        lex("size", &[S, Ah, Ee, Z], 0),
        lex("sizzle", &[S, Ih, Z, Schwa, L], 0),
        lex("skate", &[S, K, Eh, Ee, T], 0),
        lex("skeleton", &[S, K, Eh, L, Schwa, T, Schwa, N], 0),
        lex("skeptic", &[S, K, Eh, P, T, Ih, K], 0),
        lex("sketch", &[S, K, Eh, T, Sh], 0),
        lex("skew", &[S, K, Y, Oo], 0),
        lex("ski", &[S, K, Ee], 0),
        lex("skid", &[S, K, Ih, D], 0),
        lex("skif", &[S, K, Ih, F], 0),
        lex("skiff", &[S, K, Ih, F], 0),
        lex("skill", &[S, K, Ih, L], 0),
        lex("skim", &[S, K, Ih, M], 0),
        lex("skin", &[S, K, Ih, N], 0),
        lex("skinny", &[S, K, Ih, N, Ee], 0),
        lex("skip", &[S, K, Ih, P], 0),
        lex("skirmish", &[S, K, Er, M, Ih, Sh], 0),
        lex("skirt", &[S, K, Er, T], 0),
        lex("skull", &[S, K, Uh, L], 0),
        lex("skunk", &[S, K, Uh, Ng, K], 0),
        lex("sky", &[S, K, Ah, Ee], 0),
        lex("slab", &[S, L, Ae, B], 0),
        lex("slack", &[S, L, Ae, K], 0),
        lex("slain", &[S, L, Eh, Ee, N], 0),
        lex("slam", &[S, L, Ae, M], 0),
        lex("slander", &[S, L, Ae, N, D, Er], 0),
        lex("slang", &[S, L, Ae, Ng], 0),
        lex("slant", &[S, L, Ae, N, T], 0),
        lex("slap", &[S, L, Ae, P], 0),
        lex("slash", &[S, L, Ae, Sh], 0),
        lex("slate", &[S, L, Eh, Ee, T], 0),
        lex("slaughter", &[S, L, Aw, T, Er], 0),
        lex("slave", &[S, L, Eh, Ee, V], 0),
        lex("slavic", &[S, L, Ah, V, Ih, K], 0),
        lex("slay", &[S, L, Eh, Ee], 0),
        lex("sled", &[S, L, Eh, D], 0),
        lex("sledge", &[S, L, Eh, D, Zh], 0),
        lex("sleek", &[S, L, Ee, K], 0),
        lex("sleep", &[S, L, Ee, P], 0),
        lex("sleet", &[S, L, Ee, T], 0),
        lex("sleeve", &[S, L, Ee, V], 0),
        lex("sleigh", &[S, L, Eh, Ee], 0),
        lex("slender", &[S, L, Eh, N, D, Er], 0),
        lex("slept", &[S, L, Eh, P, T], 0),
        lex("slew", &[S, L, Oo], 0),
        lex("slice", &[S, L, Ah, Ee, S], 0),
        lex("slick", &[S, L, Ih, K], 0),
        lex("slid", &[S, L, Ih, D], 0),
        lex("slide", &[S, L, Ah, Ee, D], 0),
        lex("slight", &[S, L, Ah, Ee, T], 0),
        lex("slightly", &[S, L, Ah, Ee, T, L, Ee], 0),
        lex("slim", &[S, L, Ih, M], 0),
        lex("slime", &[S, L, Ah, Ee, M], 0),
        lex("sling", &[S, L, Ih, Ng], 0),
        lex("slip", &[S, L, Ih, P], 0),
        lex("slipper", &[S, L, Ih, P, Er], 0),
        lex("slippery", &[S, L, Ih, P, Er, Ee], 0),
        lex("slit", &[S, L, Ih, T], 0),
        lex("slither", &[S, L, Ih, Dh, Er], 0),
        lex("slogan", &[S, L, Oh, Uu, G, Schwa, N], 0),
        lex("slope", &[S, L, Oh, Uu, P], 0),
        lex("slot", &[S, L, Ah, T], 0),
        lex("sloth", &[S, L, Aw, Th], 0),
        lex("slouch", &[S, L, Ah, Oo, T, Sh], 0),
        lex("slough", &[S, L, Uh, F], 0),
        lex("slow", &[S, L, Oh, Uu], 0),
        lex("slowly", &[S, L, Oh, Uu, L, Ee], 0),
        lex("sludge", &[S, L, Uh, D, Zh], 0),
        lex("slug", &[S, L, Uh, G], 0),
        lex("slum", &[S, L, Uh, M], 0),
        lex("slumber", &[S, L, Uh, M, B, Er], 0),
        lex("slump", &[S, L, Uh, M, P], 0),
        lex("slur", &[S, L, Er], 0),
        lex("sly", &[S, L, Ah, Ee], 0),
        lex("smack", &[S, M, Ae, K], 0),
        lex("small", &[S, M, Aw, L], 0),
        lex("smart", &[S, M, Ah, R, T], 0),
        lex("smash", &[S, M, Ae, Sh], 0),
        lex("smear", &[S, M, Ih, R], 0),
        lex("smell", &[S, M, Eh, L], 0),
        lex("smelt", &[S, M, Eh, L, T], 0),
        lex("smile", &[S, M, Ah, Ee, L], 0),
        lex("smirk", &[S, M, Er, K], 0),
        lex("smith", &[S, M, Ih, Th], 0),
        lex("smog", &[S, M, Ah, G], 0),
        lex("smoke", &[S, M, Oh, Uu, K], 0),
        lex("smokey", &[S, M, Oh, Uu, K, Ee], 0),
        lex("smoky", &[S, M, Oh, Uu, K, Ee], 0),
        lex("smolder", &[S, M, Oh, Uu, L, D, Er], 0),
        lex("smooth", &[S, M, Oo, Dh], 0),
        lex("smudge", &[S, M, Uh, D, Zh], 0),
        lex("smug", &[S, M, Uh, G], 0),
        lex("smuggle", &[S, M, Uh, G, Schwa, L], 0),
        lex("snack", &[S, N, Ae, K], 0),
        lex("snag", &[S, N, Ae, G], 0),
        lex("snail", &[S, N, Eh, Ee, L], 0),
        lex("snake", &[S, N, Eh, Ee, K], 0),
        lex("snap", &[S, N, Ae, P], 0),
        lex("snare", &[S, N, Eh, R], 0),
        lex("snarl", &[S, N, Ah, R, L], 0),
        lex("snatch", &[S, N, Ae, T, Sh], 0),
        lex("sneak", &[S, N, Ee, K], 0),
        lex("sneaker", &[S, N, Ee, K, Er], 0),
        lex("sneer", &[S, N, Ih, R], 0),
        lex("sneeze", &[S, N, Ee, Z], 0),
        lex("sniff", &[S, N, Ih, F], 0),
        lex("snip", &[S, N, Ih, P], 0),
        lex("sniper", &[S, N, Ah, Ee, P, Er], 0),
        lex("snob", &[S, N, Ah, B], 0),
        lex("snoop", &[S, N, Oo, P], 0),
        lex("snooze", &[S, N, Oo, Z], 0),
        lex("snore", &[S, N, Aw, R], 0),
        lex("snorkel", &[S, N, Aw, R, K, Schwa, L], 0),
        lex("snort", &[S, N, Aw, R, T], 0),
        lex("snout", &[S, N, Ah, Oo, T], 0),
        lex("snow", &[S, N, Oh, Uu], 0),
        lex("snowy", &[S, N, Oh, Uu, Ee], 0),
        lex("snub", &[S, N, Uh, B], 0),
        lex("snug", &[S, N, Uh, G], 0),
        lex("snuggle", &[S, N, Uh, G, Schwa, L], 0),
        lex("so", &[S, Oh, Uu], 0),
        lex("soak", &[S, Oh, Uu, K], 0),
        lex("soap", &[S, Oh, Uu, P], 0),
        lex("soar", &[S, Aw, R], 0),
        lex("sob", &[S, Ah, B], 0),
        lex("sober", &[S, Oh, Uu, B, Er], 0),
        lex("soccer", &[S, Ah, K, Er], 0),
        lex("social", &[S, Oh, Uu, Sh, Schwa, L], 0),
        lex("society", &[S, Schwa, S, Ah, Ee, Schwa, T, Ee], 1),
        lex("sock", &[S, Ah, K], 0),
        lex("socket", &[S, Ah, K, Ih, T], 0),
        lex("soda", &[S, Oh, Uu, D, Schwa], 0),
        lex("sodium", &[S, Oh, Uu, D, Ee, Schwa, M], 0),
        lex("sofa", &[S, Oh, Uu, F, Schwa], 0),
        lex("soft", &[S, Aw, F, T], 0),
        lex("soften", &[S, Aw, F, Schwa, N], 0),
        lex("softly", &[S, Aw, F, T, L, Ee], 0),
        lex2("software", &[S, Aw, F, T, W, Eh, R], 0, 1),
        lex("soggy", &[S, Ah, G, Ee], 0),
        lex("soil", &[S, Aw, Ee, L], 0),
        lex("solar", &[S, Oh, Uu, L, Er], 0),
        lex("solder", &[S, Ah, D, Er], 0),
        lex("soldier", &[S, Oh, Uu, L, D, Zh, Er], 0),
        lex("soldiers", &[S, Oh, Uu, L, D, Zh, Er, Z], 0),
        lex("sole", &[S, Oh, Uu, L], 0),
        lex("solemn", &[S, Ah, L, Schwa, M], 0),
        lex("solicit", &[S, Schwa, L, Ih, S, Ih, T], 1),
        lex("solid", &[S, Ah, L, Ih, D], 0),
        lex2("solitary", &[S, Ah, L, Schwa, T, Eh, R, Ee], 0, 2),
        lex2("solitude", &[S, Ah, L, Schwa, T, Oo, D], 0, 2),
        lex("solo", &[S, Oh, Uu, L, Oh, Uu], 0),
        lex("soluble", &[S, Ah, L, Y, Schwa, B, Schwa, L], 0),
        lex("solution", &[S, Schwa, L, Oo, Sh, Schwa, N], 1),
        lex("solve", &[S, Ah, L, V], 0),
        lex("solvent", &[S, Ah, L, V, Schwa, N, T], 0),
        lex("somber", &[S, Ah, M, B, Er], 0),
        lex("some", &[S, Uh, M], 0),
        lex2("somebody", &[S, Uh, M, B, Ah, D, Ee], 0, 1),
        lex2("someday", &[S, Uh, M, D, Eh, Ee], 0, 1),
        lex2("somehow", &[S, Uh, M, H, Ah, Oo], 0, 1),
        lex2("someone", &[S, Uh, M, W, Uh, N], 0, 1),
        lex2("someone's", &[S, Uh, M, W, Uh, N, Z], 0, 1),
        lex2("something", &[S, Uh, M, Th, Ih, Ng], 0, 1),
        lex2("sometimes", &[S, Uh, M, T, Ah, Ee, M, Z], 0, 1),
        lex2("somewhat", &[S, Uh, M, W, Uh, T], 0, 1),
        lex2("somewhere", &[S, Uh, M, W, Eh, R], 0, 1),
        lex("son", &[S, Uh, N], 0),
        lex2("sonar", &[S, Oh, Uu, N, Ah, R], 0, 2),
        lex("sonata", &[S, Schwa, N, Ah, T, Schwa], 1),
        lex("song", &[S, Aw, Ng], 0),
        lex("songs", &[S, Aw, Ng, Z], 0),
        lex("sonic", &[S, Ah, N, Ih, K], 0),
        lex("sonnet", &[S, Ah, N, Ih, T], 0),
        lex("soon", &[S, Oo, N], 0),
        lex("soothe", &[S, Oo, Dh], 0),
        lex("sophia", &[S, Oh, Uu, F, Ee, Schwa], 2),
        lex("sophie", &[S, Oh, Uu, F, Ee], 0),
        lex2(
            "sophisticated",
            &[S, Schwa, F, Ih, S, T, Schwa, K, Eh, Ee, T, Ih, D],
            1,
            3,
        ),
        lex2("sophomore", &[S, Ah, F, M, Aw, R], 0, 1),
        lex("soprano", &[S, Schwa, P, R, Ae, N, Oh, Uu], 1),
        lex("sorcerer", &[S, Aw, R, S, Er, Er], 0),
        lex("sore", &[S, Aw, R], 0),
        lex("sorrow", &[S, Ah, R, Oh, Uu], 0),
        lex("sorry", &[S, Ah, R, Ee], 0),
        lex("sort", &[S, Aw, R, T], 0),
        lex("sorta", &[S, Aw, R, T, Schwa], 0),
        lex("sought", &[S, Aw, T], 0),
        lex("soul", &[S, Oh, Uu, L], 0),
        lex("sound", &[S, Ah, Oo, N, D], 0),
        lex("sounds", &[S, Ah, Oo, N, D, Z], 0),
        lex("soup", &[S, Oo, P], 0),
        lex("sour", &[S, Ah, Oo, Er], 0),
        lex("source", &[S, Aw, R, S], 0),
        lex("south", &[S, Ah, Oo, Th], 0),
        lex("southern", &[S, Uh, Dh, Er, N], 0),
        lex2("souvenir", &[S, Oo, V, Schwa, N, Ih, R], 2, 0),
        lex("sovereign", &[S, Ah, V, R, Schwa, N], 0),
        lex("sow", &[S, Oh, Uu], 0),
        lex("sown", &[S, Oh, Uu, N], 0),
        lex("soy", &[S, Aw, Ee], 0),
        lex("space", &[S, P, Eh, Ee, S], 0),
        lex("spacious", &[S, P, Eh, Ee, Sh, Schwa, S], 0),
        lex("spade", &[S, P, Eh, Ee, D], 0),
        lex("spaghetti", &[S, P, Schwa, G, Eh, T, Ee], 1),
        lex("spain", &[S, P, Eh, Ee, N], 0),
        lex("span", &[S, P, Ae, N], 0),
        lex("spanish", &[S, P, Ae, N, Ih, Sh], 0),
        lex("spank", &[S, P, Ae, Ng, K], 0),
        lex("spare", &[S, P, Eh, R], 0),
        lex("spark", &[S, P, Ah, R, K], 0),
        lex("sparkle", &[S, P, Ah, R, K, Schwa, L], 0),
        lex("sparrow", &[S, P, Eh, R, Oh, Uu], 0),
        lex("sparse", &[S, P, Ah, R, S], 0),
        lex("spasm", &[S, P, Ae, Z, Schwa, M], 0),
        lex("spatial", &[S, P, Eh, Ee, Sh, Schwa, L], 0),
        lex("spawn", &[S, P, Aw, N], 0),
        lex("speak", &[S, P, Ee, K], 0),
        lex("speaker", &[S, P, Ee, K, Er], 0),
        lex("speakers", &[S, P, Ee, K, Er, Z], 0),
        lex("speaking", &[S, P, Ee, K, Ih, Ng], 0),
        lex("spear", &[S, P, Ih, R], 0),
        lex("special", &[S, P, Eh, Sh, Schwa, L], 0),
        lex("specialist", &[S, P, Eh, Sh, Schwa, L, Ih, S, T], 0),
        lex("specialty", &[S, P, Eh, Sh, Schwa, L, T, Ee], 0),
        lex("species", &[S, P, Ee, Sh, Ee, Z], 0),
        lex("specific", &[S, P, Schwa, S, Ih, F, Ih, K], 1),
        lex2("specify", &[S, P, Eh, S, Schwa, F, Ah, Ee], 0, 2),
        lex("specimen", &[S, P, Eh, S, Schwa, M, Schwa, N], 0),
        lex("speck", &[S, P, Eh, K], 0),
        lex("spectacle", &[S, P, Eh, K, T, Schwa, K, Schwa, L], 0),
        lex("spectacular", &[S, P, Eh, K, T, Ae, K, Y, Schwa, L, Er], 1),
        lex("spectra", &[S, P, Eh, K, T, R, Schwa], 0),
        lex("spectral", &[S, P, Eh, K, T, R, Schwa, L], 0),
        lex("spectrum", &[S, P, Eh, K, T, R, Schwa, M], 0),
        lex2("speculate", &[S, P, Eh, K, Y, Schwa, L, Eh, Ee, T], 0, 2),
        lex("speech", &[S, P, Ee, T, Sh], 0),
        lex("speed", &[S, P, Ee, D], 0),
        lex("spell", &[S, P, Eh, L], 0),
        lex("spend", &[S, P, Eh, N, D], 0),
        lex("spent", &[S, P, Eh, N, T], 0),
        lex("sphere", &[S, F, Ih, R], 0),
        lex("spice", &[S, P, Ah, Ee, S], 0),
        lex("spicy", &[S, P, Ah, Ee, S, Ee], 0),
        lex("spider", &[S, P, Ah, Ee, D, Er], 0),
        lex("spike", &[S, P, Ah, Ee, K], 0),
        lex("spill", &[S, P, Ih, L], 0),
        lex("spin", &[S, P, Ih, N], 0),
        lex("spinach", &[S, P, Ih, N, Ih, T, Sh], 0),
        lex("spinal", &[S, P, Ah, Ee, N, Schwa, L], 0),
        lex("spindle", &[S, P, Ih, N, D, Schwa, L], 0),
        lex("spine", &[S, P, Ah, Ee, N], 0),
        lex("spiral", &[S, P, Ah, Ee, R, Schwa, L], 0),
        lex("spire", &[S, P, Ah, Ee, Er], 0),
        lex("spirit", &[S, P, Ih, R, Ih, T], 0),
        lex("spiritual", &[S, P, Ih, R, Ih, T, Sh, Oo, Schwa, L], 0),
        lex("spit", &[S, P, Ih, T], 0),
        lex("spite", &[S, P, Ah, Ee, T], 0),
        lex("splash", &[S, P, L, Ae, Sh], 0),
        lex("splendid", &[S, P, L, Eh, N, D, Ih, D], 0),
        lex("splice", &[S, P, L, Ah, Ee, S], 0),
        lex("splinter", &[S, P, L, Ih, N, T, Er], 0),
        lex("split", &[S, P, L, Ih, T], 0),
        lex("spoil", &[S, P, Aw, Ee, L], 0),
        lex("spoke", &[S, P, Oh, Uu, K], 0),
        lex("spoken", &[S, P, Oh, Uu, K, Schwa, N], 0),
        lex("spokesman", &[S, P, Oh, Uu, K, S, M, Schwa, N], 0),
        lex("sponge", &[S, P, Uh, N, D, Zh], 0),
        lex("sponsor", &[S, P, Ah, N, S, Er], 0),
        lex("spontaneous", &[S, P, Ah, N, T, Eh, Ee, N, Ee, Schwa, S], 1),
        lex("spook", &[S, P, Oo, K], 0),
        lex("spool", &[S, P, Oo, L], 0),
        lex("spoon", &[S, P, Oo, N], 0),
        lex("spore", &[S, P, Aw, R], 0),
        lex("sport", &[S, P, Aw, R, T], 0),
        lex("spot", &[S, P, Ah, T], 0),
        lex2("spotlight", &[S, P, Ah, T, L, Ah, Ee, T], 0, 1),
        lex("spouse", &[S, P, Ah, Oo, S], 0),
        lex("spout", &[S, P, Ah, Oo, T], 0),
        lex("sprain", &[S, P, R, Eh, Ee, N], 0),
        lex("sprang", &[S, P, R, Ae, Ng], 0),
        lex("sprawl", &[S, P, R, Aw, L], 0),
        lex("spray", &[S, P, R, Eh, Ee], 0),
        lex("spread", &[S, P, R, Eh, D], 0),
        lex("spree", &[S, P, R, Ee], 0),
        lex("spring", &[S, P, R, Ih, Ng], 0),
        lex("sprinkle", &[S, P, R, Ih, Ng, K, Schwa, L], 0),
        lex("sprint", &[S, P, R, Ih, N, T], 0),
        lex("sprite", &[S, P, R, Ah, Ee, T], 0),
        lex("sprout", &[S, P, R, Ah, Oo, T], 0),
        lex("spruce", &[S, P, R, Oo, S], 0),
        lex("sprung", &[S, P, R, Uh, Ng], 0),
        lex("spun", &[S, P, Uh, N], 0),
        lex("spur", &[S, P, Er], 0),
        lex("spurn", &[S, P, Er, N], 0),
        lex("spurt", &[S, P, Er, T], 0),
        lex("spy", &[S, P, Ah, Ee], 0),
        lex("squad", &[S, K, W, Ah, D], 0),
        lex("squall", &[S, K, W, Aw, L], 0),
        lex("square", &[S, K, W, Eh, R], 0),
        lex("squash", &[S, K, W, Ah, Sh], 0),
        lex("squat", &[S, K, W, Ah, T], 0),
        lex("squeak", &[S, K, W, Ee, K], 0),
        lex("squeal", &[S, K, W, Ee, L], 0),
        lex("squeeze", &[S, K, W, Ee, Z], 0),
        lex("squid", &[S, K, W, Ih, D], 0),
        lex("squint", &[S, K, W, Ih, N, T], 0),
        lex("squire", &[S, K, W, Ah, Ee, Er], 0),
        lex("squirm", &[S, K, W, Er, M], 0),
        lex("squirrel", &[S, K, W, Er, Schwa, L], 0),
        lex("squirt", &[S, K, W, Er, T], 0),
        lex("stab", &[S, T, Ae, B], 0),
        lex2("stabilize", &[S, T, Eh, Ee, B, Schwa, L, Ah, Ee, Z], 0, 3),
        lex("stable", &[S, T, Eh, Ee, B, Schwa, L], 0),
        lex("stack", &[S, T, Ae, K], 0),
        lex("stadium", &[S, T, Eh, Ee, D, Ee, Schwa, M], 0),
        lex("staff", &[S, T, Ae, F], 0),
        lex("stag", &[S, T, Ae, G], 0),
        lex("stage", &[S, T, Eh, Ee, D, Zh], 0),
        lex("stagger", &[S, T, Ae, G, Er], 0),
        lex("stagnant", &[S, T, Ae, G, N, Schwa, N, T], 0),
        lex("stain", &[S, T, Eh, Ee, N], 0),
        lex("stair", &[S, T, Eh, R], 0),
        lex("stake", &[S, T, Eh, Ee, K], 0),
        lex("stale", &[S, T, Eh, Ee, L], 0),
        lex("stalk", &[S, T, Aw, K], 0),
        lex("stalker", &[S, T, Aw, K, Er], 0),
        lex("stalkers", &[S, T, Aw, K, Er, Z], 0),
        lex("stall", &[S, T, Aw, L], 0),
        lex("stamina", &[S, T, Ae, M, Schwa, N, Schwa], 0),
        lex("stamp", &[S, T, Ae, M, P], 0),
        lex("stance", &[S, T, Ae, N, S], 0),
        lex("stand", &[S, T, Ae, N, D], 0),
        lex("standard", &[S, T, Ae, N, D, Er, D], 0),
        lex("standing", &[S, T, Ae, N, D, Ih, Ng], 0),
        lex2("standpoint", &[S, T, Ae, N, D, P, Aw, Ee, N, T], 0, 1),
        lex("stanza", &[S, T, Ae, N, Z, Schwa], 0),
        lex("staple", &[S, T, Eh, Ee, P, Schwa, L], 0),
        lex("star", &[S, T, Ah, R], 0),
        lex("starch", &[S, T, Ah, R, T, Sh], 0),
        lex("stare", &[S, T, Eh, R], 0),
        lex("stark", &[S, T, Ah, R, K], 0),
        lex2("starlight", &[S, T, Ah, R, L, Ah, Ee, T], 0, 1),
        lex("stars", &[S, T, Ah, R, Z], 0),
        lex("start", &[S, T, Ah, R, T], 0),
        lex("startle", &[S, T, Ah, R, T, Schwa, L], 0),
        lex("starve", &[S, T, Ah, R, V], 0),
        lex("state", &[S, T, Eh, Ee, T], 0),
        lex("statement", &[S, T, Eh, Ee, T, M, Schwa, N, T], 0),
        lex("static", &[S, T, Ae, T, Ih, K], 0),
        lex("station", &[S, T, Eh, Ee, Sh, Schwa, N], 0),
        lex("statue", &[S, T, Ae, T, Sh, Oo], 0),
        lex("stature", &[S, T, Ae, T, Sh, Er], 0),
        lex("status", &[S, T, Ae, T, Schwa, S], 0),
        lex2("statute", &[S, T, Ae, T, Sh, Oo, T], 0, 1),
        lex("stay", &[S, T, Eh, Ee], 0),
        lex2("steadfast", &[S, T, Eh, D, F, Ae, S, T], 0, 1),
        lex("steadier", &[S, T, Eh, D, Ee, Er], 0),
        lex("steadiest", &[S, T, Eh, D, Ee, Schwa, S, T], 0),
        lex("steadily", &[S, T, Eh, D, Schwa, L, Ee], 0),
        lex("steadiness", &[S, T, Eh, D, Ee, N, Schwa, S], 0),
        lex("steady", &[S, T, Eh, D, Ee], 0),
        lex("steak", &[S, T, Eh, Ee, K], 0),
        lex("steal", &[S, T, Ee, L], 0),
        lex("stealth", &[S, T, Eh, L, Th], 0),
        lex("steam", &[S, T, Ee, M], 0),
        lex("steed", &[S, T, Ee, D], 0),
        lex("steel", &[S, T, Ee, L], 0),
        lex("steep", &[S, T, Ee, P], 0),
        lex("steer", &[S, T, Ih, R], 0),
        lex("stellar", &[S, T, Eh, L, Er], 0),
        lex("stem", &[S, T, Eh, M], 0),
        lex("stench", &[S, T, Eh, N, T, Sh], 0),
        lex("stencil", &[S, T, Eh, N, S, Schwa, L], 0),
        lex("step", &[S, T, Eh, P], 0),
        lex("stephen", &[S, T, Ee, V, Schwa, N], 0),
        lex("stereo", &[S, T, Eh, R, Ee, Oh, Uu], 0),
        lex("sterile", &[S, T, Eh, R, Schwa, L], 0),
        lex("stern", &[S, T, Er, N], 0),
        lex("steven", &[S, T, Ee, V, Schwa, N], 0),
        lex("stew", &[S, T, Oo], 0),
        lex("steward", &[S, T, Oo, Er, D], 0),
        lex("stick", &[S, T, Ih, K], 0),
        lex("sticky", &[S, T, Ih, K, Ee], 0),
        lex("stiff", &[S, T, Ih, F], 0),
        lex("stiffness", &[S, T, Ih, F, N, Schwa, S], 0),
        lex("stifle", &[S, T, Ah, Ee, F, Schwa, L], 0),
        lex("stigma", &[S, T, Ih, G, M, Schwa], 0),
        lex("still", &[S, T, Ih, L], 0),
        lex("stilt", &[S, T, Ih, L, T], 0),
        lex2("stimulate", &[S, T, Ih, M, Y, Schwa, L, Eh, Ee, T], 0, 2),
        lex("stimulus", &[S, T, Ih, M, Y, Schwa, L, Schwa, S], 0),
        lex("sting", &[S, T, Ih, Ng], 0),
        lex("stingy", &[S, T, Ih, N, D, Zh, Ee], 0),
        lex("stink", &[S, T, Ih, Ng, K], 0),
        lex("stint", &[S, T, Ih, N, T], 0),
        lex("stipend", &[S, T, Ah, Ee, P, Eh, N, D], 0),
        lex("stir", &[S, T, Er], 0),
        lex("stitch", &[S, T, Ih, T, Sh], 0),
        lex("stock", &[S, T, Ah, K], 0),
        lex("stoic", &[S, T, Oh, Uu, Ih, K], 0),
        lex("stoke", &[S, T, Oh, Uu, K], 0),
        lex("stole", &[S, T, Oh, Uu, L], 0),
        lex("stolen", &[S, T, Oh, Uu, L, Schwa, N], 0),
        lex("stomach", &[S, T, Uh, M, Schwa, K], 0),
        lex("stomp", &[S, T, Ah, M, P], 0),
        lex("stone", &[S, T, Oh, Uu, N], 0),
        lex("stood", &[S, T, Uu, D], 0),
        lex("stool", &[S, T, Oo, L], 0),
        lex("stoop", &[S, T, Oo, P], 0),
        lex("stop", &[S, T, Ah, P], 0),
        lex("storage", &[S, T, Aw, R, Ih, D, Zh], 0),
        lex("store", &[S, T, Aw, R], 0),
        lex("stories", &[S, T, Aw, R, Ee, Z], 0),
        lex("stork", &[S, T, Aw, R, K], 0),
        lex("storm", &[S, T, Aw, R, M], 0),
        lex("stormy", &[S, T, Aw, R, M, Ee], 0),
        lex("story", &[S, T, Aw, R, Ee], 0),
        lex2("storyteller", &[S, T, Aw, R, Ee, T, Eh, L, Er], 0, 2),
        lex2("storytelling", &[S, T, Aw, R, Ee, T, Eh, L, Ih, Ng], 0, 2),
        lex("stout", &[S, T, Ah, Oo, T], 0),
        lex("stove", &[S, T, Oh, Uu, V], 0),
        lex("stow", &[S, T, Oh, Uu], 0),
        lex("straddle", &[S, T, R, Ae, D, Schwa, L], 0),
        lex("straight", &[S, T, R, Eh, Ee, T], 0),
        lex("strain", &[S, T, R, Eh, Ee, N], 0),
        lex("strait", &[S, T, R, Eh, Ee, T], 0),
        lex("strand", &[S, T, R, Ae, N, D], 0),
        lex("strange", &[S, T, R, Eh, Ee, N, D, Zh], 0),
        lex("stranger", &[S, T, R, Eh, Ee, N, D, Zh, Er], 0),
        lex("strangle", &[S, T, R, Ae, Ng, G, Schwa, L], 0),
        lex("strap", &[S, T, R, Ae, P], 0),
        lex("strata", &[S, T, R, Ae, T, Schwa], 0),
        lex("strategic", &[S, T, R, Schwa, T, Ee, D, Zh, Ih, K], 1),
        lex("strategy", &[S, T, R, Ae, T, Schwa, D, Zh, Ee], 0),
        lex("straw", &[S, T, R, Aw], 0),
        lex2("strawberry", &[S, T, R, Aw, B, Eh, R, Ee], 0, 1),
        lex("stray", &[S, T, R, Eh, Ee], 0),
        lex("streak", &[S, T, R, Ee, K], 0),
        lex("stream", &[S, T, R, Ee, M], 0),
        lex("street", &[S, T, R, Ee, T], 0),
        lex("strength", &[S, T, R, Eh, Ng, K, Th], 0),
        lex("stress", &[S, T, R, Eh, S], 0),
        lex("stretch", &[S, T, R, Eh, T, Sh], 0),
        lex("strew", &[S, T, R, Oo], 0),
        lex("strict", &[S, T, R, Ih, K, T], 0),
        lex("stride", &[S, T, R, Ah, Ee, D], 0),
        lex("strife", &[S, T, R, Ah, Ee, F], 0),
        lex("strike", &[S, T, R, Ah, Ee, K], 0),
        lex("string", &[S, T, R, Ih, Ng], 0),
        lex("strip", &[S, T, R, Ih, P], 0),
        lex("stripe", &[S, T, R, Ah, Ee, P], 0),
        lex("strive", &[S, T, R, Ah, Ee, V], 0),
        lex("strode", &[S, T, R, Oh, Uu, D], 0),
        lex("stroke", &[S, T, R, Oh, Uu, K], 0),
        lex("stroll", &[S, T, R, Oh, Uu, L], 0),
        lex("strong", &[S, T, R, Aw, Ng], 0),
        lex("strongly", &[S, T, R, Aw, Ng, L, Ee], 0),
        lex("struck", &[S, T, R, Uh, K], 0),
        lex("structure", &[S, T, R, Uh, K, T, Sh, Er], 0),
        lex("struggle", &[S, T, R, Uh, G, Schwa, L], 0),
        lex("strum", &[S, T, R, Uh, M], 0),
        lex("strung", &[S, T, R, Uh, Ng], 0),
        lex("strut", &[S, T, R, Uh, T], 0),
        lex("stub", &[S, T, Uh, B], 0),
        lex("stubble", &[S, T, Uh, B, Schwa, L], 0),
        lex("stubborn", &[S, T, Uh, B, Er, N], 0),
        lex("stuck", &[S, T, Uh, K], 0),
        lex("stud", &[S, T, Uh, D], 0),
        lex("student", &[S, T, Oo, D, Schwa, N, T], 0),
        lex("studio", &[S, T, Oo, D, Ee, Oh, Uu], 0),
        lex("studios", &[S, T, Oo, D, Ee, Oh, Uu, Z], 0),
        lex("study", &[S, T, Uh, D, Ee], 0),
        lex("stuff", &[S, T, Uh, F], 0),
        lex("stumble", &[S, T, Uh, M, B, Schwa, L], 0),
        lex("stump", &[S, T, Uh, M, P], 0),
        lex("stun", &[S, T, Uh, N], 0),
        lex("stung", &[S, T, Uh, Ng], 0),
        lex("stunt", &[S, T, Uh, N, T], 0),
        lex("stupid", &[S, T, Oo, P, Ih, D], 0),
        lex("sturdy", &[S, T, Er, D, Ee], 0),
        lex("stutter", &[S, T, Uh, T, Er], 0),
        lex("style", &[S, T, Ah, Ee, L], 0),
        lex("stylish", &[S, T, Ah, Ee, L, Ih, Sh], 0),
        lex("sub", &[S, Uh, B], 0),
        lex("subdued", &[S, Schwa, B, D, Oo, D], 1),
        lex("subject", &[S, Uh, B, D, Zh, Eh, K, T], 0),
        lex2("submarine", &[S, Uh, B, M, Er, Ee, N], 0, 2),
        lex("submerge", &[S, Schwa, B, M, Er, D, Zh], 1),
        lex("submit", &[S, Schwa, B, M, Ih, T], 1),
        lex(
            "subordinate",
            &[S, Schwa, B, Aw, R, D, Schwa, N, Schwa, T],
            1,
        ),
        lex("subscribe", &[S, Schwa, B, S, K, R, Ah, Ee, B], 1),
        lex("subsequent", &[S, Uh, B, S, Schwa, K, W, Schwa, N, T], 0),
        lex("subside", &[S, Schwa, B, S, Ah, Ee, D], 1),
        lex("subsidy", &[S, Uh, B, S, Schwa, D, Ee], 0),
        lex("substance", &[S, Uh, B, S, T, Schwa, N, S], 0),
        lex("substantial", &[S, Schwa, B, S, T, Ae, N, Sh, Schwa, L], 1),
        lex2("substitute", &[S, Uh, B, S, T, Schwa, T, Oo, T], 0, 2),
        lex("subtle", &[S, Uh, T, Schwa, L], 0),
        lex("subtlety", &[S, Uh, T, Schwa, L, T, Ee], 0),
        lex("subtract", &[S, Schwa, B, T, R, Ae, K, T], 1),
        lex("suburb", &[S, Uh, B, Er, B], 0),
        lex2("subway", &[S, Uh, B, W, Eh, Ee], 0, 1),
        lex("succeed", &[S, Schwa, K, S, Ee, D], 1),
        lex("success", &[S, Schwa, K, S, Eh, S], 1),
        lex("successful", &[S, Schwa, K, S, Eh, S, F, Schwa, L], 1),
        lex("successor", &[S, Schwa, K, S, Eh, S, Er], 1),
        lex("succumb", &[S, Schwa, K, Uh, M], 1),
        lex("such", &[S, Uh, T, Sh], 0),
        lex("suck", &[S, Uh, K], 0),
        lex("suction", &[S, Uh, K, Sh, Schwa, N], 0),
        lex("sudden", &[S, Uh, D, Schwa, N], 0),
        lex("suddenly", &[S, Uh, D, Schwa, N, L, Ee], 0),
        lex("sue", &[S, Oo], 0),
        lex("suede", &[S, W, Eh, Ee, D], 0),
        lex("suffer", &[S, Uh, F, Er], 0),
        lex("suffice", &[S, Schwa, F, Ah, Ee, S], 1),
        lex("sufficient", &[S, Schwa, F, Ih, Sh, Schwa, N, T], 1),
        lex2("suffix", &[S, Uh, F, Ih, K, S], 0, 1),
        lex2("suffocate", &[S, Uh, F, Schwa, K, Eh, Ee, T], 0, 2),
        lex("sugar", &[Sh, Uu, G, Er], 0),
        lex("suggest", &[S, Schwa, G, D, Zh, Eh, S, T], 1),
        lex(
            "suggestion",
            &[S, Schwa, G, D, Zh, Eh, S, T, Sh, Schwa, N],
            1,
        ),
        lex("suit", &[S, Oo, T], 0),
        lex("suitable", &[S, Oo, T, Schwa, B, Schwa, L], 0),
        lex2("suitcase", &[S, Oo, T, K, Eh, Ee, S], 0, 1),
        lex("suite", &[S, W, Ee, T], 0),
        lex("sulfur", &[S, Uh, L, F, Er], 0),
        lex("sulk", &[S, Uh, L, K], 0),
        lex("sullen", &[S, Uh, L, Schwa, N], 0),
        lex("sultan", &[S, Uh, L, T, Schwa, N], 0),
        lex("sum", &[S, Uh, M], 0),
        lex("summary", &[S, Uh, M, Er, Ee], 0),
        lex("summer", &[S, Uh, M, Er], 0),
        lex("summit", &[S, Uh, M, Ih, T], 0),
        lex("summon", &[S, Uh, M, Schwa, N], 0),
        lex("sun", &[S, Uh, N], 0),
        lex2("sunday", &[S, Uh, N, D, Eh, Ee], 0, 1),
        lex("sung", &[S, Uh, Ng], 0),
        lex("sunk", &[S, Uh, Ng, K], 0),
        lex("sunken", &[S, Uh, Ng, K, Schwa, N], 0),
        lex2("sunlight", &[S, Uh, N, L, Ah, Ee, T], 0, 1),
        lex("sunny", &[S, Uh, N, Ee], 0),
        lex2("sunrise", &[S, Uh, N, R, Ah, Ee, Z], 0, 1),
        lex2("sunset", &[S, Uh, N, S, Eh, T], 0, 1),
        lex2("sunshine", &[S, Uh, N, Sh, Ah, Ee, N], 0, 1),
        lex("super", &[S, Oo, P, Er], 0),
        lex("superb", &[S, Oo, P, Er, B], 1),
        lex2("superficial", &[S, Oo, P, Er, F, Ih, Sh, Schwa, L], 2, 0),
        lex("superior", &[S, Oo, P, Ih, R, Ee, Er], 1),
        lex2("supervise", &[S, Oo, P, Er, V, Ah, Ee, Z], 0, 2),
        lex("supper", &[S, Uh, P, Er], 0),
        lex("supplement", &[S, Uh, P, L, Schwa, M, Schwa, N, T], 0),
        lex("supply", &[S, Schwa, P, L, Ah, Ee], 1),
        lex("support", &[S, Schwa, P, Aw, R, T], 1),
        lex("suppose", &[S, Schwa, P, Oh, Uu, Z], 1),
        lex("suppress", &[S, Schwa, P, R, Eh, S], 1),
        lex("supreme", &[S, Schwa, P, R, Ee, M], 1),
        lex("sure", &[Sh, Uu, R], 0),
        lex("surely", &[Sh, Uu, R, L, Ee], 0),
        lex("surf", &[S, Er, F], 0),
        lex("surface", &[S, Er, F, Ih, S], 0),
        lex("surge", &[S, Er, D, Zh], 0),
        lex("surgeon", &[S, Er, D, Zh, Schwa, N], 0),
        lex("surgery", &[S, Er, D, Zh, Er, Ee], 0),
        lex2("surname", &[S, Er, N, Eh, Ee, M], 0, 1),
        lex("surpass", &[S, Er, P, Ae, S], 1),
        lex("surplus", &[S, Er, P, L, Uh, S], 0),
        lex("surprise", &[S, Er, P, R, Ah, Ee, Z], 1),
        lex("surrender", &[S, Er, Eh, N, D, Er], 1),
        lex("surround", &[S, Er, Ah, Oo, N, D], 1),
        lex2("survey", &[S, Er, V, Eh, Ee], 0, 1),
        lex("survival", &[S, Er, V, Ah, Ee, V, Schwa, L], 1),
        lex("survive", &[S, Er, V, Ah, Ee, V], 1),
        lex("susan", &[S, Oo, Z, Schwa, N], 0),
        lex("suspect", &[S, Schwa, S, P, Eh, K, T], 1),
        lex("suspend", &[S, Schwa, S, P, Eh, N, D], 1),
        lex("suspense", &[S, Schwa, S, P, Eh, N, S], 1),
        lex("suspicion", &[S, Schwa, S, P, Ih, Sh, Schwa, N], 1),
        lex("suspicious", &[S, Schwa, S, P, Ih, Sh, Schwa, S], 1),
        lex("sustain", &[S, Schwa, S, T, Eh, Ee, N], 1),
        lex("swallow", &[S, W, Ah, L, Oh, Uu], 0),
        lex("swam", &[S, W, Ae, M], 0),
        lex("swamp", &[S, W, Ah, M, P], 0),
        lex("swan", &[S, W, Ah, N], 0),
        lex("swap", &[S, W, Ah, P], 0),
        lex("swarm", &[S, W, Aw, R, M], 0),
        lex("sway", &[S, W, Eh, Ee], 0),
        lex("swear", &[S, W, Eh, R], 0),
        lex("sweat", &[S, W, Eh, T], 0),
        lex("sweater", &[S, W, Eh, T, Er], 0),
        lex("sweep", &[S, W, Ee, P], 0),
        lex("sweet", &[S, W, Ee, T], 0),
        lex("swell", &[S, W, Eh, L], 0),
        lex("swept", &[S, W, Eh, P, T], 0),
        lex("swerve", &[S, W, Er, V], 0),
        lex("swift", &[S, W, Ih, F, T], 0),
        lex("swim", &[S, W, Ih, M], 0),
        lex("swindle", &[S, W, Ih, N, D, Schwa, L], 0),
        lex("swine", &[S, W, Ah, Ee, N], 0),
        lex("swing", &[S, W, Ih, Ng], 0),
        lex("swipe", &[S, W, Ah, Ee, P], 0),
        lex("swirl", &[S, W, Er, L], 0),
        lex("swish", &[S, W, Ih, Sh], 0),
        lex("swiss", &[S, W, Ih, S], 0),
        lex("switch", &[S, W, Ih, T, Sh], 0),
        lex("swivel", &[S, W, Ih, V, Schwa, L], 0),
        lex("swollen", &[S, W, Oh, Uu, L, Schwa, N], 0),
        lex("swoop", &[S, W, Oo, P], 0),
        lex("sword", &[S, Aw, R, D], 0),
        lex("swore", &[S, W, Aw, R], 0),
        lex("sworn", &[S, W, Aw, R, N], 0),
        lex("swum", &[S, W, Uh, M], 0),
        lex("swung", &[S, W, Uh, Ng], 0),
        lex("syllable", &[S, Ih, L, Schwa, B, Schwa, L], 0),
        lex("syllabus", &[S, Ih, L, Schwa, B, Schwa, S], 0),
        lex("symbol", &[S, Ih, M, B, Schwa, L], 0),
        lex("symbolic", &[S, Ih, M, B, Ah, L, Ih, K], 1),
        lex("symmetry", &[S, Ih, M, Schwa, T, R, Ee], 0),
        lex("sympathy", &[S, Ih, M, P, Schwa, Th, Ee], 0),
        lex("symphony", &[S, Ih, M, F, Schwa, N, Ee], 0),
        lex("symptom", &[S, Ih, M, P, T, Schwa, M], 0),
        lex("sync", &[S, Ih, Ng, K], 0),
        lex2("syndrome", &[S, Ih, N, D, R, Oh, Uu, M], 0, 1),
        lex("synonym", &[S, Ih, N, Schwa, N, Ih, M], 0),
        lex2("syntax", &[S, Ih, N, T, Ae, K, S], 0, 1),
        lex("synth", &[S, Ih, N, Th], 0),
        lex("synthesis", &[S, Ih, N, Th, Schwa, S, Ih, S], 0),
        lex2("synthesize", &[S, Ih, N, Th, Schwa, S, Ah, Ee, Z], 0, 2),
        lex2("synthesized", &[S, Ih, N, Th, Schwa, S, Ah, Ee, Z, D], 0, 2),
        lex2(
            "synthesizer",
            &[S, Ih, N, Th, Schwa, S, Ah, Ee, Z, Er],
            0,
            2,
        ),
        lex("syrinx", &[S, Ih, R, Ih, Ng, K, S], 0),
        lex("syrup", &[S, Ih, R, Schwa, P], 0),
        lex("system", &[S, Ih, S, T, Schwa, M], 0),
        lex2("systematic", &[S, Ih, S, T, Schwa, M, Ae, T, Ih, K], 2, 0),
    ];

    const LEX_T: &[LexEntry] = &[
        lex("tab", &[T, Ae, B], 0),
        lex("table", &[T, Eh, Ee, B, Schwa, L], 0),
        lex("tablet", &[T, Ae, B, L, Ih, T], 0),
        lex("taboo", &[T, Schwa, B, Oo], 1),
        lex("tack", &[T, Ae, K], 0),
        lex("tackle", &[T, Ae, K, Schwa, L], 0),
        lex("tact", &[T, Ae, K, T], 0),
        lex("tactic", &[T, Ae, K, T, Ih, K], 0),
        lex("tactical", &[T, Ae, K, T, Ih, K, Schwa, L], 0),
        lex("tag", &[T, Ae, G], 0),
        lex("tail", &[T, Eh, Ee, L], 0),
        lex("tailor", &[T, Eh, Ee, L, Er], 0),
        lex("taint", &[T, Eh, Ee, N, T], 0),
        lex("take", &[T, Eh, Ee, K], 0),
        lex("taken", &[T, Eh, Ee, K, Schwa, N], 0),
        lex("tale", &[T, Eh, Ee, L], 0),
        lex("talent", &[T, Ae, L, Schwa, N, T], 0),
        lex("talisman", &[T, Ae, L, Ih, Z, M, Schwa, N], 0),
        lex("talk", &[T, Aw, K], 0),
        lex("talking", &[T, Aw, K, Ih, Ng], 0),
        lex("tall", &[T, Aw, L], 0),
        lex("tally", &[T, Ae, L, Ee], 0),
        lex("talon", &[T, Ae, L, Schwa, N], 0),
        lex("tame", &[T, Eh, Ee, M], 0),
        lex("tamper", &[T, Ae, M, P, Er], 0),
        lex("tan", &[T, Ae, N], 0),
        lex("tandem", &[T, Ae, N, D, Schwa, M], 0),
        lex("tang", &[T, Ae, Ng], 0),
        lex("tangent", &[T, Ae, N, D, Zh, Schwa, N, T], 0),
        lex2("tangerine", &[T, Ae, N, D, Zh, Er, Ee, N], 2, 0),
        lex("tangible", &[T, Ae, N, D, Zh, Schwa, B, Schwa, L], 0),
        lex("tangle", &[T, Ae, Ng, G, Schwa, L], 0),
        lex("tango", &[T, Ae, Ng, G, Oh, Uu], 0),
        lex("tank", &[T, Ae, Ng, K], 0),
        lex("tantrum", &[T, Ae, N, T, R, Schwa, M], 0),
        lex("tap", &[T, Ae, P], 0),
        lex("tape", &[T, Eh, Ee, P], 0),
        lex("taper", &[T, Eh, Ee, P, Er], 0),
        lex("tapestry", &[T, Ae, P, Schwa, S, T, R, Ee], 0),
        lex("tar", &[T, Ah, R], 0),
        lex("target", &[T, Ah, R, G, Ih, T], 0),
        lex("tariff", &[T, Eh, R, Ih, F], 0),
        lex("tarnish", &[T, Ah, R, N, Ih, Sh], 0),
        lex("tarp", &[T, Ah, R, P], 0),
        lex("tart", &[T, Ah, R, T], 0),
        lex("task", &[T, Ae, S, K], 0),
        lex("tassel", &[T, Ae, S, Schwa, L], 0),
        lex("taste", &[T, Eh, Ee, S, T], 0),
        lex("tasty", &[T, Eh, Ee, S, T, Ee], 0),
        lex("tatter", &[T, Ae, T, Er], 0),
        lex("tattoo", &[T, Ae, T, Oo], 1),
        lex("taught", &[T, Aw, T], 0),
        lex("taunt", &[T, Aw, N, T], 0),
        lex("taut", &[T, Aw, T], 0),
        lex("tavern", &[T, Ae, V, Er, N], 0),
        lex("tax", &[T, Ae, K, S], 0),
        lex("taxi", &[T, Ae, K, S, Ee], 0),
        lex("tea", &[T, Ee], 0),
        lex("teach", &[T, Ee, T, Sh], 0),
        lex("teacher", &[T, Ee, T, Sh, Er], 0),
        lex("teak", &[T, Ee, K], 0),
        lex("team", &[T, Ee, M], 0),
        lex("tear", &[T, Ih, R], 0),
        lex("tease", &[T, Ee, Z], 0),
        lex("tech", &[T, Eh, K], 0),
        lex("technical", &[T, Eh, K, N, Ih, K, Schwa, L], 0),
        lex("technician", &[T, Eh, K, N, Ih, Sh, Schwa, N], 1),
        lex("technique", &[T, Eh, K, N, Ee, K], 1),
        lex("technology", &[T, Eh, K, N, Ah, L, Schwa, D, Zh, Ee], 1),
        lex("tedious", &[T, Ee, D, Ee, Schwa, S], 0),
        lex("teen", &[T, Ee, N], 0),
        lex2("teenager", &[T, Ee, N, Eh, Ee, D, Zh, Er], 0, 1),
        lex("teeth", &[T, Ee, Th], 0),
        lex2("telecom", &[T, Eh, L, Schwa, K, Ah, M], 0, 2),
        lex2("telegram", &[T, Eh, L, Schwa, G, R, Ae, M], 0, 2),
        lex2("telegraph", &[T, Eh, L, Schwa, G, R, Ae, F], 0, 2),
        lex2("telephone", &[T, Eh, L, Schwa, F, Oh, Uu, N], 0, 2),
        lex2("telescope", &[T, Eh, L, Schwa, S, K, Oh, Uu, P], 0, 2),
        lex2("television", &[T, Eh, L, Schwa, V, Ih, Zh, Schwa, N], 0, 2),
        lex("tell", &[T, Eh, L], 0),
        lex("temper", &[T, Eh, M, P, Er], 0),
        lex("temperature", &[T, Eh, M, P, Er, Schwa, T, Sh, Er], 0),
        lex("tempest", &[T, Eh, M, P, Ih, S, T], 0),
        lex("template", &[T, Eh, M, P, L, Ih, T], 0),
        lex("temple", &[T, Eh, M, P, Schwa, L], 0),
        lex("tempo", &[T, Eh, M, P, Oh, Uu], 0),
        lex("temporal", &[T, Eh, M, P, Er, Schwa, L], 0),
        lex2("temporary", &[T, Eh, M, P, Er, Eh, R, Ee], 0, 2),
        lex("tempt", &[T, Eh, M, P, T], 0),
        lex("ten", &[T, Eh, N], 0),
        lex("tenant", &[T, Eh, N, Schwa, N, T], 0),
        lex("tend", &[T, Eh, N, D], 0),
        lex("tendency", &[T, Eh, N, D, Schwa, N, S, Ee], 0),
        lex("tender", &[T, Eh, N, D, Er], 0),
        lex("tendon", &[T, Eh, N, D, Schwa, N], 0),
        lex("tennis", &[T, Eh, N, Ih, S], 0),
        lex("tenor", &[T, Eh, N, Er], 0),
        lex("tense", &[T, Eh, N, S], 0),
        lex("tension", &[T, Eh, N, Sh, Schwa, N], 0),
        lex("tensor", &[T, Eh, N, S, Er], 0),
        lex("tent", &[T, Eh, N, T], 0),
        lex("tentacle", &[T, Eh, N, T, Schwa, K, Schwa, L], 0),
        lex("tentative", &[T, Eh, N, T, Schwa, T, Ih, V], 0),
        lex("tenth", &[T, Eh, N, Th], 0),
        lex("tenure", &[T, Eh, N, Y, Er], 0),
        lex("tepid", &[T, Eh, P, Ih, D], 0),
        lex("term", &[T, Er, M], 0),
        lex("terminal", &[T, Er, M, Schwa, N, Schwa, L], 0),
        lex2("terminate", &[T, Er, M, Schwa, N, Eh, Ee, T], 0, 2),
        lex2("termite", &[T, Er, M, Ah, Ee, T], 0, 1),
        lex("terrace", &[T, Eh, R, Ih, S], 0),
        lex("terrain", &[T, Er, Eh, Ee, N], 1),
        lex("terrible", &[T, Eh, R, Schwa, B, Schwa, L], 0),
        lex("terrific", &[T, Er, Ih, F, Ih, K], 1),
        lex2("terrified", &[T, Eh, R, Ih, F, Ah, Ee, D], 0, 2),
        lex2("terrify", &[T, Eh, R, Schwa, F, Ah, Ee], 0, 2),
        lex2("territory", &[T, Eh, R, Schwa, T, Aw, R, Ee], 0, 2),
        lex("terror", &[T, Eh, R, Er], 0),
        lex("terse", &[T, Er, S], 0),
        lex("tesla", &[T, Eh, S, L, Schwa], 0),
        lex("test", &[T, Eh, S, T], 0),
        lex("testament", &[T, Eh, S, T, Schwa, M, Schwa, N, T], 0),
        lex2("testify", &[T, Eh, S, T, Schwa, F, Ah, Ee], 0, 2),
        lex2("testimony", &[T, Eh, S, T, Schwa, M, Oh, Uu, N, Ee], 0, 2),
        lex("tether", &[T, Eh, Dh, Er], 0),
        lex("text", &[T, Eh, K, S, T], 0),
        lex2("textbook", &[T, Eh, K, S, T, B, Uu, K], 0, 1),
        lex2("textile", &[T, Eh, K, S, T, Ah, Ee, L], 0, 1),
        lex("texture", &[T, Eh, K, S, T, Sh, Er], 0),
        lex("than", &[Dh, Ae, N], 0),
        lex("thank", &[Th, Ae, Ng, K], 0),
        lex("thanks", &[Th, Ae, Ng, K, S], 0),
        lex("that", &[Dh, Ae, T], 0),
        lex("that'd", &[Dh, Ae, T, Schwa, D], 0),
        lex("that'll", &[Dh, Ae, T, Schwa, L], 0),
        lex("that's", &[Dh, Ae, T, S], 0),
        lex("thaw", &[Th, Aw], 0),
        lex("the", &[Dh, Schwa], 0),
        lex("theater", &[Th, Ee, Schwa, T, Er], 0),
        lex("theatre", &[Th, Ee, Schwa, T, Er], 0),
        lex("theft", &[Th, Eh, F, T], 0),
        lex("their", &[Dh, Eh, R], 0),
        lex("theirs", &[Dh, Eh, R, Z], 0),
        lex("them", &[Dh, Eh, M], 0),
        lex("theme", &[Th, Ee, M], 0),
        lex("themselves", &[Dh, Schwa, M, S, Eh, L, V, Z], 1),
        lex("then", &[Dh, Eh, N], 0),
        lex("theology", &[Th, Ee, Ah, L, Schwa, D, Zh, Ee], 1),
        lex("theorem", &[Th, Ih, R, Schwa, M], 0),
        lex2("theoretical", &[Th, Ee, Er, Eh, T, Ih, K, Schwa, L], 2, 0),
        lex("theory", &[Th, Ih, R, Ee], 0),
        lex("therapy", &[Th, Eh, R, Schwa, P, Ee], 0),
        lex("there", &[Dh, Eh, R], 0),
        lex("there'd", &[Dh, Eh, R, D], 0),
        lex("there'll", &[Dh, Eh, R, L], 0),
        lex("there's", &[Dh, Eh, R, Z], 0),
        lex2("thereby", &[Dh, Eh, R, B, Ah, Ee], 1, 0),
        lex2("therefore", &[Dh, Eh, R, F, Aw, R], 0, 1),
        lex("thermal", &[Th, Er, M, Schwa, L], 0),
        lex("thermometer", &[Th, Er, M, Ah, M, Schwa, T, Er], 1),
        lex2("thermostat", &[Th, Er, M, Schwa, S, T, Ae, T], 0, 2),
        lex("these", &[Dh, Ee, Z], 0),
        lex("thesis", &[Th, Ee, S, Ih, S], 0),
        lex("they", &[Dh, Eh, Ee], 0),
        lex("they'd", &[Dh, Eh, Ee, D], 0),
        lex("they'll", &[Dh, Eh, Ee, L], 0),
        lex("they're", &[Dh, Eh, R], 0),
        lex("they've", &[Dh, Eh, Ee, V], 0),
        lex("thick", &[Th, Ih, K], 0),
        lex("thicket", &[Th, Ih, K, Ih, T], 0),
        lex("thief", &[Th, Ee, F], 0),
        lex("thieves", &[Th, Ee, V, Z], 0),
        lex("thigh", &[Th, Ah, Ee], 0),
        lex("thimble", &[Th, Ih, M, B, Schwa, L], 0),
        lex("thin", &[Th, Ih, N], 0),
        lex("thing", &[Th, Ih, Ng], 0),
        lex("things", &[Th, Ih, Ng, Z], 0),
        lex("think", &[Th, Ih, Ng, K], 0),
        lex("third", &[Th, Er, D], 0),
        lex("thirst", &[Th, Er, S, T], 0),
        lex("thirsty", &[Th, Er, S, T, Ee], 0),
        lex2("thirteen", &[Th, Er, T, Ee, N], 1, 0),
        lex2("thirteenth", &[Th, Er, T, Ee, N, Th], 1, 0),
        lex("thirtieth", &[Th, Er, T, Ee, Schwa, Th], 0),
        lex("thirty", &[Th, Er, T, Ee], 0),
        lex("this", &[Dh, Ih, S], 0),
        lex("thistle", &[Th, Ih, S, Schwa, L], 0),
        lex("thomas", &[T, Ah, M, Schwa, S], 0),
        lex("thorn", &[Th, Aw, R, N], 0),
        lex("thorough", &[Th, Er, Oh, Uu], 0),
        lex("those", &[Dh, Oh, Uu, Z], 0),
        lex("though", &[Dh, Oh, Uu], 0),
        lex("thought", &[Th, Aw, T], 0),
        lex("thoughtful", &[Th, Aw, T, F, Schwa, L], 0),
        lex("thousand", &[Th, Ah, Oo, Z, Schwa, N, D], 0),
        lex("thousandth", &[Th, Ah, Oo, Z, Schwa, N, D, Th], 0),
        lex("thrash", &[Th, R, Ae, Sh], 0),
        lex("thread", &[Th, R, Eh, D], 0),
        lex("threat", &[Th, R, Eh, T], 0),
        lex("threaten", &[Th, R, Eh, T, Schwa, N], 0),
        lex("three", &[Th, R, Ee], 0),
        lex2("threshold", &[Th, R, Eh, Sh, H, Oh, Uu, L, D], 0, 1),
        lex("threw", &[Th, R, Oo], 0),
        lex("thrift", &[Th, R, Ih, F, T], 0),
        lex("thrill", &[Th, R, Ih, L], 0),
        lex("thrive", &[Th, R, Ah, Ee, V], 0),
        lex("throat", &[Th, R, Oh, Uu, T], 0),
        lex("throb", &[Th, R, Ah, B], 0),
        lex("throne", &[Th, R, Oh, Uu, N], 0),
        lex("throng", &[Th, R, Aw, Ng], 0),
        lex("throttle", &[Th, R, Ah, T, Schwa, L], 0),
        lex("through", &[Th, R, Oo], 0),
        lex("throughout", &[Th, R, Oo, Ah, Oo, T], 1),
        lex("throw", &[Th, R, Oh, Uu], 0),
        lex("thrown", &[Th, R, Oh, Uu, N], 0),
        lex("thrust", &[Th, R, Uh, S, T], 0),
        lex("thud", &[Th, Uh, D], 0),
        lex("thug", &[Th, Uh, G], 0),
        lex("thumb", &[Th, Uh, M], 0),
        lex("thump", &[Th, Uh, M, P], 0),
        lex("thunder", &[Th, Uh, N, D, Er], 0),
        lex2("thursday", &[Th, Er, Z, D, Eh, Ee], 0, 1),
        lex("thus", &[Th, Uh, S], 0),
        lex("thwart", &[Th, W, Aw, R, T], 0),
        lex("thyme", &[T, Ah, Ee, M], 0),
        lex("tick", &[T, Ih, K], 0),
        lex("ticket", &[T, Ih, K, Ih, T], 0),
        lex("tickle", &[T, Ih, K, Schwa, L], 0),
        lex("tidal", &[T, Ah, Ee, D, Schwa, L], 0),
        lex("tide", &[T, Ah, Ee, D], 0),
        lex("tidy", &[T, Ah, Ee, D, Ee], 0),
        lex("tie", &[T, Ah, Ee], 0),
        lex("tier", &[T, Ih, R], 0),
        lex("tiger", &[T, Ah, Ee, G, Er], 0),
        lex("tight", &[T, Ah, Ee, T], 0),
        lex("tighten", &[T, Ah, Ee, T, Schwa, N], 0),
        lex("tile", &[T, Ah, Ee, L], 0),
        lex("till", &[T, Ih, L], 0),
        lex("tilt", &[T, Ih, L, T], 0),
        lex("timber", &[T, Ih, M, B, Er], 0),
        lex("timbre", &[T, Ae, M, B, Er], 0),
        lex("time", &[T, Ah, Ee, M], 0),
        lex("time's", &[T, Ah, Ee, M, Z], 0),
        lex("timely", &[T, Ah, Ee, M, L, Ee], 0),
        lex("timer", &[T, Ah, Ee, M, Er], 0),
        lex("times", &[T, Ah, Ee, M, Z], 0),
        lex("timid", &[T, Ih, M, Ih, D], 0),
        lex("timothy", &[T, Ih, M, Schwa, Th, Ee], 0),
        lex("tin", &[T, Ih, N], 0),
        lex("tinge", &[T, Ih, N, D, Zh], 0),
        lex("tingle", &[T, Ih, Ng, G, Schwa, L], 0),
        lex("tinker", &[T, Ih, Ng, K, Er], 0),
        lex("tinsel", &[T, Ih, N, S, Schwa, L], 0),
        lex("tint", &[T, Ih, N, T], 0),
        lex("tiny", &[T, Ah, Ee, N, Ee], 0),
        lex("tip", &[T, Ih, P], 0),
        lex2("tiptoe", &[T, Ih, P, T, Oh, Uu], 0, 1),
        lex("tire", &[T, Ah, Ee, Er], 0),
        lex("tired", &[T, Ah, Ee, Er, D], 0),
        lex("tissue", &[T, Ih, Sh, Oo], 0),
        lex("titan", &[T, Ah, Ee, T, Schwa, N], 0),
        lex("titanic", &[T, Ah, Ee, T, Ae, N, Ih, K], 2),
        lex("titanium", &[T, Ah, Ee, T, Eh, Ee, N, Ee, Schwa, M], 2),
        lex("title", &[T, Ah, Ee, T, Schwa, L], 0),
        lex("to", &[T, Oo], 0),
        lex("toad", &[T, Oh, Uu, D], 0),
        lex("toast", &[T, Oh, Uu, S, T], 0),
        lex("tobacco", &[T, Schwa, B, Ae, K, Oh, Uu], 1),
        lex("today", &[T, Schwa, D, Eh, Ee], 1),
        lex("today's", &[T, Schwa, D, Eh, Ee, Z], 1),
        lex("toddler", &[T, Ah, D, L, Er], 0),
        lex("toe", &[T, Oh, Uu], 0),
        lex("tofu", &[T, Oh, Uu, F, Oo], 0),
        lex("together", &[T, Schwa, G, Eh, Dh, Er], 1),
        lex("toggle", &[T, Ah, G, Schwa, L], 0),
        lex("toil", &[T, Aw, Ee, L], 0),
        lex("toilet", &[T, Aw, Ee, L, Ih, T], 0),
        lex("token", &[T, Oh, Uu, K, Schwa, N], 0),
        lex("told", &[T, Oh, Uu, L, D], 0),
        lex2("tolerate", &[T, Ah, L, Er, Eh, Ee, T], 0, 2),
        lex("toll", &[T, Oh, Uu, L], 0),
        lex("tomato", &[T, Schwa, M, Eh, Ee, T, Oh, Uu], 1),
        lex("tomb", &[T, Oo, M], 0),
        lex("tome", &[T, Oh, Uu, M], 0),
        lex("tomorrow", &[T, Schwa, M, Ah, R, Oh, Uu], 1),
        lex("ton", &[T, Uh, N], 0),
        lex("tone", &[T, Oh, Uu, N], 0),
        lex("tongue", &[T, Uh, Ng], 0),
        lex("tonic", &[T, Ah, N, Ih, K], 0),
        lex("tonight", &[T, Schwa, N, Ah, Ee, T], 1),
        lex("tonsil", &[T, Ah, N, S, Schwa, L], 0),
        lex("too", &[T, Oo], 0),
        lex("took", &[T, Uu, K], 0),
        lex("tool", &[T, Oo, L], 0),
        lex2("toolkit", &[T, Oo, L, K, Ih, T], 0, 1),
        lex("tooth", &[T, Oo, Th], 0),
        lex("top", &[T, Ah, P], 0),
        lex("topic", &[T, Ah, P, Ih, K], 0),
        lex("topple", &[T, Ah, P, Schwa, L], 0),
        lex("torch", &[T, Aw, R, T, Sh], 0),
        lex("tore", &[T, Aw, R], 0),
        lex("torment", &[T, Aw, R, M, Eh, N, T], 0),
        lex("torn", &[T, Aw, R, N], 0),
        lex("tornado", &[T, Aw, R, N, Eh, Ee, D, Oh, Uu], 1),
        lex("torpedo", &[T, Aw, R, P, Ee, D, Oh, Uu], 1),
        lex("torque", &[T, Aw, R, K], 0),
        lex("torrent", &[T, Aw, R, Schwa, N, T], 0),
        lex("torso", &[T, Aw, R, S, Oh, Uu], 0),
        lex("tortoise", &[T, Aw, R, T, Schwa, S], 0),
        lex("torture", &[T, Aw, R, T, Sh, Er], 0),
        lex("toss", &[T, Aw, S], 0),
        lex("total", &[T, Oh, Uu, T, Schwa, L], 0),
        lex("totally", &[T, Oh, Uu, T, Schwa, L, Ee], 0),
        lex("tote", &[T, Oh, Uu, T], 0),
        lex("totem", &[T, Oh, Uu, T, Schwa, M], 0),
        lex("touch", &[T, Uh, T, Sh], 0),
        lex("tough", &[T, Uh, F], 0),
        lex("tour", &[T, Uu, R], 0),
        lex2("tourism", &[T, Uu, R, Ih, Z, Schwa, M], 0, 1),
        lex("tourist", &[T, Uu, R, Ih, S, T], 0),
        lex("tournament", &[T, Er, N, Schwa, M, Schwa, N, T], 0),
        lex("tow", &[T, Oh, Uu], 0),
        lex("toward", &[T, Aw, R, D], 0),
        lex("towards", &[T, Aw, R, D, Z], 0),
        lex("towel", &[T, Ah, Oo, Schwa, L], 0),
        lex("tower", &[T, Ah, Oo, Er], 0),
        lex("town", &[T, Ah, Oo, N], 0),
        lex("toxic", &[T, Ah, K, S, Ih, K], 0),
        lex("toxin", &[T, Ah, K, S, Ih, N], 0),
        lex("toy", &[T, Aw, Ee], 0),
        lex("trace", &[T, R, Eh, Ee, S], 0),
        lex("track", &[T, R, Ae, K], 0),
        lex("tract", &[T, R, Ae, K, T], 0),
        lex("tractor", &[T, R, Ae, K, T, Er], 0),
        lex("trade", &[T, R, Eh, Ee, D], 0),
        lex("tradition", &[T, R, Schwa, D, Ih, Sh, Schwa, N], 1),
        lex(
            "traditional",
            &[T, R, Schwa, D, Ih, Sh, Schwa, N, Schwa, L],
            1,
        ),
        lex("traffic", &[T, R, Ae, F, Ih, K], 0),
        lex("tragedy", &[T, R, Ae, D, Zh, Schwa, D, Ee], 0),
        lex("tragic", &[T, R, Ae, D, Zh, Ih, K], 0),
        lex("trail", &[T, R, Eh, Ee, L], 0),
        lex("trailer", &[T, R, Eh, Ee, L, Er], 0),
        lex("train", &[T, R, Eh, Ee, N], 0),
        lex("trainer", &[T, R, Eh, Ee, N, Er], 0),
        lex("training", &[T, R, Eh, Ee, N, Ih, Ng], 0),
        lex("trait", &[T, R, Eh, Ee, T], 0),
        lex("traitor", &[T, R, Eh, Ee, T, Er], 0),
        lex("trajectory", &[T, R, Schwa, D, Zh, Eh, K, T, Er, Ee], 1),
        lex("tram", &[T, R, Ae, M], 0),
        lex("tramp", &[T, R, Ae, M, P], 0),
        lex("trample", &[T, R, Ae, M, P, Schwa, L], 0),
        lex("trance", &[T, R, Ae, N, S], 0),
        lex("tranquil", &[T, R, Ae, Ng, K, W, Ih, L], 0),
        lex("transact", &[T, R, Ae, N, Z, Ae, K, T], 1),
        lex("transcend", &[T, R, Ae, N, S, Eh, N, D], 1),
        lex("transcribe", &[T, R, Ae, N, S, K, R, Ah, Ee, B], 1),
        lex("transcript", &[T, R, Ae, N, S, K, R, Ih, P, T], 0),
        lex("transfer", &[T, R, Ae, N, S, F, Er], 0),
        lex("transform", &[T, R, Ae, N, S, F, Aw, R, M], 1),
        lex("transient", &[T, R, Ae, N, Z, Ee, Schwa, N, T], 0),
        lex("transistor", &[T, R, Ae, N, Z, Ih, S, T, Er], 1),
        lex("transit", &[T, R, Ae, N, Z, Ih, T], 0),
        lex("transition", &[T, R, Ae, N, Z, Ih, Sh, Schwa, N], 1),
        lex("translate", &[T, R, Ae, N, S, L, Eh, Ee, T], 1),
        lex("transmit", &[T, R, Ae, N, Z, M, Ih, T], 1),
        lex("transparent", &[T, R, Ae, N, S, P, Eh, R, Schwa, N, T], 1),
        lex2("transport", &[T, R, Ae, N, S, P, Aw, R, T], 0, 1),
        lex("trap", &[T, R, Ae, P], 0),
        lex("trapeze", &[T, R, Ae, P, Ee, Z], 1),
        lex("trash", &[T, R, Ae, Sh], 0),
        lex("trauma", &[T, R, Aw, M, Schwa], 0),
        lex("travel", &[T, R, Ae, V, Schwa, L], 0),
        lex("traverse", &[T, R, Schwa, V, Er, S], 1),
        lex("tray", &[T, R, Eh, Ee], 0),
        lex("treacherous", &[T, R, Eh, T, Sh, Er, Schwa, S], 0),
        lex("tread", &[T, R, Eh, D], 0),
        lex("treason", &[T, R, Ee, Z, Schwa, N], 0),
        lex("treasure", &[T, R, Eh, Zh, Er], 0),
        lex("treasury", &[T, R, Eh, Zh, Er, Ee], 0),
        lex("treat", &[T, R, Ee, T], 0),
        lex("treatment", &[T, R, Ee, T, M, Schwa, N, T], 0),
        lex("treaty", &[T, R, Ee, T, Ee], 0),
        lex("treble", &[T, R, Eh, B, Schwa, L], 0),
        lex("tree", &[T, R, Ee], 0),
        lex("trek", &[T, R, Eh, K], 0),
        lex("tremble", &[T, R, Eh, M, B, Schwa, L], 0),
        lex("tremendous", &[T, R, Schwa, M, Eh, N, D, Schwa, S], 1),
        lex("tremor", &[T, R, Eh, M, Er], 0),
        lex("trench", &[T, R, Eh, N, T, Sh], 0),
        lex("trend", &[T, R, Eh, N, D], 0),
        lex("trial", &[T, R, Ah, Ee, Schwa, L], 0),
        lex2("triangle", &[T, R, Ah, Ee, Ae, Ng, G, Schwa, L], 0, 2),
        lex("tribal", &[T, R, Ah, Ee, B, Schwa, L], 0),
        lex("tribe", &[T, R, Ah, Ee, B], 0),
        lex("tribunal", &[T, R, Ah, Ee, B, Y, Oo, N, Schwa, L], 2),
        lex2("tribute", &[T, R, Ih, B, Y, Oo, T], 0, 1),
        lex("trick", &[T, R, Ih, K], 0),
        lex("trickle", &[T, R, Ih, K, Schwa, L], 0),
        lex("tricky", &[T, R, Ih, K, Ee], 0),
        lex("trident", &[T, R, Ah, Ee, D, Schwa, N, T], 0),
        lex("trifle", &[T, R, Ah, Ee, F, Schwa, L], 0),
        lex("trigger", &[T, R, Ih, G, Er], 0),
        lex("trillion", &[T, R, Ih, L, Y, Schwa, N], 0),
        lex("trilogy", &[T, R, Ih, L, Schwa, D, Zh, Ee], 0),
        lex("trim", &[T, R, Ih, M], 0),
        lex2("trimix", &[T, R, Ah, Ee, M, Ih, K, S], 0, 2),
        lex("trinity", &[T, R, Ih, N, Schwa, T, Ee], 0),
        lex("trinket", &[T, R, Ih, Ng, K, Ih, T], 0),
        lex("trio", &[T, R, Ee, Oh, Uu], 0),
        lex("trip", &[T, R, Ih, P], 0),
        lex("triple", &[T, R, Ih, P, Schwa, L], 0),
        lex2("tripod", &[T, R, Ah, Ee, P, Ah, D], 0, 2),
        lex("triumph", &[T, R, Ah, Ee, Schwa, M, F], 0),
        lex("trivial", &[T, R, Ih, V, Ee, Schwa, L], 0),
        lex("troll", &[T, R, Oh, Uu, L], 0),
        lex("trolley", &[T, R, Ah, L, Ee], 0),
        lex("trombone", &[T, R, Ah, M, B, Oh, Uu, N], 1),
        lex("troop", &[T, R, Oo, P], 0),
        lex("trope", &[T, R, Oh, Uu, P], 0),
        lex("trophy", &[T, R, Oh, Uu, F, Ee], 0),
        lex("tropic", &[T, R, Ah, P, Ih, K], 0),
        lex("tropical", &[T, R, Ah, P, Ih, K, Schwa, L], 0),
        lex("trot", &[T, R, Ah, T], 0),
        lex("trouble", &[T, R, Uh, B, Schwa, L], 0),
        lex("trough", &[T, R, Aw, F], 0),
        lex("trousers", &[T, R, Ah, Oo, Z, Er, Z], 0),
        lex("trout", &[T, R, Ah, Oo, T], 0),
        lex("truce", &[T, R, Oo, S], 0),
        lex("truck", &[T, R, Uh, K], 0),
        lex("trudge", &[T, R, Uh, D, Zh], 0),
        lex("true", &[T, R, Oo], 0),
        lex("truffle", &[T, R, Uh, F, Schwa, L], 0),
        lex("truly", &[T, R, Oo, L, Ee], 0),
        lex("trumpet", &[T, R, Uh, M, P, Ih, T], 0),
        lex("trunk", &[T, R, Uh, Ng, K], 0),
        lex("trust", &[T, R, Uh, S, T], 0),
        lex("truth", &[T, R, Oo, Th], 0),
        lex("try", &[T, R, Ah, Ee], 0),
        lex("tsunami", &[S, Oo, N, Ah, M, Ee], 1),
        lex("tub", &[T, Uh, B], 0),
        lex("tuba", &[T, Oo, B, Schwa], 0),
        lex("tube", &[T, Oo, B], 0),
        lex("tuck", &[T, Uh, K], 0),
        lex2("tuesday", &[T, Oo, Z, D, Eh, Ee], 0, 1),
        lex("tuft", &[T, Uh, F, T], 0),
        lex("tug", &[T, Uh, G], 0),
        lex("tuition", &[T, Oo, Ih, Sh, Schwa, N], 1),
        lex("tulip", &[T, Oo, L, Ih, P], 0),
        lex("tumble", &[T, Uh, M, B, Schwa, L], 0),
        lex("tumor", &[T, Oo, M, Er], 0),
        lex("tumult", &[T, Oo, M, Uh, L, T], 0),
        lex("tuna", &[T, Oo, N, Schwa], 0),
        lex("tundra", &[T, Uh, N, D, R, Schwa], 0),
        lex("tune", &[T, Oo, N], 0),
        lex("tuner", &[T, Oo, N, Er], 0),
        lex("tunic", &[T, Oo, N, Ih, K], 0),
        lex("tunnel", &[T, Uh, N, Schwa, L], 0),
        lex("turban", &[T, Er, B, Schwa, N], 0),
        lex2("turbine", &[T, Er, B, Ah, Ee, N], 0, 1),
        lex("turbo", &[T, Er, B, Oh, Uu], 0),
        lex("turbulent", &[T, Er, B, Y, Schwa, L, Schwa, N, T], 0),
        lex("turf", &[T, Er, F], 0),
        lex("turkey", &[T, Er, K, Ee], 0),
        lex2("turmoil", &[T, Er, M, Aw, Ee, L], 0, 1),
        lex("turn", &[T, Er, N], 0),
        lex("turnip", &[T, Er, N, Ih, P], 0),
        lex2("turquoise", &[T, Er, K, W, Aw, Ee, Z], 0, 1),
        lex("turret", &[T, Er, Ih, T], 0),
        lex("turtle", &[T, Er, T, Schwa, L], 0),
        lex("tusk", &[T, Uh, S, K], 0),
        lex("tutor", &[T, Oo, T, Er], 0),
        lex("tuxedo", &[T, Uh, K, S, Ee, D, Oh, Uu], 1),
        lex("twang", &[T, W, Ae, Ng], 0),
        lex("tweak", &[T, W, Ee, K], 0),
        lex("tweed", &[T, W, Ee, D], 0),
        lex("tweet", &[T, W, Ee, T], 0),
        lex("tweezers", &[T, W, Ee, Z, Er, Z], 0),
        lex("twelfth", &[T, W, Eh, L, F, Th], 0),
        lex("twelve", &[T, W, Eh, L, V], 0),
        lex("twentieth", &[T, W, Eh, N, T, Ee, Schwa, Th], 0),
        lex("twenty", &[T, W, Eh, N, T, Ee], 0),
        lex("twice", &[T, W, Ah, Ee, S], 0),
        lex("twig", &[T, W, Ih, G], 0),
        lex2("twilight", &[T, W, Ah, Ee, L, Ah, Ee, T], 0, 2),
        lex("twin", &[T, W, Ih, N], 0),
        lex("twine", &[T, W, Ah, Ee, N], 0),
        lex("twinge", &[T, W, Ih, N, D, Zh], 0),
        lex("twinkle", &[T, W, Ih, Ng, K, Schwa, L], 0),
        lex("twirl", &[T, W, Er, L], 0),
        lex("twist", &[T, W, Ih, S, T], 0),
        lex("twitch", &[T, W, Ih, T, Sh], 0),
        lex("two", &[T, Oo], 0),
        lex("tycoon", &[T, Ah, Ee, K, Oo, N], 2),
        lex("tying", &[T, Ah, Ee, Ih, Ng], 0),
        lex("type", &[T, Ah, Ee, P], 0),
        lex("typhoon", &[T, Ah, Ee, F, Oo, N], 2),
        lex("typical", &[T, Ih, P, Ih, K, Schwa, L], 0),
        lex("tyrant", &[T, Ah, Ee, R, Schwa, N, T], 0),
    ];

    const LEX_U: &[LexEntry] = &[
        lex("ugly", &[Uh, G, L, Ee], 0),
        lex("uh", &[Uh], 0),
        lex("ulcer", &[Uh, L, S, Er], 0),
        lex("ultimate", &[Uh, L, T, Schwa, M, Schwa, T], 0),
        lex("ultra", &[Uh, L, T, R, Schwa], 0),
        lex("umbrella", &[Uh, M, B, R, Eh, L, Schwa], 1),
        lex2("umpire", &[Uh, M, P, Ah, Ee, Er], 0, 1),
        lex("unable", &[Uh, N, Eh, Ee, B, Schwa, L], 1),
        lex("unanimous", &[Y, Oo, N, Ae, N, Schwa, M, Schwa, S], 1),
        lex("uncertain", &[Uh, N, S, Er, T, Schwa, N], 1),
        lex("uncle", &[Uh, Ng, K, Schwa, L], 0),
        lex("uncover", &[Uh, N, K, Uh, V, Er], 1),
        lex("under", &[Uh, N, D, Er], 0),
        lex2("undergo", &[Uh, N, D, Er, G, Oh, Uu], 2, 0),
        lex2("underground", &[Uh, N, D, Er, G, R, Ah, Oo, N, D], 2, 0),
        lex2("underline", &[Uh, N, D, Er, L, Ah, Ee, N], 0, 2),
        lex2("undermine", &[Uh, N, D, Er, M, Ah, Ee, N], 2, 0),
        lex2("underneath", &[Uh, N, D, Er, N, Ee, Th], 2, 0),
        lex2("understand", &[Uh, N, D, Er, S, T, Ae, N, D], 2, 0),
        lex2(
            "understanding",
            &[Uh, N, D, Er, S, T, Ae, N, D, Ih, Ng],
            2,
            0,
        ),
        lex2("understood", &[Uh, N, D, Er, S, T, Uu, D], 2, 0),
        lex2("undertake", &[Uh, N, D, Er, T, Eh, Ee, K], 2, 0),
        lex2("underwear", &[Uh, N, D, Er, W, Eh, R], 0, 2),
        lex("undo", &[Uh, N, D, Oo], 1),
        lex("undue", &[Uh, N, D, Oo], 1),
        lex("uneasy", &[Uh, N, Ee, Z, Ee], 1),
        lex("unfair", &[Uh, N, F, Eh, R], 1),
        lex("unfold", &[Uh, N, F, Oh, Uu, L, D], 1),
        lex(
            "unfortunate",
            &[Uh, N, F, Aw, R, T, Sh, Schwa, N, Schwa, T],
            1,
        ),
        lex2("unhurried", &[Uh, N, H, Er, Ee, D], 1, 0),
        lex2("unicode", &[Y, Oo, N, Schwa, K, Oh, Uu, D], 0, 2),
        lex2("unicorn", &[Y, Oo, N, Schwa, K, Aw, R, N], 0, 2),
        lex2("uniform", &[Y, Oo, N, Schwa, F, Aw, R, M], 0, 2),
        lex2("unify", &[Y, Oo, N, Schwa, F, Ah, Ee], 0, 2),
        lex("union", &[Y, Oo, N, Y, Schwa, N], 0),
        lex("unique", &[Y, Oo, N, Ee, K], 1),
        lex("unison", &[Y, Oo, N, Schwa, S, Schwa, N], 0),
        lex("unit", &[Y, Oo, N, Ih, T], 0),
        lex("unite", &[Y, Oo, N, Ah, Ee, T], 1),
        lex("united", &[Y, Oo, N, Ah, Ee, T, Ih, D], 1),
        lex("unity", &[Y, Oo, N, Schwa, T, Ee], 0),
        lex2("universal", &[Y, Oo, N, Schwa, V, Er, S, Schwa, L], 2, 0),
        lex2("universe", &[Y, Oo, N, Schwa, V, Er, S], 0, 2),
        lex2(
            "university",
            &[Y, Oo, N, Schwa, V, Er, S, Schwa, T, Ee],
            2,
            0,
        ),
        lex("unknown", &[Uh, N, N, Oh, Uu, N], 1),
        lex("unless", &[Uh, N, L, Eh, S], 1),
        lex("unlikely", &[Uh, N, L, Ah, Ee, K, L, Ee], 1),
        lex("unlock", &[Uh, N, L, Ah, K], 1),
        lex("unsteady", &[Uh, N, S, T, Eh, D, Ee], 1),
        lex("until", &[Uh, N, T, Ih, L], 1),
        lex("unusual", &[Uh, N, Y, Oo, Zh, Oo, Schwa, L], 1),
        lex("up", &[Uh, P], 0),
        lex2("upbeat", &[Uh, P, B, Ee, T], 0, 1),
        lex2("update", &[Uh, P, D, Eh, Ee, T], 0, 1),
        lex2("upgrade", &[Uh, P, G, R, Eh, Ee, D], 0, 1),
        lex("upheaval", &[Uh, P, H, Ee, V, Schwa, L], 1),
        lex2("uphill", &[Uh, P, H, Ih, L], 0, 1),
        lex("uphold", &[Uh, P, H, Oh, Uu, L, D], 1),
        lex2("upload", &[Uh, P, L, Oh, Uu, D], 0, 1),
        lex("upon", &[Schwa, P, Ah, N], 1),
        lex("upper", &[Uh, P, Er], 0),
        lex2("upright", &[Uh, P, R, Ah, Ee, T], 0, 1),
        lex2("uproar", &[Uh, P, R, Aw, R], 0, 1),
        lex("upset", &[Uh, P, S, Eh, T], 1),
        lex2("upside", &[Uh, P, S, Ah, Ee, D], 0, 1),
        lex("upstairs", &[Uh, P, S, T, Eh, R, Z], 1),
        lex("upstream", &[Uh, P, S, T, R, Ee, M], 1),
        lex2("uptown", &[Uh, P, T, Ah, Oo, N], 0, 1),
        lex("upward", &[Uh, P, W, Er, D], 0),
        lex("uranium", &[Y, Uu, R, Eh, Ee, N, Ee, Schwa, M], 1),
        lex("urban", &[Er, B, Schwa, N], 0),
        lex("urge", &[Er, D, Zh], 0),
        lex("urgency", &[Er, D, Zh, Schwa, N, S, Ee], 0),
        lex("urgent", &[Er, D, Zh, Schwa, N, T], 0),
        lex("urn", &[Er, N], 0),
        lex("us", &[Uh, S], 0),
        lex("usage", &[Y, Oo, S, Ih, D, Zh], 0),
        lex("use", &[Y, Oo, Z], 0),
        lex("useful", &[Y, Oo, S, F, Schwa, L], 0),
        lex("useless", &[Y, Oo, S, L, Schwa, S], 0),
        lex("user", &[Y, Oo, Z, Er], 0),
        lex("usher", &[Uh, Sh, Er], 0),
        lex("using", &[Y, Oo, Z, Ih, Ng], 0),
        lex("usual", &[Y, Oo, Zh, Oo, Schwa, L], 0),
        lex("usually", &[Y, Oo, Zh, Oo, Schwa, L, Ee], 0),
        lex("utensil", &[Y, Oo, T, Eh, N, S, Schwa, L], 1),
        lex("utility", &[Y, Oo, T, Ih, L, Schwa, T, Ee], 1),
        lex2("utilize", &[Y, Oo, T, Schwa, L, Ah, Ee, Z], 0, 2),
        lex2("utmost", &[Uh, T, M, Oh, Uu, S, T], 0, 1),
        lex("utopia", &[Y, Oo, T, Oh, Uu, P, Ee, Schwa], 1),
        lex("utter", &[Uh, T, Er], 0),
        lex("utterance", &[Uh, T, Er, Schwa, N, S], 0),
    ];

    const LEX_V: &[LexEntry] = &[
        lex("vacant", &[V, Eh, Ee, K, Schwa, N, T], 0),
        lex("vacation", &[V, Eh, Ee, K, Eh, Ee, Sh, Schwa, N], 2),
        lex("vaccine", &[V, Ae, K, S, Ee, N], 1),
        lex("vacuum", &[V, Ae, K, Y, Oo, M], 0),
        lex("vague", &[V, Eh, Ee, G], 0),
        lex("vain", &[V, Eh, Ee, N], 0),
        lex("valet", &[V, Ae, L, Eh, Ee], 1),
        lex("valiant", &[V, Ae, L, Y, Schwa, N, T], 0),
        lex("valid", &[V, Ae, L, Ih, D], 0),
        lex("valley", &[V, Ae, L, Ee], 0),
        lex("valor", &[V, Ae, L, Er], 0),
        lex("valuable", &[V, Ae, L, Y, Oo, Schwa, B, Schwa, L], 0),
        lex("value", &[V, Ae, L, Y, Oo], 0),
        lex("valve", &[V, Ae, L, V], 0),
        lex2("vampire", &[V, Ae, M, P, Ah, Ee, Er], 0, 1),
        lex("van", &[V, Ae, N], 0),
        lex("vandal", &[V, Ae, N, D, Schwa, L], 0),
        lex("vane", &[V, Eh, Ee, N], 0),
        lex("vanilla", &[V, Schwa, N, Ih, L, Schwa], 1),
        lex("vanish", &[V, Ae, N, Ih, Sh], 0),
        lex("vanity", &[V, Ae, N, Schwa, T, Ee], 0),
        lex("vantage", &[V, Ae, N, T, Ih, D, Zh], 0),
        lex("vapor", &[V, Eh, Ee, P, Er], 0),
        lex("variable", &[V, Eh, R, Ee, Schwa, B, Schwa, L], 0),
        lex("variant", &[V, Eh, R, Ee, Schwa, N, T], 0),
        lex2("variation", &[V, Eh, R, Ee, Eh, Ee, Sh, Schwa, N], 2, 0),
        lex("variety", &[V, Er, Ah, Ee, Schwa, T, Ee], 1),
        lex("various", &[V, Eh, R, Ee, Schwa, S], 0),
        lex("varnish", &[V, Ah, R, N, Ih, Sh], 0),
        lex("vary", &[V, Eh, R, Ee], 0),
        lex("vase", &[V, Eh, Ee, S], 0),
        lex("vast", &[V, Ae, S, T], 0),
        lex("vat", &[V, Ae, T], 0),
        lex("vault", &[V, Aw, L, T], 0),
        lex("veal", &[V, Ee, L], 0),
        lex("vector", &[V, Eh, K, T, Er], 0),
        lex("veer", &[V, Ih, R], 0),
        lex("vegan", &[V, Ee, G, Schwa, N], 0),
        lex("vegetable", &[V, Eh, D, Zh, T, Schwa, B, Schwa, L], 0),
        lex("vehicle", &[V, Ee, Schwa, K, Schwa, L], 0),
        lex("veil", &[V, Eh, Ee, L], 0),
        lex("vein", &[V, Eh, Ee, N], 0),
        lex("velar", &[V, Ee, L, Er], 0),
        lex("velocity", &[V, Schwa, L, Ah, S, Schwa, T, Ee], 1),
        lex("velum", &[V, Ee, L, Schwa, M], 0),
        lex("velvet", &[V, Eh, L, V, Ih, T], 0),
        lex("vendor", &[V, Eh, N, D, Er], 0),
        lex("veneer", &[V, Schwa, N, Ih, R], 1),
        lex("vengeance", &[V, Eh, N, D, Zh, Schwa, N, S], 0),
        lex("venom", &[V, Eh, N, Schwa, M], 0),
        lex("vent", &[V, Eh, N, T], 0),
        lex2("ventilate", &[V, Eh, N, T, Schwa, L, Eh, Ee, T], 0, 2),
        lex("venture", &[V, Eh, N, T, Sh, Er], 0),
        lex("venue", &[V, Eh, N, Y, Oo], 0),
        lex("venus", &[V, Ee, N, Schwa, S], 0),
        lex("veranda", &[V, Er, Ae, N, D, Schwa], 1),
        lex("verb", &[V, Er, B], 0),
        lex("verbal", &[V, Er, B, Schwa, L], 0),
        lex("verdict", &[V, Er, D, Ih, K, T], 0),
        lex("verge", &[V, Er, D, Zh], 0),
        lex2("verify", &[V, Eh, R, Schwa, F, Ah, Ee], 0, 2),
        lex("vermin", &[V, Er, M, Ih, N], 0),
        lex("versatile", &[V, Er, S, Schwa, T, Schwa, L], 0),
        lex("verse", &[V, Er, S], 0),
        lex("version", &[V, Er, Zh, Schwa, N], 0),
        lex("versus", &[V, Er, S, Schwa, S], 0),
        lex2("vertex", &[V, Er, T, Eh, K, S], 0, 1),
        lex("vertical", &[V, Er, T, Ih, K, Schwa, L], 0),
        lex2("vertigo", &[V, Er, T, Schwa, G, Oh, Uu], 0, 2),
        lex("very", &[V, Eh, R, Ee], 0),
        lex("vessel", &[V, Eh, S, Schwa, L], 0),
        lex("vest", &[V, Eh, S, T], 0),
        lex("vet", &[V, Eh, T], 0),
        lex("veteran", &[V, Eh, T, Er, Schwa, N], 0),
        lex("veto", &[V, Ee, T, Oh, Uu], 0),
        lex("vex", &[V, Eh, K, S], 0),
        lex("via", &[V, Ah, Ee, Schwa], 0),
        lex("viable", &[V, Ah, Ee, Schwa, B, Schwa, L], 0),
        lex("vibe", &[V, Ah, Ee, B], 0),
        lex("vibrant", &[V, Ah, Ee, B, R, Schwa, N, T], 0),
        lex2("vibrate", &[V, Ah, Ee, B, R, Eh, Ee, T], 0, 2),
        lex2("vibration", &[V, Ah, Ee, B, R, Eh, Ee, Sh, Schwa, N], 2, 0),
        lex("vibrato", &[V, Ih, B, R, Ah, T, Oh, Uu], 1),
        lex("vicar", &[V, Ih, K, Er], 0),
        lex("vice", &[V, Ah, Ee, S], 0),
        lex("vicinity", &[V, Ih, S, Ih, N, Schwa, T, Ee], 1),
        lex("vicious", &[V, Ih, Sh, Schwa, S], 0),
        lex("victim", &[V, Ih, K, T, Ih, M], 0),
        lex("victor", &[V, Ih, K, T, Er], 0),
        lex("victoria", &[V, Ih, K, T, Aw, R, Ee, Schwa], 1),
        lex("victory", &[V, Ih, K, T, Er, Ee], 0),
        lex("video", &[V, Ih, D, Ee, Oh, Uu], 0),
        lex("vie", &[V, Ah, Ee], 0),
        lex("view", &[V, Y, Oo], 0),
        lex("viewer", &[V, Y, Oo, Er], 0),
        lex("vigil", &[V, Ih, D, Zh, Schwa, L], 0),
        lex("vigor", &[V, Ih, G, Er], 0),
        lex("viking", &[V, Ah, Ee, K, Ih, Ng], 0),
        lex("vile", &[V, Ah, Ee, L], 0),
        lex("villa", &[V, Ih, L, Schwa], 0),
        lex("village", &[V, Ih, L, Ih, D, Zh], 0),
        lex("villain", &[V, Ih, L, Schwa, N], 0),
        lex("vine", &[V, Ah, Ee, N], 0),
        lex("vinegar", &[V, Ih, N, Schwa, G, Er], 0),
        lex("vineyard", &[V, Ih, N, Y, Er, D], 0),
        lex("vintage", &[V, Ih, N, T, Ih, D, Zh], 0),
        lex("vinyl", &[V, Ah, Ee, N, Schwa, L], 0),
        lex("viola", &[V, Ee, Oh, Uu, L, Schwa], 1),
        lex2("violate", &[V, Ah, Ee, Schwa, L, Eh, Ee, T], 0, 3),
        lex("violence", &[V, Ah, Ee, Schwa, L, Schwa, N, S], 0),
        lex("violent", &[V, Ah, Ee, Schwa, L, Schwa, N, T], 0),
        lex("violet", &[V, Ah, Ee, Schwa, L, Ih, T], 0),
        lex2("violin", &[V, Ah, Ee, Schwa, L, Ih, N], 3, 0),
        lex("viper", &[V, Ah, Ee, P, Er], 0),
        lex("viral", &[V, Ah, Ee, R, Schwa, L], 0),
        lex("virgin", &[V, Er, D, Zh, Ih, N], 0),
        lex("virtual", &[V, Er, T, Sh, Oo, Schwa, L], 0),
        lex("virtue", &[V, Er, T, Sh, Oo], 0),
        lex("virus", &[V, Ah, Ee, R, Schwa, S], 0),
        lex("visa", &[V, Ee, Z, Schwa], 0),
        lex("viscous", &[V, Ih, S, K, Schwa, S], 0),
        lex("visible", &[V, Ih, Z, Schwa, B, Schwa, L], 0),
        lex("vision", &[V, Ih, Zh, Schwa, N], 0),
        lex("visit", &[V, Ih, Z, Ih, T], 0),
        lex("visitor", &[V, Ih, Z, Ih, T, Er], 0),
        lex("visor", &[V, Ah, Ee, Z, Er], 0),
        lex("vista", &[V, Ih, S, T, Schwa], 0),
        lex("visual", &[V, Ih, Zh, Oo, Schwa, L], 0),
        lex("vital", &[V, Ah, Ee, T, Schwa, L], 0),
        lex("vitamin", &[V, Ah, Ee, T, Schwa, M, Ih, N], 0),
        lex("vivid", &[V, Ih, V, Ih, D], 0),
        lex("vixen", &[V, Ih, K, S, Schwa, N], 0),
        lex2(
            "vocabulary",
            &[V, Oh, Uu, K, Ae, B, Y, Schwa, L, Eh, R, Ee],
            2,
            4,
        ),
        lex("vocal", &[V, Oh, Uu, K, Schwa, L], 0),
        lex("vocation", &[V, Oh, Uu, K, Eh, Ee, Sh, Schwa, N], 2),
        lex("vodka", &[V, Ah, D, K, Schwa], 0),
        lex("vogue", &[V, Oh, Uu, G], 0),
        lex("voice", &[V, Aw, Ee, S], 0),
        lex("voices", &[V, Aw, Ee, S, Ih, Z], 0),
        lex("void", &[V, Aw, Ee, D], 0),
        lex("volatile", &[V, Ah, L, Schwa, T, Schwa, L], 0),
        lex("volcano", &[V, Ah, L, K, Eh, Ee, N, Oh, Uu], 1),
        lex("volley", &[V, Ah, L, Ee], 0),
        lex("volt", &[V, Oh, Uu, L, T], 0),
        lex("voltage", &[V, Oh, Uu, L, T, Ih, D, Zh], 0),
        lex("volume", &[V, Ah, L, Y, Oo, M], 0),
        lex2("voluntary", &[V, Ah, L, Schwa, N, T, Eh, R, Ee], 0, 2),
        lex2("volunteer", &[V, Ah, L, Schwa, N, T, Ih, R], 2, 0),
        lex("vomit", &[V, Ah, M, Ih, T], 0),
        lex2("vortex", &[V, Aw, R, T, Eh, K, S], 0, 1),
        lex("vote", &[V, Oh, Uu, T], 0),
        lex("voter", &[V, Oh, Uu, T, Er], 0),
        lex("vouch", &[V, Ah, Oo, T, Sh], 0),
        lex("voucher", &[V, Ah, Oo, T, Sh, Er], 0),
        lex("vow", &[V, Ah, Oo], 0),
        lex("vowel", &[V, Ah, Oo, Schwa, L], 0),
        lex("voyage", &[V, Aw, Ee, Ih, D, Zh], 0),
        lex("vulgar", &[V, Uh, L, G, Er], 0),
        lex("vulnerable", &[V, Uh, L, N, Er, Schwa, B, Schwa, L], 0),
        lex("vulture", &[V, Uh, L, T, Sh, Er], 0),
    ];

    const LEX_W: &[LexEntry] = &[
        lex("wad", &[W, Ah, D], 0),
        lex("waddle", &[W, Ah, D, Schwa, L], 0),
        lex("wade", &[W, Eh, Ee, D], 0),
        lex("wafer", &[W, Eh, Ee, F, Er], 0),
        lex("waffle", &[W, Ah, F, Schwa, L], 0),
        lex("waft", &[W, Ah, F, T], 0),
        lex("wag", &[W, Ae, G], 0),
        lex("wage", &[W, Eh, Ee, D, Zh], 0),
        lex("wager", &[W, Eh, Ee, D, Zh, Er], 0),
        lex("wagon", &[W, Ae, G, Schwa, N], 0),
        lex("wail", &[W, Eh, Ee, L], 0),
        lex("waist", &[W, Eh, Ee, S, T], 0),
        lex("wait", &[W, Eh, Ee, T], 0),
        lex("waiter", &[W, Eh, Ee, T, Er], 0),
        lex("waiting", &[W, Eh, Ee, T, Ih, Ng], 0),
        lex("waive", &[W, Eh, Ee, V], 0),
        lex("wake", &[W, Eh, Ee, K], 0),
        lex("walk", &[W, Aw, K], 0),
        lex("walked", &[W, Aw, K, T], 0),
        lex("walking", &[W, Aw, K, Ih, Ng], 0),
        lex("wall", &[W, Aw, L], 0),
        lex("wallet", &[W, Ah, L, Ih, T], 0),
        lex("wallow", &[W, Ah, L, Oh, Uu], 0),
        lex2("walnut", &[W, Aw, L, N, Uh, T], 0, 1),
        lex("walrus", &[W, Aw, L, R, Schwa, S], 0),
        lex("walter", &[W, Aw, L, T, Er], 0),
        lex("waltz", &[W, Aw, L, T, S], 0),
        lex("wand", &[W, Ah, N, D], 0),
        lex("wander", &[W, Ah, N, D, Er], 0),
        lex("wane", &[W, Eh, Ee, N], 0),
        lex("wanna", &[W, Ah, N, Schwa], 0),
        lex("want", &[W, Ah, N, T], 0),
        lex("ward", &[W, Aw, R, D], 0),
        lex("warden", &[W, Aw, R, D, Schwa, N], 0),
        lex2("wardrobe", &[W, Aw, R, D, R, Oh, Uu, B], 0, 1),
        lex("ware", &[W, Eh, R], 0),
        lex2("warehouse", &[W, Eh, R, H, Ah, Oo, S], 0, 1),
        lex2("warfare", &[W, Aw, R, F, Eh, R], 0, 1),
        lex("warily", &[W, Eh, R, Schwa, L, Ee], 0),
        lex("warm", &[W, Aw, R, M], 0),
        lex("warmth", &[W, Aw, R, M, Th], 0),
        lex("warn", &[W, Aw, R, N], 0),
        lex("warning", &[W, Aw, R, N, Ih, Ng], 0),
        lex("warp", &[W, Aw, R, P], 0),
        lex("warrant", &[W, Aw, R, Schwa, N, T], 0),
        lex("warrior", &[W, Aw, R, Ee, Er], 0),
        lex("wart", &[W, Aw, R, T], 0),
        lex("wary", &[W, Eh, R, Ee], 0),
        lex("was", &[W, Uh, Z], 0),
        lex("wash", &[W, Ah, Sh], 0),
        lex("wasn't", &[W, Uh, Z, Schwa, N, T], 0),
        lex("wasp", &[W, Ah, S, P], 0),
        lex("waste", &[W, Eh, Ee, S, T], 0),
        lex("watch", &[W, Ah, T, Sh], 0),
        lex("water", &[W, Aw, T, Er], 0),
        lex2("waterfall", &[W, Aw, T, Er, F, Aw, L], 0, 2),
        lex("watt", &[W, Ah, T], 0),
        lex("wave", &[W, Eh, Ee, V], 0),
        lex2("waveform", &[W, Eh, Ee, V, F, Aw, R, M], 0, 2),
        lex2("waveguide", &[W, Eh, Ee, V, G, Ah, Ee, D], 0, 2),
        lex("waver", &[W, Eh, Ee, V, Er], 0),
        lex("waves", &[W, Eh, Ee, V, Z], 0),
        lex("wax", &[W, Ae, K, S], 0),
        lex("way", &[W, Eh, Ee], 0),
        lex("we", &[W, Ee], 0),
        lex("we'd", &[W, Ee, D], 0),
        lex("we'll", &[W, Ee, L], 0),
        lex("we're", &[W, Ih, R], 0),
        lex("we've", &[W, Ee, V], 0),
        lex("weak", &[W, Ee, K], 0),
        lex("weaken", &[W, Ee, K, Schwa, N], 0),
        lex("weakness", &[W, Ee, K, N, Schwa, S], 0),
        lex("wealth", &[W, Eh, L, Th], 0),
        lex("wealthy", &[W, Eh, L, Th, Ee], 0),
        lex("weapon", &[W, Eh, P, Schwa, N], 0),
        lex("wear", &[W, Eh, R], 0),
        lex("weary", &[W, Ih, R, Ee], 0),
        lex("weasel", &[W, Ee, Z, Schwa, L], 0),
        lex("weather", &[W, Eh, Dh, Er], 0),
        lex("weathered", &[W, Eh, Dh, Er, D], 0),
        lex("weave", &[W, Ee, V], 0),
        lex("web", &[W, Eh, B], 0),
        lex2("website", &[W, Eh, B, S, Ah, Ee, T], 0, 1),
        lex("wed", &[W, Eh, D], 0),
        lex("wedding", &[W, Eh, D, Ih, Ng], 0),
        lex("wedge", &[W, Eh, D, Zh], 0),
        lex2("wednesday", &[W, Eh, N, Z, D, Eh, Ee], 0, 1),
        lex("weed", &[W, Ee, D], 0),
        lex("week", &[W, Ee, K], 0),
        lex2("weekday", &[W, Ee, K, D, Eh, Ee], 0, 1),
        lex2("weekend", &[W, Ee, K, Eh, N, D], 0, 1),
        lex("weekly", &[W, Ee, K, L, Ee], 0),
        lex("weep", &[W, Ee, P], 0),
        lex("weigh", &[W, Eh, Ee], 0),
        lex("weight", &[W, Eh, Ee, T], 0),
        lex("weird", &[W, Ih, R, D], 0),
        lex("welcome", &[W, Eh, L, K, Schwa, M], 0),
        lex("weld", &[W, Eh, L, D], 0),
        lex2("welfare", &[W, Eh, L, F, Eh, R], 0, 1),
        lex("well", &[W, Eh, L], 0),
        lex2("wellbeing", &[W, Eh, L, B, Ee, Ih, Ng], 1, 0),
        lex("welt", &[W, Eh, L, T], 0),
        lex("went", &[W, Eh, N, T], 0),
        lex("wept", &[W, Eh, P, T], 0),
        lex("were", &[W, Er], 0),
        lex("weren't", &[W, Er, N, T], 0),
        lex("west", &[W, Eh, S, T], 0),
        lex("western", &[W, Eh, S, T, Er, N], 0),
        lex("wet", &[W, Eh, T], 0),
        lex("whack", &[W, Ae, K], 0),
        lex("whale", &[W, Eh, Ee, L], 0),
        lex("wharf", &[W, Aw, R, F], 0),
        lex("what", &[W, Uh, T], 0),
        lex("what'd", &[W, Uh, T, Schwa, D], 0),
        lex("what'll", &[W, Uh, T, Schwa, L], 0),
        lex("what's", &[W, Uh, T, S], 0),
        lex("whatever", &[W, Uh, T, Eh, V, Er], 1),
        lex("wheat", &[W, Ee, T], 0),
        lex("wheel", &[W, Ee, L], 0),
        lex("wheeze", &[W, Ee, Z], 0),
        lex("when", &[W, Eh, N], 0),
        lex("when's", &[W, Eh, N, Z], 0),
        lex("whenever", &[W, Eh, N, Eh, V, Er], 1),
        lex("where", &[W, Eh, R], 0),
        lex("where's", &[W, Eh, R, Z], 0),
        lex2("whereas", &[W, Eh, R, Ae, Z], 1, 0),
        lex("wheres", &[W, Eh, R, Z], 0),
        lex("wherever", &[W, Eh, R, Eh, V, Er], 1),
        lex("whether", &[W, Eh, Dh, Er], 0),
        lex("which", &[W, Ih, T, Sh], 0),
        lex("whiff", &[W, Ih, F], 0),
        lex("while", &[W, Ah, Ee, L], 0),
        lex("whim", &[W, Ih, M], 0),
        lex("whimper", &[W, Ih, M, P, Er], 0),
        lex("whimsical", &[W, Ih, M, Z, Ih, K, Schwa, L], 0),
        lex("whine", &[W, Ah, Ee, N], 0),
        lex("whip", &[W, Ih, P], 0),
        lex("whir", &[W, Er], 0),
        lex("whirl", &[W, Er, L], 0),
        lex("whisk", &[W, Ih, S, K], 0),
        lex("whisker", &[W, Ih, S, K, Er], 0),
        lex("whiskey", &[W, Ih, S, K, Ee], 0),
        lex("whisper", &[W, Ih, S, P, Er], 0),
        lex("whispering", &[W, Ih, S, P, Er, Ih, Ng], 0),
        lex("whistle", &[W, Ih, S, Schwa, L], 0),
        lex("white", &[W, Ah, Ee, T], 0),
        lex("whittle", &[W, Ih, T, Schwa, L], 0),
        lex("whiz", &[W, Ih, Z], 0),
        lex("who", &[H, Oo], 0),
        lex("who'd", &[H, Oo, D], 0),
        lex("who'll", &[H, Oo, L], 0),
        lex("who's", &[H, Oo, Z], 0),
        lex("who've", &[H, Oo, V], 0),
        lex("whoa", &[W, Oh, Uu], 0),
        lex("whoever", &[H, Oo, Eh, V, Er], 1),
        lex("whole", &[H, Oh, Uu, L], 0),
        lex2("wholesale", &[H, Oh, Uu, L, S, Eh, Ee, L], 0, 2),
        lex("wholesome", &[H, Oh, Uu, L, S, Schwa, M], 0),
        lex("whom", &[H, Oo, M], 0),
        lex("whoop", &[W, Oo, P], 0),
        lex("whose", &[H, Oo, Z], 0),
        lex("why", &[W, Ah, Ee], 0),
        lex("why's", &[W, Ah, Ee, Z], 0),
        lex("wick", &[W, Ih, K], 0),
        lex("wicked", &[W, Ih, K, Ih, D], 0),
        lex("wicker", &[W, Ih, K, Er], 0),
        lex("wicket", &[W, Ih, K, Ih, T], 0),
        lex("wide", &[W, Ah, Ee, D], 0),
        lex("widely", &[W, Ah, Ee, D, L, Ee], 0),
        lex("widen", &[W, Ah, Ee, D, Schwa, N], 0),
        lex2("widespread", &[W, Ah, Ee, D, S, P, R, Eh, D], 0, 2),
        lex("widget", &[W, Ih, D, Zh, Ih, T], 0),
        lex("widow", &[W, Ih, D, Oh, Uu], 0),
        lex("width", &[W, Ih, D, Th], 0),
        lex("wield", &[W, Ee, L, D], 0),
        lex("wife", &[W, Ah, Ee, F], 0),
        lex2("wifi", &[W, Ah, Ee, F, Ah, Ee], 0, 2),
        lex("wig", &[W, Ih, G], 0),
        lex("wiggle", &[W, Ih, G, Schwa, L], 0),
        lex("wild", &[W, Ah, Ee, L, D], 0),
        lex("wilderness", &[W, Ih, L, D, Er, N, Schwa, S], 0),
        lex2("wildlife", &[W, Ah, Ee, L, D, L, Ah, Ee, F], 0, 2),
        lex("wildly", &[W, Ah, Ee, L, D, L, Ee], 0),
        lex("will", &[W, Ih, L], 0),
        lex("william", &[W, Ih, L, Y, Schwa, M], 0),
        lex("willing", &[W, Ih, L, Ih, Ng], 0),
        lex("willow", &[W, Ih, L, Oh, Uu], 0),
        lex("wilt", &[W, Ih, L, T], 0),
        lex("wily", &[W, Ah, Ee, L, Ee], 0),
        lex("win", &[W, Ih, N], 0),
        lex("wince", &[W, Ih, N, S], 0),
        lex("winch", &[W, Ih, N, T, Sh], 0),
        lex("wind", &[W, Ih, N, D], 0),
        lex("window", &[W, Ih, N, D, Oh, Uu], 0),
        lex("windy", &[W, Ih, N, D, Ee], 0),
        lex("wine", &[W, Ah, Ee, N], 0),
        lex("wing", &[W, Ih, Ng], 0),
        lex("wink", &[W, Ih, Ng, K], 0),
        lex("winner", &[W, Ih, N, Er], 0),
        lex("winter", &[W, Ih, N, T, Er], 0),
        lex("winters", &[W, Ih, N, T, Er, Z], 0),
        lex("wipe", &[W, Ah, Ee, P], 0),
        lex("wire", &[W, Ah, Ee, Er], 0),
        lex("wireless", &[W, Ah, Ee, Er, L, Schwa, S], 0),
        lex("wisdom", &[W, Ih, Z, D, Schwa, M], 0),
        lex("wise", &[W, Ah, Ee, Z], 0),
        lex("wish", &[W, Ih, Sh], 0),
        lex("wisp", &[W, Ih, S, P], 0),
        lex("wistful", &[W, Ih, S, T, F, Schwa, L], 0),
        lex("wit", &[W, Ih, T], 0),
        lex("witch", &[W, Ih, T, Sh], 0),
        lex("with", &[W, Ih, Th], 0),
        lex("withdraw", &[W, Ih, Dh, D, R, Aw], 1),
        lex("wither", &[W, Ih, Dh, Er], 0),
        lex("withhold", &[W, Ih, Dh, H, Oh, Uu, L, D], 1),
        lex("within", &[W, Ih, Dh, Ih, N], 1),
        lex("without", &[W, Ih, Dh, Ah, Oo, T], 1),
        lex("withstand", &[W, Ih, Dh, S, T, Ae, N, D], 1),
        lex("witness", &[W, Ih, T, N, Ih, S], 0),
        lex("witty", &[W, Ih, T, Ee], 0),
        lex("wives", &[W, Ah, Ee, V, Z], 0),
        lex("wizard", &[W, Ih, Z, Er, D], 0),
        lex("wobble", &[W, Ah, B, Schwa, L], 0),
        lex("woe", &[W, Oh, Uu], 0),
        lex("woke", &[W, Oh, Uu, K], 0),
        lex("woken", &[W, Oh, Uu, K, Schwa, N], 0),
        lex("wolf", &[W, Uu, L, F], 0),
        lex("wolves", &[W, Uu, L, V, Z], 0),
        lex("woman", &[W, Uu, M, Schwa, N], 0),
        lex("womb", &[W, Oo, M], 0),
        lex("women", &[W, Ih, M, Schwa, N], 0),
        lex("won", &[W, Uh, N], 0),
        lex("won't", &[W, Oh, Uu, N, T], 0),
        lex("wonder", &[W, Uh, N, D, Er], 0),
        lex("wonderful", &[W, Uh, N, D, Er, F, Schwa, L], 0),
        lex("wondrous", &[W, Uh, N, D, R, Schwa, S], 0),
        lex("wood", &[W, Uu, D], 0),
        lex("wooden", &[W, Uu, D, Schwa, N], 0),
        lex("woodland", &[W, Uu, D, L, Schwa, N, D], 0),
        lex("woods", &[W, Uu, D, Z], 0),
        lex("wool", &[W, Uu, L], 0),
        lex("word", &[W, Er, D], 0),
        lex("wording", &[W, Er, D, Ih, Ng], 0),
        lex("words", &[W, Er, D, Z], 0),
        lex("wore", &[W, Aw, R], 0),
        lex("work", &[W, Er, K], 0),
        lex("worker", &[W, Er, K, Er], 0),
        lex2("workflow", &[W, Er, K, F, L, Oh, Uu], 0, 1),
        lex2("workout", &[W, Er, K, Ah, Oo, T], 0, 1),
        lex2("workshop", &[W, Er, K, Sh, Ah, P], 0, 1),
        lex("world", &[W, Er, L, D], 0),
        lex("world's", &[W, Er, L, D, Z], 0),
        lex("worlds", &[W, Er, L, D, Z], 0),
        lex2("worldwide", &[W, Er, L, D, W, Ah, Ee, D], 1, 0),
        lex("worm", &[W, Er, M], 0),
        lex("worn", &[W, Aw, R, N], 0),
        lex("worry", &[W, Er, Ee], 0),
        lex("worse", &[W, Er, S], 0),
        lex("worship", &[W, Er, Sh, Ih, P], 0),
        lex("worst", &[W, Er, S, T], 0),
        lex("worth", &[W, Er, Th], 0),
        lex("worthy", &[W, Er, Dh, Ee], 0),
        lex("would", &[W, Uu, D], 0),
        lex("wouldn't", &[W, Uu, D, Schwa, N, T], 0),
        lex("wound", &[W, Oo, N, D], 0),
        lex("wove", &[W, Oh, Uu, V], 0),
        lex("woven", &[W, Oh, Uu, V, Schwa, N], 0),
        lex("wow", &[W, Ah, Oo], 0),
        lex("wrangle", &[R, Ae, Ng, G, Schwa, L], 0),
        lex("wrap", &[R, Ae, P], 0),
        lex("wrath", &[R, Ae, Th], 0),
        lex("wreak", &[R, Ee, K], 0),
        lex("wreath", &[R, Ee, Th], 0),
        lex("wreck", &[R, Eh, K], 0),
        lex("wren", &[R, Eh, N], 0),
        lex("wrench", &[R, Eh, N, T, Sh], 0),
        lex("wrest", &[R, Eh, S, T], 0),
        lex("wrestle", &[R, Eh, S, Schwa, L], 0),
        lex("wretch", &[R, Eh, T, Sh], 0),
        lex("wriggle", &[R, Ih, G, Schwa, L], 0),
        lex("wring", &[R, Ih, Ng], 0),
        lex("wrinkle", &[R, Ih, Ng, K, Schwa, L], 0),
        lex("wrist", &[R, Ih, S, T], 0),
        lex("writ", &[R, Ih, T], 0),
        lex("write", &[R, Ah, Ee, T], 0),
        lex("writer", &[R, Ah, Ee, T, Er], 0),
        lex("writhe", &[R, Ah, Ee, Dh], 0),
        lex("writing", &[R, Ah, Ee, T, Ih, Ng], 0),
        lex("written", &[R, Ih, T, Schwa, N], 0),
        lex("wrong", &[R, Aw, Ng], 0),
        lex("wrote", &[R, Oh, Uu, T], 0),
        lex("wrought", &[R, Aw, T], 0),
        lex("wrung", &[R, Uh, Ng], 0),
        lex("wry", &[R, Ah, Ee], 0),
    ];

    const LEX_X: &[LexEntry] = &[
        lex2("xenon", &[Z, Ee, N, Ah, N], 0, 1),
        lex2("xray", &[Eh, K, S, R, Eh, Ee], 0, 1),
        lex2("xylophone", &[Z, Ah, Ee, L, Schwa, F, Oh, Uu, N], 0, 3),
    ];

    const LEX_Y: &[LexEntry] = &[
        lex("y'all", &[Y, Aw, L], 0),
        lex("yacht", &[Y, Ah, T], 0),
        lex("yak", &[Y, Ae, K], 0),
        lex("yam", &[Y, Ae, M], 0),
        lex("yank", &[Y, Ae, Ng, K], 0),
        lex("yard", &[Y, Ah, R, D], 0),
        lex("yarn", &[Y, Ah, R, N], 0),
        lex("yawn", &[Y, Aw, N], 0),
        lex("yeah", &[Y, Ae], 0),
        lex("year", &[Y, Ih, R], 0),
        lex("yearly", &[Y, Ih, R, L, Ee], 0),
        lex("yearn", &[Y, Er, N], 0),
        lex("years", &[Y, Ih, R, Z], 0),
        lex("yeast", &[Y, Ee, S, T], 0),
        lex("yell", &[Y, Eh, L], 0),
        lex("yellow", &[Y, Eh, L, Oh, Uu], 0),
        lex("yelp", &[Y, Eh, L, P], 0),
        lex("yep", &[Y, Eh, P], 0),
        lex("yes", &[Y, Eh, S], 0),
        lex2("yesterday", &[Y, Eh, S, T, Er, D, Eh, Ee], 0, 2),
        lex("yet", &[Y, Eh, T], 0),
        lex("yew", &[Y, Oo], 0),
        lex("yield", &[Y, Ee, L, D], 0),
        lex("yodel", &[Y, Oh, Uu, D, Schwa, L], 0),
        lex("yoga", &[Y, Oh, Uu, G, Schwa], 0),
        lex("yogurt", &[Y, Oh, Uu, G, Er, T], 0),
        lex("yoke", &[Y, Oh, Uu, K], 0),
        lex("yolk", &[Y, Oh, Uu, K], 0),
        lex("yonder", &[Y, Ah, N, D, Er], 0),
        lex("you", &[Y, Oo], 0),
        lex("you'd", &[Y, Oo, D], 0),
        lex("you'll", &[Y, Oo, L], 0),
        lex("you're", &[Y, Aw, R], 0),
        lex("you've", &[Y, Oo, V], 0),
        lex("youd", &[Y, Oo, D], 0),
        lex("young", &[Y, Uh, Ng], 0),
        lex("your", &[Y, Aw, R], 0),
        lex("yours", &[Y, Aw, R, Z], 0),
        lex2("yourself", &[Y, Aw, R, S, Eh, L, F], 1, 0),
        lex("yourselves", &[Y, Aw, R, S, Eh, L, V, Z], 1),
        lex("youth", &[Y, Oo, Th], 0),
        lex("youthful", &[Y, Oo, Th, F, Schwa, L], 0),
        lex("yowl", &[Y, Ah, Oo, L], 0),
        lex("yucca", &[Y, Uh, K, Schwa], 0),
        lex("yule", &[Y, Oo, L], 0),
        lex("yummy", &[Y, Uh, M, Ee], 0),
    ];

    const LEX_Z: &[LexEntry] = &[
        lex("zeal", &[Z, Ee, L], 0),
        lex("zealot", &[Z, Eh, L, Schwa, T], 0),
        lex("zealous", &[Z, Eh, L, Schwa, S], 0),
        lex("zebra", &[Z, Ee, B, R, Schwa], 0),
        lex("zen", &[Z, Eh, N], 0),
        lex("zenith", &[Z, Ee, N, Ih, Th], 0),
        lex("zephyr", &[Z, Eh, F, Er], 0),
        lex("zero", &[Z, Ih, R, Oh, Uu], 0),
        lex("zeroth", &[Z, Ih, R, Oh, Uu, Th], 0),
        lex("zest", &[Z, Eh, S, T], 0),
        lex2("zigzag", &[Z, Ih, G, Z, Ae, G], 0, 1),
        lex("zinc", &[Z, Ih, Ng, K], 0),
        lex("zing", &[Z, Ih, Ng], 0),
        lex("zip", &[Z, Ih, P], 0),
        lex("zipper", &[Z, Ih, P, Er], 0),
        lex2("zodiac", &[Z, Oh, Uu, D, Ee, Ae, K], 0, 3),
        lex("zoe", &[Z, Oh, Uu, Ee], 0),
        lex("zombie", &[Z, Ah, M, B, Ee], 0),
        lex("zone", &[Z, Oh, Uu, N], 0),
        lex("zoo", &[Z, Oo], 0),
        lex("zoology", &[Z, Oh, Uu, Ah, L, Schwa, D, Zh, Ee], 2),
        lex("zoom", &[Z, Oo, M], 0),
        lex("zucchini", &[Z, Oo, K, Ee, N, Ee], 1),
    ];
}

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
    fn handles_out_of_vocabulary_words() {
        let phs = word_to_phonemes("synthesizer");
        assert!(phs.len() >= 5);
        assert!(lookup_lexicon("quasar").is_none());
        assert!(word_to_phonemes("quasar").len() >= 3);
    }

    #[test]
    fn parses_director_tags() {
        let utt = text_to_utterance("[whisper] hello [/whisper] [pause:250ms] [stress] world");
        assert!(utt.events.iter().any(|e| e.whisper));
        assert!(
            utt.events
                .iter()
                .any(|e| e.phoneme == Phoneme::Silence && e.duration_s == Some(0.25))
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

        // Verify all 6 wall materials and all 7 accents parse via inline tags.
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
