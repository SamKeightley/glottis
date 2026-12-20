//! Zero-dependency English text-to-phoneme (G2P) and discourse-aware prosody engine.

use std::collections::HashSet;

use crate::profile::{GasMedium, WallMaterial};
use crate::prosody::{
    ClauseKind, EventDirectorMod, Phoneme, PhonemeEvent, Utterance, VocalEventKind,
    accent_code_from_name,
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

#[derive(Debug, Clone, Copy)]
struct SavedVoiceState {
    register_tension: f32,
    oq: Option<f32>,
    tilt_db: Option<f32>,
    twang: f32,
    larynx_height: f32,
    false_fold_engagement: f32,
    f0_shift_st: f32,
}

impl SavedVoiceState {
    const fn capture(director: &EventDirectorMod) -> Self {
        Self {
            register_tension: director.register_tension,
            oq: director.oq,
            tilt_db: director.tilt_db,
            twang: director.twang,
            larynx_height: director.larynx_height,
            false_fold_engagement: director.false_fold_engagement,
            f0_shift_st: director.f0_shift_st,
        }
    }

    const fn restore(self, director: &mut EventDirectorMod) {
        director.register_tension = self.register_tension;
        director.oq = self.oq;
        director.tilt_db = self.tilt_db;
        director.twang = self.twang;
        director.larynx_height = self.larynx_height;
        director.false_fold_engagement = self.false_fold_engagement;
        director.f0_shift_st = self.f0_shift_st;
    }

    const fn reset_neutral(director: &mut EventDirectorMod) {
        director.register_tension = 0.0;
        director.oq = None;
        director.tilt_db = None;
        director.twang = 0.0;
        director.larynx_height = 0.0;
        director.false_fold_engagement = 0.0;
        director.f0_shift_st = 0.0;
    }
}

#[derive(Debug, Clone)]
struct AutomationSpan {
    start_event_idx: usize,
    kind: AutoKind,
    knots: Vec<f32>,
    saved_prev: SavedAutoValue,
}

struct TagParserState {
    whisper_mode: bool,
    emotion_whisper: bool,
    force_stress_next: bool,
    director: EventDirectorMod,
    open_spans: Vec<AutomationSpan>,
    saved_voice: Option<SavedVoiceState>,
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
                saved.restore(&mut state.director);
            } else {
                SavedVoiceState::reset_neutral(&mut state.director);
            }
            true
        }
        "breathy" | "pressed" | "tense" | "slack" | "creaky" | "fry" | "vocal-fry"
        | "vocal_fry" | "pharyngeal" | "pharyngealized" | "falsetto" => {
            if let Some(saved) = state.saved_voice {
                saved.restore(&mut state.director);
            } else {
                state.saved_voice = Some(SavedVoiceState::capture(&state.director));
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
            true
        }
        _ => false,
    }
}

fn apply_automation_span(
    span: &AutomationSpan,
    end_event_idx: usize,
    events: &mut [PhonemeEvent],
) {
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

fn close_open_span(kind: AutoKind, state: &mut TagParserState, events: &mut [PhonemeEvent]) -> bool {
    let Some(pos) = state.open_spans.iter().rposition(|s| s.kind == kind) else {
        return false;
    };
    let span = state.open_spans.remove(pos);
    apply_automation_span(&span, events.len(), events);
    restore_auto_value(&mut state.director, kind, span.saved_prev);
    true
}

fn handle_auto_open(
    kind: AutoKind,
    knots: Vec<f32>,
    state: &mut TagParserState,
    events: &mut [PhonemeEvent],
) {
    let _ = close_open_span(kind, state, events);
    if knots.len() == 1 {
        apply_auto_scalar(&mut state.director, kind, knots[0]);
    } else {
        let saved_prev = get_auto_value(&state.director, kind);
        apply_auto_scalar(&mut state.director, kind, knots[0]);
        state.open_spans.push(AutomationSpan {
            start_event_idx: events.len(),
            kind,
            knots,
            saved_prev,
        });
    }
}

fn handle_auto_close(kind: AutoKind, state: &mut TagParserState, events: &mut [PhonemeEvent]) {
    if !close_open_span(kind, state, events) {
        reset_auto_neutral(&mut state.director, kind);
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
                saved.restore(&mut state.director);
            } else {
                SavedVoiceState::reset_neutral(&mut state.director);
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
                return true;
            }
        }
        "oq" => {
            if let Some(knots) = parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(0.25, 0.88))) {
                handle_auto_open(AutoKind::Oq, knots, state, events);
                return true;
            }
        }
        "sq" => {
            if let Some(knots) = parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(1.0, 5.0))) {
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
            if let Some(knots) = parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(-0.5, 1.0))) {
                handle_auto_open(AutoKind::Twang, knots, state, events);
                return true;
            }
        }
        "larynx" => {
            if let Some(knots) = parse_knots(val, |s| parse_finite_f32(s).map(|v| v.clamp(-1.0, 1.0))) {
                handle_auto_open(AutoKind::Larynx, knots, state, events);
                return true;
            }
        }
        "effort" => {
            if let Some(v) = parse_finite_f32(val) {
                state.director.effort = v.clamp(0.0, 1.0);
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
        trailing_punct: Option<char>,
    },
    PunctOnly(char),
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
                    if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':') {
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

        let mut word_clean = String::new();
        let mut trailing_punct = None;
        for ch in raw_token.chars() {
            if ch.is_ascii_alphabetic() || ch == '\'' {
                word_clean.push(ch.to_ascii_lowercase());
            } else if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':') {
                trailing_punct = Some(ch);
            }
        }
        if !word_clean.is_empty() {
            out.push(ParsedToken::Word {
                raw: raw_token,
                clean: word_clean,
                trailing_punct,
            });
        } else if let Some(p) = trailing_punct {
            out.push(ParsedToken::PunctOnly(p));
        }
    }
    out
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

    // Subtle pre-phrase inhalation breath at the start of a sentence.
    events.push(PhonemeEvent::with_duration(Phoneme::Breath, 0.0, 0.11));

    let raw_tokens = split_tokens_with_tags(trimmed);
    let parsed = parse_token_stream(&raw_tokens);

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
                }
                *trailing_punct
            }
            ParsedToken::PunctOnly(p) => Some(*p),
            ParsedToken::Word {
                raw,
                clean,
                trailing_punct,
            } => {
                // Syntactic IntermediatePhrase auto-phrasing inside long unpunctuated stretches
                // (>= 5 words since last clause boundary) before conjunctions/relativizers when
                // at least 2 words follow in the clause.
                if words_since_boundary >= 5
                    && is_syntactic_boundary_trigger(clean)
                    && count_words_after_in_clause(&parsed, idx) >= 2
                {
                    events.push(
                        PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.032)
                            .with_clause_kind(ClauseKind::IntermediatePhrase),
                    );
                    words_since_boundary = 0;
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
                    words_since_boundary + 1 >= 5
                        && is_syntactic_boundary_trigger(nc)
                        && count_words_after_in_clause(&parsed, ni) >= 2
                });
                let adj_next_clean = if next_breaks_ip {
                    None
                } else {
                    next_word_clean.map(|(_, nc)| nc)
                };
                let adj_next_initial =
                    adj_next_clean.and_then(|nc| word_to_phonemes_with_stress(nc).0.first().copied());
                let adj_next_is_content =
                    adj_next_clean.is_some_and(|nc| !FUNCTION_WORDS.contains(&nc));

                let is_function = FUNCTION_WORDS.contains(&clean.as_str());
                let is_repeated = !is_function && !seen_content_words.insert(clean.clone());
                let forced_stress = tag_state.force_stress_next;
                let focus_active = tag_state.director.focus_boost > 0.05;
                let is_all_caps = raw.len() > 1
                    && raw
                        .chars()
                        .filter(char::is_ascii_alphabetic)
                        .all(|c| c.is_ascii_uppercase());
                let is_emphatic = forced_stress || focus_active || is_all_caps;
                let is_unforced_function = is_function && !is_emphatic;
                let is_clause_final = trailing_punct.is_some() || adj_next_clean.is_none();
                tag_state.force_stress_next = false;

                let word_stress = if is_emphatic {
                    1.0
                } else if is_function {
                    0.15
                } else if is_repeated {
                    0.45
                } else {
                    0.85
                };

                let (mut phonemes, primary_vowel_idx, secondary_vowel_idx) = if is_function {
                    let strong = is_emphatic || is_clause_final;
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

                // Apply pending coalescent palatalization (`T+Y->T+Sh`, `D+Y->D+Zh`, `S+Y->Sh`, `Z+Y->Zh`).
                if let Some(replacement) = pending_coalesce_y.take()
                    && phonemes.first() == Some(&Phoneme::Y)
                {
                    phonemes[0] = replacement;
                }

                // Cross-word coalescent palatalization & nasal place assimilation lookahead.
                if let Some(next_ph) = adj_next_initial {
                    if next_ph == Phoneme::Y {
                        match phonemes.last().copied() {
                            Some(Phoneme::T) => {
                                pending_coalesce_y = Some(Phoneme::Sh);
                            }
                            Some(Phoneme::D) => {
                                pending_coalesce_y = Some(Phoneme::Zh);
                            }
                            Some(Phoneme::S) if phonemes.len() >= 2 => {
                                phonemes.pop();
                                pending_coalesce_y = Some(Phoneme::Sh);
                            }
                            Some(Phoneme::Z) if phonemes.len() >= 2 => {
                                phonemes.pop();
                                pending_coalesce_y = Some(Phoneme::Zh);
                            }
                            _ => {}
                        }
                    } else if phonemes.last() == Some(&Phoneme::N) {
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

                let effective_whisper = tag_state.whisper_mode || tag_state.emotion_whisper;
                let mut speech_director = tag_state.director;
                speech_director.vocal_kind = VocalEventKind::Speech;

                // Connected-speech vowel-to-vowel transitions (V#V): linking `/w/` after rounded
                // vowels ("hello again", "you actually", "to ask"), linking `/j/` after front
                // high/mid vowels ("the only", "be able"), and brief 20 ms hiatus after open/central
                // vowels ("extra effort"). Consonant-to-vowel boundaries resyllabify with zero gap.
                if emitted_word
                    && phonemes.first().copied().is_some_and(Phoneme::is_vowel)
                    && let Some(prev_ev) = events.last().copied()
                    && prev_ev.director.vocal_kind == VocalEventKind::Speech
                    && prev_ev.phoneme.is_vowel()
                {
                    let mut glide_dir = speech_director;
                    glide_dir.word_initial = false;
                    glide_dir.is_function_word = false;
                    match prev_ev.phoneme {
                        Phoneme::Oo | Phoneme::Uu | Phoneme::Oh | Phoneme::Aw => {
                            let mut glide =
                                PhonemeEvent::with_duration(Phoneme::W, 0.20, 0.032)
                                    .with_director(glide_dir);
                            glide.whisper = effective_whisper;
                            events.push(glide);
                        }
                        Phoneme::Ee | Phoneme::Ih | Phoneme::Eh => {
                            let mut glide =
                                PhonemeEvent::with_duration(Phoneme::Y, 0.20, 0.032)
                                    .with_director(glide_dir);
                            glide.whisper = effective_whisper;
                            events.push(glide);
                        }
                        _ => {
                            events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.020));
                        }
                    }
                }

                let mut vowel_idx = 0usize;
                for (ph_idx, ph) in phonemes.into_iter().enumerate() {
                    let ph_stress = if ph.is_vowel() {
                        let stress = if vowel_idx == primary_vowel_idx {
                            word_stress
                        } else if secondary_vowel_idx == Some(vowel_idx) {
                            word_stress * 0.62
                        } else if ph == Phoneme::Schwa {
                            word_stress * 0.30
                        } else {
                            word_stress * 0.35
                        };
                        vowel_idx += 1;
                        stress
                    } else {
                        word_stress * 0.30
                    };
                    let mut ph_director = speech_director;
                    ph_director.word_initial = ph_idx == 0;
                    ph_director.is_function_word = is_unforced_function;
                    let mut ev = PhonemeEvent::new(ph, ph_stress).with_director(ph_director);
                    ev.whisper = effective_whisper;
                    events.push(ev);
                }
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
                ',' | ';' | ':' => ClauseKind::Continuation,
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
            } else {
                match punct {
                    ',' | ';' | ':' => {
                        events.push(
                            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14)
                                .with_clause_kind(clause_kind),
                        );
                    }
                    '.' | '!' | '?' => {
                        events.push(
                            PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.24)
                                .with_clause_kind(clause_kind),
                        );
                        events.push(PhonemeEvent::with_duration(Phoneme::Breath, 0.0, 0.10));
                    }
                    _ => {}
                }
            }
            clause_has_wh = false;
            words_since_boundary = 0;
            pending_coalesce_y = None;
        }
    }

    // Finalize any unclosed automation spans across the remaining utterance speech events.
    while let Some(span) = tag_state.open_spans.pop() {
        apply_automation_span(&span, events.len(), &mut events);
    }

    events.push(
        PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16)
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

/// Converts a single lowercase English word into
/// `(phonemes, primary_stress_vowel_idx, secondary_stress_vowel_idx)`.
fn word_to_phonemes_with_stress(word: &str) -> (Vec<Phoneme>, usize, Option<usize>) {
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
    let (phs, primary) = lookup_lexicon_base(word)?;
    Some((phs, primary, lookup_secondary_stress(word)))
}

/// Secondary lexical stress vowel indices for multi-syllabic built-in lexicon words.
fn lookup_secondary_stress(word: &str) -> Option<usize> {
    match word {
        "almost" | "always" | "someone" | "something" | "sometimes" | "somewhere"
        | "electricity" | "pronunciation" | "articulation" => Some(1),
        "calibrated" | "synthesizer" | "synthesized" | "everybody" | "everything" | "everyone"
        | "anyone" | "nobody" | "interesting" | "outside" | "nowhere" | "waveguide"
        | "yesterday" | "television" | "educate" | "celebrate" | "operate" | "terrified" => {
            Some(2)
        }
        "guarantee" | "understand" | "understanding" | "information" | "conversation"
        | "university" | "impossible" | "atmospheric" | "goodbye" | "however" | "myself"
        | "yourself" | "already" | "although" | "whereas" | "engineer" | "employee"
        | "referee" => Some(0),
        _ => None,
    }
}

/// Base built-in English lexicon returning `(phonemes, primary_stress_vowel_index)`.
#[allow(clippy::too_many_lines)]
fn lookup_lexicon_base(word: &str) -> Option<(&'static [Phoneme], usize)> {
    use Phoneme::{
        Ae, Ah, Aw, B, D, Dh, Ee, Eh, Er, F, G, H, Ih, K, L, M, N, Ng, Oh, Oo, P, R, S, Schwa, Sh,
        T, Th, Uh, Uu, V, W, Y, Z, Zh,
    };
    match word {
        // Core articles, pronouns, prepositions, conjunctions, and auxiliaries
        "a" => Some((&[Schwa], 0)),
        "an" => Some((&[Ae, N], 0)),
        "and" => Some((&[Ae, N, D], 0)),
        "are" => Some((&[Ah, R], 0)),
        "as" => Some((&[Ae, Z], 0)),
        "at" => Some((&[Ae, T], 0)),
        "be" | "bee" => Some((&[B, Ee], 0)),
        "been" => Some((&[B, Ih, N], 0)),
        "but" => Some((&[B, Uh, T], 0)),
        "by" | "buy" => Some((&[B, Ah, Ee], 0)),
        "can" => Some((&[K, Ae, N], 0)),
        "can't" => Some((&[K, Ae, N, T], 0)),
        "could" => Some((&[K, Uu, D], 0)),
        "did" => Some((&[D, Ih, D], 0)),
        "didn't" => Some((&[D, Ih, D, Schwa, N, T], 0)),
        "do" => Some((&[D, Oo], 0)),
        "does" => Some((&[D, Uh, Z], 0)),
        "doesn't" => Some((&[D, Uh, Z, Schwa, N, T], 0)),
        "don't" => Some((&[D, Oh, Uu, N, T], 0)),
        "for" | "four" => Some((&[F, Aw, R], 0)),
        "from" => Some((&[F, R, Uh, M], 0)),
        "had" => Some((&[H, Ae, D], 0)),
        "has" => Some((&[H, Ae, Z], 0)),
        "have" => Some((&[H, Ae, V], 0)),
        "he" => Some((&[H, Ee], 0)),
        "her" => Some((&[H, Er], 0)),
        "him" => Some((&[H, Ih, M], 0)),
        "his" => Some((&[H, Ih, Z], 0)),
        "i" | "eye" => Some((&[Ah, Ee], 0)),
        "i'd" | "id" => Some((&[Ah, Ee, D], 0)),
        "i'm" => Some((&[Ah, Ee, M], 0)),
        "if" => Some((&[Ih, F], 0)),
        "in" => Some((&[Ih, N], 0)),
        "into" => Some((&[Ih, N, T, Oo], 0)),
        "is" => Some((&[Ih, Z], 0)),
        "isn't" => Some((&[Ih, Z, Schwa, N, T], 0)),
        "it" => Some((&[Ih, T], 0)),
        "its" | "it's" => Some((&[Ih, T, S], 0)),
        "me" => Some((&[M, Ee], 0)),
        "my" => Some((&[M, Ah, Ee], 0)),
        "myself" => Some((&[M, Ah, Ee, S, Eh, L, F], 2)),
        "not" => Some((&[N, Ah, T], 0)),
        "of" => Some((&[Uh, V], 0)),
        "off" => Some((&[Aw, F], 0)),
        "on" => Some((&[Ah, N], 0)),
        "or" => Some((&[Aw, R], 0)),
        "our" | "hour" => Some((&[Ah, Oo, Er], 0)),
        "out" => Some((&[Ah, Oo, T], 0)),
        "she" => Some((&[Sh, Ee], 0)),
        "should" => Some((&[Sh, Uu, D], 0)),
        "so" => Some((&[S, Oh, Uu], 0)),
        "than" => Some((&[Dh, Ae, N], 0)),
        "that" => Some((&[Dh, Ae, T], 0)),
        "that's" => Some((&[Dh, Ae, T, S], 0)),
        "the" => Some((&[Dh, Schwa], 0)),
        "their" | "there" | "they're" => Some((&[Dh, Eh, R], 0)),
        "them" => Some((&[Dh, Eh, M], 0)),
        "then" => Some((&[Dh, Eh, N], 0)),
        "these" => Some((&[Dh, Ee, Z], 0)),
        "they" => Some((&[Dh, Eh, Ee], 0)),
        "this" => Some((&[Dh, Ih, S], 0)),
        "those" => Some((&[Dh, Oh, Uu, Z], 0)),
        "to" | "too" | "two" => Some((&[T, Oo], 0)),
        "up" => Some((&[Uh, P], 0)),
        "upon" => Some((&[Schwa, P, Ah, N], 1)),
        "us" => Some((&[Uh, S], 0)),
        "was" => Some((&[W, Uh, Z], 0)),
        "we" => Some((&[W, Ee], 0)),
        "we're" => Some((&[W, Ih, R], 0)),
        "were" => Some((&[W, Er], 0)),
        "what" => Some((&[W, Uh, T], 0)),
        "what's" => Some((&[W, Uh, T, S], 0)),
        "when" => Some((&[W, Eh, N], 0)),
        "where" => Some((&[W, Eh, R], 0)),
        "where's" | "wheres" => Some((&[W, Eh, R, Z], 0)),
        "which" => Some((&[W, Ih, T, Sh], 0)),
        "while" => Some((&[W, Ah, Ee, L], 0)),
        "who" => Some((&[H, Oo], 0)),
        "why" => Some((&[W, Ah, Ee], 0)),
        "will" => Some((&[W, Ih, L], 0)),
        "with" => Some((&[W, Ih, Th], 0)),
        "without" => Some((&[W, Ih, Dh, Ah, Oo, T], 1)),
        "won't" => Some((&[W, Oh, Uu, N, T], 0)),
        "would" | "wood" => Some((&[W, Uu, D], 0)),
        "you" => Some((&[Y, Oo], 0)),
        "you'll" => Some((&[Y, Oo, L], 0)),
        "your" | "you're" => Some((&[Y, Aw, R], 0)),
        "yourself" => Some((&[Y, Aw, R, S, Eh, L, F], 1)),

        // Glottis, speech, acoustics, and technology vocabulary
        "acoustic" => Some((&[Schwa, K, Oo, S, T, Ih, K], 1)),
        "air" => Some((&[Eh, R], 0)),
        "anatomy" => Some((&[Schwa, N, Ae, T, Schwa, M, Ee], 1)),
        "audio" => Some((&[Aw, D, Ee, Oh, Uu], 0)),
        "breath" => Some((&[B, R, Eh, Th], 0)),
        "breathe" => Some((&[B, R, Ee, Dh], 0)),
        "calibrated" => Some((&[K, Ae, L, Ih, B, R, Eh, Ee, T, Ih, D], 0)),
        "clone" => Some((&[K, L, Oh, Uu, N], 0)),
        "cloned" => Some((&[K, L, Oh, Uu, N, D], 0)),
        "code" => Some((&[K, Oh, Uu, D], 0)),
        "computer" => Some((&[K, Schwa, M, P, Y, Oo, T, Er], 1)),
        "consonant" => Some((&[K, Ah, N, S, Schwa, N, Schwa, N, T], 0)),
        "control" => Some((&[K, Schwa, N, T, R, Oh, Uu, L], 1)),
        "data" => Some((&[D, Eh, Ee, T, Schwa], 0)),
        "digital" => Some((&[D, Ih, D, Zh, Ih, T, Schwa, L], 0)),
        "engine" => Some((&[Eh, N, D, Zh, Ih, N], 0)),
        "filter" => Some((&[F, Ih, L, T, Er], 0)),
        "frequency" => Some((&[F, R, Ee, K, W, Schwa, N, S, Ee], 0)),
        "glottis" => Some((&[G, L, Ah, T, Ih, S], 0)),
        "hearing" => Some((&[H, Ih, R, Ih, Ng], 0)),
        "language" => Some((&[L, Ae, Ng, G, W, Ih, D, Zh], 0)),
        "listening" => Some((&[L, Ih, S, Schwa, N, Ih, Ng], 0)),
        "machine" => Some((&[M, Schwa, Sh, Ee, N], 1)),
        "memory" => Some((&[M, Eh, M, Er, Ee], 0)),
        "model" => Some((&[M, Ah, D, Schwa, L], 0)),
        "music" => Some((&[M, Y, Oo, Z, Ih, K], 0)),
        "natural" => Some((&[N, Ae, T, Sh, Er, Schwa, L], 0)),
        "noise" => Some((&[N, Aw, Ee, Z], 0)),
        "note" => Some((&[N, Oh, Uu, T], 0)),
        "phase" => Some((&[F, Eh, Ee, Z], 0)),
        "phone" => Some((&[F, Oh, Uu, N], 0)),
        "physics" => Some((&[F, Ih, Z, Ih, K, S], 0)),
        "pitch" => Some((&[P, Ih, T, Sh], 0)),
        "program" => Some((&[P, R, Oh, Uu, G, R, Ae, M], 0)),
        "pure" => Some((&[P, Y, Uu, R], 0)),
        "purely" => Some((&[P, Y, Uu, R, L, Ee], 0)),
        "radio" => Some((&[R, Eh, Ee, D, Ee, Oh, Uu], 0)),
        "resonance" => Some((&[R, Eh, Z, Schwa, N, Schwa, N, S], 0)),
        "rhythm" => Some((&[R, Ih, Dh, Schwa, M], 0)),
        "rust" => Some((&[R, Uh, S, T], 0)),
        "sample" => Some((&[S, Ae, M, P, Schwa, L], 0)),
        "science" => Some((&[S, Ah, Ee, Schwa, N, S], 0)),
        "signal" => Some((&[S, Ih, G, N, Schwa, L], 0)),
        "silence" => Some((&[S, Ah, Ee, L, Schwa, N, S], 0)),
        "sing" => Some((&[S, Ih, Ng], 0)),
        "sound" => Some((&[S, Ah, Oo, N, D], 0)),
        "sounds" => Some((&[S, Ah, Oo, N, D, Z], 0)),
        "speak" => Some((&[S, P, Ee, K], 0)),
        "speaking" => Some((&[S, P, Ee, K, Ih, Ng], 0)),
        "speech" => Some((&[S, P, Ee, T, Sh], 0)),
        "stress" => Some((&[S, T, R, Eh, S], 0)),
        "synthesizer" => Some((&[S, Ih, N, Th, Schwa, S, Ah, Ee, Z, Er], 0)),
        "system" => Some((&[S, Ih, S, T, Schwa, M], 0)),
        "text" => Some((&[T, Eh, K, S, T], 0)),
        "throat" => Some((&[Th, R, Oh, Uu, T], 0)),
        "tone" => Some((&[T, Oh, Uu, N], 0)),
        "tongue" => Some((&[T, Uh, Ng], 0)),
        "tract" => Some((&[T, R, Ae, K, T], 0)),
        "video" => Some((&[V, Ih, D, Ee, Oh, Uu], 0)),
        "vocal" => Some((&[V, Oh, Uu, K, Schwa, L], 0)),
        "voice" => Some((&[V, Aw, Ee, S], 0)),
        "vowel" => Some((&[V, Ah, Oo, Schwa, L], 0)),
        "wave" => Some((&[W, Eh, Ee, V], 0)),
        "waves" => Some((&[W, Eh, Ee, V, Z], 0)),
        "whisper" => Some((&[W, Ih, S, P, Er], 0)),
        "word" => Some((&[W, Er, D], 0)),
        "words" => Some((&[W, Er, D, Z], 0)),

        // Common high-frequency English words (alphabetical)
        "able" => Some((&[Eh, Ee, B, Schwa, L], 0)),
        "about" => Some((&[Schwa, B, Ah, Oo, T], 1)),
        "above" => Some((&[Schwa, B, Uh, V], 1)),
        "across" => Some((&[Schwa, K, R, Aw, S], 1)),
        "actually" => Some((&[Ae, K, T, Sh, Oo, Schwa, L, Ee], 0)),
        "after" => Some((&[Ae, F, T, Er], 0)),
        "again" => Some((&[Schwa, G, Eh, N], 1)),
        "against" => Some((&[Schwa, G, Eh, N, S, T], 1)),
        "all" => Some((&[Aw, L], 0)),
        "almost" => Some((&[Aw, L, M, Oh, Uu, S, T], 0)),
        "alone" => Some((&[Schwa, L, Oh, Uu, N], 1)),
        "along" => Some((&[Schwa, L, Aw, Ng], 1)),
        "already" => Some((&[Aw, L, R, Eh, D, Ee], 1)),
        "also" => Some((&[Aw, L, S, Oh, Uu], 0)),
        "always" => Some((&[Aw, L, W, Eh, Ee, Z], 0)),
        "amazing" => Some((&[Schwa, M, Eh, Ee, Z, Ih, Ng], 1)),
        "another" => Some((&[Schwa, N, Uh, Dh, Er], 1)),
        "answer" => Some((&[Ae, N, S, Er], 0)),
        "any" => Some((&[Eh, N, Ee], 0)),
        "around" => Some((&[Schwa, R, Ah, Oo, N, D], 1)),
        "ask" => Some((&[Ae, S, K], 0)),
        "away" => Some((&[Schwa, W, Eh, Ee], 1)),
        "back" => Some((&[B, Ae, K], 0)),
        "beautiful" => Some((&[B, Y, Oo, T, Ih, F, Schwa, L], 0)),
        "because" => Some((&[B, Ih, K, Aw, Z], 1)),
        "become" => Some((&[B, Ih, K, Uh, M], 1)),
        "before" => Some((&[B, Ih, F, Aw, R], 1)),
        "begin" => Some((&[B, Ih, G, Ih, N], 1)),
        "beginning" => Some((&[B, Ih, G, Ih, N, Ih, Ng], 1)),
        "behind" => Some((&[B, Ih, H, Ah, Ee, N, D], 1)),
        "believe" => Some((&[B, Ih, L, Ee, V], 1)),
        "below" => Some((&[B, Ih, L, Oh, Uu], 1)),
        "beneath" => Some((&[B, Ih, N, Ee, Th], 1)),
        "best" => Some((&[B, Eh, S, T], 0)),
        "better" => Some((&[B, Eh, T, Er], 0)),
        "between" => Some((&[B, Ih, T, W, Ee, N], 1)),
        "big" => Some((&[B, Ih, G], 0)),
        "black" => Some((&[B, L, Ae, K], 0)),
        "blue" => Some((&[B, L, Oo], 0)),
        "body" => Some((&[B, Ah, D, Ee], 0)),
        "book" => Some((&[B, Uu, K], 0)),
        "both" => Some((&[B, Oh, Uu, Th], 0)),
        "brain" => Some((&[B, R, Eh, Ee, N], 0)),
        "bright" => Some((&[B, R, Ah, Ee, T], 0)),
        "bring" => Some((&[B, R, Ih, Ng], 0)),
        "build" => Some((&[B, Ih, L, D], 0)),
        "call" => Some((&[K, Aw, L], 0)),
        "came" => Some((&[K, Eh, Ee, M], 0)),
        "change" => Some((&[T, Sh, Eh, Ee, N, D, Zh], 0)),
        "child" => Some((&[T, Sh, Ah, Ee, L, D], 0)),
        "children" => Some((&[T, Sh, Ih, L, D, R, Schwa, N], 0)),
        "city" => Some((&[S, Ih, T, Ee], 0)),
        "clear" => Some((&[K, L, Ih, R], 0)),
        "close" => Some((&[K, L, Oh, Uu, S], 0)),
        "closely" => Some((&[K, L, Oh, Uu, S, L, Ee], 0)),
        "cold" => Some((&[K, Oh, Uu, L, D], 0)),
        "color" => Some((&[K, Uh, L, Er], 0)),
        "come" => Some((&[K, Uh, M], 0)),
        "complete" => Some((&[K, Schwa, M, P, L, Ee, T], 1)),
        "continue" => Some((&[K, Schwa, N, T, Ih, N, Y, Oo], 1)),
        "country" => Some((&[K, Uh, N, T, R, Ee], 0)),
        "create" => Some((&[K, R, Ee, Eh, Ee, T], 1)),
        "day" => Some((&[D, Eh, Ee], 0)),
        "deal" => Some((&[D, Ee, L], 0)),
        "decide" => Some((&[D, Ih, S, Ah, Ee, D], 1)),
        "deep" => Some((&[D, Ee, P], 0)),
        "describe" => Some((&[D, Ih, S, K, R, Ah, Ee, B], 1)),
        "design" => Some((&[D, Ih, Z, Ah, Ee, N], 1)),
        "different" => Some((&[D, Ih, F, Er, Schwa, N, T], 0)),
        "down" => Some((&[D, Ah, Oo, N], 0)),
        "each" => Some((&[Ee, T, Sh], 0)),
        "early" => Some((&[Er, L, Ee], 0)),
        "earth" => Some((&[Er, Th], 0)),
        "easy" => Some((&[Ee, Z, Ee], 0)),
        "eight" => Some((&[Eh, Ee, T], 0)),
        "end" => Some((&[Eh, N, D], 0)),
        "energy" => Some((&[Eh, N, Er, D, Zh, Ee], 0)),
        "english" => Some((&[Ih, Ng, G, L, Ih, Sh], 0)),
        "enjoy" => Some((&[Ih, N, D, Zh, Aw, Ee], 1)),
        "enough" => Some((&[Ih, N, Uh, F], 1)),
        "even" => Some((&[Ee, V, Schwa, N], 0)),
        "evening" => Some((&[Ee, V, N, Ih, Ng], 0)),
        "ever" => Some((&[Eh, V, Er], 0)),
        "every" => Some((&[Eh, V, R, Ee], 0)),
        "everyone" => Some((&[Eh, V, R, Ee, W, Uh, N], 0)),
        "everything" => Some((&[Eh, V, R, Ee, Th, Ih, Ng], 0)),
        "example" => Some((&[Ih, G, Z, Ae, M, P, Schwa, L], 1)),
        "explain" => Some((&[Ih, K, S, P, L, Eh, Ee, N], 1)),
        "face" => Some((&[F, Eh, Ee, S], 0)),
        "family" => Some((&[F, Ae, M, Schwa, L, Ee], 0)),
        "far" => Some((&[F, Ah, R], 0)),
        "fast" => Some((&[F, Ae, S, T], 0)),
        "father" => Some((&[F, Ah, Dh, Er], 0)),
        "feel" => Some((&[F, Ee, L], 0)),
        "few" => Some((&[F, Y, Oo], 0)),
        "final" => Some((&[F, Ah, Ee, N, Schwa, L], 0)),
        "find" => Some((&[F, Ah, Ee, N, D], 0)),
        "fine" => Some((&[F, Ah, Ee, N], 0)),
        "fire" => Some((&[F, Ah, Ee, Er], 0)),
        "first" => Some((&[F, Er, S, T], 0)),
        "five" => Some((&[F, Ah, Ee, V], 0)),
        "flow" => Some((&[F, L, Oh, Uu], 0)),
        "follow" => Some((&[F, Ah, L, Oh, Uu], 0)),
        "food" => Some((&[F, Oo, D], 0)),
        "found" => Some((&[F, Ah, Oo, N, D], 0)),
        "free" => Some((&[F, R, Ee], 0)),
        "friend" => Some((&[F, R, Eh, N, D], 0)),
        "friends" => Some((&[F, R, Eh, N, D, Z], 0)),
        "full" => Some((&[F, Uu, L], 0)),
        "future" => Some((&[F, Y, Oo, T, Sh, Er], 0)),
        "game" => Some((&[G, Eh, Ee, M], 0)),
        "garden" => Some((&[G, Ah, R, D, Schwa, N], 0)),
        "gave" => Some((&[G, Eh, Ee, V], 0)),
        "get" => Some((&[G, Eh, T], 0)),
        "give" => Some((&[G, Ih, V], 0)),
        "go" => Some((&[G, Oh, Uu], 0)),
        "going" => Some((&[G, Oh, Uu, Ih, Ng], 0)),
        "gold" => Some((&[G, Oh, Uu, L, D], 0)),
        "good" => Some((&[G, Uu, D], 0)),
        "great" => Some((&[G, R, Eh, Ee, T], 0)),
        "green" => Some((&[G, R, Ee, N], 0)),
        "ground" => Some((&[G, R, Ah, Oo, N, D], 0)),
        "group" => Some((&[G, R, Oo, P], 0)),
        "grow" => Some((&[G, R, Oh, Uu], 0)),
        "guarantee" => Some((&[G, Eh, R, Schwa, N, T, Ee], 2)),
        "hand" => Some((&[H, Ae, N, D], 0)),
        "happen" => Some((&[H, Ae, P, Schwa, N], 0)),
        "happy" => Some((&[H, Ae, P, Ee], 0)),
        "hard" => Some((&[H, Ah, R, D], 0)),
        "head" => Some((&[H, Eh, D], 0)),
        "heart" => Some((&[H, Ah, R, T], 0)),
        "hello" => Some((&[H, Eh, L, Oh, Uu], 1)),
        "help" => Some((&[H, Eh, L, P], 0)),
        "here" | "hear" => Some((&[H, Ih, R], 0)),
        "hi" | "high" => Some((&[H, Ah, Ee], 0)),
        "hold" => Some((&[H, Oh, Uu, L, D], 0)),
        "home" => Some((&[H, Oh, Uu, M], 0)),
        "hope" => Some((&[H, Oh, Uu, P], 0)),
        "house" => Some((&[H, Ah, Oo, S], 0)),
        "how" => Some((&[H, Ah, Oo], 0)),
        "however" => Some((&[H, Ah, Oo, Eh, V, Er], 2)),
        "human" => Some((&[H, Y, Oo, M, Schwa, N], 0)),
        "hybrid" => Some((&[H, Ah, Ee, B, R, Ih, D], 0)),
        "idea" => Some((&[Ah, Ee, D, Ee, Schwa], 2)),
        "imagine" => Some((&[Ih, M, Ae, D, Zh, Ih, N], 1)),
        "important" => Some((&[Ih, M, P, Aw, R, T, Schwa, N, T], 1)),
        "information" => Some((&[Ih, N, F, Er, M, Eh, Ee, Sh, Schwa, N], 2)),
        "inside" => Some((&[Ih, N, S, Ah, Ee, D], 1)),
        "instead" => Some((&[Ih, N, S, T, Eh, D], 1)),
        "joy" => Some((&[D, Zh, Aw, Ee], 0)),
        "just" => Some((&[D, Zh, Uh, S, T], 0)),
        "keep" => Some((&[K, Ee, P], 0)),
        "kind" => Some((&[K, Ah, Ee, N, D], 0)),
        "large" => Some((&[L, Ah, R, D, Zh], 0)),
        "last" => Some((&[L, Ae, S, T], 0)),
        "late" => Some((&[L, Eh, Ee, T], 0)),
        "later" => Some((&[L, Eh, Ee, T, Er], 0)),
        "learn" => Some((&[L, Er, N], 0)),
        "leave" => Some((&[L, Ee, V], 0)),
        "left" => Some((&[L, Eh, F, T], 0)),
        "let" => Some((&[L, Eh, T], 0)),
        "letter" => Some((&[L, Eh, T, Er], 0)),
        "life" => Some((&[L, Ah, Ee, F], 0)),
        "light" => Some((&[L, Ah, Ee, T], 0)),
        "like" => Some((&[L, Ah, Ee, K], 0)),
        "line" => Some((&[L, Ah, Ee, N], 0)),
        "listen" => Some((&[L, Ih, S, Schwa, N], 0)),
        "little" => Some((&[L, Ih, T, Schwa, L], 0)),
        "live" => Some((&[L, Ih, V], 0)),
        "local" => Some((&[L, Oh, Uu, K, Schwa, L], 0)),
        "long" => Some((&[L, Aw, Ng], 0)),
        "look" => Some((&[L, Uu, K], 0)),
        "loud" => Some((&[L, Ah, Oo, D], 0)),
        "love" => Some((&[L, Uh, V], 0)),
        "low" => Some((&[L, Oh, Uu], 0)),
        "made" => Some((&[M, Eh, Ee, D], 0)),
        "make" => Some((&[M, Eh, Ee, K], 0)),
        "man" => Some((&[M, Ae, N], 0)),
        "many" => Some((&[M, Eh, N, Ee], 0)),
        "may" => Some((&[M, Eh, Ee], 0)),
        "mean" => Some((&[M, Ee, N], 0)),
        "measure" => Some((&[M, Eh, Zh, Er], 0)),
        "men" => Some((&[M, Eh, N], 0)),
        "might" => Some((&[M, Ah, Ee, T], 0)),
        "mind" => Some((&[M, Ah, Ee, N, D], 0)),
        "minute" => Some((&[M, Ih, N, Schwa, T], 0)),
        "moment" => Some((&[M, Oh, Uu, M, Schwa, N, T], 0)),
        "money" => Some((&[M, Uh, N, Ee], 0)),
        "more" => Some((&[M, Aw, R], 0)),
        "morning" => Some((&[M, Aw, R, N, Ih, Ng], 0)),
        "most" => Some((&[M, Oh, Uu, S, T], 0)),
        "mother" => Some((&[M, Uh, Dh, Er], 0)),
        "mountain" => Some((&[M, Ah, Oo, N, T, Schwa, N], 0)),
        "mouth" => Some((&[M, Ah, Oo, Th], 0)),
        "move" => Some((&[M, Oo, V], 0)),
        "much" => Some((&[M, Uh, T, Sh], 0)),
        "must" => Some((&[M, Uh, S, T], 0)),
        "name" => Some((&[N, Eh, Ee, M], 0)),
        "nature" => Some((&[N, Eh, Ee, T, Sh, Er], 0)),
        "near" => Some((&[N, Ih, R], 0)),
        "need" => Some((&[N, Ee, D], 0)),
        "never" => Some((&[N, Eh, V, Er], 0)),
        "new" | "knew" => Some((&[N, Oo], 0)),
        "next" => Some((&[N, Eh, K, S, T], 0)),
        "nice" => Some((&[N, Ah, Ee, S], 0)),
        "night" => Some((&[N, Ah, Ee, T], 0)),
        "nine" => Some((&[N, Ah, Ee, N], 0)),
        "no" | "know" => Some((&[N, Oh, Uu], 0)),
        "nothing" => Some((&[N, Uh, Th, Ih, Ng], 0)),
        "now" => Some((&[N, Ah, Oo], 0)),
        "number" => Some((&[N, Uh, M, B, Er], 0)),
        "ocean" => Some((&[Oh, Uu, Sh, Schwa, N], 0)),
        "often" => Some((&[Aw, F, Schwa, N], 0)),
        "old" => Some((&[Oh, Uu, L, D], 0)),
        "once" => Some((&[W, Uh, N, S], 0)),
        "one" | "won" => Some((&[W, Uh, N], 0)),
        "only" => Some((&[Oh, Uu, N, L, Ee], 0)),
        "open" => Some((&[Oh, Uu, P, Schwa, N], 0)),
        "order" => Some((&[Aw, R, D, Er], 0)),
        "other" => Some((&[Uh, Dh, Er], 0)),
        "outside" => Some((&[Ah, Oo, T, S, Ah, Ee, D], 0)),
        "over" => Some((&[Oh, Uu, V, Er], 0)),
        "own" => Some((&[Oh, Uu, N], 0)),
        "paid" => Some((&[P, Eh, Ee, D], 0)),
        "paper" => Some((&[P, Eh, Ee, P, Er], 0)),
        "part" => Some((&[P, Ah, R, T], 0)),
        "pay" => Some((&[P, Eh, Ee], 0)),
        "people" => Some((&[P, Ee, P, Schwa, L], 0)),
        "person" => Some((&[P, Er, S, Schwa, N], 0)),
        "picture" => Some((&[P, Ih, K, T, Sh, Er], 0)),
        "place" => Some((&[P, L, Eh, Ee, S], 0)),
        "play" => Some((&[P, L, Eh, Ee], 0)),
        "please" => Some((&[P, L, Ee, Z], 0)),
        "point" => Some((&[P, Aw, Ee, N, T], 0)),
        "possible" => Some((&[P, Ah, S, Schwa, B, Schwa, L], 0)),
        "power" => Some((&[P, Ah, Oo, Er], 0)),
        "problem" => Some((&[P, R, Ah, B, L, Schwa, M], 0)),
        "promise" => Some((&[P, R, Ah, M, Ih, S], 0)),
        "put" => Some((&[P, Uu, T], 0)),
        "question" => Some((&[K, W, Eh, S, T, Sh, Schwa, N], 0)),
        "quick" => Some((&[K, W, Ih, K], 0)),
        "quiet" => Some((&[K, W, Ah, Ee, Schwa, T], 0)),
        "rain" => Some((&[R, Eh, Ee, N], 0)),
        "read" => Some((&[R, Ee, D], 0)),
        "ready" => Some((&[R, Eh, D, Ee], 0)),
        "real" => Some((&[R, Ee, Schwa, L], 0)),
        "really" => Some((&[R, Ih, L, Ee], 0)),
        "reason" => Some((&[R, Ee, Z, Schwa, N], 0)),
        "remember" => Some((&[R, Ih, M, Eh, M, B, Er], 1)),
        "remembers" => Some((&[R, Ih, M, Eh, M, B, Er, Z], 1)),
        "right" | "write" => Some((&[R, Ah, Ee, T], 0)),
        "river" => Some((&[R, Ih, V, Er], 0)),
        "room" => Some((&[R, Oo, M], 0)),
        "round" => Some((&[R, Ah, Oo, N, D], 0)),
        "run" => Some((&[R, Uh, N], 0)),
        "said" => Some((&[S, Eh, D], 0)),
        "same" => Some((&[S, Eh, Ee, M], 0)),
        "saw" => Some((&[S, Aw], 0)),
        "say" => Some((&[S, Eh, Ee], 0)),
        "saying" => Some((&[S, Eh, Ee, Ih, Ng], 0)),
        "school" => Some((&[S, K, Oo, L], 0)),
        "second" => Some((&[S, Eh, K, Schwa, N, D], 0)),
        "see" | "sea" => Some((&[S, Ee], 0)),
        "seem" => Some((&[S, Ee, M], 0)),
        "set" => Some((&[S, Eh, T], 0)),
        "seven" => Some((&[S, Eh, V, Schwa, N], 0)),
        "several" => Some((&[S, Eh, V, Er, Schwa, L], 0)),
        "shape" => Some((&[Sh, Eh, Ee, P], 0)),
        "short" => Some((&[Sh, Aw, R, T], 0)),
        "show" => Some((&[Sh, Oh, Uu], 0)),
        "side" => Some((&[S, Ah, Ee, D], 0)),
        "simple" => Some((&[S, Ih, M, P, Schwa, L], 0)),
        "since" => Some((&[S, Ih, N, S], 0)),
        "six" => Some((&[S, Ih, K, S], 0)),
        "sky" => Some((&[S, K, Ah, Ee], 0)),
        "sleep" => Some((&[S, L, Ee, P], 0)),
        "slow" => Some((&[S, L, Oh, Uu], 0)),
        "small" => Some((&[S, M, Aw, L], 0)),
        "smile" => Some((&[S, M, Ah, Ee, L], 0)),
        "smooth" => Some((&[S, M, Oo, Dh], 0)),
        "soft" => Some((&[S, Aw, F, T], 0)),
        "some" => Some((&[S, Uh, M], 0)),
        "something" => Some((&[S, Uh, M, Th, Ih, Ng], 0)),
        "sometimes" => Some((&[S, Uh, M, T, Ah, Ee, M, Z], 0)),
        "soon" => Some((&[S, Oo, N], 0)),
        "space" => Some((&[S, P, Eh, Ee, S], 0)),
        "special" => Some((&[S, P, Eh, Sh, Schwa, L], 0)),
        "spoken" => Some((&[S, P, Oh, Uu, K, Schwa, N], 0)),
        "stand" => Some((&[S, T, Ae, N, D], 0)),
        "start" => Some((&[S, T, Ah, R, T], 0)),
        "state" => Some((&[S, T, Eh, Ee, T], 0)),
        "stay" => Some((&[S, T, Eh, Ee], 0)),
        "still" => Some((&[S, T, Ih, L], 0)),
        "stop" => Some((&[S, T, Ah, P], 0)),
        "story" => Some((&[S, T, Aw, R, Ee], 0)),
        "strong" => Some((&[S, T, R, Aw, Ng], 0)),
        "study" => Some((&[S, T, Uh, D, Ee], 0)),
        "such" => Some((&[S, Uh, T, Sh], 0)),
        "sun" | "son" => Some((&[S, Uh, N], 0)),
        "sure" => Some((&[Sh, Uu, R], 0)),
        "table" => Some((&[T, Eh, Ee, B, Schwa, L], 0)),
        "take" => Some((&[T, Eh, Ee, K], 0)),
        "talk" => Some((&[T, Aw, K], 0)),
        "talking" => Some((&[T, Aw, K, Ih, Ng], 0)),
        "tell" => Some((&[T, Eh, L], 0)),
        "ten" => Some((&[T, Eh, N], 0)),
        "test" => Some((&[T, Eh, S, T], 0)),
        "thank" => Some((&[Th, Ae, Ng, K], 0)),
        "thanks" => Some((&[Th, Ae, Ng, K, S], 0)),
        "thing" => Some((&[Th, Ih, Ng], 0)),
        "things" => Some((&[Th, Ih, Ng, Z], 0)),
        "think" => Some((&[Th, Ih, Ng, K], 0)),
        "thought" => Some((&[Th, Aw, T], 0)),
        "thousand" => Some((&[Th, Ah, Oo, Z, Schwa, N, D], 0)),
        "three" => Some((&[Th, R, Ee], 0)),
        "through" => Some((&[Th, R, Oo], 0)),
        "time" => Some((&[T, Ah, Ee, M], 0)),
        "today" => Some((&[T, Schwa, D, Eh, Ee], 1)),
        "together" => Some((&[T, Schwa, G, Eh, Dh, Er], 1)),
        "told" => Some((&[T, Oh, Uu, L, D], 0)),
        "tomorrow" => Some((&[T, Schwa, M, Ah, R, Oh, Uu], 1)),
        "tonight" => Some((&[T, Schwa, N, Ah, Ee, T], 1)),
        "tree" => Some((&[T, R, Ee], 0)),
        "true" => Some((&[T, R, Oo], 0)),
        "trust" => Some((&[T, R, Uh, S, T], 0)),
        "try" => Some((&[T, R, Ah, Ee], 0)),
        "turn" => Some((&[T, Er, N], 0)),
        "under" => Some((&[Uh, N, D, Er], 0)),
        "understand" => Some((&[Uh, N, D, Er, S, T, Ae, N, D], 2)),
        "until" => Some((&[Uh, N, T, Ih, L], 1)),
        "use" => Some((&[Y, Oo, Z], 0)),
        "using" => Some((&[Y, Oo, Z, Ih, Ng], 0)),
        "usually" => Some((&[Y, Oo, Zh, Oo, Schwa, L, Ee], 0)),
        "very" => Some((&[V, Eh, R, Ee], 0)),
        "vision" => Some((&[V, Ih, Zh, Schwa, N], 0)),
        "wait" | "weight" => Some((&[W, Eh, Ee, T], 0)),
        "walk" => Some((&[W, Aw, K], 0)),
        "want" => Some((&[W, Ah, N, T], 0)),
        "warm" => Some((&[W, Aw, R, M], 0)),
        "watch" => Some((&[W, Ah, T, Sh], 0)),
        "water" => Some((&[W, Aw, T, Er], 0)),
        "way" => Some((&[W, Eh, Ee], 0)),
        "welcome" => Some((&[W, Eh, L, K, Schwa, M], 0)),
        "well" => Some((&[W, Eh, L], 0)),
        "went" => Some((&[W, Eh, N, T], 0)),
        "white" => Some((&[W, Ah, Ee, T], 0)),
        "whole" => Some((&[H, Oh, Uu, L], 0)),
        "wind" => Some((&[W, Ih, N, D], 0)),
        "window" => Some((&[W, Ih, N, D, Oh, Uu], 0)),
        "woman" => Some((&[W, Uu, M, Schwa, N], 0)),
        "women" => Some((&[W, Ih, M, Schwa, N], 0)),
        "wonderful" => Some((&[W, Uh, N, D, Er, F, Schwa, L], 0)),
        "work" => Some((&[W, Er, K], 0)),
        "world" => Some((&[W, Er, L, D], 0)),
        "year" => Some((&[Y, Ih, R], 0)),
        "years" => Some((&[Y, Ih, R, Z], 0)),
        "yes" => Some((&[Y, Eh, S], 0)),
        "young" => Some((&[Y, Uh, Ng], 0)),
        "zero" => Some((&[Z, Ih, R, Oh, Uu], 0)),

        // Dramatic, emotional, singing, gas-medium, and physical-acoustics vocabulary
        "afraid" => Some((&[Schwa, F, R, Eh, Ee, D], 1)),
        "alive" => Some((&[Schwa, L, Ah, Ee, V], 1)),
        "alpine" => Some((&[Ae, L, P, Ah, Ee, N], 0)),
        "anger" => Some((&[Ae, Ng, G, Er], 0)),
        "angry" => Some((&[Ae, Ng, G, R, Ee], 0)),
        "anyone" => Some((&[Eh, N, Ee, W, Uh, N], 0)),
        "attention" => Some((&[Schwa, T, Eh, N, Sh, Schwa, N], 1)),
        "authority" => Some((&[Schwa, Th, Aw, R, Ih, T, Ee], 1)),
        "awake" => Some((&[Schwa, W, Eh, Ee, K], 1)),
        "battle" => Some((&[B, Ae, T, Schwa, L], 0)),
        "blood" => Some((&[B, L, Uh, D], 0)),
        "bodies" => Some((&[B, Ah, D, Ee, Z], 0)),
        "bones" => Some((&[B, Oh, Uu, N, Z], 0)),
        "breathing" => Some((&[B, R, Ee, Dh, Ih, Ng], 0)),
        "broken" => Some((&[B, R, Oh, Uu, K, Schwa, N], 0)),
        "calm" => Some((&[K, Ah, M], 0)),
        "captain" => Some((&[K, Ae, P, T, Schwa, N], 0)),
        "carefully" => Some((&[K, Eh, R, F, Schwa, L, Ee], 0)),
        "certainly" => Some((&[S, Er, T, Schwa, N, L, Ee], 0)),
        "chest" => Some((&[T, Sh, Eh, S, T], 0)),
        "chorus" => Some((&[K, Aw, R, Schwa, S], 0)),
        "closer" => Some((&[K, L, Oh, Uu, S, Er], 0)),
        "coming" => Some((&[K, Uh, M, Ih, Ng], 0)),
        "couldn't" => Some((&[K, Uu, D, Schwa, N, T], 0)),
        "danger" => Some((&[D, Eh, Ee, N, D, Zh, Er], 0)),
        "dark" => Some((&[D, Ah, R, K], 0)),
        "darkness" => Some((&[D, Ah, R, K, N, Schwa, S], 0)),
        "days" => Some((&[D, Eh, Ee, Z], 0)),
        "dead" => Some((&[D, Eh, D], 0)),
        "deeply" => Some((&[D, Ee, P, L, Ee], 0)),
        "definitely" => Some((&[D, Eh, F, Ih, N, Schwa, T, L, Ee], 0)),
        "distance" => Some((&[D, Ih, S, T, Schwa, N, S], 0)),
        "diving" => Some((&[D, Ah, Ee, V, Ih, Ng], 0)),
        "dream" => Some((&[D, R, Ee, M], 0)),
        "dreams" => Some((&[D, R, Ee, M, Z], 0)),
        "everybody" => Some((&[Eh, V, R, Ee, B, Ah, D, Ee], 0)),
        "exhausted" => Some((&[Ih, G, Z, Aw, S, T, Ih, D], 1)),
        "eyes" => Some((&[Ah, Ee, Z], 0)),
        "fear" => Some((&[F, Ih, R], 0)),
        "feeling" => Some((&[F, Ee, L, Ih, Ng], 0)),
        "finally" => Some((&[F, Ah, Ee, N, Schwa, L, Ee], 0)),
        "forget" => Some((&[F, Er, G, Eh, T], 1)),
        "forgive" => Some((&[F, Er, G, Ih, V], 1)),
        "formant" => Some((&[F, Aw, R, M, Schwa, N, T], 0)),
        "formants" => Some((&[F, Aw, R, M, Schwa, N, T, S], 0)),
        "gas" => Some((&[G, Ae, S], 0)),
        "general" => Some((&[D, Zh, Eh, N, Er, Schwa, L], 0)),
        "gentle" => Some((&[D, Zh, Eh, N, T, Schwa, L], 0)),
        "giant" => Some((&[D, Zh, Ah, Ee, Schwa, N, T], 0)),
        "goodbye" => Some((&[G, Uu, D, B, Ah, Ee], 1)),
        "hadn't" => Some((&[H, Ae, D, Schwa, N, T], 0)),
        "hands" => Some((&[H, Ae, N, D, Z], 0)),
        "harmony" => Some((&[H, Ah, R, M, Schwa, N, Ee], 0)),
        "hasn't" => Some((&[H, Ae, Z, Schwa, N, T], 0)),
        "haven't" => Some((&[H, Ae, V, Schwa, N, T], 0)),
        "he'd" => Some((&[H, Ee, D], 0)),
        "he's" => Some((&[H, Ee, Z], 0)),
        "hearts" => Some((&[H, Ah, R, T, S], 0)),
        "heavy" => Some((&[H, Eh, V, Ee], 0)),
        "helium" => Some((&[H, Ee, L, Ee, Schwa, M], 0)),
        "here's" => Some((&[H, Ih, R, Z], 0)),
        "honest" => Some((&[Ah, N, Ih, S, T], 0)),
        "i'll" => Some((&[Ah, Ee, L], 0)),
        "i've" => Some((&[Ah, Ee, V], 0)),
        "iron" => Some((&[Ah, Ee, Er, N], 0)),
        "kill" => Some((&[K, Ih, L], 0)),
        "king" => Some((&[K, Ih, Ng], 0)),
        "larynx" => Some((&[L, Eh, R, Ih, Ng, K, S], 0)),
        "leaving" => Some((&[L, Ee, V, Ih, Ng], 0)),
        "let's" => Some((&[L, Eh, T, S], 0)),
        "lives" => Some((&[L, Ah, Ee, V, Z], 0)),
        "looking" => Some((&[L, Uu, K, Ih, Ng], 0)),
        "lung" => Some((&[L, Uh, Ng], 0)),
        "lungs" => Some((&[L, Uh, Ng, Z], 0)),
        "maybe" => Some((&[M, Eh, Ee, B, Ee], 0)),
        "melody" => Some((&[M, Eh, L, Schwa, D, Ee], 0)),
        "metal" => Some((&[M, Eh, T, Schwa, L], 0)),
        "moon" => Some((&[M, Oo, N], 0)),
        "mountains" => Some((&[M, Ah, Oo, N, T, Schwa, N, Z], 0)),
        "nights" => Some((&[N, Ah, Ee, T, S], 0)),
        "nobody" => Some((&[N, Oh, Uu, B, Ah, D, Ee], 0)),
        "nowhere" => Some((&[N, Oh, Uu, W, Eh, R], 0)),
        "perhaps" => Some((&[P, Er, H, Ae, P, S], 1)),
        "pharynx" => Some((&[F, Eh, R, Ih, Ng, K, S], 0)),
        "planet" => Some((&[P, L, Ae, N, Ih, T], 0)),
        "pressure" => Some((&[P, R, Eh, Sh, Er], 0)),
        "probably" => Some((&[P, R, Ah, B, Schwa, B, L, Ee], 0)),
        "queen" => Some((&[K, W, Ee, N], 0)),
        "quickly" => Some((&[K, W, Ih, K, L, Ee], 0)),
        "quietly" => Some((&[K, W, Ah, Ee, Schwa, T, L, Ee], 0)),
        "running" => Some((&[R, Uh, N, Ih, Ng], 0)),
        "save" => Some((&[S, Eh, Ee, V], 0)),
        "shadow" => Some((&[Sh, Ae, D, Oh, Uu], 0)),
        "shadows" => Some((&[Sh, Ae, D, Oh, Uu, Z], 0)),
        "she'd" => Some((&[Sh, Ee, D], 0)),
        "she's" => Some((&[Sh, Ee, Z], 0)),
        "shouldn't" => Some((&[Sh, Uu, D, Schwa, N, T], 0)),
        "shout" => Some((&[Sh, Ah, Oo, T], 0)),
        "shouting" => Some((&[Sh, Ah, Oo, T, Ih, Ng], 0)),
        "singing" => Some((&[S, Ih, Ng, Ih, Ng], 0)),
        "slowly" => Some((&[S, L, Oh, Uu, L, Ee], 0)),
        "soldier" => Some((&[S, Oh, Uu, L, D, Zh, Er], 0)),
        "soldiers" => Some((&[S, Oh, Uu, L, D, Zh, Er, Z], 0)),
        "someone" => Some((&[S, Uh, M, W, Uh, N], 0)),
        "somewhere" => Some((&[S, Uh, M, W, Eh, R], 0)),
        "song" => Some((&[S, Aw, Ng], 0)),
        "songs" => Some((&[S, Aw, Ng, Z], 0)),
        "sorry" => Some((&[S, Ah, R, Ee], 0)),
        "standing" => Some((&[S, T, Ae, N, D, Ih, Ng], 0)),
        "star" => Some((&[S, T, Ah, R], 0)),
        "stars" => Some((&[S, T, Ah, R, Z], 0)),
        "steel" => Some((&[S, T, Ee, L], 0)),
        "stone" => Some((&[S, T, Oh, Uu, N], 0)),
        "storm" => Some((&[S, T, Aw, R, M], 0)),
        "suddenly" => Some((&[S, Uh, D, Schwa, N, L, Ee], 0)),
        "sulfur" => Some((&[S, Uh, L, F, Er], 0)),
        "syrinx" => Some((&[S, Ih, R, Ih, Ng, K, S], 0)),
        "terrified" => Some((&[T, Eh, R, Ih, F, Ah, Ee, D], 0)),
        "there's" => Some((&[Dh, Eh, R, Z], 0)),
        "they'd" => Some((&[Dh, Eh, Ee, D], 0)),
        "they'll" => Some((&[Dh, Eh, Ee, L], 0)),
        "they've" => Some((&[Dh, Eh, Ee, V], 0)),
        "thunder" => Some((&[Th, Uh, N, D, Er], 0)),
        "times" => Some((&[T, Ah, Ee, M, Z], 0)),
        "titan" => Some((&[T, Ah, Ee, T, Schwa, N], 0)),
        "truly" => Some((&[T, R, Oo, L, Ee], 0)),
        "truth" => Some((&[T, R, Oo, Th], 0)),
        "urgent" => Some((&[Er, D, Zh, Schwa, N, T], 0)),
        "voices" => Some((&[V, Aw, Ee, S, Ih, Z], 0)),
        "waiting" => Some((&[W, Eh, Ee, T, Ih, Ng], 0)),
        "walking" => Some((&[W, Aw, K, Ih, Ng], 0)),
        "warning" => Some((&[W, Aw, R, N, Ih, Ng], 0)),
        "wasn't" => Some((&[W, Uh, Z, Schwa, N, T], 0)),
        "waveguide" => Some((&[W, Eh, Ee, V, G, Ah, Ee, D], 0)),
        "we'd" => Some((&[W, Ee, D], 0)),
        "we'll" => Some((&[W, Ee, L], 0)),
        "we've" => Some((&[W, Ee, V], 0)),
        "weren't" => Some((&[W, Er, N, T], 0)),
        "whispering" => Some((&[W, Ih, S, P, Er, Ih, Ng], 0)),
        "worlds" => Some((&[W, Er, L, D, Z], 0)),
        "wouldn't" => Some((&[W, Uu, D, Schwa, N, T], 0)),
        "you'd" => Some((&[Y, Oo, D], 0)),
        "you've" => Some((&[Y, Oo, V], 0)),

        // Additional everyday, acoustics, and phonetic clarity vocabulary
        "ahead" => Some((&[Schwa, H, Eh, D], 1)),
        "atmospheric" => Some((&[Ae, T, M, Schwa, S, F, Eh, R, Ih, K], 2)),
        "bar" => Some((&[B, Ah, R], 0)),
        "bell" => Some((&[B, Eh, L], 0)),
        "beside" => Some((&[B, Ih, S, Ah, Ee, D], 1)),
        "blocked" => Some((&[B, L, Ah, K, T], 0)),
        "brass" => Some((&[B, R, Ae, S], 0)),
        "car" => Some((&[K, Ah, R], 0)),
        "cavern" => Some((&[K, Ae, V, Er, N], 0)),
        "cello" => Some((&[T, Sh, Eh, L, Oh, Uu], 0)),
        "cleanly" => Some((&[K, L, Ee, N, L, Ee], 0)),
        "completely" => Some((&[K, Schwa, M, P, L, Ee, T, L, Ee], 1)),
        "crystal" => Some((&[K, R, Ih, S, T, Schwa, L], 0)),
        "dar" => Some((&[D, Ah, R], 0)),
        "ear" => Some((&[Ih, R], 0)),
        "echo" => Some((&[Eh, K, Oh, Uu], 0)),
        "fee" => Some((&[F, Ee], 0)),
        "gar" => Some((&[G, Ah, R], 0)),
        "glass" => Some((&[G, L, Ae, S], 0)),
        "horn" => Some((&[H, Aw, R, N], 0)),
        "living" => Some((&[L, Ih, V, Ih, Ng], 0)),
        "moving" => Some((&[M, Oo, V, Ih, Ng], 0)),
        "mucosa" => Some((&[M, Y, Oo, K, Oh, Uu, S, Schwa], 1)),
        "nose" => Some((&[N, Oh, Uu, Z], 0)),
        "par" => Some((&[P, Ah, R], 0)),
        "plan" => Some((&[P, L, Ae, N], 0)),
        "resonant" => Some((&[R, Eh, Z, Schwa, N, Schwa, N, T], 0)),
        "rises" => Some((&[R, Ah, Ee, Z, Ih, Z], 0)),
        "sat" => Some((&[S, Ae, T], 0)),
        "shifts" => Some((&[Sh, Ih, F, T, S], 0)),
        "single" => Some((&[S, Ih, Ng, G, Schwa, L], 0)),
        "sir" => Some((&[S, Er], 0)),
        "sit" => Some((&[S, Ih, T], 0)),
        "spruce" => Some((&[S, P, R, Oo, S], 0)),
        "straight" => Some((&[S, T, R, Eh, Ee, T], 0)),
        "sue" => Some((&[S, Oo], 0)),
        "synthesized" => Some((&[S, Ih, N, Th, Schwa, S, Ah, Ee, Z, D], 0)),
        "tar" => Some((&[T, Ah, R], 0)),
        "upward" => Some((&[Uh, P, W, Er, D], 0)),
        "valley" => Some((&[V, Ae, L, Ee], 0)),
        "skull" => Some((&[S, K, Uh, L], 0)),

        // Expanded high-frequency spoken English, multi-syllabic 3-tier, and irregular vocabulary
        "achieve" => Some((&[Schwa, T, Sh, Ee, V], 1)),
        "act" => Some((&[Ae, K, T], 0)),
        "action" => Some((&[Ae, K, Sh, Schwa, N], 0)),
        "active" => Some((&[Ae, K, T, Ih, V], 0)),
        "agree" => Some((&[Schwa, G, R, Ee], 1)),
        "although" => Some((&[Aw, L, Dh, Oh, Uu], 1)),
        "appear" => Some((&[Schwa, P, Ih, R], 1)),
        "apple" => Some((&[Ae, P, Schwa, L], 0)),
        "aren't" => Some((&[Ah, R, N, T], 0)),
        "articulation" => Some((&[Ah, R, T, Ih, K, Y, Schwa, L, Eh, Ee, Sh, Schwa, N], 3)),
        "atom" => Some((&[Ae, T, Schwa, M], 0)),
        "base" => Some((&[B, Eh, Ee, S], 0)),
        "bead" => Some((&[B, Ee, D], 0)),
        "beat" => Some((&[B, Ee, T], 0)),
        "bed" => Some((&[B, Eh, D], 0)),
        "bet" => Some((&[B, Eh, T], 0)),
        "bid" => Some((&[B, Ih, D], 0)),
        "bit" => Some((&[B, Ih, T], 0)),
        "bottle" => Some((&[B, Ah, T, Schwa, L], 0)),
        "bought" => Some((&[B, Aw, T], 0)),
        "box" => Some((&[B, Ah, K, S], 0)),
        "brought" => Some((&[B, R, Aw, T], 0)),
        "built" => Some((&[B, Ih, L, T], 0)),
        "bus" => Some((&[B, Uh, S], 0)),
        "busy" => Some((&[B, Ih, Z, Ee], 0)),
        "button" => Some((&[B, Uh, T, Schwa, N], 0)),
        "cab" => Some((&[K, Ae, B], 0)),
        "cap" => Some((&[K, Ae, P], 0)),
        "care" => Some((&[K, Eh, R], 0)),
        "case" => Some((&[K, Eh, Ee, S], 0)),
        "castle" => Some((&[K, Ae, S, Schwa, L], 0)),
        "cat" => Some((&[K, Ae, T], 0)),
        "catch" => Some((&[K, Ae, T, Sh], 0)),
        "caught" => Some((&[K, Aw, T], 0)),
        "celebrate" => Some((&[S, Eh, L, Schwa, B, R, Eh, Ee, T], 0)),
        "certain" => Some((&[S, Er, T, Schwa, N], 0)),
        "check" => Some((&[T, Sh, Eh, K], 0)),
        "choose" => Some((&[T, Sh, Oo, Z], 0)),
        "clean" => Some((&[K, L, Ee, N], 0)),
        "climb" => Some((&[K, L, Ah, Ee, M], 0)),
        "collect" => Some((&[K, Schwa, L, Eh, K, T], 1)),
        "condition" => Some((&[K, Schwa, N, D, Ih, Sh, Schwa, N], 1)),
        "connect" => Some((&[K, Schwa, N, Eh, K, T], 1)),
        "conversation" => Some((&[K, Ah, N, V, Er, S, Eh, Ee, Sh, Schwa, N], 2)),
        "cool" => Some((&[K, Oo, L], 0)),
        "correct" => Some((&[K, Er, Eh, K, T], 1)),
        "cough" => Some((&[K, Aw, F], 0)),
        "curious" => Some((&[K, Y, Uu, R, Ee, Schwa, S], 0)),
        "daughter" => Some((&[D, Aw, T, Er], 0)),
        "debt" => Some((&[D, Eh, T], 0)),
        "decision" => Some((&[D, Ih, S, Ih, Zh, Schwa, N], 1)),
        "detect" => Some((&[D, Ih, T, Eh, K, T], 1)),
        "direct" => Some((&[D, Er, Eh, K, T], 1)),
        "dog" => Some((&[D, Aw, G], 0)),
        "door" => Some((&[D, Aw, R], 0)),
        "doubt" => Some((&[D, Ah, Oo, T], 0)),
        "drama" => Some((&[D, R, Ah, M, Schwa], 0)),
        "drop" => Some((&[D, R, Ah, P], 0)),
        "economy" => Some((&[Ih, K, Ah, N, Schwa, M, Ee], 1)),
        "educate" => Some((&[Eh, D, Zh, Schwa, K, Eh, Ee, T], 0)),
        "effort" => Some((&[Eh, F, Er, T], 0)),
        "either" => Some((&[Ee, Dh, Er], 0)),
        "electric" => Some((&[Ih, L, Eh, K, T, R, Ih, K], 1)),
        "electricity" => Some((&[Ih, L, Eh, K, T, R, Ih, S, Schwa, T, Ee], 2)),
        "emotion" => Some((&[Ih, M, Oh, Uu, Sh, Schwa, N], 1)),
        "employee" => Some((&[Ih, M, P, L, Aw, Ee, Ee], 3)),
        "engineer" => Some((&[Eh, N, D, Zh, Schwa, N, Ih, R], 2)),
        "equal" => Some((&[Ee, K, W, Schwa, L], 0)),
        "extra" => Some((&[Eh, K, S, T, R, Schwa], 0)),
        "felt" => Some((&[F, Eh, L, T], 0)),
        "forest" => Some((&[F, Aw, R, Ih, S, T], 0)),
        "formal" => Some((&[F, Aw, R, M, Schwa, L], 0)),
        "fought" => Some((&[F, Aw, T], 0)),
        "gonna" => Some((&[G, Uh, N, Schwa], 0)),
        "got" => Some((&[G, Ah, T], 0)),
        "grab" => Some((&[G, R, Ae, B], 0)),
        "guard" => Some((&[G, Ah, R, D], 0)),
        "guess" => Some((&[G, Eh, S], 0)),
        "guest" => Some((&[G, Eh, S, T], 0)),
        "guide" => Some((&[G, Ah, Ee, D], 0)),
        "heard" => Some((&[H, Er, D], 0)),
        "history" => Some((&[H, Ih, S, T, Er, Ee], 0)),
        "impossible" => Some((&[Ih, M, P, Ah, S, Schwa, B, Schwa, L], 1)),
        "inform" => Some((&[Ih, N, F, Aw, R, M], 1)),
        "interesting" => Some((&[Ih, N, T, R, Schwa, S, T, Ih, Ng], 0)),
        "invent" => Some((&[Ih, N, V, Eh, N, T], 1)),
        "island" => Some((&[Ah, Ee, L, Schwa, N, D], 0)),
        "jump" => Some((&[D, Zh, Uh, M, P], 0)),
        "knee" => Some((&[N, Ee], 0)),
        "knife" => Some((&[N, Ah, Ee, F], 0)),
        "knock" => Some((&[N, Ah, K], 0)),
        "known" => Some((&[N, Oh, Uu, N], 0)),
        "laugh" => Some((&[L, Ae, F], 0)),
        "logic" => Some((&[L, Ah, D, Zh, Ih, K], 0)),
        "lose" => Some((&[L, Oo, Z], 0)),
        "magic" => Some((&[M, Ae, D, Zh, Ih, K], 0)),
        "magnet" => Some((&[M, Ae, G, N, Ih, T], 0)),
        "matter" => Some((&[M, Ae, T, Er], 0)),
        "method" => Some((&[M, Eh, Th, Schwa, D], 0)),
        "miss" => Some((&[M, Ih, S], 0)),
        "motion" => Some((&[M, Oh, Uu, Sh, Schwa, N], 0)),
        "nation" => Some((&[N, Eh, Ee, Sh, Schwa, N], 0)),
        "naturally" => Some((&[N, Ae, T, Sh, Er, Schwa, L, Ee], 0)),
        "neither" => Some((&[N, Ee, Dh, Er], 0)),
        "normal" => Some((&[N, Aw, R, M, Schwa, L], 0)),
        "obvious" => Some((&[Ah, B, V, Ee, Schwa, S], 0)),
        "official" => Some((&[Schwa, F, Ih, Sh, Schwa, L], 1)),
        "operate" => Some((&[Ah, P, Er, Eh, Ee, T], 0)),
        "paint" => Some((&[P, Eh, Ee, N, T], 0)),
        "pass" => Some((&[P, Ae, S], 0)),
        "phonetics" => Some((&[F, Schwa, N, Eh, T, Ih, K, S], 1)),
        "position" => Some((&[P, Schwa, Z, Ih, Sh, Schwa, N], 1)),
        "pretty" => Some((&[P, R, Ih, T, Ee], 0)),
        "probable" => Some((&[P, R, Ah, B, Schwa, B, Schwa, L], 0)),
        "pronunciation" => Some((&[P, R, Schwa, N, Uh, N, S, Ee, Eh, Ee, Sh, Schwa, N], 3)),
        "protect" => Some((&[P, R, Schwa, T, Eh, K, T], 1)),
        "prove" => Some((&[P, R, Oo, V], 0)),
        "pull" => Some((&[P, Uu, L], 0)),
        "purpose" => Some((&[P, Er, P, Schwa, S], 0)),
        "push" => Some((&[P, Uu, Sh], 0)),
        "quite" => Some((&[K, W, Ah, Ee, T], 0)),
        "rather" => Some((&[R, Ae, Dh, Er], 0)),
        "reach" => Some((&[R, Ee, T, Sh], 0)),
        "receive" => Some((&[R, Ih, S, Ee, V], 1)),
        "red" => Some((&[R, Eh, D], 0)),
        "referee" => Some((&[R, Eh, F, Er, Ee], 2)),
        "robot" => Some((&[R, Oh, Uu, B, Ah, T], 0)),
        "rough" => Some((&[R, Uh, F], 0)),
        "sentence" => Some((&[S, Eh, N, T, Schwa, N, S], 0)),
        "serious" => Some((&[S, Ih, R, Ee, Schwa, S], 0)),
        "shoes" => Some((&[Sh, Oo, Z], 0)),
        "social" => Some((&[S, Oh, Uu, Sh, Schwa, L], 0)),
        "sofa" => Some((&[S, Oh, Uu, F, Schwa], 0)),
        "spoke" => Some((&[S, P, Oh, Uu, K], 0)),
        "station" => Some((&[S, T, Eh, Ee, Sh, Schwa, N], 0)),
        "step" => Some((&[S, T, Eh, P], 0)),
        "subtle" => Some((&[S, Uh, T, Schwa, L], 0)),
        "sugar" => Some((&[Sh, Uu, G, Er], 0)),
        "taught" => Some((&[T, Aw, T], 0)),
        "teach" => Some((&[T, Ee, T, Sh], 0)),
        "television" => Some((&[T, Eh, L, Schwa, V, Ih, Zh, Schwa, N], 0)),
        "though" => Some((&[Dh, Oh, Uu], 0)),
        "thumb" => Some((&[Th, Uh, M], 0)),
        "touch" => Some((&[T, Uh, T, Sh], 0)),
        "tough" => Some((&[T, Uh, F], 0)),
        "toward" => Some((&[T, Aw, R, D], 0)),
        "towards" => Some((&[T, Aw, R, D, Z], 0)),
        "train" => Some((&[T, R, Eh, Ee, N], 0)),
        "understanding" => Some((&[Uh, N, D, Er, S, T, Ae, N, D, Ih, Ng], 2)),
        "university" => Some((&[Y, Oo, N, Schwa, V, Er, S, Schwa, T, Ee], 2)),
        "unless" => Some((&[Uh, N, L, Eh, S], 1)),
        "view" => Some((&[V, Y, Oo], 0)),
        "wanna" => Some((&[W, Ah, N, Schwa], 0)),
        "wash" => Some((&[W, Ah, Sh], 0)),
        "whereas" => Some((&[W, Eh, R, Ae, Z], 1)),
        "whether" => Some((&[W, Eh, Dh, Er], 0)),
        "whistle" => Some((&[W, Ih, S, Schwa, L], 0)),
        "whom" => Some((&[H, Oo, M], 0)),
        "whose" => Some((&[H, Oo, Z], 0)),
        "within" => Some((&[W, Ih, Dh, Ih, N], 1)),
        "wrap" => Some((&[R, Ae, P], 0)),
        "written" => Some((&[R, Ih, T, Schwa, N], 0)),
        "wrong" => Some((&[R, Aw, Ng], 0)),
        "yesterday" => Some((&[Y, Eh, S, T, Er, D, Eh, Ee], 0)),
        _ => None,
    }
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

fn has_ascii_vowel(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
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

fn resolve_stem_candidates(
    candidates: &[String],
    allow_g2p_min_len: Option<usize>,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    for cand in candidates {
        if cand.len() >= 2
            && let Some((lex, pri, sec)) = lookup_lexicon(cand)
        {
            return Some((lex.to_vec(), pri, sec));
        }
    }
    if let Some(min_len) = allow_g2p_min_len
        && let Some(first) = candidates.first()
        && first.len() >= min_len
        && has_ascii_vowel(first)
    {
        let phs = apply_g2p_rules(first);
        let (pri, sec) = estimate_oov_stress(first, &phs);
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

/// Productive English morphological analyzer decomposing productive prefixes and inflectional /
/// derivational suffixes (with Chomsky–Halle stress-shifting rules and exact English allomorphic
/// voicing for `-s/-es` and `-ed/-d`) before falling back to raw G2P.
fn analyze_morphology(word: &str) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    if word.len() < 4 || word.contains('\'') {
        return None;
    }
    if let Some(res) = try_analyze_prefix(word) {
        return Some(res);
    }
    try_analyze_suffix(word, false)
}

fn try_analyze_prefix(word: &str) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{Ah, D, Ee, Er, Ih, M, N, Oh, Oo, P, R, S, T, Uh, Uu, V};
    const PREFIXES: &[(&str, &[Phoneme])] = &[
        ("under", &[Uh, N, D, Er]),
        ("over", &[Oh, Uu, V, Er]),
        ("dis", &[D, Ih, S]),
        ("pre", &[P, R, Ee]),
        ("mis", &[M, Ih, S]),
        ("out", &[Ah, Oo, T]),
        ("un", &[Uh, N]),
        ("re", &[R, Ee]),
    ];

    for &(prefix, pre_phs) in PREFIXES {
        let Some(rest) = word.strip_prefix(prefix) else {
            continue;
        };
        if rest.len() < 3 {
            continue;
        }
        let root = if let Some((lex, pri, _)) = lookup_lexicon(rest) {
            Some((lex.to_vec(), pri))
        } else if let Some((phs, pri, _)) = try_analyze_suffix(rest, true) {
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

#[allow(clippy::too_many_lines)]
fn try_analyze_suffix(
    word: &str,
    lexicon_root_only: bool,
) -> Option<(Vec<Phoneme>, usize, Option<usize>)> {
    use Phoneme::{Ae, B, D, Ee, Eh, Er, F, Ih, K, L, M, N, Ng, P, R, S, Schwa, Sh, T, Th, Uu, Z, Zh};

    let g2p_min = |min_len: usize| (!lexicon_root_only).then_some(min_len);

    // 1. Stress-shifting `-tion` / `-ation` (primary stress on immediately preceding syllable).
    if let Some(stem) = word.strip_suffix("tion")
        && stem.len() >= 3
    {
        let mut cands = vec![format!("{stem}t"), format!("{stem}te"), stem.to_string()];
        if let Some((mut phs, _, _)) = resolve_stem_candidates(&cands, None) {
            if phs.last() == Some(&T) {
                phs.pop();
            }
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Sh, Schwa, N]);
            return Some((phs, primary, secondary));
        }
        if let Some(astem) = word.strip_suffix("ation")
            && astem.len() >= 3
        {
            cands = vec![astem.to_string(), format!("{astem}e")];
            if let Some((mut phs, _, _)) = resolve_stem_candidates(&cands, g2p_min(3)) {
                let nuclei = syllable_nucleus_vowel_indices(&phs);
                let primary = phs.iter().filter(|p| p.is_vowel()).count();
                let secondary = (!nuclei.is_empty()).then_some(nuclei[0]);
                phs.extend_from_slice(&[Eh, Ee, Sh, Schwa, N]);
                return Some((phs, primary, secondary));
            }
        }
        if let Some((mut phs, _, _)) =
            resolve_stem_candidates(&[stem.to_string()], g2p_min(3))
        {
            if phs.last() == Some(&T) {
                phs.pop();
            }
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Sh, Schwa, N]);
            return Some((phs, primary, secondary));
        }
    }

    // 2. Stress-shifting `-sion` (`/ʒən/` after vowel, `/ʃən/` after consonant; preceding stress).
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
        if let Some((mut phs, _, _)) = resolve_stem_candidates(&cands, g2p_min(3)) {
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

    // 3. Stress-shifting `-ity` (`/əti/`, primary stress on immediately preceding syllable).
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
        if let Some((mut phs, _, _)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            let n = phs.len();
            if n >= 3 && phs[n - 3] == B && phs[n - 2] == Schwa && phs[n - 1] == L {
                phs[n - 2] = Ih;
            } else if n >= 2 && phs[n - 2] == Schwa && phs[n - 1] == L {
                phs[n - 2] = Ae;
            } else if phs.last() == Some(&K) {
                // Chomsky-Halle velar softening (`electric -> electricity`, `elastic -> elasticity`).
                if let Some(last) = phs.last_mut() {
                    *last = S;
                }
            }
            let nuclei = syllable_nucleus_vowel_indices(&phs);
            let primary = nuclei.last().copied().unwrap_or(0);
            let secondary = (nuclei.len() >= 3).then_some(nuclei[0]);
            phs.extend_from_slice(&[Schwa, T, Ee]);
            return Some((phs, primary, secondary));
        }
    }

    // 4. Stress-shifting `-ical` (`/ɪkəl/`) and `-ic` (`/ɪk/`): primary on immediately preceding syllable.
    if let Some(stem) = word.strip_suffix("ical")
        && stem.len() >= 3
    {
        let ic_word = format!("{stem}ic");
        if let Some((lex, pri, sec)) = lookup_lexicon(&ic_word) {
            let mut phs = lex.to_vec();
            phs.extend_from_slice(&[Schwa, L]);
            return Some((phs, pri, sec));
        }
        let cands = vec![
            stem.to_string(),
            format!("{stem}y"),
            format!("{stem}e"),
        ];
        if let Some((mut phs, _, _)) = resolve_stem_candidates(&cands, g2p_min(3)) {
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
        if let Some((mut phs, _, _)) = resolve_stem_candidates(&cands, g2p_min(3)) {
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

    // 5. Stress-shifting `-eer` (`/ɪr/`) & `-ee` (`/i/`): primary on final suffix syllable, secondary on 0.
    if let Some(stem) = word.strip_suffix("eer")
        && stem.len() >= 3
        && let Some((mut phs, _, _)) =
            resolve_stem_candidates(&[stem.to_string(), format!("{stem}e")], g2p_min(3))
    {
        let v_before = phs.iter().filter(|p| p.is_vowel()).count();
        phs.extend_from_slice(&[Ih, R]);
        let secondary = (v_before > 0).then_some(0);
        return Some((phs, v_before, secondary));
    }
    if let Some(stem) = word.strip_suffix("ee")
        && stem.len() >= 3
        && let Some((mut phs, _, _)) =
            resolve_stem_candidates(&[stem.to_string(), format!("{stem}e")], g2p_min(4))
    {
        let v_before = phs.iter().filter(|p| p.is_vowel()).count();
        phs.push(Ee);
        let secondary = (v_before > 0).then_some(0);
        return Some((phs, v_before, secondary));
    }

    // 6. Stress-neutral derivational suffixes.
    if let Some(stem) = word.strip_suffix("ness")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string()];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            phs.extend_from_slice(&[N, Schwa, S]);
            return Some((phs, pri, sec));
        }
    }
    if let Some(stem) = word.strip_suffix("ment")
        && stem.len() >= 3
    {
        let cands = vec![stem.to_string(), format!("{stem}e")];
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            phs.extend_from_slice(&[M, Schwa, N, T]);
            return Some((phs, pri, sec));
        }
    }
    if let Some(stem) = word.strip_suffix("ful")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string()];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            phs.extend_from_slice(&[F, Uu, L]);
            return Some((phs, pri, sec));
        }
    }
    if let Some(stem) = word.strip_suffix("less")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string()];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            phs.extend_from_slice(&[L, Schwa, S]);
            return Some((phs, pri, sec));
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
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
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
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            phs.extend_from_slice(&[Ih, Ng]);
            return Some((phs, pri, sec));
        }
    }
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
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            if phs.last() == Some(&L) {
                phs.push(Ee);
            } else {
                phs.extend_from_slice(&[L, Ee]);
            }
            return Some((phs, pri, sec));
        }
    }
    if let Some(stem) = word.strip_suffix("est")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string(), format!("{stem}e")];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        if let Some(und) = undouble_trailing_consonant(stem) {
            cands.push(und.to_string());
        }
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(4)) {
            phs.extend_from_slice(&[Schwa, S, T]);
            return Some((phs, pri, sec));
        }
    }
    if let Some(stem) = word.strip_suffix("er")
        && stem.len() >= 3
    {
        let mut cands = vec![stem.to_string(), format!("{stem}e")];
        if let Some(i_stem) = stem.strip_suffix('i') {
            cands.push(format!("{i_stem}y"));
        }
        if let Some(und) = undouble_trailing_consonant(stem) {
            cands.push(und.to_string());
        }
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(4)) {
            phs.push(Er);
            return Some((phs, pri, sec));
        }
    }

    // 7. Inflectional `-ed` / `-d` with exact English allomorphic voicing (`/ɪd/`, `/t/`, `/d/`).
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
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(3)) {
            match phs.last().copied() {
                Some(T | D) => phs.extend_from_slice(&[Ih, D]),
                Some(P | K | F | Th | S | Sh) => phs.push(T),
                _ => phs.push(D),
            }
            return Some((phs, pri, sec));
        }
    }

    // 8. Inflectional `-s` / `-es` with exact English allomorphic voicing (`/ɪz/`, `/s/`, `/z/`).
    if let Some(stem) = word.strip_suffix('s')
        && stem.len() >= 2
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
        && !word.ends_with("ous")
    {
        let mut cands = Vec::with_capacity(3);
        if let Some(i_stem) = word.strip_suffix("ies")
            && i_stem.len() >= 2
        {
            cands.push(format!("{i_stem}y"));
        }
        if let Some(e_stem) = word.strip_suffix("es")
            && e_stem.len() >= 2
        {
            cands.push(e_stem.to_string());
        }
        cands.push(stem.to_string());
        if let Some((mut phs, pri, sec)) = resolve_stem_candidates(&cands, g2p_min(4)) {
            match phs.last().copied() {
                Some(S | Z | Sh | Zh) => phs.extend_from_slice(&[Ih, Z]),
                Some(P | T | K | F | Th) => phs.push(S),
                _ => phs.push(Z),
            }
            return Some((phs, pri, sec));
        }
    }

    None
}

/// Linguistically grounded English primary/secondary stress estimator for out-of-vocabulary
/// words produced by `apply_g2p_rules` (penultimate heavy/Latinate stress and prefix avoidance).
fn estimate_oov_stress(word: &str, phs: &[Phoneme]) -> (usize, Option<usize>) {
    const UNSTRESSED_PREFIXES: &[&str] = &[
        "con", "com", "dis", "per", "pre", "pro", "sub", "be", "de", "en", "ex", "im", "in", "ob",
        "re", "un", "a",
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

    let pri_syl = if syl_count == 2 {
        usize::from(has_unstressed_prefix)
    } else {
        let penult_is_latinate = [
            "a", "o", "us", "um", "is", "on", "en", "al", "ar", "or", "er", "ive", "ous", "ent",
            "ant",
        ]
        .iter()
        .any(|end| word.ends_with(end));

        // Check whether the penultimate syllable is heavy (diphthong or followed by consonant cluster).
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
    };

    let primary = nuclei[pri_syl];
    let secondary = if pri_syl >= 2 {
        Some(nuclei[0])
    } else if pri_syl == 0 && syl_count >= 3 {
        Some(nuclei[2])
    } else {
        None
    };
    (primary, secondary)
}

/// Rule-based letter-to-sound fallback for arbitrary out-of-vocabulary English words.
#[allow(clippy::too_many_lines)]
fn apply_g2p_rules(word: &str) -> Vec<Phoneme> {
    use Phoneme::{
        Ae, Ah, Aw, B, D, Ee, Eh, Er, F, G, H, Ih, K, L, M, N, Ng, Oh, Oo, P, R, S, Schwa, Sh, T,
        Th, Uh, V, W, Y, Z, Zh,
    };

    let bytes = word.as_bytes();
    let len = bytes.len();
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        let cur = bytes[i];
        let next = bytes.get(i + 1).copied();
        let next2 = bytes.get(i + 2).copied();

        // Skip apostrophes.
        if cur == b'\'' {
            i += 1;
            continue;
        }

        // Silent trailing 'e' on multi-letter words (e.g. "make", "time").
        if cur == b'e' && i + 1 == len && len > 2 {
            i += 1;
            continue;
        }

        // Digraphs & common multi-letter patterns.
        if let Some(n) = next {
            let pair = [cur, n];
            let matched = match &pair {
                b"th" => Some(&[Th][..]),
                b"sh" => Some(&[Sh][..]),
                b"ch" => Some(&[T, Sh][..]),
                b"ph" => Some(&[F][..]),
                b"ng" => Some(&[Ng][..]),
                b"wh" => Some(&[W][..]),
                b"ck" => Some(&[K][..]),
                b"qu" => Some(&[K, W][..]),
                b"ee" | b"ea" => Some(&[Ee][..]),
                b"oo" => Some(&[Oo][..]),
                b"ai" | b"ay" => Some(&[Eh, Ee][..]),
                b"oi" | b"oy" => Some(&[Aw, Ee][..]),
                b"ou" | b"ow" => Some(&[Ah, Oo][..]),
                b"oa" => Some(&[Oh][..]),
                b"au" | b"aw" => Some(&[Aw][..]),
                b"ar" => Some(&[Ah, R][..]),
                b"er" | b"ir" | b"ur" => Some(&[Er][..]),
                b"or" => Some(&[Aw, R][..]),
                _ => None,
            };
            if let Some(phs) = matched {
                out.extend_from_slice(phs);
                i += 2;
                continue;
            }
        }

        // Single-letter rules with basic silent-e vowel lengthening.
        let has_silent_e = next.is_some() && next2 == Some(b'e') && i + 3 == len;
        match cur {
            b'a' => {
                if has_silent_e {
                    out.extend_from_slice(&[Eh, Ee]);
                } else {
                    out.push(Ae);
                }
            }
            b'e' => {
                if has_silent_e {
                    out.push(Ee);
                } else {
                    out.push(Eh);
                }
            }
            b'i' => {
                if has_silent_e {
                    out.extend_from_slice(&[Ah, Ee]);
                } else {
                    out.push(Ih);
                }
            }
            b'o' => {
                if has_silent_e {
                    out.push(Oh);
                } else {
                    out.push(Ah);
                }
            }
            b'u' => {
                if has_silent_e {
                    out.push(Oo);
                } else {
                    out.push(Uh);
                }
            }
            b'b' => out.push(B),
            b'c' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push(S);
                } else {
                    out.push(K);
                }
            }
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
            b's' => out.push(S),
            b't' => out.push(T),
            b'v' => out.push(V),
            b'w' => out.push(W),
            b'x' => out.extend_from_slice(&[K, S]),
            b'y' => {
                if i == 0 {
                    out.push(Y);
                } else {
                    out.push(Ee);
                }
            }
            b'z' => out.push(Z),
            _ => out.push(Schwa),
        }

        // Collapse doubled consonants (e.g. "tt", "ll", "ss").
        if next == Some(cur) && !matches!(cur, b'a' | b'e' | b'i' | b'o' | b'u') {
            i += 2;
        } else {
            i += 1;
        }
    }

    if out.is_empty() {
        out.push(Schwa);
    }
    out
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
        // Skip leading Breath (0); "hello" = H(1), Eh(2), L(3), Oh(4), Uu(5).
        assert_eq!(utt.events[2].phoneme, Phoneme::Eh);
        assert_eq!(utt.events[4].phoneme, Phoneme::Oh);
        assert!((utt.events[4].stress - 0.85).abs() < 1e-5);
        assert!((utt.events[2].stress - 0.85 * 0.35).abs() < 1e-5);
        assert!((utt.events[5].stress - 0.85 * 0.35).abs() < 1e-5);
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
            !utt_single
                .events
                .iter()
                .any(|e| matches!(e.phoneme, Phoneme::W | Phoneme::Y) && e.duration_s == Some(0.032))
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
        assert_eq!(lookup_lexicon("where's"), Some((&[W, Eh, R, Z][..], 0, None)));
        assert_eq!(lookup_lexicon("wheres"), Some((&[W, Eh, R, Z][..], 0, None)));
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
        assert_eq!(utt.events[0].duration_s, Some(0.11));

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

        let utt = text_to_utterance(
            "I'd pay. But where's the guarantee you actually let my men go?",
        );
        let sched = schedule_utterance(&utt, &SpeakerProfile::gravelly_veteran().habits);
        let has_stmt = sched.iter().any(|s| s.clause_kind == ClauseKind::Statement);
        let has_wh = sched.iter().any(|s| s.clause_kind == ClauseKind::WhQuestion);
        assert!(has_stmt, "expected statement clause on `I'd pay.`");
        assert!(has_wh, "expected WH-question clause on `But where's ...?`");

        let multi = text_to_utterance("Hello! How does my voice sound today? Is it clear?");
        let m_sched = schedule_utterance(&multi, &SpeakerProfile::neutral_female().habits);
        assert!(m_sched.iter().any(|s| s.clause_kind == ClauseKind::Exclamation));
        assert!(m_sched.iter().any(|s| s.clause_kind == ClauseKind::WhQuestion));
        assert!(m_sched.iter().any(|s| s.clause_kind == ClauseKind::YesNoQuestion));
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
        let utt = text_to_utterance(
            "I'd pay. But where's the guarantee you actually let my men go?",
        );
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
        assert_eq!(hello_oh.director.wall_material, Some(WallMaterial::SpruceCello));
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
        assert_eq!(world_er.director.wall_material, Some(WallMaterial::BrassHorn));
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

        // 3. `[f0:110->160->100]...[/f0]` rises to 160 Hz at midpoint then descends to 100 Hz.
        let f0_utt = text_to_utterance("[f0:110->160->100] hello world [/f0]");
        let f0_speech = speech_of(&f0_utt);
        let f0_phs: Vec<Phoneme> = f0_speech.iter().map(|e| e.phoneme).collect();
        assert_eq!(f0_phs, plain_phs, "f0 tags must not leak as spoken words");
        let f0_vals: Vec<f32> = f0_speech
            .iter()
            .map(|e| e.director.sing_f0_hz.expect("sing_f0_hz populated"))
            .collect();
        let mid = f0_vals.len() / 2;
        assert!((f0_vals[0] - 110.0).abs() < 1e-3);
        assert!((f0_vals[mid] - 160.0).abs() < 1e-3);
        assert!((*f0_vals.last().expect("last") - 100.0).abs() < 1e-3);
        assert!(f0_vals[..=mid].windows(2).all(|w| w[1] > w[0]));
        assert!(f0_vals[mid..].windows(2).all(|w| w[1] < w[0]));

        // 4. `[rate:0.75]...[/rate]` sets rate_scale=0.75 inside span and restores 1.0 outside.
        let rate_utt = text_to_utterance("[rate:0.75] hello [/rate] world");
        let rate_speech = speech_of(&rate_utt);
        let rate_phs: Vec<Phoneme> = rate_speech.iter().map(|e| e.phoneme).collect();
        assert_eq!(rate_phs, plain_phs, "rate tags must not leak as spoken words");
        let hello_len = word_to_phonemes("hello").len();
        for ev in &rate_speech[..hello_len] {
            assert!((ev.director.rate_scale - 0.75).abs() < 1e-5);
        }
        for ev in &rate_speech[hello_len..] {
            assert!((ev.director.rate_scale - 1.0).abs() < 1e-5);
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
        let mid_dir = combo_speech[combo_speech.len() / 2].director;
        assert!((first.sq.expect("sq0") - 1.5).abs() < 1e-4);
        assert!((last.sq.expect("sq1") - 3.5).abs() < 1e-4);
        assert!((first.f0_shift_st - (-2.0)).abs() < 1e-4);
        assert!((mid_dir.f0_shift_st - 4.0).abs() < 1e-4);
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
        let hello_len = word_to_phonemes("hello").len();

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
        let d_creaky = find_v(Phoneme::Oo);
        assert!((d_creaky.register_tension - 0.35).abs() < 1e-5);
        assert!((d_creaky.false_fold_engagement - 0.35).abs() < 1e-5);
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
        assert!(curve_speech.windows(2).all(|w| w[1].director.register_tension > w[0].director.register_tension));
        assert!((curve_speech[0].director.nasality - 0.0).abs() < 1e-5);
        assert!((curve_speech.last().expect("last").director.nasality - 0.4).abs() < 1e-5);
        assert!(curve_speech.windows(2).all(|w| w[1].director.nasality > w[0].director.nasality));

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
            assert!(sec_idx < vc && sec_idx != pri, "invalid secondary stress for {word}");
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
        assert_eq!(creation_pri, 1, "primary stress in `creation` falls before -tion");

        let (atomic_phs, atomic_pri, _) = word_to_phonemes_with_stress("atomic");
        assert!(atomic_phs.ends_with(&[M, Ih, K]));
        assert_eq!(atomic_pri, 1, "primary stress in `atomic` falls before -ic");

        let (reality_phs, reality_pri, _) = word_to_phonemes_with_stress("reality");
        assert!(reality_phs.ends_with(&[Ae, L, Schwa, T, Ee]));
        assert_eq!(reality_pri, 1, "primary stress in `reality` falls before -ity");

        let (trainee_phs, trainee_pri, trainee_sec) = word_to_phonemes_with_stress("trainee");
        assert!(trainee_phs.ends_with(&[N, Ee]));
        assert_eq!(trainee_pri, 2, "primary stress in `trainee` falls on final -ee");
        assert_eq!(trainee_sec, Some(0), "secondary stress in `trainee` falls on syllable 0");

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
        assert!(text_to_utterance("miss you").events.iter().any(|e| e.phoneme == Sh));
        assert!(text_to_utterance("as you").events.iter().any(|e| e.phoneme == Zh));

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
                    && e.duration_s == Some(0.032)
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
}
