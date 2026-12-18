//! Zero-dependency English text-to-phoneme (G2P) and discourse-aware prosody engine.

use std::collections::HashSet;

use crate::prosody::{Phoneme, PhonemeEvent, Utterance};

/// High-frequency function words that are naturally compressed and de-accented in running speech.
const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "had",
    "has", "have", "he", "her", "him", "his", "i", "if", "in", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "she", "so", "that", "the", "their", "them", "they", "this", "to", "us",
    "was", "we", "were", "with", "you", "your",
];

/// Converts arbitrary English text into a timed, prosodically stressed [`Utterance`].
///
/// Supports inline SSML-lite director tags:
/// - `[breath]` — inserts an audible inhalation breath.
/// - `[pause:250ms]` — inserts an explicit silence pause in milliseconds.
/// - `[stress]` — boosts primary prosodic focus on the next word.
/// - `[whisper]` / `[/whisper]` — toggles whispered (unvoiced, breathy) delivery.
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
    let mut whisper_mode = false;
    let mut force_stress_next = false;

    // Natural pre-phrase inhalation breath.
    events.push(PhonemeEvent::new(Phoneme::Breath, 0.0));

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    for (idx, raw_token) in tokens.iter().enumerate() {
        let lower_tok = raw_token.to_ascii_lowercase();
        if lower_tok == "[breath]" {
            events.push(PhonemeEvent::new(Phoneme::Breath, 0.0));
            continue;
        }
        if lower_tok == "[stress]" {
            force_stress_next = true;
            continue;
        }
        if lower_tok == "[whisper]" {
            whisper_mode = true;
            continue;
        }
        if lower_tok == "[/whisper]" {
            whisper_mode = false;
            continue;
        }
        if let Some(rest) = lower_tok.strip_prefix("[pause:")
            && let Some(ms_str) = rest.strip_suffix("ms]")
            && let Ok(ms) = ms_str.parse::<f32>()
        {
            let dur = (ms / 1000.0).clamp(0.02, 3.0);
            events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, dur));
            continue;
        }

        let mut word_clean = String::new();
        let mut trailing_punct: Option<char> = None;

        for ch in raw_token.chars() {
            if ch.is_ascii_alphabetic() || ch == '\'' {
                word_clean.push(ch.to_ascii_lowercase());
            } else if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':') {
                trailing_punct = Some(ch);
            }
        }

        if !word_clean.is_empty() {
            let is_function = FUNCTION_WORDS.contains(&word_clean.as_str());
            let is_repeated = !is_function && !seen_content_words.insert(word_clean.clone());
            let is_emphatic = force_stress_next
                || (raw_token.len() > 1
                    && raw_token
                        .chars()
                        .filter(char::is_ascii_alphabetic)
                        .all(|c| c.is_ascii_uppercase()));
            force_stress_next = false;

            let word_stress = if is_emphatic {
                1.0
            } else if is_function {
                0.15
            } else if is_repeated {
                0.45
            } else {
                0.85
            };

            let phonemes = word_to_phonemes(&word_clean);
            let mut stressed_first_vowel = false;
            for ph in phonemes {
                let ph_stress = if ph.is_vowel() && !stressed_first_vowel {
                    stressed_first_vowel = true;
                    word_stress
                } else if ph.is_vowel() {
                    word_stress * 0.45
                } else {
                    word_stress * 0.30
                };
                let mut ev = PhonemeEvent::new(ph, ph_stress);
                ev.whisper = whisper_mode;
                events.push(ev);
            }
        }

        if let Some(punct) = trailing_punct {
            let is_last = idx + 1 == tokens.len();
            match punct {
                ',' | ';' | ':' if !is_last => {
                    events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.14));
                }
                '.' | '!' | '?' if !is_last => {
                    events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.22));
                    events.push(PhonemeEvent::new(Phoneme::Breath, 0.0));
                }
                _ => {}
            }
        }
    }

    events.push(PhonemeEvent::with_duration(Phoneme::Silence, 0.0, 0.16));

    Utterance {
        events,
        is_question,
    }
}

/// Converts a single lowercase English word into a sequence of [`Phoneme`]s.
#[must_use]
pub fn word_to_phonemes(word: &str) -> Vec<Phoneme> {
    if let Some(lex) = lookup_lexicon(word) {
        return lex.to_vec();
    }
    apply_g2p_rules(word)
}

/// Compact built-in lexicon for common irregular English words.
fn lookup_lexicon(word: &str) -> Option<&'static [Phoneme]> {
    use Phoneme::{
        Ae, Ah, Aw, B, D, Dh, Ee, Eh, Er, F, G, H, Ih, K, L, M, N, Ng, Oh, Oo, P, R, S, Schwa, Sh,
        T, Th, Uh, Uu, V, W, Y, Z,
    };
    match word {
        "the" => Some(&[Dh, Schwa]),
        "a" => Some(&[Schwa]),
        "an" => Some(&[Ae, N]),
        "and" => Some(&[Ae, N, D]),
        "are" => Some(&[Ah, R]),
        "be" => Some(&[B, Ee]),
        "by" => Some(&[B, Ah, Ee]),
        "can" => Some(&[K, Ae, N]),
        "clone" => Some(&[K, L, Oh, N]),
        "cloned" => Some(&[K, L, Oh, N, D]),
        "do" => Some(&[D, Oo]),
        "for" => Some(&[F, Aw, R]),
        "from" => Some(&[F, R, Uh, M]),
        "glottis" => Some(&[G, L, Ah, T, Ih, S]),
        "good" => Some(&[G, Uu, D]),
        "have" => Some(&[H, Ae, V]),
        "he" => Some(&[H, Ee]),
        "hello" => Some(&[H, Eh, L, Oh]),
        "her" => Some(&[H, Er]),
        "here" => Some(&[H, Ih, R]),
        "hi" => Some(&[H, Ah, Ee]),
        "his" => Some(&[H, Ih, Z]),
        "how" => Some(&[H, Ah, Oo]),
        "i" => Some(&[Ah, Ee]),
        "in" => Some(&[Ih, N]),
        "is" => Some(&[Ih, Z]),
        "it" => Some(&[Ih, T]),
        "like" => Some(&[L, Ah, Ee, K]),
        "me" => Some(&[M, Ee]),
        "my" => Some(&[M, Ah, Ee]),
        "name" => Some(&[N, Eh, Ee, M]),
        "no" => Some(&[N, Oh]),
        "not" => Some(&[N, Ah, T]),
        "of" => Some(&[Uh, V]),
        "on" => Some(&[Ah, N]),
        "one" => Some(&[W, Uh, N]),
        "or" => Some(&[Aw, R]),
        "our" => Some(&[Ah, Oo, Er]),
        "out" => Some(&[Ah, Oo, T]),
        "physics" => Some(&[F, Ih, Z, Ih, K, S]),
        "rust" => Some(&[R, Uh, S, T]),
        "say" => Some(&[S, Eh, Ee]),
        "she" => Some(&[Sh, Ee]),
        "so" => Some(&[S, Oh]),
        "sound" => Some(&[S, Ah, Oo, N, D]),
        "speak" => Some(&[S, P, Ee, K]),
        "speech" => Some(&[S, P, Ee, T, Sh]),
        "test" => Some(&[T, Eh, S, T]),
        "text" => Some(&[T, Eh, K, S, T]),
        "that" => Some(&[Dh, Ae, T]),
        "their" | "there" => Some(&[Dh, Eh, R]),
        "they" => Some(&[Dh, Eh, Ee]),
        "this" => Some(&[Dh, Ih, S]),
        "to" | "too" | "two" => Some(&[T, Oo]),
        "voice" => Some(&[V, Aw, Ee, S]),
        "was" => Some(&[W, Uh, Z]),
        "we" => Some(&[W, Ee]),
        "what" => Some(&[W, Uh, T]),
        "where" => Some(&[W, Eh, R]),
        "who" => Some(&[H, Oo]),
        "why" => Some(&[W, Ah, Ee]),
        "with" => Some(&[W, Ih, Th]),
        "world" => Some(&[W, Er, L, D]),
        "yes" => Some(&[Y, Eh, S]),
        "you" => Some(&[Y, Oo]),
        "your" => Some(&[Y, Aw, R]),
        "sing" => Some(&[S, Ih, Ng]),
        _ => None,
    }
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
}
