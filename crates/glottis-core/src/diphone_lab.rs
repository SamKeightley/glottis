//! CMU Arctic and MFA `ARPABET` 41-symbol inventory and `.lab` / Praat `.TextGrid` alignment parsers.

/// Exact number of CMU Arctic `ARPABET` phone symbols supported by [`DiphoneSymbol`].
pub const NUM_DIPHONE_SYMBOLS: usize = 41;

/// Total number of ordered `(left, right)` diphone lookup buckets (`41 * 41 = 1681`).
pub const NUM_DIPHONE_PAIRS: usize = NUM_DIPHONE_SYMBOLS * NUM_DIPHONE_SYMBOLS;

/// Canonical 41-symbol CMU Arctic `ARPABET` phoneme inventory used by the diphone bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DiphoneSymbol {
    /// Silence, pause, or breath (`pau`, `ssil`, `sil`).
    Pau = 0,
    /// Open back unrounded vowel `/ɑ/` (`"father"`).
    Aa = 1,
    /// Near-open front unrounded vowel `/æ/` (`"cat"`).
    Ae = 2,
    /// Open-mid back unrounded vowel `/ʌ/` (`"cup"`).
    Ah = 3,
    /// Open-mid back rounded vowel `/ɔ/` (`"thought"`).
    Ao = 4,
    /// Back-rounding diphthong `/aʊ/` (`"now"`).
    Aw = 5,
    /// Mid-central reduced vowel `/ə/` (schwa).
    Ax = 6,
    /// Front-raising diphthong `/aɪ/` (`"time"`).
    Ay = 7,
    /// Voiced bilabial plosive `/b/`.
    B = 8,
    /// Voiceless postalveolar affricate `/tʃ/` (`"church"`).
    Ch = 9,
    /// Voiced alveolar plosive `/d/`.
    D = 10,
    /// Voiced dental fricative `/ð/` (`"this"`).
    Dh = 11,
    /// Open-mid front unrounded vowel `/ɛ/` (`"bed"`).
    Eh = 12,
    /// R-colored mid-central vowel `/ɝ/` (`"bird"`).
    Er = 13,
    /// Mid-front closing diphthong `/eɪ/` (`"say"`).
    Ey = 14,
    /// Voiceless labiodental fricative `/f/`.
    F = 15,
    /// Voiced velar plosive `/ɡ/`.
    G = 16,
    /// Voiceless glottal fricative `/h/`.
    Hh = 17,
    /// Near-close front unrounded vowel `/ɪ/` (`"sit"`).
    Ih = 18,
    /// Close front unrounded vowel `/i/` (`"see"`).
    Iy = 19,
    /// Voiced postalveolar affricate `/dʒ/` (`"judge"`).
    Jh = 20,
    /// Voiceless velar plosive `/k/`.
    K = 21,
    /// Alveolar lateral approximant `/l/`.
    L = 22,
    /// Bilabial nasal `/m/`.
    M = 23,
    /// Alveolar nasal `/n/`.
    N = 24,
    /// Velar nasal `/ŋ/` (`"sing"`).
    Ng = 25,
    /// Mid-back rounded diphthong `/oʊ/` (`"go"`).
    Ow = 26,
    /// Back-to-front diphthong `/ɔɪ/` (`"boy"`).
    Oy = 27,
    /// Voiceless bilabial plosive `/p/`.
    P = 28,
    /// Postalveolar approximant `/ɹ/`.
    R = 29,
    /// Voiceless alveolar sibilant fricative `/s/`.
    S = 30,
    /// Voiceless postalveolar sibilant fricative `/ʃ/` (`"ship"`).
    Sh = 31,
    /// Voiceless alveolar plosive `/t/`.
    T = 32,
    /// Voiceless dental fricative `/θ/` (`"think"`).
    Th = 33,
    /// Near-close back rounded vowel `/ʊ/` (`"book"`).
    Uh = 34,
    /// Close back rounded vowel `/u/` (`"blue"`).
    Uw = 35,
    /// Voiced labiodental fricative `/v/`.
    V = 36,
    /// Labio-velar approximant glide `/w/`.
    W = 37,
    /// Palatal approximant glide `/j/` (`"yes"`).
    Y = 38,
    /// Voiced alveolar sibilant fricative `/z/`.
    Z = 39,
    /// Voiced postalveolar sibilant fricative `/ʒ/` (`"measure"`).
    Zh = 40,
}

impl DiphoneSymbol {
    /// All 41 [`DiphoneSymbol`] variants in exact `repr(u8)` discriminant order.
    pub const ALL: [Self; NUM_DIPHONE_SYMBOLS] = [
        Self::Pau,
        Self::Aa,
        Self::Ae,
        Self::Ah,
        Self::Ao,
        Self::Aw,
        Self::Ax,
        Self::Ay,
        Self::B,
        Self::Ch,
        Self::D,
        Self::Dh,
        Self::Eh,
        Self::Er,
        Self::Ey,
        Self::F,
        Self::G,
        Self::Hh,
        Self::Ih,
        Self::Iy,
        Self::Jh,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::Ng,
        Self::Ow,
        Self::Oy,
        Self::P,
        Self::R,
        Self::S,
        Self::Sh,
        Self::T,
        Self::Th,
        Self::Uh,
        Self::Uw,
        Self::V,
        Self::W,
        Self::Y,
        Self::Z,
        Self::Zh,
    ];

    /// Parses a CMU Arctic / `MFA` `ARPABET` symbol string case-insensitively, mapping
    /// stress-marked vowels (`"AH0" -> Ax`, `"AH1"/"AH2" -> Ah`, `"AA1" -> Aa`, etc.) and
    /// silence tokens (`""`, `"sp"`, `"spn"`, `"pau"`, `"ssil"`, `"sil"`) cleanly.
    #[must_use]
    pub fn from_arpabet(sym: &str) -> Option<Self> {
        Self::from_arpabet_with_stress(sym).map(|(symbol, _)| symbol)
    }

    /// Parses a CMU Arctic / `MFA` `ARPABET` phone label alongside its optional lexical vowel
    /// stress digit (`Some(0 | 1 | 2)` when present, `None` otherwise).
    ///
    /// Specifically:
    /// - `""`, `"sp"`, `"spn"`, `"sil"`, `"ssil"`, `"pau"` -> `(Self::Pau, None)`
    /// - `"AH0"` -> `(Self::Ax, Some(0))` (unstressed schwa `/ə/`)
    /// - `"AH1"` / `"AH2"` -> `(Self::Ah, Some(1 | 2))` (stressed `/ʌ/`)
    /// - Other vowels with stress digits (`"AA1"`, `"IY0"`, etc.) -> `(vowel, Some(digit))`
    #[must_use]
    pub fn from_arpabet_with_stress(raw: &str) -> Option<(Self, Option<u8>)> {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return Some((Self::Pau, None));
        }
        if let Some(exact) = Self::from_exact_lower(lower.as_str()) {
            return Some((exact, None));
        }
        let last_byte = *lower.as_bytes().last()?;
        let stress = match last_byte {
            b'0' => 0_u8,
            b'1' => 1_u8,
            b'2' => 2_u8,
            _ => return None,
        };
        let base = &lower[..lower.len() - 1];
        if base == "ah" {
            let sym = if stress == 0 { Self::Ax } else { Self::Ah };
            return Some((sym, Some(stress)));
        }
        let sym = Self::from_exact_lower(base)?;
        sym.is_vowel().then_some((sym, Some(stress)))
    }

    fn from_exact_lower(lower: &str) -> Option<Self> {
        match lower {
            "pau" | "ssil" | "sil" | "sp" | "spn" => Some(Self::Pau),
            "aa" => Some(Self::Aa),
            "ae" => Some(Self::Ae),
            "ah" => Some(Self::Ah),
            "ao" => Some(Self::Ao),
            "aw" => Some(Self::Aw),
            "ax" => Some(Self::Ax),
            "ay" => Some(Self::Ay),
            "b" => Some(Self::B),
            "ch" => Some(Self::Ch),
            "d" => Some(Self::D),
            "dh" => Some(Self::Dh),
            "eh" => Some(Self::Eh),
            "er" => Some(Self::Er),
            "ey" => Some(Self::Ey),
            "f" => Some(Self::F),
            "g" => Some(Self::G),
            "hh" => Some(Self::Hh),
            "ih" => Some(Self::Ih),
            "iy" => Some(Self::Iy),
            "jh" => Some(Self::Jh),
            "k" => Some(Self::K),
            "l" => Some(Self::L),
            "m" => Some(Self::M),
            "n" => Some(Self::N),
            "ng" => Some(Self::Ng),
            "ow" => Some(Self::Ow),
            "oy" => Some(Self::Oy),
            "p" => Some(Self::P),
            "r" => Some(Self::R),
            "s" => Some(Self::S),
            "sh" => Some(Self::Sh),
            "t" => Some(Self::T),
            "th" => Some(Self::Th),
            "uh" => Some(Self::Uh),
            "uw" => Some(Self::Uw),
            "v" => Some(Self::V),
            "w" => Some(Self::W),
            "y" => Some(Self::Y),
            "z" => Some(Self::Z),
            "zh" => Some(Self::Zh),
            _ => None,
        }
    }

    /// Converts a raw `u8` discriminant (`0..41`) into a [`DiphoneSymbol`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < NUM_DIPHONE_SYMBOLS {
            Some(Self::ALL[v as usize])
        } else {
            None
        }
    }

    /// Returns the canonical lowercase CMU Arctic `ARPABET` string for this symbol.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pau => "pau",
            Self::Aa => "aa",
            Self::Ae => "ae",
            Self::Ah => "ah",
            Self::Ao => "ao",
            Self::Aw => "aw",
            Self::Ax => "ax",
            Self::Ay => "ay",
            Self::B => "b",
            Self::Ch => "ch",
            Self::D => "d",
            Self::Dh => "dh",
            Self::Eh => "eh",
            Self::Er => "er",
            Self::Ey => "ey",
            Self::F => "f",
            Self::G => "g",
            Self::Hh => "hh",
            Self::Ih => "ih",
            Self::Iy => "iy",
            Self::Jh => "jh",
            Self::K => "k",
            Self::L => "l",
            Self::M => "m",
            Self::N => "n",
            Self::Ng => "ng",
            Self::Ow => "ow",
            Self::Oy => "oy",
            Self::P => "p",
            Self::R => "r",
            Self::S => "s",
            Self::Sh => "sh",
            Self::T => "t",
            Self::Th => "th",
            Self::Uh => "uh",
            Self::Uw => "uw",
            Self::V => "v",
            Self::W => "w",
            Self::Y => "y",
            Self::Z => "z",
            Self::Zh => "zh",
        }
    }

    /// Returns the integer table index (`0..41`) for this symbol.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns `true` if this symbol is a vowel or diphthong nucleus.
    #[must_use]
    pub const fn is_vowel(self) -> bool {
        matches!(
            self,
            Self::Aa
                | Self::Ae
                | Self::Ah
                | Self::Ao
                | Self::Aw
                | Self::Ax
                | Self::Ay
                | Self::Eh
                | Self::Er
                | Self::Ey
                | Self::Ih
                | Self::Iy
                | Self::Ow
                | Self::Oy
                | Self::Uh
                | Self::Uw
        )
    }

    /// Returns `true` if this symbol is an oral plosive stop (`P, B, T, D, K, G`).
    #[must_use]
    pub const fn is_plosive(self) -> bool {
        matches!(
            self,
            Self::P | Self::B | Self::T | Self::D | Self::K | Self::G
        )
    }

    /// Returns `true` if this symbol is an affricate (`Ch, Jh`).
    #[must_use]
    pub const fn is_affricate(self) -> bool {
        matches!(self, Self::Ch | Self::Jh)
    }

    /// Returns `true` if this symbol is a fricative (`F, V, Th, Dh, S, Z, Sh, Zh, Hh`).
    #[must_use]
    pub const fn is_fricative(self) -> bool {
        matches!(
            self,
            Self::F
                | Self::V
                | Self::Th
                | Self::Dh
                | Self::S
                | Self::Z
                | Self::Sh
                | Self::Zh
                | Self::Hh
        )
    }

    /// Returns `true` if this symbol is a nasal consonant (`M, N, Ng`).
    #[must_use]
    pub const fn is_nasal(self) -> bool {
        matches!(self, Self::M | Self::N | Self::Ng)
    }

    /// Returns `true` if this symbol is a liquid or glide approximant (`L, R, W, Y`).
    #[must_use]
    pub const fn is_liquid_glide(self) -> bool {
        matches!(self, Self::L | Self::R | Self::W | Self::Y)
    }

    /// Returns a coarse 9-class phonetic place/manner context code (`0..=8`) for
    /// quasi-triphone Viterbi coarticulation matching:
    /// - `0`: Pause (`Pau`)
    /// - `1`: Front vowel (`Iy, Ih, Ey, Eh, Ae`)
    /// - `2`: Back / rounded vowel (`Uw, Uh, Ow, Ao, Oy, Aw`)
    /// - `3`: Central / low vowel (`Aa, Ah, Ax, Er, Ay`)
    /// - `4`: Labial obstruent (`P, B, F, V`)
    /// - `5`: Alveolar / dental obstruent (`T, D, S, Z, Th, Dh`)
    /// - `6`: Velar / palatal / glottal obstruent (`K, G, Sh, Zh, Ch, Jh, Hh`)
    /// - `7`: Nasal (`M, N, Ng`)
    /// - `8`: Liquid / glide (`L, R, W, Y`)
    #[must_use]
    pub const fn context_class(self) -> u8 {
        match self {
            Self::Pau => 0,
            Self::Iy | Self::Ih | Self::Ey | Self::Eh | Self::Ae => 1,
            Self::Uw | Self::Uh | Self::Ow | Self::Ao | Self::Oy | Self::Aw => 2,
            Self::Aa | Self::Ah | Self::Ax | Self::Er | Self::Ay => 3,
            Self::P | Self::B | Self::F | Self::V => 4,
            Self::T | Self::D | Self::S | Self::Z | Self::Th | Self::Dh => 5,
            Self::K | Self::G | Self::Sh | Self::Zh | Self::Ch | Self::Jh | Self::Hh => 6,
            Self::M | Self::N | Self::Ng => 7,
            Self::L | Self::R | Self::W | Self::Y => 8,
        }
    }

    /// Maps an ordered `(left, right)` pair into a flat index in `0..NUM_DIPHONE_PAIRS`.
    #[must_use]
    pub const fn pair_index(left: Self, right: Self) -> usize {
        left.index() * NUM_DIPHONE_SYMBOLS + right.index()
    }
}

/// One time-aligned phone interval parsed from a CMU Arctic `.lab` alignment file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabSegment {
    /// CMU Arctic `ARPABET` phone symbol.
    pub symbol: DiphoneSymbol,
    /// Segment start time in seconds.
    pub start_s: f32,
    /// Segment end time in seconds.
    pub end_s: f32,
}

impl LabSegment {
    /// Duration of this aligned label segment in seconds.
    #[must_use]
    pub fn duration_s(self) -> f32 {
        (self.end_s - self.start_s).max(0.0)
    }
}

/// Parses a CMU Arctic Festvox/xlabel `.lab` alignment file into consecutive [`LabSegment`]s.
///
/// Skips header lines up through `#`, parses `<end_s> <color_id> <symbol>` entries spanning
/// `[prev_end_s, end_s]`, merges consecutive `Pau` (`pau`/`ssil`/`sil`) intervals cleanly,
/// and ignores zero-duration or malformed lines.
#[must_use]
pub fn parse_cmu_arctic_lab(lab_text: &str) -> Vec<LabSegment> {
    let has_header = lab_text
        .lines()
        .any(|line| line.trim_start().starts_with('#'));
    let mut in_body = !has_header;
    let mut prev_end_s = 0.0_f32;
    let mut out: Vec<LabSegment> = Vec::new();

    for line in lab_text.lines() {
        let trimmed = line.trim();
        if !in_body {
            if trimmed.starts_with('#') {
                in_body = true;
            }
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(end_str), Some(color_str), Some(sym_str)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if color_str.parse::<i32>().is_err() {
            continue;
        }
        let Ok(end_s) = end_str.parse::<f32>() else {
            continue;
        };
        if !end_s.is_finite() || end_s <= prev_end_s + 1e-6 {
            continue;
        }
        let start_s = prev_end_s;
        prev_end_s = end_s;

        let Some(symbol) = DiphoneSymbol::from_arpabet(sym_str) else {
            continue;
        };

        if symbol == DiphoneSymbol::Pau
            && let Some(prev) = out.last_mut()
            && prev.symbol == DiphoneSymbol::Pau
            && (start_s - prev.end_s).abs() <= 1e-4
        {
            prev.end_s = end_s;
            continue;
        }

        out.push(LabSegment {
            symbol,
            start_s,
            end_s,
        });
    }

    out
}

/// Parses a Praat `.TextGrid` alignment file (long or short text format, e.g. from Montreal
/// Forced Aligner) into consecutive [`LabSegment`]s.
///
/// Automatically selects the phone `IntervalTier` (preferring tier names such as `"phones"`,
/// `"phone"`, or `"phonemes"`, or the tier with the highest ARPABET phone density), maps
/// `MFA`/`CMUdict` stress symbols (`"AH0" -> Ax`, `"AH1" -> Ah`, `"AA1" -> Aa`, `""`/`"sp"`/
/// `"spn"` -> `Pau`), and merges adjacent `Pau` intervals cleanly.
#[must_use]
pub fn parse_praat_textgrid(text: &str) -> Vec<LabSegment> {
    let mut tiers = parse_textgrid_long_tiers(text);
    if tiers.is_empty() {
        tiers = parse_textgrid_short_tiers(text);
    }
    let Some(chosen) = select_phone_tier(&tiers) else {
        return Vec::new();
    };

    let mut out: Vec<LabSegment> = Vec::with_capacity(chosen.1.len());
    for &(start_s, end_s, ref label) in &chosen.1 {
        if !start_s.is_finite() || !end_s.is_finite() || end_s <= start_s + 1e-6 {
            continue;
        }
        let Some(symbol) = DiphoneSymbol::from_arpabet(label) else {
            continue;
        };
        if symbol == DiphoneSymbol::Pau
            && let Some(prev) = out.last_mut()
            && prev.symbol == DiphoneSymbol::Pau
            && (start_s - prev.end_s).abs() <= 1e-3
        {
            prev.end_s = prev.end_s.max(end_s);
            continue;
        }
        out.push(LabSegment {
            symbol,
            start_s: start_s.max(0.0),
            end_s,
        });
    }
    out
}

/// Parses either a Praat `.TextGrid` or CMU Arctic `.lab` alignment file by auto-detecting
/// `"ooTextFile"` / `"TextGrid"` / `"IntervalTier"` headers.
#[must_use]
pub fn parse_alignment_file(text: &str) -> Vec<LabSegment> {
    let is_textgrid = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(12)
        .any(|line| {
            line.contains("ooTextFile")
                || line.contains("TextGrid")
                || line.contains("IntervalTier")
        });
    if is_textgrid {
        parse_praat_textgrid(text)
    } else {
        parse_cmu_arctic_lab(text)
    }
}

type TextGridTier = (String, Vec<(f32, f32, String)>);

fn extract_praat_quoted(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix('"')?.strip_suffix('"')?;
    Some(inner.replace("\"\"", "\""))
}

fn parse_textgrid_long_tiers(text: &str) -> Vec<TextGridTier> {
    let mut tiers: Vec<TextGridTier> = Vec::new();
    let mut cur_is_interval = false;
    let mut cur_name = String::new();
    let mut cur_intervals: Vec<(f32, f32, String)> = Vec::new();
    let mut has_tier = false;
    let mut in_interval = false;
    let mut cur_xmin: Option<f32> = None;
    let mut cur_xmax: Option<f32> = None;

    let flush_tier = |tiers: &mut Vec<TextGridTier>,
                      has_tier: &mut bool,
                      cur_is_interval: &mut bool,
                      cur_name: &mut String,
                      cur_intervals: &mut Vec<(f32, f32, String)>| {
        if *has_tier && *cur_is_interval && !cur_intervals.is_empty() {
            tiers.push((std::mem::take(cur_name), std::mem::take(cur_intervals)));
        } else {
            cur_name.clear();
            cur_intervals.clear();
        }
        *has_tier = false;
        *cur_is_interval = false;
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("item [") && !line.starts_with("item []") {
            flush_tier(
                &mut tiers,
                &mut has_tier,
                &mut cur_is_interval,
                &mut cur_name,
                &mut cur_intervals,
            );
            has_tier = true;
            in_interval = false;
            cur_xmin = None;
            cur_xmax = None;
            continue;
        }
        if line.starts_with("intervals [") {
            in_interval = true;
            cur_xmin = None;
            cur_xmax = None;
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = lhs.trim();
        let val = rhs.trim();
        match key {
            "class" => {
                if let Some(cls) = extract_praat_quoted(val) {
                    if !has_tier {
                        has_tier = true;
                    }
                    cur_is_interval = cls.eq_ignore_ascii_case("IntervalTier");
                    in_interval = false;
                }
            }
            "name" => {
                if let Some(name) = extract_praat_quoted(val) {
                    cur_name = name;
                }
            }
            "xmin" if in_interval => {
                cur_xmin = val.parse::<f32>().ok();
            }
            "xmax" if in_interval => {
                cur_xmax = val.parse::<f32>().ok();
            }
            "text" if in_interval => {
                if cur_is_interval
                    && let (Some(xmin), Some(xmax), Some(lbl)) =
                        (cur_xmin, cur_xmax, extract_praat_quoted(val))
                {
                    cur_intervals.push((xmin, xmax, lbl));
                }
                in_interval = false;
                cur_xmin = None;
                cur_xmax = None;
            }
            _ => {}
        }
    }

    flush_tier(
        &mut tiers,
        &mut has_tier,
        &mut cur_is_interval,
        &mut cur_name,
        &mut cur_intervals,
    );
    tiers
}

fn parse_textgrid_short_tiers(text: &str) -> Vec<TextGridTier> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let Some(exists_pos) = lines.iter().position(|&l| l == "<exists>") else {
        return Vec::new();
    };
    let mut idx = exists_pos + 1;
    let Some(num_tiers) = lines.get(idx).and_then(|s| s.parse::<usize>().ok()) else {
        return Vec::new();
    };
    idx += 1;

    let max_tiers = lines.len().saturating_sub(idx) / 5;
    let bounded_tiers = num_tiers.min(max_tiers);
    let mut tiers = Vec::with_capacity(bounded_tiers);
    for _ in 0..bounded_tiers {
        if idx + 4 >= lines.len() {
            break;
        }
        let Some(cls) = lines.get(idx).and_then(|s| extract_praat_quoted(s)) else {
            break;
        };
        let Some(name) = lines.get(idx + 1).and_then(|s| extract_praat_quoted(s)) else {
            break;
        };
        // Skip tier xmin (idx + 2) and xmax (idx + 3), then read item count at idx + 4.
        let Some(count) = lines.get(idx + 4).and_then(|s| s.parse::<usize>().ok()) else {
            break;
        };
        idx += 5;
        if cls.eq_ignore_ascii_case("IntervalTier") {
            let max_intervals = lines.len().saturating_sub(idx) / 3;
            let bounded_count = count.min(max_intervals);
            let mut intervals = Vec::with_capacity(bounded_count);
            for _ in 0..bounded_count {
                if idx + 2 >= lines.len() {
                    break;
                }
                let xmin = lines[idx].parse::<f32>();
                let xmax = lines[idx + 1].parse::<f32>();
                let label = extract_praat_quoted(lines[idx + 2]);
                idx += 3;
                if let (Ok(s), Ok(e), Some(lbl)) = (xmin, xmax, label) {
                    intervals.push((s, e, lbl));
                }
            }
            if !intervals.is_empty() {
                tiers.push((name, intervals));
            }
        } else {
            // TextTier (point tier): 2 lines per point (`number`, `mark`).
            idx = idx.saturating_add(count.saturating_mul(2));
            if idx >= lines.len() {
                break;
            }
        }
    }
    tiers
}

fn select_phone_tier(tiers: &[TextGridTier]) -> Option<&TextGridTier> {
    if tiers.is_empty() {
        return None;
    }
    if let Some(exact) = tiers.iter().find(|(name, _)| {
        let low = name.trim().to_ascii_lowercase();
        matches!(
            low.as_str(),
            "phones" | "phone" | "phonemes" | "phoneme" | "arpabet"
        ) || low.contains("phone")
    }) {
        return Some(exact);
    }
    if tiers.len() == 1 {
        return tiers.first();
    }
    // Fall back to the tier with the highest count of valid non-pause ARPABET phone labels.
    tiers.iter().max_by_key(|(_, intervals)| {
        intervals
            .iter()
            .filter(|(_, _, lbl)| {
                DiphoneSymbol::from_arpabet(lbl).is_some_and(|s| s != DiphoneSymbol::Pau)
            })
            .count()
    })
}
