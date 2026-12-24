//! Zero-LLM pure-Rust symbolic English language understanding, syntactic chunking,
//! discourse pragmatics, and affective acting analyzer.
//!
//! Runs deterministically in sub-millisecond time with zero external dependencies and
//! zero neural networks:
//! 1. **Stage 1**: Punctuation- and tag-aware tokenizer + morphological/contextual rule-based
//!    English POS tagger with classic noun/verb stress-shift heteronym disambiguation.
//! 2. **Stage 2**: Syntactic & discourse pragmatic chunking (compound nouns, phrasal verbs,
//!    contrastive pivots/targets, negation/intensifier focus, list intonation, parenthetical
//!    appositives, tag questions, opening vocatives, and cross-clause given/new deaccenting).
//! 3. **Stage 3**: Curated VAD (valence, arousal, dominance) affective lexicon with clause-local
//!    smoothing mapped conservatively onto physical vocal-tract and phonatory acting deltas.

use std::collections::HashSet;

/// Coarse-grained English part-of-speech tag produced by the symbolic rule-based tagger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosTag {
    /// Article, demonstrative, or possessive determiner (`"the"`, `"a"`, `"this"`, `"my"`).
    Determiner,
    /// Personal, reflexive, indefinite, or contracted pronoun (`"I"`, `"you"`, `"I'm"`, `"it's"`).
    Pronoun,
    /// Preposition or spatial particle (`"in"`, `"on"`, `"from"`, `"through"`).
    Preposition,
    /// Coordinating or subordinating conjunction (`"and"`, `"or"`, `"because"`, `"while"`).
    Conjunction,
    /// Auxiliary verb (`"is"`, `"are"`, `"was"`, `"have"`, `"did"`).
    Auxiliary,
    /// Modal auxiliary (`"can"`, `"could"`, `"will"`, `"would"`, `"should"`, `"may"`).
    Modal,
    /// Negation word or negative contraction (`"not"`, `"never"`, `"zero"`, `"without"`, `"don't"`).
    Negation,
    /// General adverb (`"softly"`, `"slowly"`, `"here"`, `"now"`, `"again"`).
    Adverb,
    /// Epistemic or degree intensifier (`"really"`, `"actually"`, `"purely"`, `"honestly"`, `"only"`).
    Intensifier,
    /// Descriptive or participial adjective (`"warm"`, `"natural"`, `"quiet"`, `"urgent"`).
    Adjective,
    /// Common noun (`"voice"`, `"airflow"`, `"guarantee"`, `"physics"`).
    Noun,
    /// Capitalized proper name (`"Elena"`, `"Chloe"`, `"Boston"`).
    ProperNoun,
    /// Lexical verb or participle (`"walk"`, `"sit"`, `"listen"`, `"record"`).
    Verb,
    /// Greeting or expressive interjection (`"hi"`, `"hello"`, `"hey"`, `"oh"`, `"dear"`).
    Interjection,
    /// Spelled-out cardinal/ordinal number or digit token (`"eighteen"`, `"thirty"`, `"42"`).
    Number,
    /// Interrogative or relative WH-word (`"who"`, `"what"`, `"where"`, `"where's"`, `"why"`).
    WhWord,
    /// Contrastive or rhetorical discourse marker (`"but"`, `"yet"`, `"however"`, `"instead"`).
    DiscourseMarker,
}

/// Discourse-pragmatic and syntactic prosodic role assigned to a spoken token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiscourseRole {
    /// Standard unmarked discourse role.
    #[default]
    Normal,
    /// Focused content head (nuclear accent, negation/intensifier head, or emphatic emphasis).
    ContentFocus,
    /// Mid-utterance contrastive pivot (`"but"`, `"yet"`, `"however"`, `"instead"`, `"without"`).
    ContrastPivot,
    /// Primary content word elevated immediately after a contrastive pivot.
    ContrastTarget,
    /// Left-stressed head of an English compound noun (`"VOCAL tract"`, `"NEURAL networks"`).
    CompoundHead,
    /// Subordinated right-hand tail of an English compound noun (`"vocal TRACT"`).
    CompoundTail,
    /// Base verb of an English phrasal verb (`"sit back"`, `"walk away"`, `"let go"`).
    PhrasalVerbHead,
    /// Elevated stressed particle of an English phrasal verb (`"sit BACK"`, `"walk AWAY"`).
    PhrasalParticle,
    /// Non-final item in a spoken list (`"natural, warm, ..."`), receiving continuation lift.
    ListItem,
    /// Final item in a spoken list (`"... and easy"`), receiving decisive nuclear closure.
    ListFinal,
    /// Parenthetical aside or age appositive (`", eighteen,"`, `", thirty."`, `"( ... )"`).
    Parenthetical,
    /// Conversational clause-final tag question (`", right?"`, `", isn't it?"`, `", don't you?"`).
    TagQuestion,
    /// Opening greeting or vocative address (`"Hello dear,"`, `"Good morning."`, `"Hi!"`).
    Vocative,
    /// Repeated given/old content lemma deaccented on subsequent non-contrasted mention.
    GivenDeaccented,
}

/// Three-dimensional affective tone (Valence, Arousal, Dominance) on `-1.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffectiveTone {
    /// Emotional polarity (`-1.0` = dark/sorrowful, `0.0` = neutral, `+1.0` = bright/joyful).
    pub valence: f32,
    /// Physiological activation (`-1.0` = calm/hushed, `0.0` = neutral, `+1.0` = intense/urgent).
    pub arousal: f32,
    /// Interpersonal stance (`-1.0` = gentle/hesitant, `0.0` = neutral, `+1.0` = commanding/firm).
    pub dominance: f32,
}

impl Default for AffectiveTone {
    fn default() -> Self {
        Self::neutral()
    }
}

impl AffectiveTone {
    /// Returns a strictly neutral affective tone (`0.0, 0.0, 0.0`).
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            valence: 0.0,
            arousal: 0.0,
            dominance: 0.0,
        }
    }

    /// Returns `true` when valence, arousal, and dominance are all within `1e-4` of neutral.
    #[must_use]
    pub fn is_neutral(self) -> bool {
        self.valence.abs() < 1e-4 && self.arousal.abs() < 1e-4 && self.dominance.abs() < 1e-4
    }
}

/// Complete symbolic linguistic, discourse-pragmatic, and affective acting analysis for one word.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenAnalysis {
    /// Lowercased word key aligned with spoken token order (bracket tags stripped).
    pub word: String,
    /// Symbolic part-of-speech tag.
    pub pos: PosTag,
    /// Discourse-pragmatic prosodic role.
    pub role: DiscourseRole,
    /// Unified linguistic prominence (`0.0..=1.5`: `0.15..0.35` function/given,
    /// `0.65..0.95` content, `1.05..1.45` nuclear/contrast/intensified focus).
    pub prominence: f32,
    /// Whether this token carries nuclear or contrastive clause focus.
    pub is_nuclear_focus: bool,
    /// Whether this token acts as a mid-utterance contrastive discourse pivot.
    pub is_contrast_pivot: bool,
    /// Whether this token's normalized content lemma was previously introduced in discourse memory.
    pub is_given_info: bool,
    /// Subtle rhetorical pre-word pause in milliseconds (`0.0..=120.0`).
    pub pre_pause_ms: f32,
    /// Local speaking-rate multiplier (`0.78..=1.25`: `< 1.0` slower/grave, `> 1.0` brisker aside).
    pub rate_mult: f32,
    /// Expressive pitch target bias in semitones (`-3.0..=3.0`).
    pub pitch_bias_st: f32,
    /// Vocal effort delta (`-0.18..=0.25`) derived from prominence and affective activation.
    pub effort_delta: f32,
    /// Dynamic larynx height delta (`-0.22..=0.18`: lower on dark/solemn, brighter on joyful).
    pub larynx_delta: f32,
    /// Epilaryngeal twang projection delta (`-0.10..=0.20`).
    pub twang_delta: f32,
    /// Klatt spectral tilt delta in dB (`-2.5..=4.0`: positive = softer/warmer, negative = crisper).
    pub tilt_delta_db: f32,
    /// Clause-smoothed affective tone for this token.
    pub affect: AffectiveTone,
    /// Noun/verb heteronym stress disambiguation: `Some(true)` = stress first syllable (noun,
    /// e.g. *"`REcord`"*), `Some(false)` = stress second syllable (verb, e.g. *"`reCORD`"*).
    pub heteronym_stress_first: Option<bool>,
}

/// Complete utterance-level symbolic NLP and discourse analysis result.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DiscourseAnalysis {
    /// Ordered per-word linguistic and acting annotations matching spoken word indices.
    pub tokens: Vec<TokenAnalysis>,
}

impl DiscourseAnalysis {
    /// Returns the [`TokenAnalysis`] for spoken word index `idx`, if in bounds.
    #[must_use]
    pub fn token_for_index(&self, idx: usize) -> Option<&TokenAnalysis> {
        self.tokens.get(idx)
    }
}

// Bitflags for `RawToken` orthographic/structural state (avoids excessive bool fields).
const FLAG_CAPITALIZED: u16 = 1 << 0;
const FLAG_ALL_CAPS: u16 = 1 << 1;
const FLAG_DIGIT: u16 = 1 << 2;
const FLAG_SENTENCE_START: u16 = 1 << 3;
const FLAG_CLAUSE_START: u16 = 1 << 4;
const FLAG_IN_PARENS: u16 = 1 << 5;
const FLAG_IN_DASHES: u16 = 1 << 6;
const FLAG_HYPHEN_PREV: u16 = 1 << 7;
const FLAG_HYPHEN_NEXT: u16 = 1 << 8;
const FLAG_DASH_BEFORE: u16 = 1 << 9;
const FLAG_DASH_AFTER: u16 = 1 << 10;

#[derive(Debug, Clone)]
struct RawToken {
    word: String,
    flags: u16,
    sentence_id: usize,
    clause_id: usize,
    trailing_punct: Option<char>,
}

impl RawToken {
    const fn has(&self, mask: u16) -> bool {
        (self.flags & mask) != 0
    }
}

/// Classic English noun/verb stress-shift heteronyms (sorted for binary search).
const HETERONYMS: &[&str] = &[
    "address", "conduct", "conflict", "contrast", "decrease", "export", "import", "increase",
    "insult", "object", "permit", "present", "produce", "progress", "project", "protest", "rebel",
    "record", "subject", "suspect",
];

/// Curated lexicalized English compound pairs `(head, tail)` receiving left-head stress.
const KNOWN_COMPOUNDS: &[(&str, &str)] = &[
    ("air", "flow"),
    ("autumn", "wind"),
    ("black", "box"),
    ("blue", "sky"),
    ("breath", "group"),
    ("broadcast", "voice"),
    ("chest", "voice"),
    ("dark", "matter"),
    ("first", "principles"),
    ("formant", "track"),
    ("glottal", "pulse"),
    ("head", "cold"),
    ("head", "voice"),
    ("high", "school"),
    ("lung", "pressure"),
    ("morning", "sun"),
    ("neural", "network"),
    ("neural", "networks"),
    ("open", "source"),
    ("pink", "noise"),
    ("pitch", "contour"),
    ("real", "time"),
    ("sound", "wave"),
    ("sound", "waves"),
    ("speech", "physics"),
    ("stress", "timing"),
    ("studio", "cadence"),
    ("vocal", "fold"),
    ("vocal", "folds"),
    ("vocal", "tract"),
    ("voice", "engine"),
    ("voice", "quality"),
    ("white", "noise"),
];

/// Compact built-in zero-LLM contrastive antonym pairs for discourse-level focus boosting.
const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("cold", "warm"),
    ("dark", "bright"),
    ("quiet", "loud"),
    ("simple", "real"),
    ("soft", "sharp"),
    ("old", "new"),
    ("high", "low"),
    ("fast", "slow"),
    ("light", "heavy"),
    ("open", "closed"),
    ("near", "far"),
    ("true", "false"),
    ("in", "out"),
    ("up", "down"),
    ("live", "die"),
    ("start", "end"),
    ("first", "last"),
    ("speak", "silence"),
];

/// Curated zero-LLM affective lexicon: `(word, valence_x100, arousal_x100, dominance_x100)`.
///
/// Strictly sorted in ascending ASCII order for `O(log N)` binary search.
const AFFECT_LEXICON: &[(&str, i8, i8, i8)] = &[
    ("absolute", 15, 25, 78),
    ("abyss", -78, 15, -35),
    ("ache", -70, -15, -45),
    ("achieve", 72, 42, 68),
    ("afraid", -72, 62, -68),
    ("aged", -25, -48, 15),
    ("agony", -90, 72, -60),
    ("alarm", -55, 86, 15),
    ("alert", 5, 72, 48),
    ("alive", 78, 62, 42),
    ("alone", -58, -45, -42),
    ("amaze", 82, 68, 25),
    ("amazing", 86, 68, 30),
    ("amber", 35, -32, 0),
    ("ambush", -65, 84, 35),
    ("ancient", -15, -42, 35),
    ("anger", -80, 88, 52),
    ("angry", -78, 86, 50),
    ("anguish", -88, 55, -58),
    ("anxious", -62, 68, -55),
    ("ash", -52, -40, -20),
    ("ashes", -55, -42, -22),
    ("asleep", 28, -82, -35),
    ("attack", -68, 92, 62),
    ("authority", 10, 28, 88),
    ("autumn", -10, -38, -5),
    ("awake", 25, 38, 22),
    ("awesome", 84, 65, 38),
    ("awful", -82, 38, -32),
    ("balm", 58, -62, -10),
    ("barren", -62, -48, -28),
    ("battle", -52, 90, 62),
    ("beaming", 86, 52, 32),
    ("beauty", 82, -12, 15),
    ("bitter", -68, 22, 10),
    ("black", -35, -18, 12),
    ("blaze", -15, 88, 58),
    ("bleak", -74, -45, -35),
    ("bless", 78, -18, 18),
    ("blind", -55, -12, -48),
    ("bliss", 92, -18, 15),
    ("blood", -72, 74, 28),
    ("bloom", 78, 22, 18),
    ("bold", 45, 52, 76),
    ("bolt", -18, 84, 42),
    ("bomb", -82, 95, 48),
    ("bounce", 62, 64, 28),
    ("brace", -15, 56, 52),
    ("brave", 68, 48, 78),
    ("break", -45, 58, 25),
    ("breath", 25, -62, -15),
    ("breathe", 35, -55, 5),
    ("breeze", 62, -52, -12),
    ("bright", 78, 55, 28),
    ("brilliant", 88, 62, 48),
    ("broadcast", 18, 18, 52),
    ("broken", -74, -22, -52),
    ("brutal", -82, 78, 55),
    ("burden", -62, -25, -42),
    ("burn", -45, 82, 42),
    ("burning", -48, 84, 40),
    ("burst", 5, 82, 45),
    ("calm", 58, -78, 12),
    ("candlelight", 62, -68, -18),
    ("care", 68, -28, 15),
    ("careful", 18, -18, 22),
    ("caress", 74, -58, -15),
    ("celebrate", 90, 78, 45),
    ("chaos", -72, 90, -25),
    ("charge", -10, 86, 68),
    ("cheer", 84, 70, 38),
    ("cheerful", 86, 58, 32),
    ("chill", -28, -32, -12),
    ("choice", 28, 32, 58),
    ("clash", -52, 85, 52),
    ("clean", 52, -15, 22),
    ("clear", 52, -12, 32),
    ("cold", -42, -28, 5),
    ("collapse", -76, 65, -62),
    ("comfort", 74, -58, 5),
    ("command", 12, 45, 92),
    ("confident", 68, 32, 82),
    ("control", 18, 25, 84),
    ("cool", 42, -25, 28),
    ("courage", 72, 52, 82),
    ("cozy", 78, -68, -12),
    ("cradle", 64, -65, -10),
    ("crash", -68, 90, 22),
    ("creak", -32, -25, -18),
    ("crisis", -78, 86, -22),
    ("crisp", 45, 22, 35),
    ("critical", -45, 72, 45),
    ("cruel", -85, 58, 45),
    ("cry", -72, 52, -48),
    ("crypt", -68, -42, -12),
    ("dance", 82, 72, 35),
    ("danger", -76, 86, -18),
    ("dangerous", -74, 84, -12),
    ("dare", 15, 65, 72),
    ("dark", -62, -32, -10),
    ("darkness", -68, -35, -18),
    ("dawn", 62, -28, 12),
    ("dazzle", 82, 68, 32),
    ("dead", -84, -52, -45),
    ("dear", 76, -38, -12),
    ("death", -88, -22, -45),
    ("decay", -74, -42, -38),
    ("decisive", 38, 45, 82),
    ("declare", 18, 42, 76),
    ("deep", -12, -45, 28),
    ("defend", 28, 62, 74),
    ("delicate", 48, -52, -32),
    ("delight", 90, 62, 30),
    ("despair", -92, -18, -74),
    ("desperate", -78, 82, -55),
    ("destroy", -82, 86, 58),
    ("dew", 48, -58, -22),
    ("die", -86, 18, -58),
    ("dim", -38, -55, -25),
    ("direct", 22, 22, 62),
    ("disaster", -88, 82, -45),
    ("discipline", 25, 22, 78),
    ("distant", -32, -48, -18),
    ("dominate", -10, 62, 92),
    ("doom", -86, 35, -38),
    ("doubt", -48, 12, -45),
    ("dread", -82, 58, -58),
    ("dream", 68, -48, -10),
    ("dreary", -68, -58, -35),
    ("drift", 15, -62, -22),
    ("dusk", -8, -52, -10),
    ("dust", -35, -45, -18),
    ("dusty", -38, -48, -20),
    ("duty", 18, 22, 68),
    ("dying", -84, -22, -62),
    ("eager", 68, 68, 35),
    ("ease", 68, -62, 12),
    ("easy", 64, -48, 18),
    ("echo", -15, -38, -8),
    ("electric", 52, 84, 48),
    ("ember", 12, -28, 8),
    ("embrace", 78, -25, 18),
    ("emergency", -72, 92, 12),
    ("empire", 5, 32, 86),
    ("empty", -62, -52, -42),
    ("endure", 18, -12, 62),
    ("energetic", 76, 82, 52),
    ("energy", 64, 78, 48),
    ("enforce", 5, 42, 84),
    ("enjoy", 84, 38, 28),
    ("exact", 25, 15, 58),
    ("excited", 84, 84, 42),
    ("execute", -12, 48, 76),
    ("exhausted", -58, -75, -55),
    ("explode", -62, 95, 45),
    ("explosion", -68, 95, 42),
    ("fade", -38, -58, -28),
    ("faded", -45, -58, -32),
    ("fading", -42, -58, -30),
    ("faint", -28, -62, -45),
    ("faith", 68, -12, 32),
    ("fall", -42, 18, -32),
    ("fallen", -62, -32, -42),
    ("fantastic", 90, 72, 42),
    ("fate", -22, -15, -18),
    ("fear", -82, 74, -68),
    ("feather", 52, -64, -28),
    ("festive", 84, 68, 32),
    ("fierce", -25, 86, 74),
    ("fight", -48, 88, 62),
    ("fire", -18, 84, 48),
    ("firm", 28, 22, 74),
    ("flame", -8, 74, 42),
    ("flash", 22, 76, 32),
    ("flee", -62, 82, -55),
    ("flourish", 82, 48, 48),
    ("flow", 54, -42, 12),
    ("fog", -32, -52, -22),
    ("fond", 76, -32, 5),
    ("force", -12, 68, 82),
    ("forgotten", -64, -48, -45),
    ("fortress", 15, 22, 82),
    ("fragile", -38, -35, -58),
    ("frantic", -68, 92, -45),
    ("free", 82, 42, 58),
    ("fresh", 74, 32, 28),
    ("friendly", 82, 22, 18),
    ("fright", -78, 80, -65),
    ("frost", -35, -32, 5),
    ("fun", 86, 68, 35),
    ("funny", 82, 58, 28),
    ("furious", -84, 94, 58),
    ("fury", -82, 95, 62),
    ("gasp", -48, 78, -42),
    ("gentle", 74, -68, -18),
    ("ghost", -52, 12, -25),
    ("glad", 82, 35, 25),
    ("gleam", 68, 28, 18),
    ("glee", 88, 72, 35),
    ("glitter", 72, 45, 18),
    ("gloom", -74, -52, -38),
    ("gloomy", -72, -54, -38),
    ("glorious", 88, 65, 58),
    ("glow", 68, -28, 12),
    ("gold", 62, 12, 38),
    ("golden", 72, -12, 25),
    ("good", 72, 12, 25),
    ("grace", 78, -38, 25),
    ("grand", 65, 32, 62),
    ("grave", -72, -38, 18),
    ("gray", -35, -48, -18),
    ("great", 78, 45, 52),
    ("grey", -35, -48, -18),
    ("grief", -88, -22, -55),
    ("grim", -72, -15, 22),
    ("grin", 74, 42, 32),
    ("grit", 12, 52, 68),
    ("guarantee", 45, 22, 68),
    ("guard", 15, 42, 68),
    ("happy", 88, 52, 32),
    ("hard", -28, 38, 45),
    ("harmony", 84, -48, 18),
    ("harsh", -64, 52, 42),
    ("hate", -90, 82, 42),
    ("haunt", -68, 18, -22),
    ("haunted", -72, 22, -32),
    ("hazard", -68, 74, -15),
    ("heart", 62, 12, 15),
    ("hearth", 72, -52, 12),
    ("heat", -10, 58, 28),
    ("heavy", -42, -32, 15),
    ("hell", -88, 78, 15),
    ("hero", 78, 58, 78),
    ("hollow", -58, -48, -32),
    ("home", 74, -42, 18),
    ("honest", 64, 5, 42),
    ("honestly", 48, 12, 35),
    ("honor", 72, 25, 76),
    ("hope", 78, 18, 25),
    ("hopeful", 78, 25, 25),
    ("horror", -92, 86, -65),
    ("howl", -48, 82, 28),
    ("hurry", -28, 84, 15),
    ("hurt", -78, 45, -52),
    ("hush", 32, -82, -12),
    ("hushed", 32, -84, -18),
    ("ice", -28, -22, 12),
    ("impact", -15, 78, 58),
    ("inspire", 82, 55, 48),
    ("inspired", 84, 58, 48),
    ("intense", -8, 86, 52),
    ("intimate", 68, -62, -15),
    ("iron", -8, 28, 78),
    ("joy", 94, 68, 42),
    ("joyful", 92, 65, 38),
    ("judge", -12, 18, 76),
    ("jump", 45, 72, 38),
    ("justice", 62, 35, 78),
    ("keen", 58, 55, 42),
    ("kill", -90, 88, 48),
    ("kind", 82, -28, 15),
    ("king", 32, 25, 88),
    ("laugh", 88, 68, 38),
    ("laughter", 90, 68, 38),
    ("law", 18, 12, 78),
    ("lead", 42, 38, 78),
    ("leader", 48, 38, 84),
    ("leap", 62, 74, 48),
    ("light", 68, 12, 18),
    ("lightning", -18, 92, 48),
    ("listen", 22, -38, -8),
    ("lively", 82, 74, 42),
    ("lonely", -74, -48, -52),
    ("loss", -78, -28, -52),
    ("lost", -68, -18, -55),
    ("loud", -18, 78, 48),
    ("love", 94, 38, 25),
    ("lovely", 86, -12, 15),
    ("lull", 58, -80, -15),
    ("lullaby", 74, -84, -22),
    ("mad", -72, 82, 38),
    ("magic", 82, 42, 28),
    ("magical", 84, 38, 25),
    ("marvelous", 88, 55, 35),
    ("master", 38, 28, 86),
    ("matters", 18, 48, 62),
    ("meadow", 72, -58, -12),
    ("melancholic", -68, -55, -38),
    ("mellow", 64, -68, -5),
    ("memory", 12, -38, -8),
    ("menace", -78, 76, 42),
    ("merry", 86, 62, 32),
    ("midnight", -28, -42, -5),
    ("might", 38, 48, 82),
    ("mighty", 52, 55, 86),
    ("mild", 45, -52, -12),
    ("misery", -90, 12, -68),
    ("mission", 32, 48, 72),
    ("mist", 5, -58, -18),
    ("moon", 42, -55, -12),
    ("moonlight", 64, -65, -18),
    ("morning", 62, -12, 12),
    ("mourn", -82, -38, -48),
    ("mournful", -82, -45, -48),
    ("murmur", 22, -74, -28),
    ("natural", 62, -28, 18),
    ("nestle", 72, -68, -22),
    ("nice", 72, -12, 12),
    ("night", -22, -45, -8),
    ("noble", 68, 18, 72),
    ("oath", 28, 25, 76),
    ("obsidian", -35, -18, 35),
    ("old", -18, -42, 12),
    ("order", 22, 22, 78),
    ("pain", -84, 58, -55),
    ("pale", -32, -48, -32),
    ("panic", -84, 94, -68),
    ("panicked", -84, 92, -68),
    ("peace", 84, -74, 15),
    ("peaceful", 84, -76, 12),
    ("peak", 58, 52, 65),
    ("peril", -76, 82, -32),
    ("pierce", -45, 74, 48),
    ("pillow", 62, -76, -25),
    ("play", 78, 58, 32),
    ("playful", 82, 62, 32),
    ("pleasant", 78, -28, 15),
    ("power", 42, 62, 88),
    ("powerful", 52, 64, 90),
    ("precise", 38, 18, 62),
    ("pressure", -38, 68, 22),
    ("pride", 62, 38, 74),
    ("prime", 52, 35, 62),
    ("principle", 38, 12, 68),
    ("proof", 35, 18, 64),
    ("protect", 58, 42, 72),
    ("proud", 72, 38, 72),
    ("pulse", 18, 58, 28),
    ("pure", 76, -28, 18),
    ("quick", 22, 68, 35),
    ("quiet", 38, -76, -15),
    ("quietly", 38, -78, -18),
    ("race", 18, 82, 42),
    ("radiant", 88, 55, 38),
    ("rage", -86, 95, 58),
    ("rain", -22, -45, -18),
    ("raw", -18, 55, 32),
    ("ready", 48, 48, 58),
    ("regret", -74, -22, -48),
    ("relax", 72, -74, 5),
    ("relaxed", 74, -76, 8),
    ("resolute", 45, 32, 82),
    ("resolve", 48, 35, 80),
    ("rest", 66, -74, 5),
    ("restful", 74, -78, 5),
    ("rich", 58, -8, 42),
    ("ring", 45, 52, 48),
    ("ripple", 48, -45, -12),
    ("roar", -18, 92, 74),
    ("rough", -42, 42, 32),
    ("ruin", -82, 18, -45),
    ("ruins", -68, -32, -32),
    ("rule", 18, 28, 86),
    ("rush", -18, 84, 28),
    ("rust", -48, -42, -22),
    ("sad", -80, -38, -52),
    ("safe", 74, -48, 28),
    ("savage", -72, 88, 58),
    ("scared", -78, 76, -68),
    ("scream", -76, 95, -22),
    ("secure", 68, -28, 58),
    ("serene", 82, -80, 12),
    ("settle", 45, -52, 12),
    ("settles", 45, -54, 12),
    ("shadow", -52, -28, -18),
    ("shadows", -55, -28, -18),
    ("sharp", 10, 58, 56),
    ("shatter", -72, 82, 12),
    ("shelter", 68, -52, 22),
    ("shield", 42, 32, 72),
    ("shine", 82, 42, 32),
    ("shining", 84, 45, 32),
    ("shock", -68, 90, -38),
    ("shout", -15, 95, 72),
    ("shriek", -72, 95, -25),
    ("sigh", -15, -62, -28),
    ("silent", -12, -78, -8),
    ("silk", 64, -58, -10),
    ("silky", 68, -60, -12),
    ("slam", -52, 88, 58),
    ("slash", -68, 86, 52),
    ("sleep", 52, -84, -25),
    ("slow", 5, -68, -5),
    ("slowly", 8, -70, -8),
    ("smile", 86, 25, 22),
    ("smiling", 88, 28, 22),
    ("smooth", 66, -48, 18),
    ("smoothly", 66, -50, 18),
    ("snap", -28, 78, 48),
    ("soft", 64, -72, -22),
    ("softly", 62, -76, -28),
    ("solemn", -38, -48, 35),
    ("solid", 45, 12, 68),
    ("somber", -64, -55, -12),
    ("soothe", 76, -74, 5),
    ("soothing", 78, -76, 5),
    ("sorrow", -86, -35, -55),
    ("sorrowful", -86, -42, -55),
    ("sovereign", 32, 22, 88),
    ("spark", 64, 72, 38),
    ("sparkle", 82, 55, 25),
    ("speed", 25, 78, 45),
    ("spring", 72, 32, 22),
    ("stand", 25, 28, 68),
    ("stark", -42, -12, 38),
    ("steady", 48, -16, 52),
    ("steel", -5, 32, 78),
    ("stern", -35, 28, 76),
    ("still", 25, -72, 5),
    ("stillness", 42, -82, 5),
    ("stone", -25, -35, 38),
    ("storm", -48, 84, 38),
    ("strain", -52, 68, 12),
    ("strength", 64, 48, 84),
    ("stress", -62, 74, -22),
    ("strike", -45, 86, 65),
    ("strong", 58, 45, 82),
    ("studio", 32, -18, 35),
    ("subtle", 18, -58, -18),
    ("sudden", -22, 78, 12),
    ("sunlit", 84, -12, 18),
    ("sunny", 86, 35, 25),
    ("sunrise", 82, 12, 22),
    ("sunset", 68, -45, 5),
    ("sure", 55, 15, 62),
    ("surge", 18, 82, 58),
    ("sweet", 82, -28, 5),
    ("sword", -22, 68, 72),
    ("tear", -74, 22, -45),
    ("tears", -76, 18, -48),
    ("tender", 78, -58, -15),
    ("tenderly", 78, -62, -18),
    ("tense", -55, 74, 15),
    ("tension", -52, 72, 18),
    ("terrified", -90, 92, -78),
    ("terror", -94, 94, -75),
    ("threat", -78, 78, 22),
    ("thrill", 82, 86, 45),
    ("thrilled", 88, 84, 45),
    ("throne", 22, 25, 88),
    ("thunder", -32, 84, 58),
    ("tight", -32, 52, 28),
    ("tired", -48, -72, -45),
    ("titan", 18, 48, 90),
    ("tomb", -78, -48, -22),
    ("tragedy", -90, 28, -55),
    ("tranquil", 82, -82, 10),
    ("trap", -72, 68, -38),
    ("tremble", -62, 68, -62),
    ("triumph", 90, 78, 82),
    ("true", 65, 12, 52),
    ("trust", 78, -12, 48),
    ("truth", 64, 15, 62),
    ("twilight", 12, -58, -12),
    ("unbreakable", 62, 48, 88),
    ("unwind", 68, -72, 5),
    ("urgent", -25, 90, 55),
    ("valley", 38, -48, -10),
    ("velvet", 68, -58, 5),
    ("veteran", 18, 12, 76),
    ("vibrant", 84, 72, 45),
    ("victor", 78, 62, 84),
    ("victory", 90, 78, 82),
    ("violent", -86, 92, 48),
    ("violently", -86, 92, 45),
    ("vivid", 74, 58, 35),
    ("void", -68, -45, -35),
    ("warm", 76, -32, 15),
    ("warmth", 80, -38, 15),
    ("warning", -58, 76, 38),
    ("weak", -64, -42, -68),
    ("weary", -58, -68, -42),
    ("weathered", -28, -42, 35),
    ("weep", -82, -12, -58),
    ("welcome", 84, 28, 25),
    ("whisper", 28, -82, -32),
    ("whispery", 25, -84, -35),
    ("wild", 10, 84, 48),
    ("will", 25, 32, 68),
    ("win", 86, 68, 72),
    ("wind", 10, -28, -5),
    ("winter", -32, -38, 5),
    ("wisdom", 74, -18, 65),
    ("wise", 72, -18, 64),
    ("wither", -72, -48, -45),
    ("woe", -86, -28, -58),
    ("wonderful", 90, 52, 32),
    ("worn", -48, -55, -28),
    ("worry", -68, 52, -48),
    ("wound", -76, 48, -45),
    ("wounded", -78, 35, -52),
    ("wrath", -88, 92, 68),
    ("yay", 88, 78, 32),
    ("yell", -35, 94, 58),
    ("zest", 82, 74, 42),
];

/// Analyzes an English utterance using pure symbolic linguistic rules, syntactic/discourse
/// pragmatics, and a zero-LLM affective lexicon.
#[must_use]
pub fn analyze_discourse(text: &str) -> DiscourseAnalysis {
    let raw = tokenize_text(text);
    if raw.is_empty() {
        return DiscourseAnalysis::default();
    }

    let mut pos = tag_pos_initial(&raw);
    let mut heteronyms = vec![None; raw.len()];
    disambiguate_pos_context(&raw, &mut pos, &mut heteronyms);

    let mut tokens: Vec<TokenAnalysis> = raw
        .iter()
        .enumerate()
        .map(|(i, tok)| TokenAnalysis {
            word: tok.word.clone(),
            pos: pos[i],
            role: DiscourseRole::Normal,
            prominence: base_prominence(pos[i]),
            is_nuclear_focus: false,
            is_contrast_pivot: false,
            is_given_info: false,
            pre_pause_ms: 0.0,
            rate_mult: 1.0,
            pitch_bias_st: 0.0,
            effort_delta: 0.0,
            larynx_delta: 0.0,
            twang_delta: 0.0,
            tilt_delta_db: 0.0,
            affect: AffectiveTone::neutral(),
            heteronym_stress_first: heteronyms[i],
        })
        .collect();

    // Stage 2: Syntactic chunking & discourse pragmatics.
    detect_parentheticals(&raw, &mut tokens);
    apply_em_dash_clause_breaks(&raw, &mut tokens);
    detect_tag_questions(&raw, &mut tokens);
    detect_vocatives(&raw, &mut tokens);
    detect_lists(&raw, &mut tokens);
    detect_compounds(&raw, &mut tokens);
    detect_phrasal_verbs(&raw, &mut tokens);
    detect_contrast_pivots(&raw, &mut tokens);
    detect_negation_and_intensifier_focus(&raw, &mut tokens);
    detect_antonym_contrasts(&raw, &mut tokens);
    apply_given_new_deaccenting(&raw, &mut tokens);
    ensure_clause_nuclear_focus(&raw, &mut tokens);
    shape_clause_anchor_hierarchy(&raw, &mut tokens);

    // Stage 3: Affective tone smoothing & tasteful acoustic acting projection.
    apply_affective_acting(&raw, &mut tokens);

    DiscourseAnalysis { tokens }
}

// ---------------------------------------------------------------------------
// Stage 0: Tag- & Punctuation-Aware Tokenizer
// ---------------------------------------------------------------------------

/// Strips `[...]` inline director tags cleanly without shifting spoken word indices.
fn strip_bracket_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut iter = text.char_indices().peekable();
    while let Some((_, ch)) = iter.next() {
        if ch == '[' {
            let mut look = iter.clone();
            let mut close_end = None;
            for (idx, c) in look.by_ref() {
                if c == ']' {
                    close_end = Some(idx + c.len_utf8());
                    break;
                }
                if c == '[' || c == '\n' || c == '\r' {
                    break;
                }
            }
            if let Some(end) = close_end {
                let prev_alnum = out
                    .chars()
                    .last()
                    .is_some_and(|ch| ch.is_ascii_alphanumeric());
                let next_alnum = text[end..]
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_alphanumeric());
                if prev_alnum && next_alnum {
                    out.push(' ');
                }
                while let Some(&(idx, _)) = iter.peek() {
                    if idx >= end {
                        break;
                    }
                    iter.next();
                }
                continue;
            }
        }
        out.push(ch);
    }
    out
}

struct TokenizeState {
    sentence_id: usize,
    clause_id: usize,
    paren_depth: usize,
    flags: u8,
}

const TS_SENT_START: u8 = 1 << 0;
const TS_CLAUSE_START: u8 = 1 << 1;
const TS_PENDING_DASH: u8 = 1 << 2;

impl TokenizeState {
    const fn new() -> Self {
        Self {
            sentence_id: 0,
            clause_id: 0,
            paren_depth: 0,
            flags: TS_SENT_START | TS_CLAUSE_START,
        }
    }

    const fn has(&self, mask: u8) -> bool {
        (self.flags & mask) != 0
    }

    const fn break_clause(&mut self) {
        self.clause_id += 1;
        self.flags |= TS_CLAUSE_START;
    }

    const fn break_sentence(&mut self) {
        self.sentence_id += 1;
        self.clause_id += 1;
        self.flags |= TS_SENT_START | TS_CLAUSE_START;
    }
}

fn tokenize_text(text: &str) -> Vec<RawToken> {
    let stripped = strip_bracket_tags(text);
    let mut tokens: Vec<RawToken> = Vec::new();
    let mut state = TokenizeState::new();

    for chunk in stripped.split_whitespace() {
        if is_standalone_dash(chunk) {
            if let Some(last) = tokens.last_mut() {
                last.flags |= FLAG_DASH_AFTER;
                if last.trailing_punct.is_none() {
                    last.trailing_punct = Some('\u{2014}');
                }
            }
            state.flags |= TS_PENDING_DASH;
            state.break_clause();
            continue;
        }

        let dash_segments = split_on_em_dash(chunk);
        let seg_count = dash_segments.len();
        for (seg_idx, seg) in dash_segments.into_iter().enumerate() {
            let dash_after_seg = seg_idx + 1 < seg_count;
            if seg.is_empty() {
                if dash_after_seg {
                    state.flags |= TS_PENDING_DASH;
                    state.break_clause();
                }
                continue;
            }
            push_dash_segment(seg, dash_after_seg, &mut state, &mut tokens);
        }
    }

    mark_paired_dash_spans(&mut tokens);
    tokens
}

fn push_dash_segment(
    seg: &str,
    dash_after_seg: bool,
    state: &mut TokenizeState,
    tokens: &mut Vec<RawToken>,
) {
    let (leading_parens, core, trailing_punct, closing_parens) = peel_punct(seg);
    state.paren_depth += leading_parens;
    if leading_parens > 0 {
        state.break_clause();
    }

    let hyphen_parts: Vec<&str> = core
        .split(['-', '\u{2013}'])
        .filter(|p| !p.is_empty())
        .collect();
    let part_count = hyphen_parts.len();
    for (p_idx, piece) in hyphen_parts.into_iter().enumerate() {
        let Some((clean, orth_flags)) = clean_piece(piece) else {
            continue;
        };
        let mut flags = orth_flags;
        if state.has(TS_SENT_START) {
            flags |= FLAG_SENTENCE_START;
        }
        if state.has(TS_CLAUSE_START) {
            flags |= FLAG_CLAUSE_START;
        }
        if state.paren_depth > 0 {
            flags |= FLAG_IN_PARENS;
        }
        if p_idx > 0 {
            flags |= FLAG_HYPHEN_PREV;
        }
        if p_idx + 1 < part_count {
            flags |= FLAG_HYPHEN_NEXT;
        }
        if p_idx == 0 && state.has(TS_PENDING_DASH) {
            flags |= FLAG_DASH_BEFORE;
            state.flags &= !TS_PENDING_DASH;
        }
        let is_last_piece = p_idx + 1 == part_count;
        if is_last_piece && dash_after_seg {
            flags |= FLAG_DASH_AFTER;
        }
        let tok_punct = if is_last_piece {
            trailing_punct.or_else(|| dash_after_seg.then_some('\u{2014}'))
        } else {
            None
        };

        tokens.push(RawToken {
            word: clean,
            flags,
            sentence_id: state.sentence_id,
            clause_id: state.clause_id,
            trailing_punct: tok_punct,
        });
        state.flags &= !(TS_SENT_START | TS_CLAUSE_START);
    }

    if closing_parens > 0 {
        state.paren_depth = state.paren_depth.saturating_sub(closing_parens);
        state.break_clause();
    }
    if let Some(p) = trailing_punct {
        if matches!(p, '.' | '?' | '!') {
            state.break_sentence();
        } else if matches!(p, ',' | ';' | ':' | ')') {
            state.break_clause();
        }
    }
    if dash_after_seg {
        state.flags |= TS_PENDING_DASH;
        state.break_clause();
    }
}

fn is_standalone_dash(chunk: &str) -> bool {
    matches!(chunk, "-" | "--" | "---" | "\u{2013}" | "\u{2014}")
}

fn split_on_em_dash(chunk: &str) -> Vec<&str> {
    if !chunk.contains('\u{2014}') && !chunk.contains("--") {
        return vec![chunk];
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let bytes = chunk.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if chunk[idx..].starts_with('\u{2014}') {
            parts.push(&chunk[start..idx]);
            idx += '\u{2014}'.len_utf8();
            start = idx;
        } else if chunk[idx..].starts_with("--") {
            parts.push(&chunk[start..idx]);
            idx += 2;
            while idx < bytes.len() && bytes[idx] == b'-' {
                idx += 1;
            }
            start = idx;
        } else {
            let step = chunk[idx..].chars().next().map_or(1, char::len_utf8);
            idx += step;
        }
    }
    parts.push(&chunk[start..]);
    parts
}

fn peel_punct(seg: &str) -> (usize, &str, Option<char>, usize) {
    let mut leading_parens = 0usize;
    let mut start = seg.len();
    for (idx, ch) in seg.char_indices() {
        if ch.is_ascii_alphanumeric() {
            start = idx;
            break;
        }
        if ch == '(' {
            leading_parens += 1;
        }
    }

    let mut closing_parens = 0usize;
    let mut trailing_punct = None;
    let mut end = start;
    for (idx, ch) in seg.char_indices().rev() {
        if ch.is_ascii_alphanumeric() {
            end = idx + ch.len_utf8();
            break;
        }
        if ch == ')' {
            closing_parens += 1;
            if trailing_punct.is_none() {
                trailing_punct = Some(')');
            }
        } else if matches!(ch, '.' | '?' | '!' | ',' | ';' | ':')
            && !matches!(trailing_punct, Some('.' | '?' | '!' | ',' | ';' | ':'))
        {
            trailing_punct = Some(ch);
        }
    }

    let core = if start <= end { &seg[start..end] } else { "" };
    (leading_parens, core, trailing_punct, closing_parens)
}

fn clean_piece(piece: &str) -> Option<(String, u16)> {
    let has_digit = piece.chars().any(|c| c.is_ascii_digit());
    let mut alpha_count = 0usize;
    let mut upper_count = 0usize;
    let mut first_alpha_upper = false;

    for ch in piece.chars() {
        if ch.is_ascii_alphabetic() {
            if alpha_count == 0 {
                first_alpha_upper = ch.is_ascii_uppercase();
            }
            alpha_count += 1;
            if ch.is_ascii_uppercase() {
                upper_count += 1;
            }
        }
    }

    let mut flags = 0u16;
    if first_alpha_upper {
        flags |= FLAG_CAPITALIZED;
    }
    if alpha_count > 1 && alpha_count == upper_count {
        flags |= FLAG_ALL_CAPS;
    }
    if has_digit {
        flags |= FLAG_DIGIT;
        let cleaned: String = piece
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | ','))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let trimmed = cleaned.trim_matches(['.', ',']).to_string();
        return (!trimmed.is_empty()).then_some((trimmed, flags));
    }

    let mut clean = String::with_capacity(piece.len());
    for ch in piece.chars() {
        if ch.is_ascii_alphabetic() {
            clean.push(ch.to_ascii_lowercase());
        } else if ch == '\'' || ch == '\u{2019}' {
            clean.push('\'');
        }
    }
    let trimmed = clean.trim_matches('\'').to_string();
    (!trimmed.is_empty()).then_some((trimmed, flags))
}

/// Marks tokens enclosed between matching `— ... —` pairs within the same sentence.
fn mark_paired_dash_spans(tokens: &mut [RawToken]) {
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].has(FLAG_DASH_BEFORE) {
            let sent = tokens[i].sentence_id;
            let mut end = i;
            let mut closed = false;
            while end < tokens.len() && tokens[end].sentence_id == sent {
                if tokens[end].has(FLAG_DASH_AFTER) {
                    closed = true;
                    break;
                }
                end += 1;
            }
            if closed && end.saturating_sub(i) < 10 {
                for tok in &mut tokens[i..=end] {
                    tok.flags |= FLAG_IN_DASHES;
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Morphological + Contextual Rule-Based English POS Tagger
// ---------------------------------------------------------------------------

fn tag_pos_initial(raw: &[RawToken]) -> Vec<PosTag> {
    raw.iter().map(classify_single_token).collect()
}

fn classify_single_token(tok: &RawToken) -> PosTag {
    let w = tok.word.as_str();
    if tok.has(FLAG_DIGIT) {
        return PosTag::Number;
    }
    if let Some(closed) = classify_closed_class(w) {
        return closed;
    }
    if tok.has(FLAG_CAPITALIZED) && !tok.has(FLAG_SENTENCE_START) && !tok.has(FLAG_ALL_CAPS) {
        return PosTag::ProperNoun;
    }
    if let Some(open) = classify_common_open_class(w) {
        return open;
    }
    classify_by_morphology(w)
}

fn classify_closed_class(word: &str) -> Option<PosTag> {
    if is_negation_word(word) {
        return Some(PosTag::Negation);
    }
    if is_discourse_marker(word) {
        return Some(PosTag::DiscourseMarker);
    }
    if is_intensifier_word(word) {
        return Some(PosTag::Intensifier);
    }
    if is_wh_word(word) {
        return Some(PosTag::WhWord);
    }
    if is_determiner_word(word) {
        return Some(PosTag::Determiner);
    }
    if is_pronoun_word(word) {
        return Some(PosTag::Pronoun);
    }
    if is_modal_word(word) {
        return Some(PosTag::Modal);
    }
    if is_auxiliary_word(word) {
        return Some(PosTag::Auxiliary);
    }
    if is_conjunction_word(word) {
        return Some(PosTag::Conjunction);
    }
    if is_preposition_word(word) {
        return Some(PosTag::Preposition);
    }
    if is_interjection_word(word) {
        return Some(PosTag::Interjection);
    }
    if is_number_word(word) {
        return Some(PosTag::Number);
    }
    None
}

fn is_negation_word(w: &str) -> bool {
    matches!(
        w,
        "not"
            | "never"
            | "no"
            | "none"
            | "nothing"
            | "zero"
            | "neither"
            | "nor"
            | "without"
            | "nobody"
            | "nowhere"
            | "don't"
            | "won't"
            | "can't"
            | "cannot"
            | "wouldn't"
            | "shouldn't"
            | "couldn't"
            | "didn't"
            | "doesn't"
            | "isn't"
            | "aren't"
            | "wasn't"
            | "weren't"
            | "haven't"
            | "hasn't"
            | "hadn't"
            | "ain't"
            | "mustn't"
            | "needn't"
    )
}

fn is_discourse_marker(w: &str) -> bool {
    matches!(
        w,
        "but"
            | "yet"
            | "however"
            | "instead"
            | "though"
            | "although"
            | "whereas"
            | "rather"
            | "still"
            | "otherwise"
            | "nevertheless"
            | "nonetheless"
            | "meanwhile"
            | "anyway"
            | "besides"
            | "therefore"
            | "moreover"
            | "furthermore"
    )
}

fn is_intensifier_word(w: &str) -> bool {
    matches!(
        w,
        "really"
            | "actually"
            | "truly"
            | "purely"
            | "honestly"
            | "completely"
            | "very"
            | "so"
            | "quite"
            | "always"
            | "every"
            | "all"
            | "only"
            | "just"
            | "dare"
            | "must"
            | "straight"
            | "right"
            | "utterly"
            | "totally"
            | "entirely"
            | "deeply"
            | "extremely"
            | "simply"
            | "literally"
            | "especially"
            | "particularly"
            | "indeed"
            | "certainly"
            | "definitely"
            | "absolutely"
            | "clearly"
    )
}

fn is_wh_word(w: &str) -> bool {
    matches!(
        w,
        "who"
            | "whom"
            | "whose"
            | "what"
            | "which"
            | "where"
            | "when"
            | "why"
            | "how"
            | "who's"
            | "what's"
            | "where's"
            | "when's"
            | "why's"
            | "how's"
            | "whatever"
            | "whoever"
            | "wherever"
            | "whenever"
    )
}

fn is_determiner_word(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "this"
            | "that"
            | "these"
            | "those"
            | "my"
            | "your"
            | "his"
            | "her"
            | "its"
            | "our"
            | "their"
            | "some"
            | "any"
            | "each"
            | "either"
            | "both"
            | "such"
            | "another"
    )
}

fn is_pronoun_word(w: &str) -> bool {
    matches!(
        w,
        "i" | "me"
            | "you"
            | "he"
            | "him"
            | "she"
            | "it"
            | "we"
            | "us"
            | "they"
            | "them"
            | "myself"
            | "yourself"
            | "himself"
            | "herself"
            | "itself"
            | "ourselves"
            | "themselves"
            | "mine"
            | "yours"
            | "hers"
            | "ours"
            | "theirs"
            | "someone"
            | "somebody"
            | "something"
            | "anyone"
            | "anybody"
            | "anything"
            | "everyone"
            | "everybody"
            | "everything"
            | "i'm"
            | "i've"
            | "i'll"
            | "i'd"
            | "you're"
            | "you've"
            | "you'll"
            | "you'd"
            | "he's"
            | "he'll"
            | "he'd"
            | "she's"
            | "she'll"
            | "she'd"
            | "it's"
            | "it'll"
            | "we're"
            | "we've"
            | "we'll"
            | "we'd"
            | "they're"
            | "they've"
            | "they'll"
            | "they'd"
            | "that's"
            | "there's"
            | "here's"
            | "let's"
    )
}

fn is_modal_word(w: &str) -> bool {
    matches!(
        w,
        "can" | "could" | "will" | "would" | "shall" | "should" | "may" | "might" | "ought"
    )
}

fn is_auxiliary_word(w: &str) -> bool {
    matches!(
        w,
        "am" | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
    )
}

fn is_conjunction_word(w: &str) -> bool {
    matches!(
        w,
        "and"
            | "or"
            | "because"
            | "if"
            | "unless"
            | "until"
            | "while"
            | "since"
            | "as"
            | "than"
            | "whether"
    )
}

fn is_preposition_word(w: &str) -> bool {
    matches!(
        w,
        "in" | "on"
            | "at"
            | "to"
            | "from"
            | "with"
            | "by"
            | "of"
            | "for"
            | "about"
            | "into"
            | "through"
            | "over"
            | "under"
            | "between"
            | "among"
            | "against"
            | "during"
            | "before"
            | "after"
            | "above"
            | "below"
            | "behind"
            | "beside"
            | "beyond"
            | "across"
            | "along"
            | "around"
            | "near"
            | "upon"
            | "within"
            | "toward"
            | "towards"
            | "onto"
            | "off"
            | "out"
            | "up"
            | "down"
            | "away"
            | "back"
            | "past"
            | "throughout"
            | "beneath"
            | "underneath"
            | "amid"
            | "despite"
            | "except"
            | "per"
            | "via"
    )
}

fn is_interjection_word(w: &str) -> bool {
    matches!(
        w,
        "hi" | "hey"
            | "hello"
            | "welcome"
            | "oh"
            | "ah"
            | "aha"
            | "well"
            | "please"
            | "sorry"
            | "dear"
            | "wow"
            | "whoa"
            | "alas"
            | "hmm"
            | "uh"
            | "um"
            | "yeah"
            | "yes"
            | "yep"
            | "nah"
            | "nope"
            | "okay"
            | "ok"
            | "thanks"
            | "goodbye"
            | "bye"
            | "greetings"
            | "cheers"
            | "bravo"
            | "hush"
            | "huh"
            | "eh"
    )
}

fn is_number_word(w: &str) -> bool {
    matches!(
        w,
        "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "thirteen"
            | "fourteen"
            | "fifteen"
            | "sixteen"
            | "seventeen"
            | "eighteen"
            | "nineteen"
            | "twenty"
            | "thirty"
            | "forty"
            | "fifty"
            | "sixty"
            | "seventy"
            | "eighty"
            | "ninety"
            | "hundred"
            | "thousand"
            | "million"
            | "billion"
            | "first"
            | "second"
            | "third"
            | "fourth"
            | "fifth"
            | "sixth"
            | "seventh"
            | "eighth"
            | "ninth"
            | "tenth"
            | "half"
            | "quarter"
            | "dozen"
    )
}

fn classify_common_open_class(w: &str) -> Option<PosTag> {
    if is_common_verb(w) {
        return Some(PosTag::Verb);
    }
    if is_common_adjective(w) {
        return Some(PosTag::Adjective);
    }
    if is_common_adverb(w) {
        return Some(PosTag::Adverb);
    }
    None
}

/// High-frequency unmarked English verbs (strictly sorted for binary search).
const COMMON_VERBS: &[&str] = &[
    "ask", "asks", "began", "begin", "begins", "break", "breaks", "breathe", "breathes", "bring",
    "brings", "broke", "brought", "call", "calls", "came", "carries", "carry", "come", "comes",
    "drift", "drifts", "drop", "drops", "endure", "endures", "fade", "fades", "fall", "falls",
    "feel", "feels", "fell", "felt", "find", "finds", "flew", "flow", "flows", "fly", "found",
    "gave", "get", "gets", "give", "given", "gives", "go", "goes", "gone", "got", "grew", "grow",
    "grows", "hear", "heard", "hears", "held", "help", "helps", "hold", "holds", "jump", "jumps",
    "keep", "keeps", "kept", "knew", "know", "known", "knows", "learn", "learns", "leave",
    "leaves", "left", "let", "lets", "listen", "listens", "live", "lives", "look", "looks", "lose",
    "loses", "lost", "made", "make", "makes", "mean", "means", "meant", "meet", "meets", "met",
    "move", "moves", "need", "needs", "paid", "pay", "pays", "play", "plays", "put", "puts", "ran",
    "read", "reads", "relax", "ring", "rings", "rise", "rises", "run", "runs", "said", "sang",
    "sat", "saw", "say", "says", "see", "seem", "seems", "seen", "sees", "set", "sets", "settle",
    "settles", "shout", "shouts", "show", "shows", "sing", "sings", "sit", "sits", "sound",
    "sounds", "speak", "speaks", "spoke", "stand", "stands", "start", "starts", "stay", "stays",
    "stood", "stop", "stops", "take", "taken", "takes", "talk", "talks", "tell", "tells", "think",
    "thinks", "thought", "told", "took", "tried", "tries", "trust", "try", "turn", "turns", "use",
    "uses", "wait", "waits", "walk", "walks", "want", "wants", "went", "whisper", "whispers",
    "win", "wins", "won", "work", "works", "write", "writes", "wrote",
];

/// High-frequency non-suffixed English adjectives (strictly sorted for binary search).
const COMMON_ADJECTIVES: &[&str] = &[
    "alive", "alone", "ancient", "asleep", "awake", "bad", "big", "black", "bleak", "blue", "bold",
    "brave", "brief", "bright", "calm", "clean", "clear", "close", "cold", "cool", "crisp", "dark",
    "deep", "direct", "dry", "early", "easy", "empty", "exact", "faint", "false", "far", "fast",
    "fierce", "fine", "firm", "free", "fresh", "full", "gentle", "glad", "golden", "good", "grand",
    "grave", "gray", "great", "green", "grey", "grim", "happy", "hard", "heavy", "high", "hollow",
    "hot", "huge", "human", "intimate", "keen", "kind", "large", "last", "late", "light", "little",
    "long", "loose", "loud", "low", "mad", "modern", "narrow", "natural", "neural", "new", "next",
    "nice", "old", "open", "other", "own", "pale", "physical", "plain", "poor", "proud", "pure",
    "quiet", "rapid", "rare", "raw", "ready", "real", "red", "rich", "rough", "sad", "safe",
    "same", "sharp", "short", "silent", "simple", "slow", "small", "smooth", "soft", "solemn",
    "steady", "stern", "strange", "strong", "subtle", "sunny", "sure", "sweet", "tall", "tender",
    "tight", "tiny", "true", "urgent", "vast", "vivid", "vocal", "warm", "weak", "wet", "white",
    "whole", "wide", "wild", "wise", "wrong", "young",
];

fn is_common_verb(w: &str) -> bool {
    COMMON_VERBS.binary_search(&w).is_ok()
}

fn is_common_adjective(w: &str) -> bool {
    COMMON_ADJECTIVES.binary_search(&w).is_ok()
}

fn is_common_adverb(w: &str) -> bool {
    matches!(
        w,
        "here"
            | "there"
            | "now"
            | "then"
            | "today"
            | "tonight"
            | "tomorrow"
            | "yesterday"
            | "soon"
            | "again"
            | "already"
            | "ever"
            | "often"
            | "seldom"
            | "sometimes"
            | "almost"
            | "enough"
            | "too"
            | "also"
            | "even"
            | "perhaps"
            | "maybe"
            | "together"
            | "apart"
            | "ahead"
            | "forward"
            | "backward"
            | "inside"
            | "outside"
            | "elsewhere"
            | "forever"
            | "forth"
            | "hence"
            | "thus"
            | "once"
            | "twice"
    )
}

const NOUN_SUFFIXES: &[&str] = &[
    "tion", "sion", "ment", "ness", "ship", "ance", "ence", "ology", "graphy", "hood", "ture",
    "ics", "ity", "ism", "ist", "dom",
];

const ADJ_SUFFIXES: &[&str] = &[
    "ous", "ful", "less", "able", "ible", "ive", "ary", "ory", "ish", "ent", "ant",
];

const NON_ADV_LY: &[&str] = &[
    "early", "lovely", "friendly", "lonely", "silly", "holy", "ugly", "family", "rally", "ally",
    "belly", "jelly", "lily", "folly", "reply", "supply", "apply", "rely", "july", "italy",
];

const NON_VERB_ING: &[&str] = &[
    "morning",
    "evening",
    "thing",
    "nothing",
    "something",
    "everything",
    "anything",
    "string",
    "spring",
    "ceiling",
    "feeling",
    "meaning",
    "building",
    "timing",
];

fn classify_by_morphology(w: &str) -> PosTag {
    if w.len() < 5 {
        return PosTag::Noun;
    }
    if NOUN_SUFFIXES.iter().any(|s| w.ends_with(s)) {
        return PosTag::Noun;
    }
    if w.ends_with("ly") && !NON_ADV_LY.contains(&w) {
        return PosTag::Adverb;
    }
    if ADJ_SUFFIXES.iter().any(|s| w.ends_with(s))
        || ((w.ends_with("al") || w.ends_with("ic")) && !matches!(w, "metal" | "music"))
    {
        return PosTag::Adjective;
    }
    if ["ize", "ise", "ify", "ate"].iter().any(|s| w.ends_with(s))
        && !matches!(
            w,
            "state" | "plate" | "gate" | "fate" | "climate" | "estate"
        )
    {
        return PosTag::Verb;
    }
    if w.ends_with("ing") && !NON_VERB_ING.contains(&w) {
        return PosTag::Verb;
    }
    if w.ends_with("ed")
        && !matches!(
            w,
            "speed" | "breed" | "steed" | "creed" | "hundred" | "sacred"
        )
    {
        return PosTag::Verb;
    }
    PosTag::Noun
}

/// Contextual Brill-style disambiguation pass + noun/verb stress-shift heteronym resolution.
fn disambiguate_pos_context(raw: &[RawToken], pos: &mut [PosTag], heteronyms: &mut [Option<bool>]) {
    let n = raw.len();
    for i in 0..n {
        let word = raw[i].word.as_str();
        let is_het = HETERONYMS.binary_search(&word).is_ok();

        let prev_same_clause = i
            .checked_sub(1)
            .filter(|&p| raw[p].clause_id == raw[i].clause_id);
        let next_same_clause =
            (i + 1 < n && raw[i + 1].clause_id == raw[i].clause_id).then_some(i + 1);

        let prev_is_noun_intro = prev_same_clause.is_some_and(|p| {
            matches!(
                pos[p],
                PosTag::Determiner | PosTag::Adjective | PosTag::Number
            ) || (pos[p] == PosTag::Preposition && raw[p].word != "to")
        });
        let prev_is_verb_intro = prev_same_clause.is_some_and(|p| {
            matches!(pos[p], PosTag::Modal | PosTag::Auxiliary)
                || raw[p].word == "to"
                || matches!(raw[p].word.as_str(), "must" | "dare")
                || is_subject_pronoun(raw[p].word.as_str())
                || is_negative_aux_contraction(raw[p].word.as_str())
        });
        let next_is_object_intro = next_same_clause.is_some_and(|nx| {
            pos[nx] == PosTag::Determiner || is_object_pronoun(raw[nx].word.as_str())
        });

        if is_het {
            let coord_verb = prev_same_clause
                .is_some_and(|p| matches!(raw[p].word.as_str(), "and" | "or"))
                && nearest_content_pos_is_verb(raw, pos, i);
            let resolved = if prev_is_noun_intro {
                PosTag::Noun
            } else if prev_is_verb_intro || next_is_object_intro || coord_verb {
                PosTag::Verb
            } else {
                PosTag::Noun
            };
            pos[i] = resolved;
            heteronyms[i] = Some(resolved == PosTag::Noun);
            continue;
        }

        // General contextual Brill disambiguation for open-class words.
        if prev_is_noun_intro && pos[i] == PosTag::Verb {
            let next_is_noun = next_same_clause
                .is_some_and(|nx| matches!(pos[nx], PosTag::Noun | PosTag::ProperNoun));
            if next_is_noun && (word.ends_with("ing") || word.ends_with("ed")) {
                pos[i] = PosTag::Adjective;
            } else if !next_is_noun {
                pos[i] = PosTag::Noun;
            }
        } else if prev_is_verb_intro && pos[i] == PosTag::Noun && !raw[i].has(FLAG_CAPITALIZED) {
            let looks_strictly_nominal = word.len() >= 5
                && ["tion", "sion", "ment", "ness", "ity", "ship", "ics"]
                    .iter()
                    .any(|s| word.ends_with(s));
            if !looks_strictly_nominal && next_is_object_intro {
                pos[i] = PosTag::Verb;
            }
        }
    }
}

fn is_subject_pronoun(w: &str) -> bool {
    matches!(
        w,
        "i" | "you"
            | "he"
            | "she"
            | "we"
            | "they"
            | "who"
            | "i'll"
            | "i'd"
            | "we'll"
            | "we'd"
            | "you'll"
            | "you'd"
            | "they'll"
            | "they'd"
            | "he'll"
            | "he'd"
            | "she'll"
            | "she'd"
    )
}

fn is_object_pronoun(w: &str) -> bool {
    matches!(w, "me" | "you" | "him" | "her" | "it" | "us" | "them")
}

fn is_negative_aux_contraction(w: &str) -> bool {
    matches!(
        w,
        "don't"
            | "doesn't"
            | "didn't"
            | "won't"
            | "can't"
            | "cannot"
            | "wouldn't"
            | "shouldn't"
            | "couldn't"
            | "mustn't"
    )
}

fn nearest_content_pos_is_verb(raw: &[RawToken], pos: &[PosTag], idx: usize) -> bool {
    let sent = raw[idx].sentence_id;
    let mut k = idx;
    while k > 0 {
        k -= 1;
        if raw[k].sentence_id != sent {
            break;
        }
        if matches!(pos[k], PosTag::Verb | PosTag::Noun) {
            return pos[k] == PosTag::Verb;
        }
    }
    false
}

const fn base_prominence(pos: PosTag) -> f32 {
    match pos {
        PosTag::Determiner | PosTag::Preposition | PosTag::Conjunction => 0.20,
        PosTag::Pronoun | PosTag::Auxiliary => 0.26,
        PosTag::Modal => 0.30,
        PosTag::DiscourseMarker => 0.62,
        PosTag::Adverb => 0.76,
        PosTag::Interjection => 0.78,
        PosTag::Adjective => 0.80,
        PosTag::Verb => 0.82,
        PosTag::Number => 0.84,
        PosTag::WhWord => 0.85,
        PosTag::Intensifier | PosTag::Noun => 0.88,
        PosTag::ProperNoun => 0.92,
        PosTag::Negation => 1.08,
    }
}

const fn is_content_pos(pos: PosTag) -> bool {
    matches!(
        pos,
        PosTag::Noun
            | PosTag::ProperNoun
            | PosTag::Verb
            | PosTag::Adjective
            | PosTag::Adverb
            | PosTag::Number
    )
}

// ---------------------------------------------------------------------------
// Stage 2: Syntactic Chunking & Discourse Pragmatics
// ---------------------------------------------------------------------------

fn apply_parenthetical_style(tok: &mut TokenAnalysis, add_pre_pause: bool) {
    tok.role = DiscourseRole::Parenthetical;
    tok.pitch_bias_st = -1.5;
    tok.rate_mult = 1.07;
    tok.effort_delta -= 0.08;
    tok.tilt_delta_db += 1.4;
    tok.prominence = (tok.prominence * 0.72).clamp(0.32, 0.72);
    if add_pre_pause {
        tok.pre_pause_ms = tok.pre_pause_ms.max(35.0);
    }
}

fn detect_parentheticals(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    // 1. Explicit `( ... )` or `— ... —` parenthetical spans.
    for i in 0..raw.len() {
        if raw[i].has(FLAG_IN_PARENS) || raw[i].has(FLAG_IN_DASHES) {
            let is_start =
                i == 0 || (!raw[i - 1].has(FLAG_IN_PARENS) && !raw[i - 1].has(FLAG_IN_DASHES));
            apply_parenthetical_style(&mut tokens[i], is_start && i > 0);
        }
    }

    // 2. Comma-enclosed short appositives/ages/interrupters and sentence-final ages after names.
    let mut c_start = 0usize;
    while c_start < raw.len() {
        let cid = raw[c_start].clause_id;
        let mut c_end = c_start + 1;
        while c_end < raw.len() && raw[c_end].clause_id == cid {
            c_end += 1;
        }
        let span_len = c_end - c_start;
        let prev_was_comma = c_start > 0 && raw[c_start - 1].trailing_punct == Some(',');
        let ends_comma = raw[c_end - 1].trailing_punct == Some(',');
        let ends_terminal = matches!(raw[c_end - 1].trailing_punct, Some('.' | '!'));

        if prev_was_comma && (1..=4).contains(&span_len) {
            let all_numbers = tokens[c_start..c_end]
                .iter()
                .all(|t| t.pos == PosTag::Number);
            let next_is_coord = raw
                .get(c_end)
                .is_some_and(|nx| matches!(nx.word.as_str(), "and" | "or"));
            let is_age_after_name = all_numbers
                && span_len <= 2
                && (ends_comma || ends_terminal)
                && (tokens[c_start - 1].pos == PosTag::ProperNoun
                    || (c_start >= 2
                        && matches!(
                            raw[c_start - 2].word.as_str(),
                            "i'm" | "am" | "named" | "called"
                        )));
            let is_mid_sentence_age = all_numbers
                && span_len <= 2
                && ends_comma
                && tokens[c_start - 1].pos != PosTag::Number
                && !next_is_coord;
            let is_comma_interrupter =
                ends_comma && is_parenthetical_interrupter(&raw[c_start..c_end]);
            let is_appositive_mod =
                ends_comma && is_appositive_parenthetical_span(raw, tokens, c_start, c_end);

            if is_age_after_name || is_mid_sentence_age || is_comma_interrupter || is_appositive_mod
            {
                for tok in &mut tokens[c_start..c_end] {
                    if tok.role == DiscourseRole::Normal {
                        apply_parenthetical_style(tok, false);
                    }
                }
            }
        }
        c_start = c_end;
    }
}

fn is_participle_word(w: &str) -> bool {
    w.len() >= 5 && (w.ends_with("ing") || w.ends_with("ed"))
}

fn is_adjectival_modifier(raw_tok: &RawToken, tok: &TokenAnalysis) -> bool {
    tok.pos == PosTag::Adjective || (tok.pos == PosTag::Verb && is_participle_word(&raw_tok.word))
}

fn clause_is_parallel_list_continuation(
    raw: &[RawToken],
    tokens: &[TokenAnalysis],
    start: usize,
    sentence_id: usize,
) -> bool {
    let mut cursor = start;
    for _ in 0..3 {
        if cursor >= raw.len() || raw[cursor].sentence_id != sentence_id {
            return false;
        }
        if matches!(raw[cursor].word.as_str(), "and" | "or") {
            return true;
        }
        let cid = raw[cursor].clause_id;
        let mut end = cursor + 1;
        while end < raw.len() && raw[end].clause_id == cid {
            end += 1;
        }
        let len = end - cursor;
        if !(1..=4).contains(&len) || raw[end - 1].trailing_punct != Some(',') {
            return false;
        }
        let starts_predicate = (cursor..end).any(|idx| {
            let pos = tokens[idx].pos;
            matches!(pos, PosTag::Auxiliary | PosTag::Modal)
                || (pos == PosTag::Verb
                    && !raw[idx].word.ends_with("ing")
                    && !(raw[idx].word.ends_with("ed") && idx + 1 == end))
        });
        if starts_predicate {
            return false;
        }
        cursor = end;
    }
    false
}

fn prev_clause_blocks_nominal_appositive(
    raw: &[RawToken],
    tokens: &[TokenAnalysis],
    c_start: usize,
) -> bool {
    let prev_cid = raw[c_start - 1].clause_id;
    let mut prev_start = c_start - 1;
    while prev_start > 0 && raw[prev_start - 1].clause_id == prev_cid {
        prev_start -= 1;
    }
    let first_pos = tokens[prev_start].pos;
    if matches!(first_pos, PosTag::Conjunction | PosTag::WhWord) {
        return true;
    }
    if first_pos == PosTag::Preposition {
        let has_verb = tokens[prev_start..c_start]
            .iter()
            .any(|t| matches!(t.pos, PosTag::Verb | PosTag::Auxiliary | PosTag::Modal));
        return !has_verb;
    }
    false
}

fn is_appositive_parenthetical_span(
    raw: &[RawToken],
    tokens: &[TokenAnalysis],
    c_start: usize,
    c_end: usize,
) -> bool {
    let span_len = c_end - c_start;
    if !(2..=4).contains(&span_len)
        || c_start == 0
        || c_end >= raw.len()
        || raw[c_start - 1].sentence_id != raw[c_start].sentence_id
        || raw[c_end].sentence_id != raw[c_start].sentence_id
    {
        return false;
    }
    if clause_is_parallel_list_continuation(raw, tokens, c_end, raw[c_start].sentence_id) {
        return false;
    }

    let span_raw = &raw[c_start..c_end];
    let span_tok = &tokens[c_start..c_end];

    let is_coord_word = |w: &str| matches!(w, "and" | "or" | "yet");
    let is_adv_or_int = |p: PosTag| matches!(p, PosTag::Adverb | PosTag::Intensifier);

    // 1. Coordinated adjectival/adverbial modifier: `Adj + (and|or|yet) + Adj`
    //    (e.g., `, crisp and cold,`, `, dark and deep,`, `, warm yet sharp,`).
    let is_coord_mod = match span_len {
        3 => {
            is_coord_word(&span_raw[1].word)
                && ((is_adjectival_modifier(&span_raw[0], &span_tok[0])
                    && is_adjectival_modifier(&span_raw[2], &span_tok[2]))
                    || (is_adv_or_int(span_tok[0].pos) && is_adv_or_int(span_tok[2].pos)))
        }
        4 => {
            (is_adv_or_int(span_tok[0].pos)
                && is_adjectival_modifier(&span_raw[1], &span_tok[1])
                && is_coord_word(&span_raw[2].word)
                && is_adjectival_modifier(&span_raw[3], &span_tok[3]))
                || (is_adjectival_modifier(&span_raw[0], &span_tok[0])
                    && is_coord_word(&span_raw[1].word)
                    && is_adv_or_int(span_tok[2].pos)
                    && is_adjectival_modifier(&span_raw[3], &span_tok[3]))
        }
        _ => false,
    };
    if is_coord_mod {
        return true;
    }

    // 2. Adverb + Adjective / Participle (`Adv + Adj` or `Adv + Verb(participle)`),
    //    e.g., `, strangely quiet,`, `, softly glowing,`.
    let is_adv_mod = match span_len {
        2 => is_adv_or_int(span_tok[0].pos) && is_adjectival_modifier(&span_raw[1], &span_tok[1]),
        3 => {
            is_adv_or_int(span_tok[0].pos)
                && is_adv_or_int(span_tok[1].pos)
                && is_adjectival_modifier(&span_raw[2], &span_tok[2])
        }
        _ => false,
    };
    if is_adv_mod {
        return true;
    }

    // 3. Nominal appositive `Det + Adj? + Noun` immediately after a Noun/ProperNoun,
    //    e.g., `"the river, a dark ribbon, flows"`.
    if matches!(tokens[c_start - 1].pos, PosTag::Noun | PosTag::ProperNoun)
        && !prev_clause_blocks_nominal_appositive(raw, tokens, c_start)
        && span_tok[0].pos == PosTag::Determiner
        && matches!(
            span_tok[span_len - 1].pos,
            PosTag::Noun | PosTag::ProperNoun
        )
    {
        return (1..(span_len - 1)).all(|k| {
            is_adjectival_modifier(&span_raw[k], &span_tok[k])
                || matches!(
                    span_tok[k].pos,
                    PosTag::Noun | PosTag::Adverb | PosTag::Number
                )
        });
    }

    false
}

/// Inserts a natural rhetorical breath beat and fresh-clause lift when a single trailing
/// em-dash opens a new clause (e.g., `"— carrying every little ripple..."`).
fn apply_em_dash_clause_breaks(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    for i in 0..raw.len() {
        let prev_in_dashes = i.checked_sub(1).is_some_and(|p| raw[p].has(FLAG_IN_DASHES));
        if raw[i].has(FLAG_DASH_BEFORE)
            && !raw[i].has(FLAG_IN_DASHES)
            && !raw[i].has(FLAG_IN_PARENS)
            && !prev_in_dashes
        {
            tokens[i].pre_pause_ms = tokens[i].pre_pause_ms.max(85.0);
            tokens[i].pitch_bias_st += 0.25;
            tokens[i].rate_mult = (tokens[i].rate_mult * 0.97).clamp(0.78, 1.25);
        }
    }
}

fn is_parenthetical_interrupter(span: &[RawToken]) -> bool {
    match span.len() {
        1 => matches!(
            span[0].word.as_str(),
            "dear"
                | "however"
                | "though"
                | "perhaps"
                | "maybe"
                | "indeed"
                | "please"
                | "frankly"
                | "naturally"
        ),
        2 => matches!(
            (span[0].word.as_str(), span[1].word.as_str()),
            ("in", "fact" | "short")
                | ("of", "course")
                | ("you", "know")
                | ("i", "think" | "mean")
                | ("for", "example")
                | ("after", "all")
                | ("to", "me")
        ),
        3 => matches!(
            (
                span[0].word.as_str(),
                span[1].word.as_str(),
                span[2].word.as_str()
            ),
            ("by", "the", "way") | ("as", "a", "rule") | ("to", "be", "fair")
        ),
        _ => false,
    }
}

fn detect_tag_questions(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut c_start = 0usize;
    while c_start < raw.len() {
        let cid = raw[c_start].clause_id;
        let mut c_end = c_start + 1;
        while c_end < raw.len() && raw[c_end].clause_id == cid {
            c_end += 1;
        }
        let span_len = c_end - c_start;
        let prev_comma = c_start > 0 && raw[c_start - 1].trailing_punct == Some(',');
        let ends_q = raw[c_end - 1].trailing_punct == Some('?');
        if prev_comma
            && ends_q
            && (1..=3).contains(&span_len)
            && is_tag_question_span(&raw[c_start..c_end], &tokens[c_start..c_end])
        {
            for tok in &mut tokens[c_start..c_end] {
                tok.role = DiscourseRole::TagQuestion;
                tok.pitch_bias_st += 1.25;
                tok.prominence = tok.prominence.max(0.90);
            }
        }
        c_start = c_end;
    }
}

fn is_tag_question_span(raw_span: &[RawToken], tok_span: &[TokenAnalysis]) -> bool {
    match raw_span.len() {
        1 => matches!(
            raw_span[0].word.as_str(),
            "right" | "okay" | "ok" | "yeah" | "huh" | "eh" | "true" | "sure" | "yes" | "no"
        ),
        2 => {
            let first_aux = matches!(
                tok_span[0].pos,
                PosTag::Auxiliary | PosTag::Modal | PosTag::Negation
            );
            let second_pron = tok_span[1].pos == PosTag::Pronoun || raw_span[1].word == "there";
            first_aux && second_pron
        }
        3 => {
            matches!(tok_span[0].pos, PosTag::Auxiliary | PosTag::Modal)
                && tok_span[1].pos == PosTag::Pronoun
                && raw_span[2].word == "not"
        }
        _ => false,
    }
}

fn detect_vocatives(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut c_start = 0usize;
    while c_start < raw.len() {
        let cid = raw[c_start].clause_id;
        let mut c_end = c_start + 1;
        while c_end < raw.len() && raw[c_end].clause_id == cid {
            c_end += 1;
        }
        let span_len = c_end - c_start;
        let is_sent_open = raw[c_start].has(FLAG_SENTENCE_START);
        let ends_boundary = matches!(raw[c_end - 1].trailing_punct, Some(',' | '!' | '.'));
        if is_sent_open
            && ends_boundary
            && (1..=3).contains(&span_len)
            && is_vocative_greeting(&raw[c_start..c_end], &tokens[c_start..c_end])
        {
            for tok in &mut tokens[c_start..c_end] {
                tok.role = DiscourseRole::Vocative;
                tok.pitch_bias_st += 0.65;
                tok.prominence = tok.prominence.max(0.88);
                tok.effort_delta += 0.03;
                tok.tilt_delta_db -= 0.4;
            }
        }
        c_start = c_end;
    }
}

fn is_vocative_greeting(raw_span: &[RawToken], tok_span: &[TokenAnalysis]) -> bool {
    let w0 = raw_span[0].word.as_str();
    match raw_span.len() {
        1 => matches!(w0, "hi" | "hey" | "hello" | "welcome" | "greetings"),
        2 => {
            let w1 = raw_span[1].word.as_str();
            matches!(
                (w0, w1),
                ("good", "morning" | "evening" | "afternoon" | "night")
                    | ("welcome", "back" | "home")
                    | (
                        "hello" | "hi" | "hey",
                        "dear" | "there" | "everyone" | "folks" | "all"
                    )
            ) || (matches!(w0, "hello" | "hi" | "hey" | "dear")
                && tok_span[1].pos == PosTag::ProperNoun)
        }
        3 => {
            matches!(
                (w0, raw_span[1].word.as_str()),
                ("good", "morning" | "evening" | "afternoon") | ("welcome", "back")
            ) && (tok_span[2].pos == PosTag::ProperNoun
                || matches!(raw_span[2].word.as_str(), "everyone" | "folks" | "dear"))
        }
        _ => false,
    }
}

fn detect_lists(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let n = raw.len();
    for conj_idx in 2..n.saturating_sub(1) {
        if !matches!(raw[conj_idx].word.as_str(), "and" | "or") {
            continue;
        }
        let sent = raw[conj_idx].sentence_id;
        if raw[conj_idx - 1].sentence_id != sent || raw[conj_idx + 1].sentence_id != sent {
            continue;
        }
        // Locate final list item after `and` / `or` within the same clause (1..=4 tokens).
        let final_start = conj_idx + 1;
        let final_cid = raw[final_start].clause_id;
        let mut final_end = final_start + 1;
        while final_end < n && raw[final_end].clause_id == final_cid {
            final_end += 1;
        }
        let final_len = final_end - final_start;
        if !(1..=4).contains(&final_len) {
            continue;
        }
        if !tokens[final_start..final_end]
            .iter()
            .any(|t| is_content_pos(t.pos))
        {
            continue;
        }
        if matches!(
            tokens[final_start].pos,
            PosTag::Pronoun | PosTag::DiscourseMarker
        ) || tokens[final_start].role != DiscourseRole::Normal
        {
            continue;
        }

        // Collect preceding comma-separated items (supporting Oxford `A, B, and C` and `A, B and C`).
        let final_has_verb = tokens[final_start..final_end]
            .iter()
            .any(|t| t.pos == PosTag::Verb);
        let items = collect_preceding_list_items(raw, tokens, conj_idx, final_has_verb);
        if items.len() < 2 {
            continue;
        }

        // Escalating tricolon / multi-item coordinate list progression: item 1 -> item 2 -> ...
        // builds rising focus and continuation lift, followed by a subtle rhythmic lift on the
        // coordinating conjunction and a decisive nuclear peak on the closing item C.
        for (item_num, &(s, e)) in items.iter().enumerate() {
            let step = item_num as f32;
            let lift = (1.26 + 0.26 * step).clamp(1.25, 1.78);
            let item_prom = (0.96 + 0.09 * step).clamp(0.96, 1.14);
            let item_effort = (0.01 + 0.02 * step).min(0.05);
            for tok in &mut tokens[s..e] {
                if is_content_pos(tok.pos) && tok.role == DiscourseRole::Normal {
                    tok.role = DiscourseRole::ListItem;
                    tok.pitch_bias_st += lift;
                    tok.prominence = tok.prominence.max(item_prom);
                    tok.effort_delta += item_effort;
                    if item_num >= 1 {
                        tok.rate_mult = (tok.rate_mult * 0.98).clamp(0.78, 1.25);
                    }
                }
            }
        }
        tokens[conj_idx].pitch_bias_st += 0.35;
        tokens[conj_idx].rate_mult = (tokens[conj_idx].rate_mult * 0.96).clamp(0.78, 1.25);
        if raw[conj_idx - 1].trailing_punct != Some(',') {
            tokens[conj_idx].pre_pause_ms = tokens[conj_idx].pre_pause_ms.max(35.0);
        }

        let final_head = (final_start..final_end)
            .rev()
            .find(|&idx| is_content_pos(tokens[idx].pos));
        for tok in &mut tokens[final_start..final_end] {
            if is_content_pos(tok.pos) && tok.role == DiscourseRole::Normal {
                tok.role = DiscourseRole::ListFinal;
            }
        }
        if let Some(head_idx) = final_head {
            tokens[head_idx].role = DiscourseRole::ListFinal;
            tokens[head_idx].is_nuclear_focus = true;
            tokens[head_idx].prominence = tokens[head_idx].prominence.max(1.22);
            tokens[head_idx].effort_delta += 0.05;
            tokens[head_idx].pitch_bias_st -= 0.45;
        }
    }
}

fn collect_preceding_list_items(
    raw: &[RawToken],
    tokens: &[TokenAnalysis],
    conj_idx: usize,
    final_has_verb: bool,
) -> Vec<(usize, usize)> {
    let sent = raw[conj_idx].sentence_id;
    let has_oxford_comma = raw[conj_idx - 1].trailing_punct == Some(',');
    let mut items_rev: Vec<(usize, usize)> = Vec::new();
    let mut cursor = conj_idx;

    // Walk backward across short comma-delimited middle items (`B`, `C`, ...).
    while cursor > 0 && raw[cursor - 1].sentence_id == sent {
        let item_end = cursor;
        if items_rev.is_empty() && !has_oxford_comma {
            // Oxford-less `A, B and C`: item B starts at clause_start of `conj_idx - 1`.
            let cid = raw[item_end - 1].clause_id;
            let mut item_start = item_end - 1;
            while item_start > 0 && raw[item_start - 1].clause_id == cid {
                item_start -= 1;
            }
            if item_start == 0 || raw[item_start - 1].trailing_punct != Some(',') {
                return Vec::new();
            }
            let len = item_end - item_start;
            if !(1..=4).contains(&len)
                || tokens[item_start..item_end]
                    .iter()
                    .any(|t| t.role != DiscourseRole::Normal)
                || !tokens[item_start..item_end]
                    .iter()
                    .any(|t| is_content_pos(t.pos))
            {
                return Vec::new();
            }
            items_rev.push((item_start, item_end));
            cursor = item_start;
            continue;
        }

        if raw[item_end - 1].trailing_punct != Some(',') {
            break;
        }
        let cid = raw[item_end - 1].clause_id;
        let mut clause_start = item_end - 1;
        while clause_start > 0 && raw[clause_start - 1].clause_id == cid {
            clause_start -= 1;
        }

        let preceded_by_comma = clause_start > 0
            && raw[clause_start - 1].trailing_punct == Some(',')
            && tokens[clause_start - 1].role != DiscourseRole::Parenthetical;
        let next_has_verb = items_rev.last().map_or(final_has_verb, |&(ns, ne)| {
            tokens[ns..ne].iter().any(|t| t.pos == PosTag::Verb)
        });
        let has_intro_predicate = !next_has_verb
            && (clause_start..item_end).any(|idx| {
                let pos = tokens[idx].pos;
                matches!(pos, PosTag::Auxiliary | PosTag::Modal)
                    || (pos == PosTag::Verb
                        && !raw[idx].word.ends_with("ing")
                        && !(raw[idx].word.ends_with("ed") && idx + 1 == item_end))
            });
        let span_len = item_end - clause_start;

        if preceded_by_comma && !has_intro_predicate && (1..=4).contains(&span_len) {
            if tokens[clause_start..item_end]
                .iter()
                .any(|t| t.role != DiscourseRole::Normal)
                || !tokens[clause_start..item_end]
                    .iter()
                    .any(|t| is_content_pos(t.pos))
            {
                return Vec::new();
            }
            items_rev.push((clause_start, item_end));
            cursor = clause_start;
        } else {
            // Introductory clause ending in `,`: extract the trailing parallel item phrase.
            if let Some(first_span) = extract_first_list_item(
                raw,
                tokens,
                clause_start,
                item_end,
                items_rev.last().copied(),
            ) {
                items_rev.push(first_span);
            }
            break;
        }
    }

    items_rev.reverse();
    items_rev
}

fn extract_first_list_item(
    raw: &[RawToken],
    tokens: &[TokenAnalysis],
    clause_start: usize,
    clause_end: usize,
    next_item: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    let last_idx = clause_end.checked_sub(1)?;
    if tokens[last_idx].role != DiscourseRole::Normal || !is_content_pos(tokens[last_idx].pos) {
        return None;
    }
    let next_is_verb =
        next_item.is_some_and(|(ns, ne)| tokens[ns..ne].iter().any(|t| t.pos == PosTag::Verb));

    let mut start = last_idx;
    while start > clause_start && (clause_end - start) < 4 {
        let prev = start - 1;
        let keep = raw[start].has(FLAG_HYPHEN_PREV)
            || matches!(
                tokens[prev].pos,
                PosTag::Adjective | PosTag::Noun | PosTag::ProperNoun | PosTag::Number
            )
            || (next_is_verb && tokens[prev].pos == PosTag::Verb);
        if !keep || tokens[prev].role != DiscourseRole::Normal {
            break;
        }
        start = prev;
    }
    Some((start, clause_end))
}

fn detect_compounds(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut i = 0usize;
    while i + 1 < raw.len() {
        let same_clause = raw[i].clause_id == raw[i + 1].clause_id;
        let both_normal =
            tokens[i].role == DiscourseRole::Normal && tokens[i + 1].role == DiscourseRole::Normal;
        if same_clause && both_normal {
            let known = KNOWN_COMPOUNDS
                .binary_search(&(raw[i].word.as_str(), raw[i + 1].word.as_str()))
                .is_ok();
            let noun_noun = tokens[i].pos == PosTag::Noun && tokens[i + 1].pos == PosTag::Noun;
            if known || noun_noun {
                tokens[i].role = DiscourseRole::CompoundHead;
                tokens[i].prominence = (tokens[i].prominence + 0.18).min(1.45);
                tokens[i + 1].role = DiscourseRole::CompoundTail;
                tokens[i + 1].prominence = (tokens[i + 1].prominence - 0.14).max(0.42);
                i += 2;
                continue;
            }
        }
        i += 1;
    }
}

fn detect_phrasal_verbs(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let n = raw.len();
    for i in 0..n.saturating_sub(1) {
        if tokens[i].pos != PosTag::Verb && !is_phrasal_participle(raw[i].word.as_str()) {
            continue;
        }
        // Idiomatic `"let go"` and split `"let <1..=2 words> go"`.
        if raw[i].word == "let" {
            for gap in 1..=3 {
                if i + gap < n
                    && raw[i + gap].clause_id == raw[i].clause_id
                    && raw[i + gap].word == "go"
                {
                    mark_phrasal_pair(tokens, i, i + gap);
                    break;
                }
            }
            continue;
        }

        if raw[i + 1].clause_id != raw[i].clause_id {
            continue;
        }
        let particle = raw[i + 1].word.as_str();
        if !is_phrasal_particle(particle) {
            continue;
        }
        let next_is_np = i + 2 < n
            && raw[i + 2].clause_id == raw[i + 1].clause_id
            && matches!(
                tokens[i + 2].pos,
                PosTag::Determiner | PosTag::Noun | PosTag::ProperNoun
            );
        let locative_ambiguous = matches!(particle, "in" | "on" | "through")
            && next_is_np
            && !is_known_phrasal_pair(raw[i].word.as_str(), particle);
        if locative_ambiguous {
            continue;
        }
        mark_phrasal_pair(tokens, i, i + 1);
    }
}

fn mark_phrasal_pair(tokens: &mut [TokenAnalysis], verb_idx: usize, part_idx: usize) {
    if tokens[verb_idx].role == DiscourseRole::Normal {
        tokens[verb_idx].role = DiscourseRole::PhrasalVerbHead;
    }
    if tokens[part_idx].role == DiscourseRole::Normal {
        tokens[part_idx].role = DiscourseRole::PhrasalParticle;
    }
    let lifted = tokens[verb_idx].prominence.max(0.76) + 0.22;
    tokens[part_idx].prominence = tokens[part_idx].prominence.max(lifted).min(1.42);
}

fn is_phrasal_particle(w: &str) -> bool {
    matches!(
        w,
        "back"
            | "in"
            | "out"
            | "up"
            | "down"
            | "off"
            | "on"
            | "away"
            | "over"
            | "through"
            | "around"
    )
}

fn is_phrasal_participle(w: &str) -> bool {
    matches!(
        w,
        "stuffed"
            | "fed"
            | "tied"
            | "worn"
            | "wound"
            | "wrapped"
            | "caught"
            | "hung"
            | "locked"
            | "shut"
            | "dried"
            | "warmed"
            | "cooled"
            | "broken"
            | "burned"
            | "burnt"
            | "washed"
    )
}

fn is_known_phrasal_pair(verb: &str, particle: &str) -> bool {
    matches!(
        (verb, particle),
        (
            "jump" | "come" | "step" | "dive" | "tune" | "check" | "give",
            "in"
        ) | (
            "hold" | "hang" | "carry" | "move" | "keep" | "turn" | "put" | "go",
            "on"
        ) | (
            "pass" | "follow" | "break" | "pull" | "push" | "go" | "get",
            "through"
        )
    )
}

fn detect_contrast_pivots(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let n = raw.len();
    for i in 1..n {
        if tokens[i].role == DiscourseRole::Parenthetical {
            continue;
        }
        let w = raw[i].word.as_str();
        let is_pivot = matches!(
            w,
            "but"
                | "yet"
                | "however"
                | "instead"
                | "though"
                | "although"
                | "whereas"
                | "rather"
                | "otherwise"
                | "without"
        ) || (w == "still" && raw[i].has(FLAG_CLAUSE_START));
        if !is_pivot {
            continue;
        }

        tokens[i].role = DiscourseRole::ContrastPivot;
        tokens[i].is_contrast_pivot = true;
        tokens[i].prominence = tokens[i].prominence.max(0.75);

        if !raw[i].has(FLAG_CLAUSE_START) {
            let pause = if matches!(w, "but" | "yet" | "however" | "instead" | "whereas") {
                48.0
            } else {
                38.0
            };
            tokens[i].pre_pause_ms = tokens[i].pre_pause_ms.max(pause);
        }

        // Elevate the next primary content word in the same sentence as `ContrastTarget`.
        let sent = raw[i].sentence_id;
        for j in (i + 1)..n {
            if raw[j].sentence_id != sent {
                break;
            }
            if tokens[j].role == DiscourseRole::Parenthetical {
                continue;
            }
            if is_content_pos(tokens[j].pos) && !matches!(tokens[j].pos, PosTag::Adverb) {
                tokens[j].role = DiscourseRole::ContrastTarget;
                tokens[j].is_nuclear_focus = true;
                tokens[j].prominence = tokens[j].prominence.max(1.28);
                tokens[j].pitch_bias_st += 0.95;
                tokens[j].rate_mult = (tokens[j].rate_mult * 0.93).clamp(0.78, 1.25);
                break;
            }
        }
    }
}

fn detect_negation_and_intensifier_focus(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let n = raw.len();
    for i in 0..n {
        if matches!(
            tokens[i].role,
            DiscourseRole::Parenthetical | DiscourseRole::TagQuestion
        ) {
            continue;
        }
        if raw[i].has(FLAG_ALL_CAPS) {
            tokens[i].is_nuclear_focus = true;
            tokens[i].prominence = tokens[i].prominence.max(1.32);
            tokens[i].pitch_bias_st += 0.80;
            tokens[i].effort_delta += 0.08;
            if tokens[i].role == DiscourseRole::Normal {
                tokens[i].role = DiscourseRole::ContentFocus;
            }
            continue;
        }

        let is_focus_neg = tokens[i].pos == PosTag::Negation && raw[i].word != "without";
        let is_focus_int = tokens[i].pos == PosTag::Intensifier
            && matches!(
                raw[i].word.as_str(),
                "only"
                    | "actually"
                    | "really"
                    | "truly"
                    | "purely"
                    | "honestly"
                    | "completely"
                    | "every"
                    | "all"
                    | "dare"
                    | "utterly"
                    | "totally"
                    | "entirely"
                    | "literally"
                    | "always"
            );
        if !is_focus_neg && !is_focus_int {
            continue;
        }

        tokens[i].prominence = tokens[i].prominence.max(1.24);
        tokens[i].is_nuclear_focus = true;
        if tokens[i].role == DiscourseRole::Normal {
            tokens[i].role = DiscourseRole::ContentFocus;
        }

        // Also elevate the immediately following content head in the same clause.
        let cid = raw[i].clause_id;
        for j in (i + 1)..=(i + 2).min(n.saturating_sub(1)) {
            if raw[j].clause_id != cid {
                break;
            }
            if is_content_pos(tokens[j].pos) {
                tokens[j].prominence = (tokens[j].prominence + 0.14).clamp(1.12, 1.42);
                tokens[j].is_nuclear_focus = true;
                if tokens[j].role == DiscourseRole::Normal {
                    tokens[j].role = DiscourseRole::ContentFocus;
                }
                break;
            }
        }
    }
}

fn antonym_lookup_key(word: &str) -> String {
    match word {
        "closed" => String::from("closed"),
        "silent" | "silenced" => String::from("silence"),
        "lived" | "living" | "lives" => String::from("live"),
        "died" | "dying" | "dies" => String::from("die"),
        "quietly" => String::from("quiet"),
        "loudly" => String::from("loud"),
        "softly" => String::from("soft"),
        "sharply" => String::from("sharp"),
        "slowly" => String::from("slow"),
        "warmly" => String::from("warm"),
        "coldly" => String::from("cold"),
        "brightly" => String::from("bright"),
        "darkly" => String::from("dark"),
        "spoken" | "spoke" | "speaking" | "speaks" => String::from("speak"),
        _ => stem_lemma(word),
    }
}

fn are_antonyms(a: &str, b: &str) -> bool {
    ANTONYM_PAIRS
        .iter()
        .any(|&(x, y)| (a == x && b == y) || (a == y && b == x))
}

fn is_antonym_member(key: &str) -> bool {
    ANTONYM_PAIRS.iter().any(|&(x, y)| key == x || key == y)
}

fn is_unstressed_locative_prep(raw: &[RawToken], tokens: &[TokenAnalysis], idx: usize) -> bool {
    tokens[idx].pos == PosTag::Preposition
        && tokens[idx].role != DiscourseRole::PhrasalParticle
        && matches!(raw[idx].word.as_str(), "in" | "out" | "up" | "down")
        && raw.get(idx + 1).is_some_and(|nx| {
            nx.clause_id == raw[idx].clause_id
                && matches!(tokens[idx + 1].pos, PosTag::Determiner | PosTag::Pronoun)
        })
}

/// Detects contrastive antonym pairs across a passage (within the same or adjacent sentence)
/// and elevates contrastive focus cleanly on the second member of the pair.
fn detect_antonym_contrasts(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut prior_keys: Vec<(usize, String)> = Vec::new();
    for j in 0..raw.len() {
        let key_j = antonym_lookup_key(&raw[j].word);
        if !is_antonym_member(&key_j) || is_unstressed_locative_prep(raw, tokens, j) {
            continue;
        }
        let sid_j = raw[j].sentence_id;
        let has_prior_antonym = prior_keys
            .iter()
            .rev()
            .any(|(sid_i, key_i)| sid_j <= sid_i + 1 && are_antonyms(key_i, &key_j));

        if has_prior_antonym
            && !matches!(
                tokens[j].role,
                DiscourseRole::Parenthetical | DiscourseRole::TagQuestion | DiscourseRole::Vocative
            )
        {
            match tokens[j].role {
                DiscourseRole::ListItem => {
                    // Preserve list structure while adding a subtle contrastive lift.
                    tokens[j].prominence = (tokens[j].prominence + 0.05).min(1.14);
                    tokens[j].pitch_bias_st += 0.20;
                }
                DiscourseRole::ListFinal => {
                    tokens[j].is_nuclear_focus = true;
                    tokens[j].prominence = (tokens[j].prominence + 0.10).clamp(1.22, 1.45);
                }
                _ => {
                    if matches!(
                        tokens[j].role,
                        DiscourseRole::Normal | DiscourseRole::ContentFocus
                    ) {
                        tokens[j].role = DiscourseRole::ContrastTarget;
                    }
                    tokens[j].is_nuclear_focus = true;
                    tokens[j].prominence = (tokens[j].prominence + 0.22).clamp(1.22, 1.45);
                    tokens[j].pitch_bias_st += 0.80;
                    tokens[j].effort_delta += 0.05;
                    tokens[j].rate_mult = (tokens[j].rate_mult * 0.94).clamp(0.78, 1.25);
                }
            }
        }
        prior_keys.push((sid_j, key_j));
    }
}

fn apply_given_new_deaccenting(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut seen_lemmas: HashSet<String> = HashSet::new();
    for (raw_tok, tok) in raw.iter().zip(tokens.iter_mut()) {
        if !is_content_pos(tok.pos) || tok.pos == PosTag::Number {
            continue;
        }
        let lemma = stem_lemma(&raw_tok.word);
        if lemma.len() < 3 {
            continue;
        }
        let protected = tok.is_nuclear_focus
            || matches!(
                tok.role,
                DiscourseRole::ContrastTarget
                    | DiscourseRole::Parenthetical
                    | DiscourseRole::TagQuestion
                    | DiscourseRole::Vocative
                    | DiscourseRole::ListItem
                    | DiscourseRole::ListFinal
                    | DiscourseRole::PhrasalParticle
            );
        if !seen_lemmas.insert(lemma) {
            tok.is_given_info = true;
            if !protected {
                tok.role = DiscourseRole::GivenDeaccented;
                tok.prominence = (tok.prominence - 0.14)
                    .min(tok.prominence * 0.68)
                    .clamp(0.22, 0.72);
                tok.rate_mult = (tok.rate_mult * 1.04).clamp(0.78, 1.25);
            }
        }
    }
}

fn trim_doubled_consonant(stem: &str) -> &str {
    let bytes = stem.as_bytes();
    if bytes.len() >= 4 {
        let last = bytes[bytes.len() - 1];
        let prev = bytes[bytes.len() - 2];
        if last == prev && !matches!(last, b'l' | b's' | b'z' | b'a' | b'e' | b'i' | b'o' | b'u') {
            return &stem[..bytes.len() - 1];
        }
    }
    stem
}

fn stem_lemma(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_string();
    }
    if let Some(stem) = word.strip_suffix("ies")
        && stem.len() >= 2
    {
        return format!("{stem}y");
    }
    if let Some(stem) = word.strip_suffix("ing")
        && stem.len() >= 3
        && !NON_VERB_ING.contains(&word)
        && !matches!(
            word,
            "bring"
                | "cling"
                | "fling"
                | "king"
                | "ring"
                | "sing"
                | "sling"
                | "sting"
                | "swing"
                | "wing"
                | "wring"
        )
    {
        return trim_doubled_consonant(stem).to_string();
    }
    if let Some(stem) = word.strip_suffix("ed")
        && stem.len() >= 3
        && !matches!(
            word,
            "bleed"
                | "breed"
                | "creed"
                | "feed"
                | "hundred"
                | "need"
                | "sacred"
                | "seed"
                | "shed"
                | "sled"
                | "speed"
                | "steed"
                | "weed"
        )
    {
        return trim_doubled_consonant(stem).to_string();
    }
    if let Some(stem) = word.strip_suffix("es")
        && stem.len() >= 3
        && (stem.ends_with("ch")
            || stem.ends_with("sh")
            || stem.ends_with('x')
            || stem.ends_with('z')
            || stem.ends_with('s'))
    {
        return stem.to_string();
    }
    if let Some(stem) = word.strip_suffix('s')
        && stem.len() >= 3
        && !stem.ends_with('s')
        && !matches!(
            word,
            "this" | "physics" | "news" | "lens" | "focus" | "plus" | "thus"
        )
    {
        return stem.to_string();
    }
    word.to_string()
}

fn ensure_clause_nuclear_focus(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut s_start = 0usize;
    while s_start < raw.len() {
        let sid = raw[s_start].sentence_id;
        let mut s_end = s_start + 1;
        while s_end < raw.len() && raw[s_end].sentence_id == sid {
            s_end += 1;
        }
        let has_focus = tokens[s_start..s_end].iter().any(|t| t.is_nuclear_focus);
        if !has_focus {
            let candidate = (s_start..s_end).rev().find(|&i| {
                (is_content_pos(tokens[i].pos) || tokens[i].role == DiscourseRole::PhrasalParticle)
                    && !matches!(
                        tokens[i].role,
                        DiscourseRole::Parenthetical
                            | DiscourseRole::GivenDeaccented
                            | DiscourseRole::CompoundTail
                            | DiscourseRole::PhrasalVerbHead
                            | DiscourseRole::TagQuestion
                    )
            });
            if let Some(idx) = candidate {
                tokens[idx].is_nuclear_focus = true;
                tokens[idx].prominence = tokens[idx].prominence.max(1.10);
                if tokens[idx].role == DiscourseRole::Normal {
                    tokens[idx].role = DiscourseRole::ContentFocus;
                }
            }
        }
        // Boost newly introduced focal content words (`!is_given_info`) across multi-word discourse
        // without altering isolated single-word lexical stress calibration probes.
        if raw.len() >= 4 {
            for tok in &mut tokens[s_start..s_end] {
                if tok.is_nuclear_focus
                    && !tok.is_given_info
                    && is_content_pos(tok.pos)
                    && !matches!(
                        tok.role,
                        DiscourseRole::Parenthetical | DiscourseRole::ContrastTarget
                    )
                {
                    tok.prominence = tok.prominence.max((tok.prominence + 0.06).min(1.24));
                }
            }
        }
        s_start = s_end;
    }
}

const fn is_closed_class_function_pos(pos: PosTag) -> bool {
    matches!(
        pos,
        PosTag::Determiner
            | PosTag::Preposition
            | PosTag::Conjunction
            | PosTag::Pronoun
            | PosTag::Auxiliary
            | PosTag::Modal
    )
}

const fn is_preexisting_anchor(tok: &TokenAnalysis) -> bool {
    tok.is_nuclear_focus
        || matches!(
            tok.role,
            DiscourseRole::ContrastTarget
                | DiscourseRole::ListItem
                | DiscourseRole::ListFinal
                | DiscourseRole::CompoundHead
                | DiscourseRole::PhrasalParticle
        )
}

const fn is_promotable_content(tok: &TokenAnalysis) -> bool {
    matches!(tok.role, DiscourseRole::Normal) && !tok.is_nuclear_focus && is_content_pos(tok.pos)
}

fn is_reducible_function_token(
    raw: &[RawToken],
    tokens: &[TokenAnalysis],
    c_start: usize,
    c_end: usize,
    idx: usize,
) -> bool {
    let tok = &tokens[idx];
    if tok.role != DiscourseRole::Normal || tok.is_nuclear_focus {
        return false;
    }
    if is_closed_class_function_pos(tok.pos) {
        return true;
    }
    if raw[idx].word == "just"
        && idx > c_start
        && matches!(
            tokens[idx - 1].pos,
            PosTag::Auxiliary | PosTag::Modal | PosTag::Pronoun
        )
    {
        return true;
    }
    tok.pos == PosTag::WhWord
        && !raw[idx].has(FLAG_CLAUSE_START)
        && raw[c_end - 1].trailing_punct != Some('?')
        && idx > c_start
        && tokens[idx - 1].pos == PosTag::Preposition
        && idx + 1 < c_end
        && tokens[idx + 1].pos == PosTag::Pronoun
}

fn reduce_function_word_runs(
    raw: &[RawToken],
    tokens: &mut [TokenAnalysis],
    c_start: usize,
    c_end: usize,
) {
    let mut i = c_start;
    while i < c_end {
        if !is_reducible_function_token(raw, tokens, c_start, c_end, i) {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < c_end && is_reducible_function_token(raw, tokens, c_start, c_end, i) {
            i += 1;
        }
        let run_len = i - run_start;
        if run_len >= 2 {
            let run_rate = if run_len >= 3 { 1.12 } else { 1.09 };
            for tok in &mut tokens[run_start..i] {
                let target_prom = match tok.pos {
                    PosTag::Determiner | PosTag::Preposition | PosTag::Conjunction => 0.18,
                    PosTag::Pronoun | PosTag::Auxiliary => 0.22,
                    _ => 0.26,
                };
                tok.prominence = tok.prominence.min(target_prom).clamp(0.18, 0.28);
                tok.rate_mult = (tok.rate_mult * run_rate).clamp(0.78, 1.25);
            }
        }
    }
}

fn select_clause_anchors(
    tokens: &[TokenAnalysis],
    content_indices: &[usize],
    c_end: usize,
) -> Vec<usize> {
    let max_anchors = if content_indices.len() >= 7 { 3 } else { 2 };
    let mut anchors: Vec<usize> = Vec::with_capacity(max_anchors.max(4));

    // 1. Pre-existing focal and syntactic/discourse anchors are always preserved.
    for (c_pos, &tok_idx) in content_indices.iter().enumerate() {
        if is_preexisting_anchor(&tokens[tok_idx]) {
            anchors.push(c_pos);
        }
    }

    let spaced = |c_pos: usize, existing: &[usize]| -> bool {
        existing.iter().all(|&a| a.abs_diff(c_pos) >= 2)
    };

    // 2. Clause-final noun head gets anchor priority when the clause tail lacks focus
    //    (e.g., `"stone"` in `"carrying ... over smooth dark stone."`).
    if let Some(last_c) = content_indices.len().checked_sub(1)
        && anchors.len() < max_anchors
    {
        let last_tok = &tokens[content_indices[last_c]];
        if is_promotable_content(last_tok)
            && matches!(last_tok.pos, PosTag::Noun | PosTag::ProperNoun)
            && spaced(last_c, &anchors)
        {
            anchors.push(last_c);
        }
    }

    // 3. Earliest descriptive `Adj + Noun` phrase heads (e.g., `"quiet"` in `"quiet wind"`,
    //    `"blue"` in `"blue valley"`, `"human"` in `"simple human voice"`).
    for (c_pos, &tok_idx) in content_indices.iter().enumerate() {
        if anchors.len() >= max_anchors {
            break;
        }
        if is_promotable_content(&tokens[tok_idx])
            && tokens[tok_idx].pos == PosTag::Adjective
            && tok_idx + 1 < c_end
            && matches!(tokens[tok_idx + 1].pos, PosTag::Noun | PosTag::ProperNoun)
            && spaced(c_pos, &anchors)
        {
            anchors.push(c_pos);
        }
    }

    // 4. Stacked modifier `Adj + Adj + Noun` opening anchor when the final noun is already
    //    anchored (e.g., `"smooth"` in `"smooth dark stone"`).
    for (c_pos, &tok_idx) in content_indices.iter().enumerate() {
        if anchors.len() >= max_anchors {
            break;
        }
        if is_promotable_content(&tokens[tok_idx])
            && tokens[tok_idx].pos == PosTag::Adjective
            && tok_idx + 2 < c_end
            && tokens[tok_idx + 1].pos == PosTag::Adjective
            && matches!(tokens[tok_idx + 2].pos, PosTag::Noun | PosTag::ProperNoun)
            && spaced(c_pos, &anchors)
        {
            anchors.push(c_pos);
        }
    }

    // 5. Fallback for modifier-free clauses: opening imperative/subject head, then spaced nouns.
    if anchors.len() < max_anchors {
        for (c_pos, &tok_idx) in content_indices.iter().enumerate().take(2) {
            if is_promotable_content(&tokens[tok_idx])
                && matches!(
                    tokens[tok_idx].pos,
                    PosTag::Noun | PosTag::ProperNoun | PosTag::Verb
                )
                && spaced(c_pos, &anchors)
            {
                anchors.push(c_pos);
                break;
            }
        }
    }
    for (c_pos, &tok_idx) in content_indices.iter().enumerate() {
        if anchors.len() >= max_anchors {
            break;
        }
        if is_promotable_content(&tokens[tok_idx])
            && matches!(tokens[tok_idx].pos, PosTag::Noun | PosTag::ProperNoun)
            && spaced(c_pos, &anchors)
        {
            anchors.push(c_pos);
        }
    }

    anchors
}

/// Shapes long narrative clauses (`>= 5` normal content words) into 2–3 sweeping semantic
/// phrase anchors separated by smoothly subordinated melodic bridge words, and gently reduces
/// runs of `>= 2` consecutive closed-class function words.
fn shape_clause_anchor_hierarchy(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let mut c_start = 0usize;
    while c_start < raw.len() {
        let cid = raw[c_start].clause_id;
        let mut c_end = c_start + 1;
        while c_end < raw.len() && raw[c_end].clause_id == cid {
            c_end += 1;
        }

        reduce_function_word_runs(raw, tokens, c_start, c_end);

        let has_special_clause_role = tokens[c_start..c_end].iter().any(|t| {
            matches!(
                t.role,
                DiscourseRole::Parenthetical
                    | DiscourseRole::Vocative
                    | DiscourseRole::TagQuestion
                    | DiscourseRole::ListItem
                    | DiscourseRole::ListFinal
            )
        });
        let normal_content_count = tokens[c_start..c_end]
            .iter()
            .filter(|t| is_promotable_content(t))
            .count();

        if !has_special_clause_role && normal_content_count >= 5 {
            let content_indices: Vec<usize> = (c_start..c_end)
                .filter(|&i| {
                    is_content_pos(tokens[i].pos)
                        || tokens[i].role == DiscourseRole::PhrasalParticle
                })
                .collect();
            let anchors = select_clause_anchors(tokens, &content_indices, c_end);

            for (c_pos, &tok_idx) in content_indices.iter().enumerate() {
                if anchors.contains(&c_pos) {
                    if !is_preexisting_anchor(&tokens[tok_idx]) {
                        tokens[tok_idx].prominence =
                            (tokens[tok_idx].prominence + 0.24).clamp(1.02, 1.18);
                    } else if tokens[tok_idx].is_nuclear_focus {
                        tokens[tok_idx].prominence = tokens[tok_idx].prominence.max(1.10);
                    }
                    tokens[tok_idx].rate_mult =
                        (tokens[tok_idx].rate_mult * 0.94).clamp(0.78, 1.25);
                } else if is_promotable_content(&tokens[tok_idx]) {
                    tokens[tok_idx].prominence =
                        (tokens[tok_idx].prominence * 0.76).clamp(0.56, 0.70);
                    tokens[tok_idx].rate_mult =
                        (tokens[tok_idx].rate_mult * 1.04).clamp(0.78, 1.25);
                }
            }
        }

        c_start = c_end;
    }
}

// ---------------------------------------------------------------------------
// Stage 3: Zero-LLM Affective Lexicon, Sliding Smoothing & Acoustic Projection
// ---------------------------------------------------------------------------

fn lookup_affect_exact(word: &str) -> Option<AffectiveTone> {
    let idx = AFFECT_LEXICON
        .binary_search_by_key(&word, |&(w, _, _, _)| w)
        .ok()?;
    let (_, v, a, d) = AFFECT_LEXICON[idx];
    Some(AffectiveTone {
        valence: f32::from(v) / 100.0,
        arousal: f32::from(a) / 100.0,
        dominance: f32::from(d) / 100.0,
    })
}

fn lookup_affect(word: &str) -> Option<AffectiveTone> {
    if let Some(tone) = lookup_affect_exact(word) {
        return Some(tone);
    }
    let stem = stem_lemma(word);
    if stem != word
        && let Some(tone) = lookup_affect_exact(&stem)
    {
        return Some(tone);
    }
    if let Some(base) = word.strip_suffix("ly")
        && base.len() >= 3
        && let Some(tone) = lookup_affect_exact(base)
    {
        return Some(tone);
    }
    None
}

fn compute_clause_affect_means(
    raw: &[RawToken],
    raw_affects: &[Option<AffectiveTone>],
) -> Vec<AffectiveTone> {
    let mut means = vec![AffectiveTone::neutral(); raw.len()];
    let mut c_start = 0usize;
    while c_start < raw.len() {
        let cid = raw[c_start].clause_id;
        let mut c_end = c_start + 1;
        while c_end < raw.len() && raw[c_end].clause_id == cid {
            c_end += 1;
        }
        let mut sum_v = 0.0_f32;
        let mut sum_a = 0.0_f32;
        let mut sum_d = 0.0_f32;
        let mut count = 0_u16;
        for tone in raw_affects[c_start..c_end].iter().flatten() {
            sum_v += tone.valence;
            sum_a += tone.arousal;
            sum_d += tone.dominance;
            count = count.saturating_add(1);
        }
        if count > 0 {
            let inv = 1.0 / f32::from(count);
            let mean = AffectiveTone {
                valence: (sum_v * inv).clamp(-1.0, 1.0),
                arousal: (sum_a * inv).clamp(-1.0, 1.0),
                dominance: (sum_d * inv).clamp(-1.0, 1.0),
            };
            for slot in &mut means[c_start..c_end] {
                *slot = mean;
            }
        }
        c_start = c_end;
    }
    means
}

/// Computes normalized `[0.0, 1.0]` progress across each major clause ending in `'!'`
/// (bounded by sentence boundaries or `;`, `:`, `—`), returning `None` outside exclamations.
fn compute_exclamation_progress(raw: &[RawToken]) -> Vec<Option<f32>> {
    let n = raw.len();
    let mut progress = vec![None; n];
    let mut m_start = 0usize;
    while m_start < n {
        let sid = raw[m_start].sentence_id;
        let mut m_end = m_start + 1;
        while m_end < n && raw[m_end].sentence_id == sid {
            if matches!(raw[m_end - 1].trailing_punct, Some(';' | ':' | '\u{2014}')) {
                break;
            }
            m_end += 1;
        }
        if raw[m_end - 1].trailing_punct == Some('!') {
            let span = (m_end - m_start).saturating_sub(1);
            let denom = f32::from(u16::try_from(span.max(1)).unwrap_or(u16::MAX));
            for (offset, slot) in progress[m_start..m_end].iter_mut().enumerate() {
                let frac = if span == 0 {
                    1.0
                } else {
                    let num = f32::from(u16::try_from(offset).unwrap_or(u16::MAX));
                    (num / denom).clamp(0.0, 1.0)
                };
                *slot = Some(frac);
            }
        }
        m_start = m_end;
    }
    progress
}

fn apply_affective_acting(raw: &[RawToken], tokens: &mut [TokenAnalysis]) {
    let n = raw.len();
    let raw_affects: Vec<Option<AffectiveTone>> =
        raw.iter().map(|t| lookup_affect(&t.word)).collect();
    let clause_means = compute_clause_affect_means(raw, &raw_affects);
    let excl_progress = compute_exclamation_progress(raw);

    // 3-token clause-local sliding window smoothing blended with a 28% clause-wide
    // emotional register baseline so mood flows cohesively across full phrases.
    for i in 0..n {
        let cid = raw[i].clause_id;
        let center = raw_affects[i];
        let left = i
            .checked_sub(1)
            .filter(|&l| raw[l].clause_id == cid)
            .and_then(|l| raw_affects[l]);
        let right = (i + 1 < n && raw[i + 1].clause_id == cid)
            .then(|| raw_affects[i + 1])
            .flatten();

        let local = smooth_affect_window(center, left, right);
        let cm = clause_means[i];
        let smoothed = AffectiveTone {
            valence: (local.valence * 0.72 + cm.valence * 0.28).clamp(-1.0, 1.0),
            arousal: (local.arousal * 0.72 + cm.arousal * 0.28).clamp(-1.0, 1.0),
            dominance: (local.dominance * 0.72 + cm.dominance * 0.28).clamp(-1.0, 1.0),
        };
        tokens[i].affect = smoothed;

        let prom = tokens[i].prominence.clamp(0.0, 1.5);
        tokens[i].prominence = prom;

        let mut effort_add = smoothed.arousal * 0.14
            + smoothed.dominance * 0.06
            + (prom - 0.80).clamp(-0.40, 0.60) * 0.12;
        let larynx_add =
            smoothed.valence * 0.10 + smoothed.arousal * 0.07 - smoothed.dominance * 0.08;
        let mut twang_add =
            smoothed.arousal * 0.10 + smoothed.dominance * 0.06 + (prom - 0.85).max(0.0) * 0.10;
        let mut tilt_add =
            -smoothed.arousal * 2.2 - (prom - 0.90).max(0.0) * 1.8 - smoothed.dominance * 0.6;
        let mut pitch_add = 0.0_f32;

        if let Some(prog) = excl_progress[i]
            && (is_content_pos(tokens[i].pos) || tokens[i].role == DiscourseRole::PhrasalParticle)
            && !matches!(
                tokens[i].role,
                DiscourseRole::Parenthetical | DiscourseRole::Vocative
            )
        {
            effort_add += 0.05 + 0.04 * prog;
            tilt_add -= 0.60 + 0.50 * prog;
            twang_add += 0.04 + 0.04 * prog;
            pitch_add += 0.35 + 0.30 * prog;
        }

        tokens[i].effort_delta = (tokens[i].effort_delta + effort_add).clamp(-0.18, 0.25);
        tokens[i].larynx_delta = (tokens[i].larynx_delta + larynx_add).clamp(-0.22, 0.18);
        tokens[i].twang_delta = (tokens[i].twang_delta + twang_add).clamp(-0.10, 0.20);
        tokens[i].tilt_delta_db = (tokens[i].tilt_delta_db + tilt_add).clamp(-2.5, 4.0);

        let mut rate = tokens[i].rate_mult;
        if tokens[i].is_nuclear_focus && tokens[i].role != DiscourseRole::Parenthetical {
            rate *= 0.94;
        }
        if smoothed.arousal < -0.35 {
            rate *= 1.0 + smoothed.arousal * 0.09;
        } else if smoothed.arousal > 0.45 && !tokens[i].is_nuclear_focus {
            rate *= 1.0 + (smoothed.arousal - 0.45) * 0.12;
        }
        tokens[i].rate_mult = rate.clamp(0.78, 1.25);
        tokens[i].pitch_bias_st = (tokens[i].pitch_bias_st + pitch_add).clamp(-3.0, 3.0);
        tokens[i].pre_pause_ms = tokens[i].pre_pause_ms.clamp(0.0, 120.0);
    }
}

fn smooth_affect_window(
    center: Option<AffectiveTone>,
    left: Option<AffectiveTone>,
    right: Option<AffectiveTone>,
) -> AffectiveTone {
    let mut val = 0.0_f32;
    let mut aro = 0.0_f32;
    let mut dom = 0.0_f32;
    let mut weight = 0.0_f32;

    if let Some(c) = center {
        val += c.valence * 0.60;
        aro += c.arousal * 0.60;
        dom += c.dominance * 0.60;
        weight += 0.60;
    }
    if let Some(l) = left {
        let w = if center.is_some() { 0.20 } else { 0.35 };
        val += l.valence * w;
        aro += l.arousal * w;
        dom += l.dominance * w;
        weight += w;
    }
    if let Some(r) = right {
        let w = if center.is_some() { 0.20 } else { 0.35 };
        val += r.valence * w;
        aro += r.arousal * w;
        dom += r.dominance * w;
        weight += w;
    }

    if weight < 1e-4 {
        return AffectiveTone::neutral();
    }
    let norm = if center.is_some() { weight } else { 1.0 };
    AffectiveTone {
        valence: (val / norm).clamp(-1.0, 1.0),
        arousal: (aro / norm).clamp(-1.0, 1.0),
        dominance: (dom / norm).clamp(-1.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_tok<'a>(analysis: &'a DiscourseAnalysis, word: &str) -> &'a TokenAnalysis {
        analysis
            .tokens
            .iter()
            .find(|t| t.word == word)
            .unwrap_or_else(|| panic!("expected token `{word}` in {:?}", analysis.tokens))
    }

    #[test]
    fn static_tables_are_strictly_sorted_and_in_bounds() {
        for (name, slice) in [
            ("HETERONYMS", HETERONYMS),
            ("COMMON_VERBS", COMMON_VERBS),
            ("COMMON_ADJECTIVES", COMMON_ADJECTIVES),
        ] {
            for pair in slice.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "{name} out of order: `{}` >= `{}`",
                    pair[0],
                    pair[1]
                );
            }
        }
        for pair in KNOWN_COMPOUNDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "KNOWN_COMPOUNDS out of order: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
        for pair in AFFECT_LEXICON.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "AFFECT_LEXICON out of order: `{}` >= `{}`",
                pair[0].0,
                pair[1].0
            );
        }
        for &(word, v, a, d) in AFFECT_LEXICON {
            assert!(
                (-100..=100).contains(&v) && (-100..=100).contains(&a) && (-100..=100).contains(&d),
                "affect out of range for `{word}`: ({v}, {a}, {d})"
            );
        }
        assert!(AFFECT_LEXICON.len() >= 350);
    }

    #[test]
    fn strips_bracket_tags_without_shifting_word_indices() {
        let analysis =
            analyze_discourse("[emotion:warm]Hello [focus]world[/focus][pause:120ms] today!");
        let words: Vec<&str> = analysis.tokens.iter().map(|t| t.word.as_str()).collect();
        assert_eq!(words, vec!["hello", "world", "today"]);
        assert_eq!(
            analysis.token_for_index(1).map(|t| t.word.as_str()),
            Some("world")
        );
        assert!(analysis.token_for_index(9).is_none());
    }

    #[test]
    fn tags_pos_and_disambiguates_noun_verb_heteronyms() {
        let rec = analyze_discourse("We should record the record.");
        assert_eq!(rec.tokens[0].pos, PosTag::Pronoun);
        assert_eq!(rec.tokens[1].pos, PosTag::Modal);
        assert_eq!(rec.tokens[2].pos, PosTag::Verb);
        assert_eq!(rec.tokens[2].heteronym_stress_first, Some(false));
        assert_eq!(rec.tokens[3].pos, PosTag::Determiner);
        assert_eq!(rec.tokens[4].pos, PosTag::Noun);
        assert_eq!(rec.tokens[4].heteronym_stress_first, Some(true));

        let pres = analyze_discourse("Present a present in contrast.");
        assert_eq!(pres.tokens[0].pos, PosTag::Verb);
        assert_eq!(pres.tokens[0].heteronym_stress_first, Some(false));
        assert_eq!(pres.tokens[2].pos, PosTag::Noun);
        assert_eq!(pres.tokens[2].heteronym_stress_first, Some(true));
        assert_eq!(pres.tokens[4].pos, PosTag::Noun);
        assert_eq!(pres.tokens[4].heteronym_stress_first, Some(true));
    }

    #[test]
    fn elevates_compound_noun_heads_over_tails() {
        let analysis = analyze_discourse("The vocal tract needs zero neural networks.");
        let vocal = find_tok(&analysis, "vocal");
        let tract = find_tok(&analysis, "tract");
        assert_eq!(vocal.role, DiscourseRole::CompoundHead);
        assert_eq!(tract.role, DiscourseRole::CompoundTail);
        assert!(vocal.prominence > tract.prominence + 0.15);

        let neural = find_tok(&analysis, "neural");
        let networks = find_tok(&analysis, "networks");
        assert_eq!(neural.role, DiscourseRole::CompoundHead);
        assert_eq!(networks.role, DiscourseRole::CompoundTail);
        assert!(neural.prominence > networks.prominence + 0.15);
    }

    #[test]
    fn elevates_phrasal_verb_particles() {
        let analysis = analyze_discourse("Sit back, jump in, or walk away.");
        for (verb, part) in [("sit", "back"), ("jump", "in"), ("walk", "away")] {
            let v = find_tok(&analysis, verb);
            let p = find_tok(&analysis, part);
            assert_eq!(v.role, DiscourseRole::PhrasalVerbHead);
            assert_eq!(p.role, DiscourseRole::PhrasalParticle);
            assert!(
                p.prominence > v.prominence + 0.10,
                "particle `{part}` ({:.2}) must outrank `{verb}` ({:.2})",
                p.prominence,
                v.prominence
            );
        }

        let stuffed = analyze_discourse("My nose feels stuffed up.");
        assert_eq!(
            find_tok(&stuffed, "up").role,
            DiscourseRole::PhrasalParticle
        );
    }

    #[test]
    fn detects_contrast_pivots_and_targets() {
        let dramatic =
            analyze_discourse("I'd pay. But where's the guarantee you actually let my men go?");
        let but = find_tok(&dramatic, "but");
        assert_eq!(but.role, DiscourseRole::ContrastPivot);
        assert!(but.is_contrast_pivot);
        assert!(but.pre_pause_ms.abs() < 1e-3);

        let guarantee = find_tok(&dramatic, "guarantee");
        assert_eq!(guarantee.role, DiscourseRole::ContrastTarget);
        assert!(guarantee.is_nuclear_focus);
        assert!(guarantee.prominence >= 1.25);
        assert!(guarantee.pitch_bias_st >= 0.9);

        let actually = find_tok(&dramatic, "actually");
        assert!(actually.is_nuclear_focus);
        assert!(actually.prominence >= 1.22);

        // Mid-clause contrast without preceding punctuation inserts a subtle rhetorical pause.
        let mid = analyze_discourse("She tried hard but winter arrived early.");
        let mid_but = find_tok(&mid, "but");
        assert_eq!(mid_but.role, DiscourseRole::ContrastPivot);
        assert!((35.0..=55.0).contains(&mid_but.pre_pause_ms));
        assert_eq!(find_tok(&mid, "winter").role, DiscourseRole::ContrastTarget);
    }

    #[test]
    fn detects_list_intonation_items_and_final_fall() {
        let a = analyze_discourse("It sounds natural, warm, and easy.");
        let natural = find_tok(&a, "natural");
        let warm = find_tok(&a, "warm");
        let easy = find_tok(&a, "easy");
        assert_eq!(natural.role, DiscourseRole::ListItem);
        assert_eq!(warm.role, DiscourseRole::ListItem);
        assert_eq!(easy.role, DiscourseRole::ListFinal);
        assert!(natural.pitch_bias_st >= 1.2 && warm.pitch_bias_st >= 1.2);
        assert!(easy.is_nuclear_focus);
        assert!(easy.pitch_bias_st < warm.pitch_bias_st);

        let b = analyze_discourse("This runs on airflow, lungs, and vocal-fold physics.");
        assert_eq!(find_tok(&b, "airflow").role, DiscourseRole::ListItem);
        assert_eq!(find_tok(&b, "lungs").role, DiscourseRole::ListItem);
        let physics = find_tok(&b, "physics");
        assert_eq!(physics.role, DiscourseRole::ListFinal);
        assert!(physics.is_nuclear_focus);
    }

    #[test]
    fn drops_parenthetical_ages_appositives_and_asides() {
        let elena = analyze_discourse("I'm Elena, thirty.");
        let thirty = find_tok(&elena, "thirty");
        assert_eq!(thirty.pos, PosTag::Number);
        assert_eq!(thirty.role, DiscourseRole::Parenthetical);
        assert!(thirty.pitch_bias_st <= -1.4);
        assert!(thirty.rate_mult >= 1.05);
        assert!(thirty.tilt_delta_db > 0.5);

        let chloe = analyze_discourse("Hi! I'm Chloe, eighteen, and honestly, it feels easy.");
        assert_eq!(find_tok(&chloe, "hi").role, DiscourseRole::Vocative);
        assert_eq!(find_tok(&chloe, "chloe").pos, PosTag::ProperNoun);
        assert_eq!(
            find_tok(&chloe, "eighteen").role,
            DiscourseRole::Parenthetical
        );

        let age_hyph = analyze_discourse("I'm Marcus, twenty-one, from Boston.");
        assert_eq!(
            find_tok(&age_hyph, "twenty").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&age_hyph, "one").role,
            DiscourseRole::Parenthetical
        );

        let parens = analyze_discourse("The tract (purely physical) resonates.");
        assert_eq!(
            find_tok(&parens, "purely").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&parens, "physical").role,
            DiscourseRole::Parenthetical
        );

        let dashed = analyze_discourse("The signal — in fact — stays steady.");
        assert_eq!(find_tok(&dashed, "in").role, DiscourseRole::Parenthetical);
        assert_eq!(find_tok(&dashed, "fact").role, DiscourseRole::Parenthetical);
    }

    #[test]
    fn detects_tag_questions_and_vocatives() {
        let tag = analyze_discourse("Pure physics, zero neural networks, right?");
        let right = find_tok(&tag, "right");
        assert_eq!(right.role, DiscourseRole::TagQuestion);
        assert!(right.pitch_bias_st >= 1.0);

        let aux_tag = analyze_discourse("It feels warm, isn't it?");
        assert_eq!(find_tok(&aux_tag, "isn't").role, DiscourseRole::TagQuestion);
        assert_eq!(
            aux_tag.tokens.last().expect("tag pronoun").role,
            DiscourseRole::TagQuestion
        );

        let greet = analyze_discourse("Hello dear, good morning.");
        assert_eq!(find_tok(&greet, "hello").role, DiscourseRole::Vocative);
        assert_eq!(find_tok(&greet, "dear").role, DiscourseRole::Vocative);
    }

    #[test]
    fn deaccents_repeated_given_lemmas_across_sentences() {
        let analysis = analyze_discourse("I saw a dark raven. The raven flew into the garden.");
        let ravens: Vec<&TokenAnalysis> = analysis
            .tokens
            .iter()
            .filter(|t| t.word == "raven")
            .collect();
        assert_eq!(ravens.len(), 2);
        assert_ne!(ravens[0].role, DiscourseRole::GivenDeaccented);
        assert_eq!(ravens[1].role, DiscourseRole::GivenDeaccented);
        assert!(ravens[1].prominence < ravens[0].prominence * 0.80);
    }

    #[test]
    fn separates_calm_dark_from_wild_urgent_affective_acting() {
        let calm = analyze_discourse("In the quiet dark, listen softly.");
        let intense = analyze_discourse("Wild, bright, urgent, shout!");

        let mean = |xs: &[TokenAnalysis], f: fn(&TokenAnalysis) -> f32| -> f32 {
            xs.iter().map(f).sum::<f32>() / (xs.len().max(1) as f32)
        };

        let calm_arousal = mean(&calm.tokens, |t| t.affect.arousal);
        let intense_arousal = mean(&intense.tokens, |t| t.affect.arousal);
        assert!(
            calm_arousal < -0.20 && intense_arousal > 0.45,
            "expected low calm arousal ({calm_arousal:.2}) vs high intense arousal ({intense_arousal:.2})"
        );

        let calm_effort = mean(&calm.tokens, |t| t.effort_delta);
        let intense_effort = mean(&intense.tokens, |t| t.effort_delta);
        assert!(
            intense_effort > calm_effort + 0.12,
            "intense effort ({intense_effort:.3}) should exceed calm ({calm_effort:.3})"
        );

        let calm_tilt = mean(&calm.tokens, |t| t.tilt_delta_db);
        let intense_tilt = mean(&intense.tokens, |t| t.tilt_delta_db);
        assert!(
            calm_tilt > intense_tilt + 1.5,
            "calm speech should have softer positive tilt ({calm_tilt:.2}) vs crisp intense ({intense_tilt:.2})"
        );

        assert!(AffectiveTone::neutral().is_neutral());
        assert!(!find_tok(&intense, "shout").affect.is_neutral());
    }

    #[test]
    fn detects_appositive_parentheticals_without_hijacking_lists() {
        let sentence = analyze_discourse(
            "The air, crisp and cold, feels clear, warm, and steady — carrying every little ripple of water over smooth dark stone.",
        );
        assert_eq!(
            find_tok(&sentence, "crisp").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&sentence, "cold").role,
            DiscourseRole::Parenthetical
        );
        assert!(find_tok(&sentence, "crisp").pitch_bias_st <= -1.4);
        assert_eq!(find_tok(&sentence, "feels").role, DiscourseRole::Normal);
        assert_eq!(find_tok(&sentence, "clear").role, DiscourseRole::ListItem);
        assert_eq!(find_tok(&sentence, "warm").role, DiscourseRole::ListItem);
        assert_eq!(find_tok(&sentence, "steady").role, DiscourseRole::ListFinal);
        assert!(find_tok(&sentence, "steady").is_nuclear_focus);

        let adv_part = analyze_discourse(
            "The lantern, softly glowing, lit the hall, strangely quiet, until dawn.",
        );
        assert_eq!(
            find_tok(&adv_part, "softly").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&adv_part, "glowing").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&adv_part, "strangely").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&adv_part, "quiet").role,
            DiscourseRole::Parenthetical
        );

        let nominal = analyze_discourse("The river, a dark ribbon, flows toward the valley.");
        assert_eq!(
            find_tok(&nominal, "dark").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(
            find_tok(&nominal, "ribbon").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(find_tok(&nominal, "flows").role, DiscourseRole::Normal);

        // Ensure 3-item nominal lists are never misclassified as appositive parentheticals.
        let np_list = analyze_discourse("We saw the river, a dark ribbon, and the tall peak.");
        assert_ne!(
            find_tok(&np_list, "ribbon").role,
            DiscourseRole::Parenthetical
        );
        assert_eq!(find_tok(&np_list, "ribbon").role, DiscourseRole::ListItem);
        assert_eq!(find_tok(&np_list, "peak").role, DiscourseRole::ListFinal);
    }

    #[test]
    fn inserts_rhetorical_pre_pause_on_trailing_em_dash_clause() {
        let trailing = analyze_discourse(
            "The air feels clear, warm, and steady — carrying every little ripple of water.",
        );
        let carrying = find_tok(&trailing, "carrying");
        assert!(
            carrying.pre_pause_ms >= 80.0,
            "expected em-dash rhetorical pre_pause_ms >= 80 ms, got {:.1}",
            carrying.pre_pause_ms
        );
        assert!(carrying.pitch_bias_st >= 0.20);

        // Paired `— ... —` parentheticals keep their parenthetical role and do not add
        // a trailing-clause dash pause onto the following resumed main verb.
        let paired = analyze_discourse("The signal — in fact — stays steady.");
        assert_eq!(find_tok(&paired, "in").role, DiscourseRole::Parenthetical);
        assert!(find_tok(&paired, "stays").pre_pause_ms < 1.0);
    }

    #[test]
    fn blends_clause_wide_register_and_lifts_exclamation_climax() {
        let climax = analyze_discourse("You let the sound ring out bright, sharp, and alive!");
        let calm = analyze_discourse(
            "Usually, from one soft breath, and the subtle measure of how we speak.",
        );

        let mean = |xs: &[&TokenAnalysis], f: fn(&TokenAnalysis) -> f32| -> f32 {
            let count = f32::from(u16::try_from(xs.len().max(1)).unwrap_or(u16::MAX));
            xs.iter().copied().map(f).sum::<f32>() / count
        };

        let climax_tail: Vec<&TokenAnalysis> = climax
            .tokens
            .iter()
            .filter(|t| matches!(t.word.as_str(), "bright" | "sharp" | "and" | "alive"))
            .collect();
        let calm_span: Vec<&TokenAnalysis> = calm
            .tokens
            .iter()
            .filter(|t| {
                matches!(
                    t.word.as_str(),
                    "one" | "soft" | "breath" | "and" | "the" | "subtle" | "measure"
                )
            })
            .collect();

        let climax_effort = mean(&climax_tail, |t| t.effort_delta);
        let calm_effort = mean(&calm_span, |t| t.effort_delta);
        let climax_tilt = mean(&climax_tail, |t| t.tilt_delta_db);
        let calm_tilt = mean(&calm_span, |t| t.tilt_delta_db);

        assert!(
            climax_effort > calm_effort + 0.14,
            "exclamatory climax effort ({climax_effort:.3}) should strongly exceed calm clause ({calm_effort:.3})"
        );
        assert!(
            climax_tilt < calm_tilt - 1.8,
            "exclamatory climax tilt ({climax_tilt:.2} dB) should be crisper than calm clause ({calm_tilt:.2} dB)"
        );

        // Clause-wide baseline carries calm mood into non-adjacent words like `speak`.
        let speak = find_tok(&calm, "speak");
        assert!(
            speak.affect.arousal < -0.10,
            "expected clause-wide calm baseline to tint `speak`, got arousal={:.3}",
            speak.affect.arousal
        );

        // Studio benchmark sentence stays crisp and nearly neutral.
        let studio = analyze_discourse(
            "The clear studio signal moves across each syllable with natural balance and steady precision.",
        );
        let all_studio: Vec<&TokenAnalysis> = studio.tokens.iter().collect();
        let studio_effort = mean(&all_studio, |t| t.effort_delta);
        let studio_tilt = mean(&all_studio, |t| t.tilt_delta_db);
        assert!(
            studio_effort.abs() < 0.08 && studio_tilt.abs() < 0.8,
            "neutral studio sentence should stay balanced: effort={studio_effort:.3}, tilt={studio_tilt:.2} dB"
        );
    }

    #[test]
    fn shapes_long_narrative_clause_anchor_hierarchy_and_function_runs() {
        let long = analyze_discourse(
            "Listen closely to the quiet wind moving through the blue valley before the world wakes.",
        );
        let quiet = find_tok(&long, "quiet");
        let blue = find_tok(&long, "blue");
        let world = find_tok(&long, "world");
        let moving = find_tok(&long, "moving");

        // Primary semantic anchors bloom clearly above subordinated intermediate bridge words.
        assert!(
            quiet.prominence >= 0.95 && blue.prominence >= 0.95 && world.prominence >= 1.05,
            "expected phrase anchors >= 0.95: quiet={:.2}, blue={:.2}, world={:.2}",
            quiet.prominence,
            blue.prominence,
            world.prominence
        );
        assert!(
            quiet.rate_mult < 1.0
                && blue.rate_mult < 1.0
                && moving.rate_mult > blue.rate_mult + 0.05,
            "anchors should hold gentle poise while bridges glide brisker: quiet={:.3}, blue={:.3}, moving={:.3}",
            quiet.rate_mult,
            blue.rate_mult,
            moving.rate_mult
        );
        for word in ["closely", "wind", "moving", "valley"] {
            let bridge = find_tok(&long, word);
            assert!(
                (0.52..=0.72).contains(&bridge.prominence),
                "expected subordinated bridge `{word}` in 0.52..=0.72, got {:.2}",
                bridge.prominence
            );
            assert!(
                quiet.prominence > bridge.prominence + 0.22
                    && blue.prominence > bridge.prominence + 0.22,
                "anchors must clearly outrank bridge `{word}` ({:.2})",
                bridge.prominence
            );
        }

        // Consecutive function-word runs ("to the", "through the", "before the") reduce cleanly.
        for idx in [2_usize, 3, 7, 8, 11, 12] {
            let fn_tok = &long.tokens[idx];
            assert!(
                (0.18..=0.28).contains(&fn_tok.prominence) && fn_tok.rate_mult >= 1.05,
                "expected reduced function-word run token `{}`: prom={:.2}, rate={:.3}",
                fn_tok.word,
                fn_tok.prominence,
                fn_tok.rate_mult
            );
        }

        // Also verifies "is just", "simple" before "human voice", and "of how we" reduction.
        let hedge =
            analyze_discourse("You'd think a simple human voice is just air and vibration, right?");
        assert!(find_tok(&hedge, "human").prominence >= 0.95);
        assert!((0.52..=0.72).contains(&find_tok(&hedge, "simple").prominence));
        assert!((0.18..=0.28).contains(&find_tok(&hedge, "is").prominence));
        assert!((0.18..=0.28).contains(&find_tok(&hedge, "just").prominence));

        let smooth_tail = analyze_discourse(
            "Usually, from one soft breath, and the subtle measure of how we speak.",
        );
        for word in ["of", "how", "we"] {
            let tok = find_tok(&smooth_tail, word);
            assert!(
                (0.18..=0.28).contains(&tok.prominence) && tok.rate_mult >= 1.05,
                "expected reduced lead-in `{word}`: prom={:.2}, rate={:.3}",
                tok.prominence,
                tok.rate_mult
            );
        }

        // Short clauses (< 5 normal content words) stay untouched by anchor subordination.
        let short = analyze_discourse("The clear voice spoke slowly today.");
        assert!(find_tok(&short, "clear").prominence >= 0.78);
        assert!(find_tok(&short, "spoke").prominence >= 0.80);

        // Opening declarative greeting assigns strong nuclear prominence to "morning" above "good".
        let morning_script = analyze_discourse(
            "Good morning. Listen closely to the quiet wind moving through the blue valley before the world wakes.",
        );
        let good = find_tok(&morning_script, "good");
        let morning = find_tok(&morning_script, "morning");
        assert!(morning.is_nuclear_focus && morning.prominence >= 1.08);
        assert!(morning.prominence > good.prominence + 0.15);
        assert!((1.02..=1.18).contains(&find_tok(&morning_script, "quiet").prominence));
        assert!((1.02..=1.18).contains(&find_tok(&morning_script, "blue").prominence));
        assert!((0.56..=0.70).contains(&find_tok(&morning_script, "moving").prominence));
    }

    #[test]
    fn discourse_memory_tracks_given_vs_new_lemmas_across_inflections() {
        let passage = analyze_discourse(
            "The travelers reached a quiet valley. Soon the traveler crossed the valleys toward a bright lantern.",
        );
        let first_trav = find_tok(&passage, "travelers");
        let second_trav = find_tok(&passage, "traveler");
        let first_val = find_tok(&passage, "valley");
        let second_val = find_tok(&passage, "valleys");
        let lantern = find_tok(&passage, "lantern");

        assert!(!first_trav.is_given_info);
        assert!(second_trav.is_given_info);
        assert_eq!(second_trav.role, DiscourseRole::GivenDeaccented);
        assert!(second_trav.prominence <= first_trav.prominence - 0.14);

        assert!(!first_val.is_given_info);
        assert!(second_val.is_given_info);
        assert_eq!(second_val.role, DiscourseRole::GivenDeaccented);
        assert!(second_val.prominence < first_val.prominence - 0.20);

        // Newly introduced focal noun in the second sentence gets new-information boost.
        assert!(!lantern.is_given_info);
        assert!(lantern.is_nuclear_focus);
        assert!(lantern.prominence >= 1.16);
    }

    #[test]
    fn tricolon_lists_escalate_progression_and_peak_on_closing_item() {
        let steady = analyze_discourse("The voice feels clear, warm, and steady.");
        let clear = find_tok(&steady, "clear");
        let warm = find_tok(&steady, "warm");
        let and_tok = find_tok(&steady, "and");
        let closing = find_tok(&steady, "steady");

        assert_eq!(clear.role, DiscourseRole::ListItem);
        assert_eq!(warm.role, DiscourseRole::ListItem);
        assert_eq!(closing.role, DiscourseRole::ListFinal);
        assert!(
            clear.prominence < warm.prominence && warm.prominence < closing.prominence,
            "tricolon prominence must escalate: clear={:.2}, warm={:.2}, steady={:.2}",
            clear.prominence,
            warm.prominence,
            closing.prominence
        );
        assert!(
            warm.pitch_bias_st > clear.pitch_bias_st && closing.pitch_bias_st < warm.pitch_bias_st,
            "tricolon pitch must rise item1->item2 then close decisively: {:.2}, {:.2}, {:.2}",
            clear.pitch_bias_st,
            warm.pitch_bias_st,
            closing.pitch_bias_st
        );
        assert!(and_tok.pitch_bias_st >= 0.30);

        let alive = analyze_discourse("You let the sound ring out bright, sharp, and alive!");
        let bright = find_tok(&alive, "bright");
        let sharp = find_tok(&alive, "sharp");
        let climax = find_tok(&alive, "alive");
        assert!(bright.prominence < sharp.prominence && sharp.prominence < climax.prominence);
        assert!(climax.is_nuclear_focus);
    }

    #[test]
    fn detects_contrastive_antonym_pairs_and_boosts_second_member() {
        let thermal = analyze_discourse("The wind felt cold. Soon the room grew warm.");
        let cold = find_tok(&thermal, "cold");
        let warm = find_tok(&thermal, "warm");
        assert_ne!(cold.role, DiscourseRole::ContrastTarget);
        assert_eq!(warm.role, DiscourseRole::ContrastTarget);
        assert!(warm.is_nuclear_focus);
        assert!(
            warm.prominence >= 1.20 && warm.pitch_bias_st >= 0.70,
            "second antonym `warm` must receive contrastive focus: prom={:.2}, pitch={:.2}",
            warm.prominence,
            warm.pitch_bias_st
        );

        let light_dark = analyze_discourse("The hall was dark before the dawn turned bright.");
        let bright = find_tok(&light_dark, "bright");
        assert_eq!(bright.role, DiscourseRole::ContrastTarget);
        assert!(bright.is_nuclear_focus && bright.prominence >= 1.20);

        let speech = analyze_discourse("First they kept silence, then they began to speak.");
        let speak = find_tok(&speech, "speak");
        assert_eq!(speak.role, DiscourseRole::ContrastTarget);
        assert!(speak.is_nuclear_focus && speak.prominence >= 1.20);
    }
}
