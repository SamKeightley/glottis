//! Physical speaker anatomy, gas-medium acoustics, motor habits, and orthogonal Voice Algebra.

/// Acoustic gas medium inside the vocal tract (speed of sound `c` and density `ρ`).
///
/// Changing the gas medium physically shifts formant resonances (`∝ c`) and aerodynamic
/// vocal-fold driving resistance (`∝ √ρ`) without artificial pitch-shifting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GasMedium {
    /// Warm humid terrestrial air (`c = 35_000 cm/s`, `ρ = 0.00114 g/cm³`).
    Air,
    /// Pure helium (`c = 97_000 cm/s`, `ρ = 0.000178 g/cm³`): dramatic upward formant shift.
    Helium,
    /// Sulfur hexafluoride SF₆ (`c = 13_400 cm/s`, `ρ = 0.00617 g/cm³`): deep booming formants.
    Sf6,
    /// Deep-sea heliox/trimix diving gas (`c = 58_000 cm/s`, `ρ = 0.00052 g/cm³`).
    Trimix,
    /// Freezing alpine air (`c = 32_600 cm/s`, `ρ = 0.00134 g/cm³`).
    ColdAlpine,
    /// Arbitrary planetary or synthetic atmosphere.
    Custom {
        /// Speed of sound in cm/s (clamped to `8_000..=150_000`).
        sound_speed_cm_s: f32,
        /// Gas density in g/cm³ (clamped to `0.00005..=0.02`).
        density_g_cm3: f32,
    },
}

impl GasMedium {
    /// Thick, dense resonant exoplanet atmosphere (`c = 22_000 cm/s`, `ρ = 0.0045 g/cm³`).
    #[must_use]
    pub const fn alien_dense() -> Self {
        Self::Custom {
            sound_speed_cm_s: 22_000.0,
            density_g_cm3: 0.0045,
        }
    }

    /// Thin eerie resonant Martian `CO₂` atmosphere (`c = 24_000 cm/s`, `ρ = 0.000_08 g/cm³`).
    #[must_use]
    pub const fn martian_co2() -> Self {
        Self::Custom {
            sound_speed_cm_s: 24_000.0,
            density_g_cm3: 0.000_08,
        }
    }

    /// Crisp cryogenic Titan-like methane atmosphere (`c = 44_500 cm/s`, `ρ = 0.0018 g/cm³`).
    #[must_use]
    pub const fn cryo_methane() -> Self {
        Self::Custom {
            sound_speed_cm_s: 44_500.0,
            density_g_cm3: 0.0018,
        }
    }

    /// Ultra-bright hydrogen–helium gas-giant atmosphere (`c = 118_000 cm/s`, `ρ = 0.000_09 g/cm³`).
    #[must_use]
    pub const fn hydrogen_helium() -> Self {
        Self::Custom {
            sound_speed_cm_s: 118_000.0,
            density_g_cm3: 0.000_09,
        }
    }

    /// Returns `(sound_speed_cm_s, density_g_cm3)` for this gas medium.
    #[must_use]
    pub const fn physical_constants(self) -> (f32, f32) {
        match self {
            Self::Air => (35_000.0, 0.001_14),
            Self::Helium => (97_000.0, 0.000_178),
            Self::Sf6 => (13_400.0, 0.006_17),
            Self::Trimix => (58_000.0, 0.000_52),
            Self::ColdAlpine => (32_600.0, 0.001_34),
            Self::Custom {
                sound_speed_cm_s,
                density_g_cm3,
            } => (
                sound_speed_cm_s.clamp(8_000.0, 150_000.0),
                density_g_cm3.clamp(0.000_05, 0.02),
            ),
        }
    }

    /// Parses a gas name (`air`, `helium`, `sf6`, `trimix`, `alpine`, `alien-dense`, `martian`,
    /// `cryo-methane`, `hydrogen-helium`).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "air" | "earth" => Some(Self::Air),
            "helium" | "he" => Some(Self::Helium),
            "sf6" | "sulfur" => Some(Self::Sf6),
            "trimix" | "heliox" | "diving" => Some(Self::Trimix),
            "alpine" | "cold" | "cold-alpine" => Some(Self::ColdAlpine),
            "alien-dense" | "alien_dense" | "alien" => Some(Self::alien_dense()),
            "martian" | "martian-co2" | "martian_co2" | "mars" | "co2" => Some(Self::martian_co2()),
            "cryo-methane" | "cryo_methane" | "titan" | "methane" => Some(Self::cryo_methane()),
            "hydrogen-helium" | "hydrogen_helium" | "h2he" => Some(Self::hydrogen_helium()),
            _ => None,
        }
    }
}

/// Physical acoustic wall material lining the vocal tract (metaphorical & real tissue impedance).
///
/// Governs per-segment yielding-wall resonance frequency, mass inertia, compliance, and
/// reflection sheen in the Sondhi–Schroeter / Birkholz transmission-line model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WallMaterial {
    /// Living human soft mucosa (`~185 Hz` yielding cheek/throat wall resonance, warm damping).
    #[default]
    LivingMucosa,
    /// Resonant tonewood cello body (`~260 Hz` & `~520 Hz` woody body resonance, warm sustain).
    SpruceCello,
    /// Rigid metallic brass horn (`~880 Hz` & bright upper-partial metallic flare, ultra-low wall loss).
    BrassHorn,
    /// Heavy wet stone cavern (`~140 Hz` deep rigid wall + resonant mineral shimmer).
    WetStone,
    /// Thin resonant crystal glass (`~1450 Hz` high-Q vitreous ring with glassy harmonics).
    CrystalGlass,
    /// Segmented insectoid chitin exoskeleton (`~640 Hz` hollow dry buzz + crisp clicky edges).
    InsectChitin,
}

impl WallMaterial {
    /// Canonical lowercase key name used in `.glottis` profiles and CLI flags.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LivingMucosa => "mucosa",
            Self::SpruceCello => "cello",
            Self::BrassHorn => "brass",
            Self::WetStone => "stone",
            Self::CrystalGlass => "glass",
            Self::InsectChitin => "chitin",
        }
    }

    /// Parses a material name (`mucosa|flesh|human`, `cello|wood|spruce`, `brass|horn|metal`,
    /// `stone|cavern`, `glass|crystal`, `chitin|insect`).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mucosa" | "flesh" | "human" | "living" | "default" => Some(Self::LivingMucosa),
            "cello" | "wood" | "spruce" | "spruce-cello" => Some(Self::SpruceCello),
            "brass" | "horn" | "metal" | "brass-horn" => Some(Self::BrassHorn),
            "stone" | "cavern" | "wet-stone" | "rock" => Some(Self::WetStone),
            "glass" | "crystal" | "crystal-glass" => Some(Self::CrystalGlass),
            "chitin" | "insect" | "insect-chitin" => Some(Self::InsectChitin),
            _ => None,
        }
    }
}

/// Physical studio microphone and acoustic space voicing applied at the output radiation stage.
///
/// Models real-world microphone proximity warmth, presence contour, and gentle high-frequency
/// transducer rolloff without altering underlying vocal-tract or glottal physics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MicProfile {
    /// Pure anechoic reference with exact unity EQ (used for canonical core presets).
    #[default]
    FlatReference,
    /// Large-diaphragm studio condenser: clean `88 Hz` rumble HPF, warm controlled `+1.65 dB`
    /// `175 Hz` chest shelf, `-1.15 dB` `740 Hz` anti-honk cut, `+2.05 dB` `1.6 kHz` vocal body,
    /// `-1.95 dB` `2.55 kHz` anti-ring polish, open `+2.35 dB` `3.75 kHz` air shelf, silky
    /// `13.8 kHz` top rolloff, and subtle `4.3–12.7 ms` treated-booth early reflections.
    StudioCondenser,
    /// Broadcast dynamic vocal microphone (`SM7B`/`RE20` character): `56 Hz` sub-rumble HPF,
    /// controlled `+2.1 dB` `155 Hz` chest proximity, clean `-1.35 dB` `680 Hz` anti-box/honk
    /// cut, `+1.85 dB` `1.6 kHz` articulation body, `-1.75 dB` `2.55 kHz` polish, open `+2.35 dB`
    /// `3.85 kHz` broadcast presence, `12.8 kHz` rolloff, and tight `4.1–11.9 ms` booth field.
    BroadcastDynamic,
    /// Near-field intimate voicing: lush `+2.95 dB` `145 Hz` close-mic chest shelf, clean
    /// `-0.95 dB` `720 Hz` anti-honk polish, warm `-1.9 dB` `5.8 kHz` de-ess dip, and soft
    /// `10.2 kHz` top rolloff.
    CloseIntimate,
    /// Stage and room voicing: projected presence with lively natural early-reflection room sense.
    StageRoom,
}

impl MicProfile {
    /// Canonical lowercase key name used in `.glottis` profiles and CLI flags.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlatReference => "flat-reference",
            Self::StudioCondenser => "studio-condenser",
            Self::BroadcastDynamic => "broadcast-dynamic",
            Self::CloseIntimate => "close-intimate",
            Self::StageRoom => "stage-room",
        }
    }

    /// Human-readable display label for this microphone and space voicing profile.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FlatReference => "Flat Reference",
            Self::StudioCondenser => "Studio Condenser",
            Self::BroadcastDynamic => "Broadcast Dynamic",
            Self::CloseIntimate => "Close Intimate",
            Self::StageRoom => "Stage Room",
        }
    }

    /// Returns all available [`MicProfile`] variants in canonical catalog order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::FlatReference,
            Self::StudioCondenser,
            Self::BroadcastDynamic,
            Self::CloseIntimate,
            Self::StageRoom,
        ]
    }

    /// Parses a microphone profile name (case-insensitive; supports short names, kebab-case,
    /// `snake_case`, and display labels).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "flat" | "flat-reference" | "flat_reference" | "flatreference" | "flat reference"
            | "reference" | "anechoic" | "unity" | "default" => Some(Self::FlatReference),
            "studio" | "condenser" | "studio-condenser" | "studio_condenser"
            | "studiocondenser" | "studio condenser" => Some(Self::StudioCondenser),
            "broadcast" | "dynamic" | "broadcast-dynamic" | "broadcast_dynamic"
            | "broadcastdynamic" | "broadcast dynamic" | "sm7b" | "re20" | "radio" => {
                Some(Self::BroadcastDynamic)
            }
            "close" | "intimate" | "close-intimate" | "close_intimate" | "closeintimate"
            | "close intimate" | "nearfield" | "near-field" => Some(Self::CloseIntimate),
            "stage" | "room" | "stage-room" | "stage_room" | "stageroom" | "stage room"
            | "live" => Some(Self::StageRoom),
            _ => None,
        }
    }
}

impl std::fmt::Display for MicProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Physical dimensions and tissue properties of a speaker's vocal apparatus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anatomy {
    /// Total vocal tract length from glottis to lips in centimeters (typically 13.0–19.5 cm,
    /// up to 34.0 cm for mythical/giant vocal tracts).
    pub tract_length_cm: f32,
    /// Fraction of the tract occupied by the pharynx vs. oral cavity (typically 0.40–0.55).
    pub pharynx_ratio: f32,
    /// Length of the branching nasal cavity in centimeters (typically 10.0–13.5 cm).
    pub nasal_length_cm: f32,
    /// Multiplier on vocal-fold mass (larger mass -> lower natural register).
    pub fold_mass_scale: f32,
    /// Multiplier on vocal-fold stiffness.
    pub fold_stiffness_scale: f32,
    /// Resting glottal chink area in cm² (higher -> breathier phonation).
    pub glottal_rest_area_cm2: f32,
    /// Soft-tissue acoustic damping per waveguide step (0.005–0.04).
    pub wall_damping: f32,
    /// Twin piriform fossa mean side-branch depth in centimeters (1.4–2.8 cm).
    pub piriform_length_cm: f32,
    /// Left-vs-right piriform fossa depth asymmetry in centimeters (`0.0..=0.9`; Dang & Honda 1997
    /// twin asymmetric troughs around ~4.1 kHz and ~4.8 kHz giving individual speaker fingerprint).
    pub piriform_asymmetry_cm: f32,
    /// Epiglottal vallecula / laryngeal ventricle side-branch depth in centimeters (`0.6..=2.4`;
    /// shapes individual ~3.3–3.9 kHz vocal timbre, Takemoto et al. 2013).
    pub vallecula_depth_cm: f32,
    /// Palatal arch / vault height (`-1.0` = low flat palate, `0.0` = neutral, `+1.0` = high
    /// cathedral arch shifting front-cavity `F2`/`F3` brightness).
    pub palatal_vault: f32,
    /// Dentition / incisor-edge sibilant sharpness (`-1.0` = soft/lispy, `0.0` = natural crisp,
    /// `+1.0` = keen bright `/s, z, ʃ/` centroid & selectivity).
    pub sibilant_sharpness: f32,
    /// Anatomical velopharyngeal baseline bias (`-0.5` = tight/denasal, `0.0` = neutral,
    /// `+0.5` = warm permanent mask nasality).
    pub nasal_coupling_bias: f32,
    /// Resting lip protrusion / fullness polarity (`-1.0` = spread/thin, `0.0` = neutral,
    /// `+1.0` = full/protruded warmth).
    pub lip_protrusion_bias: f32,
    /// Subglottal trachea and chest resonance coupling strength (0.0–1.0).
    pub chest_resonance: f32,
    /// Subtle warm vocal-booth early reflection and 35 ms tail mix (0.0–0.4).
    pub room_mix: f32,
    /// 8-band long-term average spectrum (LTAS) timbre EQ offsets in dB.
    pub timbre_eq_db: [f32; 8],
    /// Speaker-specific 4-mode log-area vocal-tract eigenmode offsets (palate arch, pharynx
    /// expansion, oral taper, lip flare) in `[-0.5, 0.5]`.
    pub tract_eigenmodes: [f32; 4],
    /// Epilaryngeal tube narrowing / "twang" projection (`0.0` = relaxed conversational ~1.3 cm²,
    /// `1.0` = strong shouting/singer's-formant constriction ~0.48 cm²).
    pub epilarynx_twang: f32,
    /// Dynamic larynx height offset (`-1.0` = deeply lowered/dark authority, `0.0` = neutral,
    /// `+1.0` = raised/bright youth).
    pub larynx_height: f32,
    /// Left/right vocal-fold mass/tension asymmetry (`0.0` = symmetric, `0.0..=0.5` triggers
    /// physical period-doubling bifurcations, voice cracks, and subharmonic growl).
    pub asymmetry: f32,
    /// Physiological speaker age in years (`5.0..=95.0`; `30.0` = neutral adult baseline).
    pub age_years: f32,
    /// Speed of sound of the vocal-tract gas medium in cm/s (default `35_000.0` warm air).
    pub gas_sound_speed_cm_s: f32,
    /// Density of the vocal-tract gas medium in g/cm³ (default `0.00114` warm air).
    pub gas_density_g_cm3: f32,
    /// Optional avian dual-source syrinx secondary oscillator frequency ratio (`0.0` = disabled;
    /// e.g. `1.5` = fifth, `1.25` = major third, `0.75` = eerie sub-fourth).
    pub syrinx_ratio: f32,
    /// Physical vocal-tract wall impedance material (default [`WallMaterial::LivingMucosa`]).
    pub wall_material: WallMaterial,
    /// Subglottal tracheal length in centimeters (`9.0..=18.0`, default `12.5`; Lulich 2010
    /// airway length shifting individual subglottal resonances `Sg1`/`Sg2`).
    pub trachea_length_cm: f32,
    /// Subglottal tracheal acoustic coupling depth (`0.0..=1.0`, default `0.30`).
    pub subglottal_coupling: f32,
    /// Maxillary sinus Helmholtz anti-resonance frequency in Hz (`500.0..=1100.0`, default
    /// `720.0`; speaker-unique cranial sinus spectral notch).
    pub maxillary_sinus_hz: f32,
    /// Nasal tract formant bandwidth / mask-resonance damping multiplier (`0.5..=2.0`, default
    /// `1.0`).
    pub nasal_tract_damping: f32,
    /// Articulatory vowel-space expansion multiplier (`0.75..=1.25`, default `1.0`; casual
    /// compact vs. hyper-articulate vowel dispersion).
    pub vowel_space_expansion: f32,
    /// Habitual tongue fronting/backing posture bias (`-1.0..=1.0`, default `0.0`; fronted bright
    /// vs. backed dark oral posture).
    pub tongue_fronting_bias: f32,
    /// Upper-to-lower incisor obstacle-jet gap in millimeters (`0.5..=4.0`, default `1.5`;
    /// Shadle dental-jet spacing shaping `/s, z, sh/` frication).
    pub incisor_gap_mm: f32,
    /// Superior–inferior vocal-fold mucosal-wave ripple amplitude (`0.0..=1.0`, default `0.18`;
    /// Titze 1988 mucosal-wave texture breaking uniform `LF` periodicity).
    pub mucosal_ripple: f32,
    /// Glottal pulse opening-vs-closing skew bias (`-0.25..=0.25`, default `0.0`; Rothenberg 1981
    /// / Alku `NAQ` waveshape signature).
    pub glottal_skew_bias: f32,
    /// Output studio microphone and acoustic space voicing (default [`MicProfile::FlatReference`]).
    pub mic_profile: MicProfile,
}

impl Default for Anatomy {
    fn default() -> Self {
        Self {
            tract_length_cm: 17.5,
            pharynx_ratio: 0.50,
            nasal_length_cm: 12.2,
            fold_mass_scale: 1.15,
            fold_stiffness_scale: 1.0,
            glottal_rest_area_cm2: 0.015,
            wall_damping: 0.011,
            piriform_length_cm: 2.1,
            piriform_asymmetry_cm: 0.34,
            vallecula_depth_cm: 1.30,
            palatal_vault: 0.0,
            sibilant_sharpness: 0.0,
            nasal_coupling_bias: 0.0,
            lip_protrusion_bias: 0.04,
            chest_resonance: 0.28,
            room_mix: 0.04,
            timbre_eq_db: [0.0; 8],
            tract_eigenmodes: [0.0; 4],
            epilarynx_twang: 0.24,
            larynx_height: 0.0,
            asymmetry: 0.0,
            age_years: 32.0,
            gas_sound_speed_cm_s: 35_000.0,
            gas_density_g_cm3: 0.001_14,
            syrinx_ratio: 0.0,
            wall_material: WallMaterial::LivingMucosa,
            trachea_length_cm: 12.5,
            subglottal_coupling: 0.30,
            maxillary_sinus_hz: 720.0,
            nasal_tract_damping: 1.0,
            vowel_space_expansion: 1.0,
            tongue_fronting_bias: 0.0,
            incisor_gap_mm: 1.5,
            mucosal_ripple: 0.18,
            glottal_skew_bias: 0.0,
            mic_profile: MicProfile::FlatReference,
        }
    }
}

impl Anatomy {
    /// Clamps the orthogonal Voice DNA anatomical fields to their valid physical bounds.
    pub fn clamp_dna(&mut self) {
        self.trachea_length_cm = self.trachea_length_cm.clamp(9.0, 18.0);
        self.subglottal_coupling = self.subglottal_coupling.clamp(0.0, 1.0);
        self.maxillary_sinus_hz = self.maxillary_sinus_hz.clamp(500.0, 1100.0);
        self.nasal_tract_damping = self.nasal_tract_damping.clamp(0.5, 2.0);
        self.vowel_space_expansion = self.vowel_space_expansion.clamp(0.75, 1.25);
        self.tongue_fronting_bias = self.tongue_fronting_bias.clamp(-1.0, 1.0);
        self.incisor_gap_mm = self.incisor_gap_mm.clamp(0.5, 4.0);
        self.mucosal_ripple = self.mucosal_ripple.clamp(0.0, 1.0);
        self.glottal_skew_bias = self.glottal_skew_bias.clamp(-0.25, 0.25);
    }
}

/// Speaker-specific motor control and prosodic habits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakingHabits {
    /// Habitual fundamental frequency (`F0`) in Hz.
    pub base_f0_hz: f32,
    /// Expressive pitch excursion in semitones.
    pub f0_range_semitones: f32,
    /// Global speaking rate multiplier (1.0 = normal, >1.0 = faster).
    pub speaking_rate: f32,
    /// Articulator spring cutoff frequency in Hz (low = slurred/relaxed, high = crisp).
    pub articulator_stiffness_hz: f32,
    /// $1/f$ micro-fluctuation on vocal-fold tension (0.002–0.02).
    pub jitter_amount: f32,
    /// $1/f$ micro-fluctuation on subglottal lung pressure (0.005–0.04).
    pub shimmer_amount: f32,
    /// Pitch-synchronous glottal aspiration noise gain (0.02–0.40).
    pub breathiness: f32,
    /// Tendency toward phrase-final sub-harmonic vocal fry (0.0–0.5).
    pub fry_tendency: f32,
    /// Fant's LF glottal waveshape parameter (`Rd`: 0.3 = pressed, 1.0 = modal, 2.7 = breathy).
    pub glottal_rd: f32,
    /// Chaotic false-fold roughness / aperiodic glottal closure perturbation (0.0–1.0).
    pub gravel: f32,
    /// Period-doubling diplophonia at `F0/2` and `F0/3` common in deep gravelly voices (0.0–1.0).
    pub subharmonic: f32,
    /// Overall vocal effort (`0.0` = intimate whisper-soft, `0.5` = conversational, `1.0` = shouting).
    pub vocal_effort: f32,
    /// Emotional laryngeal/respiratory micro-tremor (`4–8 Hz`, `0.0..=1.0`).
    pub tremor_amount: f32,
    /// Singing cricothyroid vibrato depth in semitones (`0.0` = speech, `0.4..=1.2` = singing).
    pub vibrato_depth: f32,
    /// Rate of progressive vocal-fold mucosal fatigue accumulation under loud phonation (`0.0..=1.0`).
    pub fatigue_rate: f32,
    /// Laver (1980) phonation tension continuum (`-1.0` = slack/breathy, `0.0` = modal,
    /// `+1.0` = tense/pressed/pharyngealized).
    pub phonation_tension: f32,
    /// Rhythmic contrast and stress-timed metrical foot compression strength (`0.4..=1.8`,
    /// `1.0` = natural English, higher = vivid expressive contrast).
    pub prosodic_dynamics: f32,
    /// Slow `1–3 Hz` neuromuscular motor-unit drift & return-phase micro-perturbation (`0.0..=1.0`)
    /// breaking synthetic periodic uniformity organically across glottal cycles.
    pub neuromuscular_drift: f32,
    /// Voicing onset softness (`0.0..=1.0`, default `0.35`; crisp glottal attack vs. soft breathy
    /// adduction onset).
    pub voicing_onset_softness: f32,
    /// Clause progress fraction where phrase-final creak/fry begins (`0.55..=0.95`, default
    /// `0.78`).
    pub phrase_final_creak_onset: f32,
    /// Pre-voiceless glottal abduction anticipation strength (`0.0..=1.0`, default `0.55`;
    /// Löfqvist & `McGowan` 1992 laryngeal devoicing overlap).
    pub abduction_anticipation: f32,
    /// Glottal aspiration spectral softness (`0.0..=1.0`, default `0.50`; velvety dark vs. crisp
    /// bright aspiration contour).
    pub aspiration_softness: f32,
    /// Natural phrase-start respiratory breath intake level (`0.0..=1.0`, default `0.35`; quiet
    /// vs. audible natural inhalation).
    pub breath_intake_level: f32,
    /// Declarative `F0` declination slope multiplier (`0.4..=1.8`, default `1.0`; steady vs.
    /// steep phrase-level pitch downtrend).
    pub declination_slope: f32,
    /// Pitch-accent peak temporal alignment (`-1.0..=1.0`, default `0.0`; early punchy vs. late
    /// relaxed peak timing).
    pub accent_peak_alignment: f32,
    /// Elastic rhythm push/pull across stressed vs. unstressed syllable runs (`0.0..=1.0`,
    /// default `0.55`; Campbell 1992 foot-level timing elasticity).
    pub tempo_elasticity: f32,
    /// Speaker voice-onset-time scale (`0.65..=1.55`, default `1.0`).
    /// `1.0` keeps the Lisker–Abramson stop aspirations; higher values lengthen them.
    pub vot_scale: f32,
}

impl Default for SpeakingHabits {
    fn default() -> Self {
        Self {
            base_f0_hz: 118.0,
            f0_range_semitones: 6.8,
            speaking_rate: 1.0,
            articulator_stiffness_hz: 32.0,
            jitter_amount: 0.0060,
            shimmer_amount: 0.019,
            breathiness: 0.05,
            fry_tendency: 0.10,
            glottal_rd: 0.69,
            gravel: 0.01,
            subharmonic: 0.0,
            vocal_effort: 0.50,
            tremor_amount: 0.0,
            vibrato_depth: 0.0,
            fatigue_rate: 0.0,
            phonation_tension: 0.04,
            prosodic_dynamics: 1.0,
            neuromuscular_drift: 0.32,
            voicing_onset_softness: 0.35,
            phrase_final_creak_onset: 0.78,
            abduction_anticipation: 0.55,
            aspiration_softness: 0.50,
            breath_intake_level: 0.35,
            declination_slope: 1.0,
            accent_peak_alignment: 0.0,
            tempo_elasticity: 0.55,
            vot_scale: 1.0,
        }
    }
}

impl SpeakingHabits {
    /// Clamps the orthogonal Voice DNA motor and prosodic habit fields to valid physical bounds.
    pub fn clamp_dna(&mut self) {
        self.voicing_onset_softness = self.voicing_onset_softness.clamp(0.0, 1.0);
        self.phrase_final_creak_onset = self.phrase_final_creak_onset.clamp(0.55, 0.95);
        self.abduction_anticipation = self.abduction_anticipation.clamp(0.0, 1.0);
        self.aspiration_softness = self.aspiration_softness.clamp(0.0, 1.0);
        self.breath_intake_level = self.breath_intake_level.clamp(0.0, 1.0);
        self.declination_slope = self.declination_slope.clamp(0.4, 1.8);
        self.accent_peak_alignment = self.accent_peak_alignment.clamp(-1.0, 1.0);
        self.tempo_elasticity = self.tempo_elasticity.clamp(0.0, 1.0);
        self.vot_scale = if self.vot_scale.is_finite() {
            self.vot_scale.clamp(0.65, 1.55)
        } else {
            1.0
        };
    }
}

/// Complete parametric identity of a speaker: physical anatomy + motor habits.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerProfile {
    /// Human-readable label for this profile.
    pub name: String,
    /// Physical vocal-tract and glottal dimensions.
    pub anatomy: Anatomy,
    /// Prosodic and articulatory control habits.
    pub habits: SpeakingHabits,
}

/// 4-way orthogonal **Voice Algebra** composition recipe consumed by
/// [`SpeakerProfile::compose_algebra`].
///
/// Independently combines skull/vocal-tract geometry, vocal-fold source biomechanics, prosodic
/// motor habits, and acoustic wall/gas/microphone environment, followed by optional physiological
/// aging, proportional linear size scaling, and log-frequency pitch transposition.
#[derive(Debug, Clone, Copy)]
pub struct VoiceAlgebraSpec<'a> {
    /// Skull & cavity geometry source (tract length, pharynx/nasal/piriform/vallecula/trachea
    /// dimensions, tract eigenmodes, palatal vault, dentition/sibilants, lips, maxillary sinus).
    pub skull_tract: &'a SpeakerProfile,
    /// Vocal-fold oscillator & phonation source (fold mass/stiffness, rest chink area, `glottal_rd`,
    /// `asymmetry`, `mucosal_ripple`, `glottal_skew_bias`, `gravel`, `subharmonic`, `fry_tendency`,
    /// `breathiness`, `phonation_tension`, `jitter`/`shimmer`).
    pub vocal_folds: &'a SpeakerProfile,
    /// Motor control & prosodic habits source (`base_f0_hz`, `F0` range, speaking rate, articulator
    /// stiffness, vowel-space expansion, tongue fronting, prosodic dynamics, neuromuscular drift).
    pub motor_habits: &'a SpeakerProfile,
    /// Acoustic environment & resonator lining source (`wall_material`, gas medium `c`/`ρ`,
    /// `mic_profile`, `room_mix`, `timbre_eq_db`, `chest_resonance`, `epilarynx_twang`).
    pub acoustic_space: &'a SpeakerProfile,
    /// Optional physiological age override in years (`5.0..=95.0`) applied via
    /// [`SpeakerProfile::with_age`] prior to scaling and pitch transposition.
    pub age_override: Option<f32>,
    /// Proportional linear anatomical scale factor (`0.65..=1.80`, `1.0` = neutral) scaling all
    /// vocal-tract, nasal, piriform, vallecula, trachea, and incisor dimensions and inversely
    /// scaling `maxillary_sinus_hz`.
    pub size_scale: f32,
    /// Clean log-frequency transposition applied to `base_f0_hz` in semitones (`-18.0..=18.0`,
    /// `0.0` = neutral).
    pub pitch_shift_semitones: f32,
}

impl<'a> VoiceAlgebraSpec<'a> {
    /// Builds a neutral 4-way specification where all four orthogonal axes inherit from `base`
    /// with no age override, `size_scale = 1.0`, and `pitch_shift_semitones = 0.0`.
    #[must_use]
    pub const fn uniform(base: &'a SpeakerProfile) -> Self {
        Self {
            skull_tract: base,
            vocal_folds: base,
            motor_habits: base,
            acoustic_space: base,
            age_override: None,
            size_scale: 1.0,
            pitch_shift_semitones: 0.0,
        }
    }
}

/// Biological vocal-tract sex category for base speaker characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharacterGender {
    /// Female vocal-tract morphology (Fitch & Giedd 1999: shorter pharynx ratio, lighter folds).
    Female,
    /// Male vocal-tract morphology (post-pubertal laryngeal descent, elongated pharynx).
    Male,
}

impl CharacterGender {
    /// Returns a human-readable gender label (`"Female"` or `"Male"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Female => "Female",
            Self::Male => "Male",
        }
    }

    /// Returns a compact single-letter gender tag (`"F"` or `"M"`).
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Female => "F",
            Self::Male => "M",
        }
    }
}

impl std::fmt::Display for CharacterGender {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Metadata and complete physical voice profile for a base character in the speaker catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct CharacterInfo {
    /// Short CLI/WASM preset identifier (e.g. `"chloe"`, `"walter"`).
    pub id: &'static str,
    /// Human-readable display name (e.g. `"Chloe"`).
    pub display_name: &'static str,
    /// Biological vocal-tract sex category (`Female` or `Male`).
    pub gender: CharacterGender,
    /// Character age in years (`18`, `21`, `30`, `40`, or `60`).
    pub age_years: u8,
    /// Concise vocal character description / archetype.
    pub archetype: &'static str,
    /// Complete physical anatomy and motor-habits speaker profile.
    pub profile: SpeakerProfile,
}

impl SpeakerProfile {
    /// Adult male reference profile (~17.5 cm tract, ~118 Hz base `F0`).
    #[must_use]
    pub fn neutral_male() -> Self {
        Self {
            name: String::from("neutral-male"),
            anatomy: Anatomy::default(),
            habits: SpeakingHabits::default(),
        }
    }

    /// Adult female reference profile (~14.8 cm tract, ~210 Hz base `F0`).
    #[must_use]
    pub fn neutral_female() -> Self {
        Self {
            name: String::from("neutral-female"),
            anatomy: Anatomy {
                tract_length_cm: 14.8,
                pharynx_ratio: 0.42,
                nasal_length_cm: 10.8,
                fold_mass_scale: 0.72,
                fold_stiffness_scale: 1.12,
                glottal_rest_area_cm2: 0.022,
                wall_damping: 0.0115,
                piriform_length_cm: 1.7,
                piriform_asymmetry_cm: 0.24,
                vallecula_depth_cm: 1.05,
                palatal_vault: 0.24,
                sibilant_sharpness: -0.06,
                nasal_coupling_bias: 0.04,
                lip_protrusion_bias: -0.08,
                chest_resonance: 0.24,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [0.08, -0.05, 0.06, 0.04],
                epilarynx_twang: 0.20,
                larynx_height: 0.10,
                asymmetry: 0.0,
                age_years: 29.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
                trachea_length_cm: 11.2,
                subglottal_coupling: 0.28,
                maxillary_sinus_hz: 820.0,
                nasal_tract_damping: 0.96,
                vowel_space_expansion: 1.04,
                tongue_fronting_bias: 0.10,
                incisor_gap_mm: 1.4,
                mucosal_ripple: 0.20,
                glottal_skew_bias: -0.04,
                mic_profile: MicProfile::FlatReference,
            },
            habits: SpeakingHabits {
                base_f0_hz: 210.0,
                f0_range_semitones: 8.2,
                speaking_rate: 1.02,
                articulator_stiffness_hz: 34.5,
                jitter_amount: 0.0062,
                shimmer_amount: 0.0195,
                breathiness: 0.085,
                fry_tendency: 0.05,
                glottal_rd: 0.98,
                gravel: 0.005,
                subharmonic: 0.0,
                vocal_effort: 0.49,
                tremor_amount: 0.0,
                vibrato_depth: 0.0,
                fatigue_rate: 0.0,
                phonation_tension: -0.10,
                prosodic_dynamics: 1.12,
                neuromuscular_drift: 0.33,
                voicing_onset_softness: 0.44,
                phrase_final_creak_onset: 0.82,
                abduction_anticipation: 0.58,
                aspiration_softness: 0.58,
                breath_intake_level: 0.38,
                declination_slope: 0.94,
                accent_peak_alignment: -0.06,
                tempo_elasticity: 0.60,
                vot_scale: 1.0,
            },
        }
    }

    /// Crisp, deep narrator profile with firm articulation and low breathiness.
    #[must_use]
    pub fn crisp_narrator() -> Self {
        Self {
            name: String::from("crisp-narrator"),
            anatomy: Anatomy {
                tract_length_cm: 18.2,
                pharynx_ratio: 0.52,
                nasal_length_cm: 12.8,
                fold_mass_scale: 1.35,
                fold_stiffness_scale: 0.95,
                glottal_rest_area_cm2: 0.010,
                wall_damping: 0.0102,
                piriform_length_cm: 2.3,
                piriform_asymmetry_cm: 0.38,
                vallecula_depth_cm: 1.40,
                palatal_vault: 0.24,
                sibilant_sharpness: 0.04,
                nasal_coupling_bias: -0.06,
                lip_protrusion_bias: 0.04,
                chest_resonance: 0.44,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [0.09, 0.06, 0.11, -0.05],
                epilarynx_twang: 0.38,
                larynx_height: -0.14,
                asymmetry: 0.02,
                age_years: 42.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
                trachea_length_cm: 13.4,
                subglottal_coupling: 0.38,
                maxillary_sinus_hz: 685.0,
                nasal_tract_damping: 0.96,
                vowel_space_expansion: 1.10,
                tongue_fronting_bias: 0.06,
                incisor_gap_mm: 1.38,
                mucosal_ripple: 0.17,
                glottal_skew_bias: 0.12,
                mic_profile: MicProfile::FlatReference,
            },
            habits: SpeakingHabits {
                base_f0_hz: 96.0,
                f0_range_semitones: 7.8,
                speaking_rate: 0.96,
                articulator_stiffness_hz: 36.8,
                jitter_amount: 0.0059,
                shimmer_amount: 0.0185,
                breathiness: 0.038,
                fry_tendency: 0.14,
                glottal_rd: 0.74,
                gravel: 0.05,
                subharmonic: 0.03,
                vocal_effort: 0.59,
                tremor_amount: 0.0,
                vibrato_depth: 0.0,
                fatigue_rate: 0.0,
                phonation_tension: 0.15,
                prosodic_dynamics: 1.22,
                neuromuscular_drift: 0.31,
                voicing_onset_softness: 0.24,
                phrase_final_creak_onset: 0.76,
                abduction_anticipation: 0.44,
                aspiration_softness: 0.42,
                breath_intake_level: 0.30,
                declination_slope: 1.24,
                accent_peak_alignment: -0.22,
                tempo_elasticity: 0.48,
                vot_scale: 1.0,
            },
        }
    }

    /// Deep, gravelly veteran profile (~18.8 cm tract, ~86 Hz base `F0`) with strong chest
    /// resonance, asymmetric vocal folds, false-fold gravel, and sub-harmonic diplophonia.
    #[must_use]
    pub fn gravelly_veteran() -> Self {
        Self {
            name: String::from("gravelly-veteran"),
            anatomy: Anatomy {
                tract_length_cm: 18.8,
                pharynx_ratio: 0.54,
                nasal_length_cm: 13.1,
                fold_mass_scale: 1.48,
                fold_stiffness_scale: 0.89,
                glottal_rest_area_cm2: 0.015,
                wall_damping: 0.0142,
                piriform_length_cm: 2.40,
                piriform_asymmetry_cm: 0.52,
                vallecula_depth_cm: 1.62,
                palatal_vault: -0.26,
                sibilant_sharpness: -0.16,
                nasal_coupling_bias: -0.08,
                lip_protrusion_bias: 0.24,
                chest_resonance: 0.56,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [-0.11, 0.17, -0.09, 0.08],
                epilarynx_twang: 0.34,
                larynx_height: -0.38,
                asymmetry: 0.09,
                age_years: 56.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
                trachea_length_cm: 14.0,
                subglottal_coupling: 0.46,
                maxillary_sinus_hz: 620.0,
                nasal_tract_damping: 1.18,
                vowel_space_expansion: 0.94,
                tongue_fronting_bias: -0.20,
                incisor_gap_mm: 2.05,
                mucosal_ripple: 0.42,
                glottal_skew_bias: 0.14,
                mic_profile: MicProfile::FlatReference,
            },
            habits: SpeakingHabits {
                base_f0_hz: 86.0,
                f0_range_semitones: 6.6,
                speaking_rate: 0.91,
                articulator_stiffness_hz: 28.8,
                jitter_amount: 0.0076,
                shimmer_amount: 0.0235,
                breathiness: 0.065,
                fry_tendency: 0.22,
                glottal_rd: 0.78,
                gravel: 0.27,
                subharmonic: 0.14,
                vocal_effort: 0.60,
                tremor_amount: 0.035,
                vibrato_depth: 0.0,
                fatigue_rate: 0.05,
                phonation_tension: 0.22,
                prosodic_dynamics: 1.18,
                neuromuscular_drift: 0.41,
                voicing_onset_softness: 0.28,
                phrase_final_creak_onset: 0.68,
                abduction_anticipation: 0.48,
                aspiration_softness: 0.58,
                breath_intake_level: 0.44,
                declination_slope: 1.32,
                accent_peak_alignment: 0.16,
                tempo_elasticity: 0.66,
                vot_scale: 1.0,
            },
        }
    }

    /// Mythical 29 cm giant / titan vocal apparatus with cavernous sub-60 Hz chest resonance.
    #[must_use]
    pub fn giant_titan() -> Self {
        Self {
            name: String::from("giant-titan"),
            anatomy: Anatomy {
                tract_length_cm: 29.0,
                pharynx_ratio: 0.56,
                nasal_length_cm: 19.5,
                fold_mass_scale: 2.40,
                fold_stiffness_scale: 0.72,
                glottal_rest_area_cm2: 0.020,
                wall_damping: 0.016,
                piriform_length_cm: 2.8,
                piriform_asymmetry_cm: 0.55,
                vallecula_depth_cm: 2.10,
                palatal_vault: 0.25,
                sibilant_sharpness: -0.20,
                nasal_coupling_bias: 0.04,
                lip_protrusion_bias: 0.24,
                chest_resonance: 0.92,
                room_mix: 0.14,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [0.22, 0.25, 0.12, 0.15],
                epilarynx_twang: 0.15,
                larynx_height: -0.85,
                asymmetry: 0.18,
                age_years: 65.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
                trachea_length_cm: 18.0,
                subglottal_coupling: 0.50,
                maxillary_sinus_hz: 520.0,
                nasal_tract_damping: 1.15,
                vowel_space_expansion: 0.95,
                tongue_fronting_bias: -0.15,
                incisor_gap_mm: 2.8,
                mucosal_ripple: 0.34,
                glottal_skew_bias: 0.06,
                mic_profile: MicProfile::FlatReference,
            },
            habits: SpeakingHabits {
                base_f0_hz: 56.0,
                f0_range_semitones: 5.5,
                speaking_rate: 0.78,
                articulator_stiffness_hz: 19.0,
                jitter_amount: 0.009,
                shimmer_amount: 0.026,
                breathiness: 0.11,
                fry_tendency: 0.32,
                glottal_rd: 0.76,
                gravel: 0.38,
                subharmonic: 0.34,
                vocal_effort: 0.70,
                tremor_amount: 0.03,
                vibrato_depth: 0.0,
                fatigue_rate: 0.0,
                phonation_tension: 0.24,
                prosodic_dynamics: 1.08,
                neuromuscular_drift: 0.45,
                voicing_onset_softness: 0.35,
                phrase_final_creak_onset: 0.70,
                abduction_anticipation: 0.50,
                aspiration_softness: 0.62,
                breath_intake_level: 0.45,
                declination_slope: 1.0,
                accent_peak_alignment: 0.0,
                tempo_elasticity: 0.55,
                vot_scale: 1.0,
            },
        }
    }

    /// Bio-inspired dual-source avian syrinx voice speaking with two simultaneous harmonic pitches.
    #[must_use]
    pub fn syrinx_chorus() -> Self {
        let mut p = Self::neutral_female();
        p.name = String::from("syrinx-chorus");
        p.anatomy.syrinx_ratio = 1.498; // Pure musical fifth dual-source vocalization
        p.anatomy.tract_length_cm = 15.6;
        p.anatomy.epilarynx_twang = 0.35;
        p.habits.base_f0_hz = 185.0;
        p.habits.vibrato_depth = 0.25;
        p
    }

    /// Returns the catalog of 20 physically distinct base characters (10 women and 10 men,
    /// two of each sex at ages 18, 21, 30, 40, and 60), grounded in Fitch & Giedd (1999),
    /// Huber et al. (1999), Linville (2001), and Xue & Hao (2003).
    #[must_use]
    pub fn character_catalog() -> Vec<CharacterInfo> {
        CHARACTER_SPECS.iter().map(CharacterSpec::to_info).collect()
    }

    /// Resolves any built-in speaker profile by preset or character name (case-insensitive).
    ///
    /// Supports all 6 original core presets (`male`/`neutral-male`, `female`/`neutral-female`,
    /// `narrator`/`crisp-narrator`, `veteran`/`gravelly-veteran`, `giant`/`giant-titan`/`titan`,
    /// `syrinx`/`syrinx-chorus`), the 50/50 `morph` blend, and all 20 base characters from
    /// [`Self::character_catalog`] (e.g. `"chloe"`, `"elena"`, `"marcus"`, `"walter"`).
    #[must_use]
    pub fn by_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "male" | "neutral-male" | "neutral_male" => Some(Self::neutral_male()),
            "female" | "neutral-female" | "neutral_female" => Some(Self::neutral_female()),
            "narrator" | "crisp-narrator" | "crisp_narrator" => Some(Self::crisp_narrator()),
            "veteran" | "gravelly-veteran" | "gravelly_veteran" => Some(Self::gravelly_veteran()),
            "giant" | "giant-titan" | "giant_titan" | "titan" => Some(Self::giant_titan()),
            "syrinx" | "syrinx-chorus" | "syrinx_chorus" => Some(Self::syrinx_chorus()),
            "morph" => Some(Self::neutral_male().lerp(&Self::neutral_female(), 0.5)),
            other => CHARACTER_SPECS
                .iter()
                .find(|spec| spec.id == other)
                .map(CharacterSpec::to_profile),
        }
    }

    /// Orthogonal **Voice Algebra**: grafts `tract_source`'s skull/cavity geometry,
    /// `glottis_source`'s vocal-fold mass/grit/`Rd`/asymmetry, and `habits_source`'s prosodic
    /// cadence & articulator crispness into a brand-new composite speaker identity.
    #[must_use]
    pub fn graft(tract_source: &Self, glottis_source: &Self, habits_source: &Self) -> Self {
        Self {
            name: format!(
                "graft({}+{}+{})",
                tract_source.name, glottis_source.name, habits_source.name
            ),
            anatomy: Anatomy {
                tract_length_cm: tract_source.anatomy.tract_length_cm,
                pharynx_ratio: tract_source.anatomy.pharynx_ratio,
                nasal_length_cm: tract_source.anatomy.nasal_length_cm,
                piriform_length_cm: tract_source.anatomy.piriform_length_cm,
                piriform_asymmetry_cm: tract_source.anatomy.piriform_asymmetry_cm,
                vallecula_depth_cm: tract_source.anatomy.vallecula_depth_cm,
                palatal_vault: tract_source.anatomy.palatal_vault,
                sibilant_sharpness: tract_source.anatomy.sibilant_sharpness,
                nasal_coupling_bias: tract_source.anatomy.nasal_coupling_bias,
                lip_protrusion_bias: tract_source.anatomy.lip_protrusion_bias,
                wall_damping: tract_source.anatomy.wall_damping,
                chest_resonance: tract_source.anatomy.chest_resonance,
                room_mix: tract_source.anatomy.room_mix,
                timbre_eq_db: tract_source.anatomy.timbre_eq_db,
                tract_eigenmodes: tract_source.anatomy.tract_eigenmodes,
                epilarynx_twang: tract_source.anatomy.epilarynx_twang,
                larynx_height: tract_source.anatomy.larynx_height,
                gas_sound_speed_cm_s: tract_source.anatomy.gas_sound_speed_cm_s,
                gas_density_g_cm3: tract_source.anatomy.gas_density_g_cm3,
                wall_material: tract_source.anatomy.wall_material,
                trachea_length_cm: tract_source.anatomy.trachea_length_cm,
                subglottal_coupling: tract_source.anatomy.subglottal_coupling,
                maxillary_sinus_hz: tract_source.anatomy.maxillary_sinus_hz,
                nasal_tract_damping: tract_source.anatomy.nasal_tract_damping,
                vowel_space_expansion: tract_source.anatomy.vowel_space_expansion,
                tongue_fronting_bias: tract_source.anatomy.tongue_fronting_bias,
                incisor_gap_mm: tract_source.anatomy.incisor_gap_mm,
                mic_profile: tract_source.anatomy.mic_profile,
                // Vocal-fold source properties grafted from `glottis_source`
                fold_mass_scale: glottis_source.anatomy.fold_mass_scale,
                fold_stiffness_scale: glottis_source.anatomy.fold_stiffness_scale,
                glottal_rest_area_cm2: glottis_source.anatomy.glottal_rest_area_cm2,
                asymmetry: glottis_source.anatomy.asymmetry,
                age_years: glottis_source.anatomy.age_years,
                syrinx_ratio: glottis_source.anatomy.syrinx_ratio,
                mucosal_ripple: glottis_source.anatomy.mucosal_ripple,
                glottal_skew_bias: glottis_source.anatomy.glottal_skew_bias,
            },
            habits: SpeakingHabits {
                // Source phonation habits from `glottis_source`
                base_f0_hz: glottis_source.habits.base_f0_hz,
                glottal_rd: glottis_source.habits.glottal_rd,
                breathiness: glottis_source.habits.breathiness,
                gravel: glottis_source.habits.gravel,
                subharmonic: glottis_source.habits.subharmonic,
                fry_tendency: glottis_source.habits.fry_tendency,
                jitter_amount: glottis_source.habits.jitter_amount,
                shimmer_amount: glottis_source.habits.shimmer_amount,
                fatigue_rate: glottis_source.habits.fatigue_rate,
                phonation_tension: glottis_source.habits.phonation_tension,
                voicing_onset_softness: glottis_source.habits.voicing_onset_softness,
                abduction_anticipation: glottis_source.habits.abduction_anticipation,
                aspiration_softness: glottis_source.habits.aspiration_softness,
                // Motor & prosodic delivery from `habits_source`
                f0_range_semitones: habits_source.habits.f0_range_semitones,
                speaking_rate: habits_source.habits.speaking_rate,
                articulator_stiffness_hz: habits_source.habits.articulator_stiffness_hz,
                vocal_effort: habits_source.habits.vocal_effort,
                tremor_amount: habits_source.habits.tremor_amount,
                vibrato_depth: habits_source.habits.vibrato_depth,
                prosodic_dynamics: habits_source.habits.prosodic_dynamics,
                neuromuscular_drift: habits_source.habits.neuromuscular_drift,
                phrase_final_creak_onset: habits_source.habits.phrase_final_creak_onset,
                breath_intake_level: habits_source.habits.breath_intake_level,
                declination_slope: habits_source.habits.declination_slope,
                accent_peak_alignment: habits_source.habits.accent_peak_alignment,
                tempo_elasticity: habits_source.habits.tempo_elasticity,
                vot_scale: habits_source.habits.vot_scale,
            },
        }
    }

    /// Full 4-way orthogonal **Voice Algebra** composition: independently combines
    /// `spec.skull_tract`, `spec.vocal_folds`, `spec.motor_habits`, and `spec.acoustic_space`,
    /// then applies optional `age_override`, proportional linear `size_scale` (`0.65..=1.80`),
    /// and log-frequency `pitch_shift_semitones` (`-18.0..=18.0`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compose_algebra(spec: VoiceAlgebraSpec<'_>, name: impl Into<String>) -> Self {
        let skull = &spec.skull_tract.anatomy;
        let folds_a = &spec.vocal_folds.anatomy;
        let folds_h = &spec.vocal_folds.habits;
        let motor_a = &spec.motor_habits.anatomy;
        let motor_h = &spec.motor_habits.habits;
        let space = &spec.acoustic_space.anatomy;
        let label = name.into();

        let mut out = Self {
            name: label.clone(),
            anatomy: Anatomy {
                // 1. Skull & vocal-tract cavity geometry
                tract_length_cm: skull.tract_length_cm,
                pharynx_ratio: skull.pharynx_ratio,
                nasal_length_cm: skull.nasal_length_cm,
                wall_damping: skull.wall_damping,
                piriform_length_cm: skull.piriform_length_cm,
                piriform_asymmetry_cm: skull.piriform_asymmetry_cm,
                vallecula_depth_cm: skull.vallecula_depth_cm,
                palatal_vault: skull.palatal_vault,
                sibilant_sharpness: skull.sibilant_sharpness,
                nasal_coupling_bias: skull.nasal_coupling_bias,
                lip_protrusion_bias: skull.lip_protrusion_bias,
                tract_eigenmodes: skull.tract_eigenmodes,
                larynx_height: skull.larynx_height,
                trachea_length_cm: skull.trachea_length_cm,
                subglottal_coupling: skull.subglottal_coupling,
                maxillary_sinus_hz: skull.maxillary_sinus_hz,
                nasal_tract_damping: skull.nasal_tract_damping,
                incisor_gap_mm: skull.incisor_gap_mm,
                // 2. Vocal-fold anatomy
                fold_mass_scale: folds_a.fold_mass_scale,
                fold_stiffness_scale: folds_a.fold_stiffness_scale,
                glottal_rest_area_cm2: folds_a.glottal_rest_area_cm2,
                asymmetry: folds_a.asymmetry,
                age_years: folds_a.age_years,
                syrinx_ratio: folds_a.syrinx_ratio,
                mucosal_ripple: folds_a.mucosal_ripple,
                glottal_skew_bias: folds_a.glottal_skew_bias,
                // 3. Articulatory motor-posture fields
                vowel_space_expansion: motor_a.vowel_space_expansion,
                tongue_fronting_bias: motor_a.tongue_fronting_bias,
                // 4. Acoustic space, wall material, gas medium & studio voicing
                wall_material: space.wall_material,
                gas_sound_speed_cm_s: space.gas_sound_speed_cm_s,
                gas_density_g_cm3: space.gas_density_g_cm3,
                mic_profile: space.mic_profile,
                room_mix: space.room_mix,
                timbre_eq_db: space.timbre_eq_db,
                chest_resonance: space.chest_resonance,
                epilarynx_twang: space.epilarynx_twang,
            },
            habits: SpeakingHabits {
                // Vocal-fold phonation habits
                glottal_rd: folds_h.glottal_rd,
                gravel: folds_h.gravel,
                subharmonic: folds_h.subharmonic,
                fry_tendency: folds_h.fry_tendency,
                breathiness: folds_h.breathiness,
                phonation_tension: folds_h.phonation_tension,
                jitter_amount: folds_h.jitter_amount,
                shimmer_amount: folds_h.shimmer_amount,
                fatigue_rate: folds_h.fatigue_rate,
                voicing_onset_softness: folds_h.voicing_onset_softness,
                abduction_anticipation: folds_h.abduction_anticipation,
                aspiration_softness: folds_h.aspiration_softness,
                // Motor & prosodic control habits
                base_f0_hz: motor_h.base_f0_hz,
                f0_range_semitones: motor_h.f0_range_semitones,
                speaking_rate: motor_h.speaking_rate,
                articulator_stiffness_hz: motor_h.articulator_stiffness_hz,
                prosodic_dynamics: motor_h.prosodic_dynamics,
                neuromuscular_drift: motor_h.neuromuscular_drift,
                vocal_effort: motor_h.vocal_effort,
                tremor_amount: motor_h.tremor_amount,
                vibrato_depth: motor_h.vibrato_depth,
                phrase_final_creak_onset: motor_h.phrase_final_creak_onset,
                breath_intake_level: motor_h.breath_intake_level,
                declination_slope: motor_h.declination_slope,
                accent_peak_alignment: motor_h.accent_peak_alignment,
                tempo_elasticity: motor_h.tempo_elasticity,
                vot_scale: motor_h.vot_scale,
            },
        };

        if let Some(age) = spec.age_override
            && age.is_finite()
        {
            out = out.with_age(age);
            out.name = label;
        }

        let scale = if spec.size_scale.is_finite() {
            spec.size_scale.clamp(0.65, 1.80)
        } else {
            1.0
        };
        if (scale - 1.0).abs() > 1e-6 {
            out.anatomy.tract_length_cm = (out.anatomy.tract_length_cm * scale).clamp(8.5, 42.0);
            out.anatomy.nasal_length_cm = (out.anatomy.nasal_length_cm * scale).clamp(6.0, 28.0);
            out.anatomy.piriform_length_cm =
                (out.anatomy.piriform_length_cm * scale).clamp(0.9, 5.0);
            out.anatomy.piriform_asymmetry_cm =
                (out.anatomy.piriform_asymmetry_cm * scale).clamp(0.0, 1.5);
            out.anatomy.vallecula_depth_cm =
                (out.anatomy.vallecula_depth_cm * scale).clamp(0.4, 4.2);
            out.anatomy.trachea_length_cm =
                (out.anatomy.trachea_length_cm * scale).clamp(9.0, 18.0);
            out.anatomy.incisor_gap_mm = (out.anatomy.incisor_gap_mm * scale).clamp(0.5, 4.0);
            out.anatomy.maxillary_sinus_hz =
                (out.anatomy.maxillary_sinus_hz / scale).clamp(500.0, 1_100.0);
        }

        let semitones = if spec.pitch_shift_semitones.is_finite() {
            spec.pitch_shift_semitones.clamp(-18.0, 18.0)
        } else {
            0.0
        };
        if semitones.abs() > 1e-6 {
            out.habits.base_f0_hz =
                (out.habits.base_f0_hz * 2.0_f32.powf(semitones / 12.0)).clamp(35.0, 600.0);
        }

        out.anatomy.clamp_dna();
        out.habits.clamp_dna();
        out
    }

    /// Returns a copy of this profile physiologically aged to `target_age_years` (`5.0..=95.0`).
    ///
    /// Models pediatric vocal-tract growth (`5..20`), adult stability, and presbyphonia
    /// (`55..95`: vocal-fold bowing/chink, slight tissue stiffening/tremor, slower articulation).
    #[must_use]
    pub fn with_age(&self, target_age_years: f32) -> Self {
        let age = target_age_years.clamp(5.0, 95.0);
        let mut out = self.clone();
        out.name = format!("{}-age{}", self.name, age.round() as u32);
        out.anatomy.age_years = age;

        if age < 22.0 {
            // Pediatric growth curve: shorter vocal tract and lighter folds -> higher formants & F0.
            let youth = (22.0 - age) / 17.0; // 0 at 22y -> 1 at 5y
            out.anatomy.tract_length_cm =
                (self.anatomy.tract_length_cm * (1.0 - 0.32 * youth)).clamp(10.5, 34.0);
            out.anatomy.pharynx_ratio =
                (self.anatomy.pharynx_ratio - 0.12 * youth).clamp(0.35, 0.62);
            out.anatomy.vallecula_depth_cm =
                (self.anatomy.vallecula_depth_cm * (1.0 - 0.30 * youth)).clamp(0.6, 2.4);
            out.anatomy.nasal_length_cm =
                (self.anatomy.nasal_length_cm * (1.0 - 0.30 * youth)).clamp(7.5, 24.0);
            out.anatomy.trachea_length_cm =
                (self.anatomy.trachea_length_cm * (1.0 - 0.28 * youth)).clamp(9.0, 18.0);
            out.anatomy.fold_mass_scale =
                (self.anatomy.fold_mass_scale * (1.0 - 0.45 * youth)).clamp(0.4, 3.0);
            out.habits.base_f0_hz =
                (self.habits.base_f0_hz * (1.0 + 0.78 * youth)).clamp(50.0, 420.0);
            out.anatomy.larynx_height =
                (self.anatomy.larynx_height + 0.45 * youth).clamp(-1.0, 1.0);
        } else if age > 55.0 {
            // Presbyphonia: glottal bowing/chink, subtle tremor, micro-asymmetry, slower articulators.
            let elder = (age - 55.0) / 40.0; // 0 at 55y -> 1 at 95y
            out.anatomy.glottal_rest_area_cm2 =
                (self.anatomy.glottal_rest_area_cm2 + 0.016 * elder).clamp(0.005, 0.065);
            out.anatomy.asymmetry = (self.anatomy.asymmetry + 0.14 * elder).clamp(0.0, 0.5);
            out.anatomy.mucosal_ripple =
                (self.anatomy.mucosal_ripple + 0.10 * elder).clamp(0.0, 1.0);
            out.habits.breathiness = (self.habits.breathiness + 0.10 * elder).clamp(0.02, 0.45);
            out.habits.voicing_onset_softness =
                (self.habits.voicing_onset_softness + 0.12 * elder).clamp(0.0, 1.0);
            out.habits.jitter_amount =
                (self.habits.jitter_amount + 0.007 * elder).clamp(0.002, 0.028);
            out.habits.shimmer_amount =
                (self.habits.shimmer_amount + 0.012 * elder).clamp(0.005, 0.05);
            out.habits.tremor_amount = (self.habits.tremor_amount + 0.30 * elder).clamp(0.0, 1.0);
            out.habits.speaking_rate =
                (self.habits.speaking_rate * (1.0 - 0.16 * elder)).clamp(0.55, 1.5);
            out.habits.articulator_stiffness_hz =
                (self.habits.articulator_stiffness_hz * (1.0 - 0.25 * elder)).clamp(10.0, 40.0);
        }
        out
    }

    /// Returns a copy of this profile breathing the specified [`GasMedium`].
    #[must_use]
    pub fn with_gas(&self, gas: GasMedium) -> Self {
        let (c, rho) = gas.physical_constants();
        let mut out = self.clone();
        out.anatomy.gas_sound_speed_cm_s = c;
        out.anatomy.gas_density_g_cm3 = rho;
        out
    }

    /// Returns a copy of this profile lined with the specified acoustic [`WallMaterial`].
    #[must_use]
    pub fn with_wall_material(&self, material: WallMaterial) -> Self {
        let mut out = self.clone();
        out.anatomy.wall_material = material;
        out
    }

    /// Returns a copy of this profile voiced through the specified studio [`MicProfile`].
    #[must_use]
    pub fn with_mic_profile(&self, mic_profile: MicProfile) -> Self {
        let mut out = self.clone();
        out.anatomy.mic_profile = mic_profile;
        out
    }

    /// Returns a copy of this profile with all orthogonal Voice DNA fields clamped to valid bounds.
    #[must_use]
    pub fn clamped(&self) -> Self {
        let mut out = self.clone();
        out.anatomy.clamp_dna();
        out.habits.clamp_dna();
        out
    }

    /// Linearly interpolates between two speaker profiles (`t` in `[0.0, 1.0]`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            name: format!("morph({},{},{t:.2})", self.name, other.name),
            anatomy: Anatomy {
                tract_length_cm: mix(self.anatomy.tract_length_cm, other.anatomy.tract_length_cm),
                pharynx_ratio: mix(self.anatomy.pharynx_ratio, other.anatomy.pharynx_ratio),
                nasal_length_cm: mix(self.anatomy.nasal_length_cm, other.anatomy.nasal_length_cm),
                fold_mass_scale: mix(self.anatomy.fold_mass_scale, other.anatomy.fold_mass_scale),
                fold_stiffness_scale: mix(
                    self.anatomy.fold_stiffness_scale,
                    other.anatomy.fold_stiffness_scale,
                ),
                glottal_rest_area_cm2: mix(
                    self.anatomy.glottal_rest_area_cm2,
                    other.anatomy.glottal_rest_area_cm2,
                ),
                wall_damping: mix(self.anatomy.wall_damping, other.anatomy.wall_damping),
                piriform_length_cm: mix(
                    self.anatomy.piriform_length_cm,
                    other.anatomy.piriform_length_cm,
                ),
                piriform_asymmetry_cm: mix(
                    self.anatomy.piriform_asymmetry_cm,
                    other.anatomy.piriform_asymmetry_cm,
                ),
                vallecula_depth_cm: mix(
                    self.anatomy.vallecula_depth_cm,
                    other.anatomy.vallecula_depth_cm,
                ),
                palatal_vault: mix(self.anatomy.palatal_vault, other.anatomy.palatal_vault),
                sibilant_sharpness: mix(
                    self.anatomy.sibilant_sharpness,
                    other.anatomy.sibilant_sharpness,
                ),
                nasal_coupling_bias: mix(
                    self.anatomy.nasal_coupling_bias,
                    other.anatomy.nasal_coupling_bias,
                ),
                lip_protrusion_bias: mix(
                    self.anatomy.lip_protrusion_bias,
                    other.anatomy.lip_protrusion_bias,
                ),
                chest_resonance: mix(self.anatomy.chest_resonance, other.anatomy.chest_resonance),
                room_mix: mix(self.anatomy.room_mix, other.anatomy.room_mix),
                timbre_eq_db: std::array::from_fn(|i| {
                    mix(self.anatomy.timbre_eq_db[i], other.anatomy.timbre_eq_db[i])
                }),
                tract_eigenmodes: std::array::from_fn(|i| {
                    mix(
                        self.anatomy.tract_eigenmodes[i],
                        other.anatomy.tract_eigenmodes[i],
                    )
                }),
                epilarynx_twang: mix(self.anatomy.epilarynx_twang, other.anatomy.epilarynx_twang),
                larynx_height: mix(self.anatomy.larynx_height, other.anatomy.larynx_height),
                asymmetry: mix(self.anatomy.asymmetry, other.anatomy.asymmetry),
                age_years: mix(self.anatomy.age_years, other.anatomy.age_years),
                gas_sound_speed_cm_s: mix(
                    self.anatomy.gas_sound_speed_cm_s,
                    other.anatomy.gas_sound_speed_cm_s,
                ),
                gas_density_g_cm3: mix(
                    self.anatomy.gas_density_g_cm3,
                    other.anatomy.gas_density_g_cm3,
                ),
                syrinx_ratio: mix(self.anatomy.syrinx_ratio, other.anatomy.syrinx_ratio),
                wall_material: if t < 0.5 {
                    self.anatomy.wall_material
                } else {
                    other.anatomy.wall_material
                },
                trachea_length_cm: mix(
                    self.anatomy.trachea_length_cm,
                    other.anatomy.trachea_length_cm,
                )
                .clamp(9.0, 18.0),
                subglottal_coupling: mix(
                    self.anatomy.subglottal_coupling,
                    other.anatomy.subglottal_coupling,
                )
                .clamp(0.0, 1.0),
                maxillary_sinus_hz: mix(
                    self.anatomy.maxillary_sinus_hz,
                    other.anatomy.maxillary_sinus_hz,
                )
                .clamp(500.0, 1100.0),
                nasal_tract_damping: mix(
                    self.anatomy.nasal_tract_damping,
                    other.anatomy.nasal_tract_damping,
                )
                .clamp(0.5, 2.0),
                vowel_space_expansion: mix(
                    self.anatomy.vowel_space_expansion,
                    other.anatomy.vowel_space_expansion,
                )
                .clamp(0.75, 1.25),
                tongue_fronting_bias: mix(
                    self.anatomy.tongue_fronting_bias,
                    other.anatomy.tongue_fronting_bias,
                )
                .clamp(-1.0, 1.0),
                incisor_gap_mm: mix(self.anatomy.incisor_gap_mm, other.anatomy.incisor_gap_mm)
                    .clamp(0.5, 4.0),
                mucosal_ripple: mix(self.anatomy.mucosal_ripple, other.anatomy.mucosal_ripple)
                    .clamp(0.0, 1.0),
                glottal_skew_bias: mix(
                    self.anatomy.glottal_skew_bias,
                    other.anatomy.glottal_skew_bias,
                )
                .clamp(-0.25, 0.25),
                mic_profile: if t < 0.5 {
                    self.anatomy.mic_profile
                } else {
                    other.anatomy.mic_profile
                },
            },
            habits: SpeakingHabits {
                base_f0_hz: mix(self.habits.base_f0_hz, other.habits.base_f0_hz),
                f0_range_semitones: mix(
                    self.habits.f0_range_semitones,
                    other.habits.f0_range_semitones,
                ),
                speaking_rate: mix(self.habits.speaking_rate, other.habits.speaking_rate),
                articulator_stiffness_hz: mix(
                    self.habits.articulator_stiffness_hz,
                    other.habits.articulator_stiffness_hz,
                ),
                jitter_amount: mix(self.habits.jitter_amount, other.habits.jitter_amount),
                shimmer_amount: mix(self.habits.shimmer_amount, other.habits.shimmer_amount),
                breathiness: mix(self.habits.breathiness, other.habits.breathiness),
                fry_tendency: mix(self.habits.fry_tendency, other.habits.fry_tendency),
                glottal_rd: mix(self.habits.glottal_rd, other.habits.glottal_rd),
                gravel: mix(self.habits.gravel, other.habits.gravel),
                subharmonic: mix(self.habits.subharmonic, other.habits.subharmonic),
                vocal_effort: mix(self.habits.vocal_effort, other.habits.vocal_effort),
                tremor_amount: mix(self.habits.tremor_amount, other.habits.tremor_amount),
                vibrato_depth: mix(self.habits.vibrato_depth, other.habits.vibrato_depth),
                fatigue_rate: mix(self.habits.fatigue_rate, other.habits.fatigue_rate),
                phonation_tension: mix(
                    self.habits.phonation_tension,
                    other.habits.phonation_tension,
                ),
                prosodic_dynamics: mix(
                    self.habits.prosodic_dynamics,
                    other.habits.prosodic_dynamics,
                ),
                neuromuscular_drift: mix(
                    self.habits.neuromuscular_drift,
                    other.habits.neuromuscular_drift,
                ),
                voicing_onset_softness: mix(
                    self.habits.voicing_onset_softness,
                    other.habits.voicing_onset_softness,
                )
                .clamp(0.0, 1.0),
                phrase_final_creak_onset: mix(
                    self.habits.phrase_final_creak_onset,
                    other.habits.phrase_final_creak_onset,
                )
                .clamp(0.55, 0.95),
                abduction_anticipation: mix(
                    self.habits.abduction_anticipation,
                    other.habits.abduction_anticipation,
                )
                .clamp(0.0, 1.0),
                aspiration_softness: mix(
                    self.habits.aspiration_softness,
                    other.habits.aspiration_softness,
                )
                .clamp(0.0, 1.0),
                breath_intake_level: mix(
                    self.habits.breath_intake_level,
                    other.habits.breath_intake_level,
                )
                .clamp(0.0, 1.0),
                declination_slope: mix(
                    self.habits.declination_slope,
                    other.habits.declination_slope,
                )
                .clamp(0.4, 1.8),
                accent_peak_alignment: mix(
                    self.habits.accent_peak_alignment,
                    other.habits.accent_peak_alignment,
                )
                .clamp(-1.0, 1.0),
                tempo_elasticity: mix(self.habits.tempo_elasticity, other.habits.tempo_elasticity)
                    .clamp(0.0, 1.0),
                vot_scale: mix(self.habits.vot_scale, other.habits.vot_scale).clamp(0.65, 1.55),
            },
        }
    }

    /// Perceptually uniform mid-phoneme voice metamorphosis (`t` in `[0.0, 1.0]`).
    ///
    /// Interpolates positive frequency, vocal-tract geometry, and gas-medium acoustic dimensions
    /// (`base_f0_hz`, `tract_length_cm`, `nasal_length_cm`, `piriform_length_cm`,
    /// `vallecula_depth_cm`, `trachea_length_cm`, `maxillary_sinus_hz`, `gas_sound_speed_cm_s`,
    /// `gas_density_g_cm3`, fold mass/stiffness, `glottal_rd`, speaking rate, and articulator
    /// stiffness) in **log-space** so sweeping across extreme voices (e.g., child `260 Hz / 12.5 cm`
    /// -> giant `58 Hz / 30 cm`) moves evenly in musical octaves and perceptual formant barks.
    #[must_use]
    pub fn morph_perceptual(&self, target: &Self, t: f32) -> Self {
        let u = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let log_mix = |a: f32, b: f32, floor: f32| -> f32 {
            if u <= 0.0 {
                return a;
            }
            if u >= 1.0 {
                return b;
            }
            let la = a.max(floor).ln();
            let lb = b.max(floor).ln();
            (la + (lb - la) * u).exp()
        };

        let mut out = self.lerp(target, u);
        out.name = format!("morph-perceptual({},{},{u:.2})", self.name, target.name);

        out.habits.base_f0_hz = log_mix(self.habits.base_f0_hz, target.habits.base_f0_hz, 20.0);
        out.habits.glottal_rd = log_mix(self.habits.glottal_rd, target.habits.glottal_rd, 0.2);
        out.habits.speaking_rate =
            log_mix(self.habits.speaking_rate, target.habits.speaking_rate, 0.3);
        out.habits.articulator_stiffness_hz = log_mix(
            self.habits.articulator_stiffness_hz,
            target.habits.articulator_stiffness_hz,
            5.0,
        );

        out.anatomy.tract_length_cm = log_mix(
            self.anatomy.tract_length_cm,
            target.anatomy.tract_length_cm,
            5.0,
        );
        out.anatomy.nasal_length_cm = log_mix(
            self.anatomy.nasal_length_cm,
            target.anatomy.nasal_length_cm,
            4.0,
        );
        out.anatomy.piriform_length_cm = log_mix(
            self.anatomy.piriform_length_cm,
            target.anatomy.piriform_length_cm,
            0.5,
        );
        out.anatomy.vallecula_depth_cm = log_mix(
            self.anatomy.vallecula_depth_cm,
            target.anatomy.vallecula_depth_cm,
            0.3,
        );
        out.anatomy.trachea_length_cm = log_mix(
            self.anatomy.trachea_length_cm,
            target.anatomy.trachea_length_cm,
            5.0,
        )
        .clamp(9.0, 18.0);
        out.anatomy.maxillary_sinus_hz = log_mix(
            self.anatomy.maxillary_sinus_hz,
            target.anatomy.maxillary_sinus_hz,
            200.0,
        )
        .clamp(500.0, 1_100.0);
        out.anatomy.gas_sound_speed_cm_s = log_mix(
            self.anatomy.gas_sound_speed_cm_s,
            target.anatomy.gas_sound_speed_cm_s,
            5_000.0,
        )
        .clamp(8_000.0, 150_000.0);
        out.anatomy.gas_density_g_cm3 = log_mix(
            self.anatomy.gas_density_g_cm3,
            target.anatomy.gas_density_g_cm3,
            0.000_01,
        )
        .clamp(0.000_05, 0.02);
        out.anatomy.fold_mass_scale = log_mix(
            self.anatomy.fold_mass_scale,
            target.anatomy.fold_mass_scale,
            0.1,
        );
        out.anatomy.fold_stiffness_scale = log_mix(
            self.anatomy.fold_stiffness_scale,
            target.anatomy.fold_stiffness_scale,
            0.1,
        );
        out
    }

    /// Serializes this profile into a compact (`< 2 KB`), human-readable, zero-dependency
    /// Voice DNA key-value format.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_profile_text(&self) -> String {
        format!(
            "name={}\n\
             tract_length_cm={:.4}\n\
             pharynx_ratio={:.4}\n\
             nasal_length_cm={:.4}\n\
             fold_mass_scale={:.4}\n\
             fold_stiffness_scale={:.4}\n\
             glottal_rest_area_cm2={:.5}\n\
             wall_damping={:.5}\n\
             piriform_length_cm={:.4}\n\
             piriform_asymmetry_cm={:.4}\n\
             vallecula_depth_cm={:.4}\n\
             palatal_vault={:.4}\n\
             sibilant_sharpness={:.4}\n\
             nasal_coupling_bias={:.4}\n\
             lip_protrusion_bias={:.4}\n\
             chest_resonance={:.4}\n\
             room_mix={:.4}\n\
             epilarynx_twang={:.4}\n\
             larynx_height={:.4}\n\
             asymmetry={:.4}\n\
             age_years={:.2}\n\
             gas_sound_speed_cm_s={:.2}\n\
             gas_density_g_cm3={:.6}\n\
             syrinx_ratio={:.4}\n\
             wall_material={}\n\
             trachea_length_cm={:.4}\n\
             subglottal_coupling={:.4}\n\
             maxillary_sinus_hz={:.2}\n\
             nasal_tract_damping={:.4}\n\
             vowel_space_expansion={:.4}\n\
             tongue_fronting_bias={:.4}\n\
             incisor_gap_mm={:.4}\n\
             mucosal_ripple={:.4}\n\
             glottal_skew_bias={:.4}\n\
             mic_profile={}\n\
             base_f0_hz={:.2}\n\
             f0_range_semitones={:.3}\n\
             speaking_rate={:.4}\n\
             articulator_stiffness_hz={:.3}\n\
             jitter_amount={:.5}\n\
             shimmer_amount={:.5}\n\
             breathiness={:.4}\n\
             fry_tendency={:.4}\n\
             glottal_rd={:.4}\n\
             gravel={:.4}\n\
             subharmonic={:.4}\n\
             vocal_effort={:.4}\n\
             tremor_amount={:.4}\n\
             vibrato_depth={:.4}\n\
             fatigue_rate={:.4}\n\
             phonation_tension={:.4}\n\
             prosodic_dynamics={:.4}\n\
             neuromuscular_drift={:.4}\n\
             voicing_onset_softness={:.4}\n\
             phrase_final_creak_onset={:.4}\n\
             abduction_anticipation={:.4}\n\
             aspiration_softness={:.4}\n\
             breath_intake_level={:.4}\n\
             declination_slope={:.4}\n\
             accent_peak_alignment={:.4}\n\
             tempo_elasticity={:.4}\n\
             vot_scale={:.4}\n\
             tract_eigenmodes={:.4},{:.4},{:.4},{:.4}\n\
             timbre_eq_db={:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}\n",
            self.name,
            self.anatomy.tract_length_cm,
            self.anatomy.pharynx_ratio,
            self.anatomy.nasal_length_cm,
            self.anatomy.fold_mass_scale,
            self.anatomy.fold_stiffness_scale,
            self.anatomy.glottal_rest_area_cm2,
            self.anatomy.wall_damping,
            self.anatomy.piriform_length_cm,
            self.anatomy.piriform_asymmetry_cm,
            self.anatomy.vallecula_depth_cm,
            self.anatomy.palatal_vault,
            self.anatomy.sibilant_sharpness,
            self.anatomy.nasal_coupling_bias,
            self.anatomy.lip_protrusion_bias,
            self.anatomy.chest_resonance,
            self.anatomy.room_mix,
            self.anatomy.epilarynx_twang,
            self.anatomy.larynx_height,
            self.anatomy.asymmetry,
            self.anatomy.age_years,
            self.anatomy.gas_sound_speed_cm_s,
            self.anatomy.gas_density_g_cm3,
            self.anatomy.syrinx_ratio,
            self.anatomy.wall_material.as_str(),
            self.anatomy.trachea_length_cm,
            self.anatomy.subglottal_coupling,
            self.anatomy.maxillary_sinus_hz,
            self.anatomy.nasal_tract_damping,
            self.anatomy.vowel_space_expansion,
            self.anatomy.tongue_fronting_bias,
            self.anatomy.incisor_gap_mm,
            self.anatomy.mucosal_ripple,
            self.anatomy.glottal_skew_bias,
            self.anatomy.mic_profile.as_str(),
            self.habits.base_f0_hz,
            self.habits.f0_range_semitones,
            self.habits.speaking_rate,
            self.habits.articulator_stiffness_hz,
            self.habits.jitter_amount,
            self.habits.shimmer_amount,
            self.habits.breathiness,
            self.habits.fry_tendency,
            self.habits.glottal_rd,
            self.habits.gravel,
            self.habits.subharmonic,
            self.habits.vocal_effort,
            self.habits.tremor_amount,
            self.habits.vibrato_depth,
            self.habits.fatigue_rate,
            self.habits.phonation_tension,
            self.habits.prosodic_dynamics,
            self.habits.neuromuscular_drift,
            self.habits.voicing_onset_softness,
            self.habits.phrase_final_creak_onset,
            self.habits.abduction_anticipation,
            self.habits.aspiration_softness,
            self.habits.breath_intake_level,
            self.habits.declination_slope,
            self.habits.accent_peak_alignment,
            self.habits.tempo_elasticity,
            self.habits.vot_scale,
            self.anatomy.tract_eigenmodes[0],
            self.anatomy.tract_eigenmodes[1],
            self.anatomy.tract_eigenmodes[2],
            self.anatomy.tract_eigenmodes[3],
            self.anatomy.timbre_eq_db[0],
            self.anatomy.timbre_eq_db[1],
            self.anatomy.timbre_eq_db[2],
            self.anatomy.timbre_eq_db[3],
            self.anatomy.timbre_eq_db[4],
            self.anatomy.timbre_eq_db[5],
            self.anatomy.timbre_eq_db[6],
            self.anatomy.timbre_eq_db[7],
        )
    }

    /// Parses a [`SpeakerProfile`] from the key-value text format produced by [`Self::to_profile_text`].
    ///
    /// Missing keys inherit defaults from [`Self::neutral_male`].
    ///
    /// # Errors
    /// Returns an error string if a numeric field cannot be parsed.
    #[allow(clippy::too_many_lines)]
    pub fn from_profile_text(text: &str) -> Result<Self, String> {
        let mut profile = Self::neutral_male();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                return Err(format!("line {}: expected key=value", line_no + 1));
            };
            let key = key.trim();
            let val = val.trim();
            let parse_f32 = |v: &str| {
                let parsed = v.parse::<f32>().map_err(|err| {
                    format!("line {}: invalid float for `{key}`: {err}", line_no + 1)
                })?;
                if !parsed.is_finite() {
                    return Err(format!(
                        "line {}: non-finite float for `{key}`",
                        line_no + 1
                    ));
                }
                Ok(parsed)
            };
            match key {
                "name" => val.clone_into(&mut profile.name),
                "tract_length_cm" => profile.anatomy.tract_length_cm = parse_f32(val)?,
                "pharynx_ratio" => profile.anatomy.pharynx_ratio = parse_f32(val)?,
                "nasal_length_cm" => profile.anatomy.nasal_length_cm = parse_f32(val)?,
                "fold_mass_scale" => profile.anatomy.fold_mass_scale = parse_f32(val)?,
                "fold_stiffness_scale" => profile.anatomy.fold_stiffness_scale = parse_f32(val)?,
                "glottal_rest_area_cm2" => profile.anatomy.glottal_rest_area_cm2 = parse_f32(val)?,
                "wall_damping" => profile.anatomy.wall_damping = parse_f32(val)?,
                "piriform_length_cm" => profile.anatomy.piriform_length_cm = parse_f32(val)?,
                "piriform_asymmetry_cm" => {
                    profile.anatomy.piriform_asymmetry_cm = parse_f32(val)?;
                }
                "vallecula_depth_cm" => profile.anatomy.vallecula_depth_cm = parse_f32(val)?,
                "palatal_vault" => profile.anatomy.palatal_vault = parse_f32(val)?,
                "sibilant_sharpness" => profile.anatomy.sibilant_sharpness = parse_f32(val)?,
                "nasal_coupling_bias" => profile.anatomy.nasal_coupling_bias = parse_f32(val)?,
                "lip_protrusion_bias" => profile.anatomy.lip_protrusion_bias = parse_f32(val)?,
                "chest_resonance" => profile.anatomy.chest_resonance = parse_f32(val)?,
                "room_mix" => profile.anatomy.room_mix = parse_f32(val)?,
                "epilarynx_twang" => profile.anatomy.epilarynx_twang = parse_f32(val)?,
                "larynx_height" => profile.anatomy.larynx_height = parse_f32(val)?,
                "asymmetry" => profile.anatomy.asymmetry = parse_f32(val)?,
                "age_years" => profile.anatomy.age_years = parse_f32(val)?,
                "gas_sound_speed_cm_s" => profile.anatomy.gas_sound_speed_cm_s = parse_f32(val)?,
                "gas_density_g_cm3" => profile.anatomy.gas_density_g_cm3 = parse_f32(val)?,
                "syrinx_ratio" => profile.anatomy.syrinx_ratio = parse_f32(val)?,
                "wall_material" => {
                    profile.anatomy.wall_material =
                        WallMaterial::from_name(val).unwrap_or(WallMaterial::LivingMucosa);
                }
                "trachea_length_cm" => profile.anatomy.trachea_length_cm = parse_f32(val)?,
                "subglottal_coupling" => profile.anatomy.subglottal_coupling = parse_f32(val)?,
                "maxillary_sinus_hz" => profile.anatomy.maxillary_sinus_hz = parse_f32(val)?,
                "nasal_tract_damping" => profile.anatomy.nasal_tract_damping = parse_f32(val)?,
                "vowel_space_expansion" => {
                    profile.anatomy.vowel_space_expansion = parse_f32(val)?;
                }
                "tongue_fronting_bias" => profile.anatomy.tongue_fronting_bias = parse_f32(val)?,
                "incisor_gap_mm" => profile.anatomy.incisor_gap_mm = parse_f32(val)?,
                "mucosal_ripple" => profile.anatomy.mucosal_ripple = parse_f32(val)?,
                "glottal_skew_bias" => profile.anatomy.glottal_skew_bias = parse_f32(val)?,
                "mic_profile" => {
                    profile.anatomy.mic_profile =
                        MicProfile::from_name(val).unwrap_or(MicProfile::FlatReference);
                }
                "base_f0_hz" => profile.habits.base_f0_hz = parse_f32(val)?,
                "f0_range_semitones" => profile.habits.f0_range_semitones = parse_f32(val)?,
                "speaking_rate" => profile.habits.speaking_rate = parse_f32(val)?,
                "articulator_stiffness_hz" => {
                    profile.habits.articulator_stiffness_hz = parse_f32(val)?;
                }
                "jitter_amount" => profile.habits.jitter_amount = parse_f32(val)?,
                "shimmer_amount" => profile.habits.shimmer_amount = parse_f32(val)?,
                "breathiness" => profile.habits.breathiness = parse_f32(val)?,
                "fry_tendency" => profile.habits.fry_tendency = parse_f32(val)?,
                "glottal_rd" => profile.habits.glottal_rd = parse_f32(val)?,
                "gravel" => profile.habits.gravel = parse_f32(val)?,
                "subharmonic" => profile.habits.subharmonic = parse_f32(val)?,
                "vocal_effort" => profile.habits.vocal_effort = parse_f32(val)?,
                "tremor_amount" => profile.habits.tremor_amount = parse_f32(val)?,
                "vibrato_depth" => profile.habits.vibrato_depth = parse_f32(val)?,
                "fatigue_rate" => profile.habits.fatigue_rate = parse_f32(val)?,
                "phonation_tension" => profile.habits.phonation_tension = parse_f32(val)?,
                "prosodic_dynamics" => profile.habits.prosodic_dynamics = parse_f32(val)?,
                "neuromuscular_drift" => profile.habits.neuromuscular_drift = parse_f32(val)?,
                "voicing_onset_softness" => {
                    profile.habits.voicing_onset_softness = parse_f32(val)?;
                }
                "phrase_final_creak_onset" => {
                    profile.habits.phrase_final_creak_onset = parse_f32(val)?;
                }
                "abduction_anticipation" => {
                    profile.habits.abduction_anticipation = parse_f32(val)?;
                }
                "aspiration_softness" => profile.habits.aspiration_softness = parse_f32(val)?,
                "breath_intake_level" => profile.habits.breath_intake_level = parse_f32(val)?,
                "declination_slope" => profile.habits.declination_slope = parse_f32(val)?,
                "accent_peak_alignment" => {
                    profile.habits.accent_peak_alignment = parse_f32(val)?;
                }
                "tempo_elasticity" => profile.habits.tempo_elasticity = parse_f32(val)?,
                "vot_scale" => profile.habits.vot_scale = parse_f32(val)?,
                "tract_eigenmodes" => {
                    let parts: Vec<&str> = val.split(',').collect();
                    if parts.len() != 4 {
                        return Err(format!(
                            "line {}: expected 4 comma-separated floats for `tract_eigenmodes`, got {}",
                            line_no + 1,
                            parts.len()
                        ));
                    }
                    for (slot, part) in profile.anatomy.tract_eigenmodes.iter_mut().zip(parts) {
                        *slot = parse_f32(part.trim())?;
                    }
                }
                "timbre_eq_db" => {
                    let parts: Vec<&str> = val.split(',').collect();
                    if parts.len() != 8 {
                        return Err(format!(
                            "line {}: expected 8 comma-separated floats for `timbre_eq_db`, got {}",
                            line_no + 1,
                            parts.len()
                        ));
                    }
                    for (slot, part) in profile.anatomy.timbre_eq_db.iter_mut().zip(parts) {
                        *slot = parse_f32(part.trim())?;
                    }
                }
                _ => {}
            }
        }
        profile.anatomy.clamp_dna();
        profile.habits.clamp_dna();
        Ok(profile)
    }

    /// Saves this speaker profile to disk.
    ///
    /// # Errors
    /// Returns an [`std::io::Error`] if the file cannot be written.
    pub fn save_to_file<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        std::fs::write(path, self.to_profile_text())
    }

    /// Loads a speaker profile from disk.
    ///
    /// # Errors
    /// Returns an [`std::io::Error`] if the file cannot be read or parsed.
    pub fn load_from_file<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_profile_text(&text)
            .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg))
    }
}

struct CharacterSpec {
    id: &'static str,
    display_name: &'static str,
    gender: CharacterGender,
    age_years: u8,
    archetype: &'static str,
    tract_length_cm: f32,
    pharynx_ratio: f32,
    nasal_length_cm: f32,
    fold_mass_scale: f32,
    fold_stiffness_scale: f32,
    glottal_rest_area_cm2: f32,
    wall_damping: f32,
    piriform_length_cm: f32,
    piriform_asymmetry_cm: f32,
    vallecula_depth_cm: f32,
    palatal_vault: f32,
    sibilant_sharpness: f32,
    nasal_coupling_bias: f32,
    lip_protrusion_bias: f32,
    chest_resonance: f32,
    tract_eigenmodes: [f32; 4],
    epilarynx_twang: f32,
    larynx_height: f32,
    asymmetry: f32,
    trachea_length_cm: f32,
    subglottal_coupling: f32,
    maxillary_sinus_hz: f32,
    nasal_tract_damping: f32,
    vowel_space_expansion: f32,
    tongue_fronting_bias: f32,
    incisor_gap_mm: f32,
    mucosal_ripple: f32,
    glottal_skew_bias: f32,
    mic_profile: MicProfile,
    base_f0_hz: f32,
    f0_range_semitones: f32,
    speaking_rate: f32,
    articulator_stiffness_hz: f32,
    jitter_amount: f32,
    shimmer_amount: f32,
    breathiness: f32,
    fry_tendency: f32,
    glottal_rd: f32,
    gravel: f32,
    subharmonic: f32,
    vocal_effort: f32,
    tremor_amount: f32,
    fatigue_rate: f32,
    phonation_tension: f32,
    prosodic_dynamics: f32,
    neuromuscular_drift: f32,
    voicing_onset_softness: f32,
    phrase_final_creak_onset: f32,
    abduction_anticipation: f32,
    aspiration_softness: f32,
    breath_intake_level: f32,
    declination_slope: f32,
    accent_peak_alignment: f32,
    tempo_elasticity: f32,
    vot_scale: f32,
}

impl CharacterSpec {
    fn to_profile(&self) -> SpeakerProfile {
        SpeakerProfile {
            name: String::from(self.id),
            anatomy: Anatomy {
                tract_length_cm: self.tract_length_cm,
                pharynx_ratio: self.pharynx_ratio,
                nasal_length_cm: self.nasal_length_cm,
                fold_mass_scale: self.fold_mass_scale,
                fold_stiffness_scale: self.fold_stiffness_scale,
                glottal_rest_area_cm2: self.glottal_rest_area_cm2,
                wall_damping: self.wall_damping,
                piriform_length_cm: self.piriform_length_cm,
                piriform_asymmetry_cm: self.piriform_asymmetry_cm,
                vallecula_depth_cm: self.vallecula_depth_cm,
                palatal_vault: self.palatal_vault,
                sibilant_sharpness: self.sibilant_sharpness,
                nasal_coupling_bias: self.nasal_coupling_bias,
                lip_protrusion_bias: self.lip_protrusion_bias,
                chest_resonance: self.chest_resonance,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: self.tract_eigenmodes,
                epilarynx_twang: self.epilarynx_twang,
                larynx_height: self.larynx_height,
                asymmetry: self.asymmetry,
                age_years: f32::from(self.age_years),
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
                trachea_length_cm: self.trachea_length_cm,
                subglottal_coupling: self.subglottal_coupling,
                maxillary_sinus_hz: self.maxillary_sinus_hz,
                nasal_tract_damping: self.nasal_tract_damping,
                vowel_space_expansion: self.vowel_space_expansion,
                tongue_fronting_bias: self.tongue_fronting_bias,
                incisor_gap_mm: self.incisor_gap_mm,
                mucosal_ripple: self.mucosal_ripple,
                glottal_skew_bias: self.glottal_skew_bias,
                mic_profile: self.mic_profile,
            },
            habits: SpeakingHabits {
                base_f0_hz: self.base_f0_hz,
                f0_range_semitones: self.f0_range_semitones,
                speaking_rate: self.speaking_rate,
                articulator_stiffness_hz: self.articulator_stiffness_hz,
                jitter_amount: self.jitter_amount,
                shimmer_amount: self.shimmer_amount,
                breathiness: self.breathiness,
                fry_tendency: self.fry_tendency,
                glottal_rd: self.glottal_rd,
                gravel: self.gravel,
                subharmonic: self.subharmonic,
                vocal_effort: self.vocal_effort,
                tremor_amount: self.tremor_amount,
                vibrato_depth: 0.0,
                fatigue_rate: self.fatigue_rate,
                phonation_tension: self.phonation_tension,
                prosodic_dynamics: self.prosodic_dynamics,
                neuromuscular_drift: self.neuromuscular_drift,
                voicing_onset_softness: self.voicing_onset_softness,
                phrase_final_creak_onset: self.phrase_final_creak_onset,
                abduction_anticipation: self.abduction_anticipation,
                aspiration_softness: self.aspiration_softness,
                breath_intake_level: self.breath_intake_level,
                declination_slope: self.declination_slope,
                accent_peak_alignment: self.accent_peak_alignment,
                tempo_elasticity: self.tempo_elasticity,
                vot_scale: self.vot_scale,
            },
        }
    }

    fn to_info(&self) -> CharacterInfo {
        CharacterInfo {
            id: self.id,
            display_name: self.display_name,
            gender: self.gender,
            age_years: self.age_years,
            archetype: self.archetype,
            profile: self.to_profile(),
        }
    }
}

const CHARACTER_SPECS: [CharacterSpec; 20] = [
    // --- 10 Female Base Characters (2 each at ages 18, 21, 30, 40, 60) ---
    CharacterSpec {
        id: "chloe",
        display_name: "Chloe",
        gender: CharacterGender::Female,
        age_years: 18,
        archetype: "Airy bright fast young soprano",
        tract_length_cm: 14.2,
        pharynx_ratio: 0.40,
        nasal_length_cm: 10.2,
        fold_mass_scale: 0.63,
        fold_stiffness_scale: 1.19,
        glottal_rest_area_cm2: 0.023,
        wall_damping: 0.0092,
        piriform_length_cm: 1.46,
        piriform_asymmetry_cm: 0.14,
        vallecula_depth_cm: 0.78,
        palatal_vault: 0.52,
        sibilant_sharpness: -0.03,
        nasal_coupling_bias: 0.08,
        lip_protrusion_bias: -0.34,
        chest_resonance: 0.25,
        tract_eigenmodes: [0.19, -0.14, 0.16, 0.14],
        epilarynx_twang: 0.23,
        larynx_height: 0.34,
        asymmetry: 0.0,
        trachea_length_cm: 10.2,
        subglottal_coupling: 0.15,
        maxillary_sinus_hz: 1040.0,
        nasal_tract_damping: 0.76,
        vowel_space_expansion: 1.07,
        tongue_fronting_bias: 0.36,
        incisor_gap_mm: 1.18,
        mucosal_ripple: 0.11,
        glottal_skew_bias: 0.04,
        mic_profile: MicProfile::StudioCondenser,
        base_f0_hz: 224.0,
        f0_range_semitones: 8.6,
        speaking_rate: 1.02,
        articulator_stiffness_hz: 36.8,
        jitter_amount: 0.0054,
        shimmer_amount: 0.0168,
        breathiness: 0.088,
        fry_tendency: 0.03,
        glottal_rd: 1.04,
        gravel: 0.0,
        subharmonic: 0.0,
        vocal_effort: 0.56,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.10,
        prosodic_dynamics: 1.32,
        neuromuscular_drift: 0.29,
        voicing_onset_softness: 0.42,
        phrase_final_creak_onset: 0.92,
        abduction_anticipation: 0.56,
        aspiration_softness: 0.44,
        breath_intake_level: 0.42,
        declination_slope: 0.68,
        accent_peak_alignment: -0.46,
        tempo_elasticity: 0.74,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "maya",
        display_name: "Maya",
        gender: CharacterGender::Female,
        age_years: 18,
        archetype: "Warm relaxed fuller alto-leaning teen",
        tract_length_cm: 15.0,
        pharynx_ratio: 0.44,
        nasal_length_cm: 10.9,
        fold_mass_scale: 0.77,
        fold_stiffness_scale: 1.06,
        glottal_rest_area_cm2: 0.025,
        wall_damping: 0.0148,
        piriform_length_cm: 1.74,
        piriform_asymmetry_cm: 0.29,
        vallecula_depth_cm: 1.14,
        palatal_vault: -0.28,
        sibilant_sharpness: -0.16,
        nasal_coupling_bias: -0.06,
        lip_protrusion_bias: 0.32,
        chest_resonance: 0.36,
        tract_eigenmodes: [-0.15, 0.14, -0.12, 0.11],
        epilarynx_twang: 0.15,
        larynx_height: -0.16,
        asymmetry: 0.0,
        trachea_length_cm: 10.9,
        subglottal_coupling: 0.41,
        maxillary_sinus_hz: 810.0,
        nasal_tract_damping: 1.22,
        vowel_space_expansion: 0.89,
        tongue_fronting_bias: -0.24,
        incisor_gap_mm: 2.16,
        mucosal_ripple: 0.27,
        glottal_skew_bias: -0.16,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 194.0,
        f0_range_semitones: 6.8,
        speaking_rate: 0.91,
        articulator_stiffness_hz: 27.6,
        jitter_amount: 0.0059,
        shimmer_amount: 0.0184,
        breathiness: 0.094,
        fry_tendency: 0.16,
        glottal_rd: 1.15,
        gravel: 0.015,
        subharmonic: 0.0,
        vocal_effort: 0.42,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.22,
        prosodic_dynamics: 0.90,
        neuromuscular_drift: 0.33,
        voicing_onset_softness: 0.64,
        phrase_final_creak_onset: 0.66,
        abduction_anticipation: 0.70,
        aspiration_softness: 0.72,
        breath_intake_level: 0.50,
        declination_slope: 1.14,
        accent_peak_alignment: 0.44,
        tempo_elasticity: 0.58,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "zoe",
        display_name: "Zoe",
        gender: CharacterGender::Female,
        age_years: 21,
        archetype: "Crisp punchy hyper-articulate presenter",
        tract_length_cm: 14.3,
        pharynx_ratio: 0.41,
        nasal_length_cm: 10.4,
        fold_mass_scale: 0.66,
        fold_stiffness_scale: 1.17,
        glottal_rest_area_cm2: 0.019,
        wall_damping: 0.0086,
        piriform_length_cm: 1.54,
        piriform_asymmetry_cm: 0.36,
        vallecula_depth_cm: 0.86,
        palatal_vault: 0.38,
        sibilant_sharpness: -0.02,
        nasal_coupling_bias: -0.14,
        lip_protrusion_bias: -0.28,
        chest_resonance: 0.27,
        tract_eigenmodes: [0.16, -0.08, 0.20, -0.14],
        epilarynx_twang: 0.24,
        larynx_height: 0.22,
        asymmetry: 0.0,
        trachea_length_cm: 10.35,
        subglottal_coupling: 0.21,
        maxillary_sinus_hz: 980.0,
        nasal_tract_damping: 0.84,
        vowel_space_expansion: 1.15,
        tongue_fronting_bias: 0.32,
        incisor_gap_mm: 1.04,
        mucosal_ripple: 0.13,
        glottal_skew_bias: 0.18,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 214.0,
        f0_range_semitones: 7.8,
        speaking_rate: 1.01,
        articulator_stiffness_hz: 38.8,
        jitter_amount: 0.0052,
        shimmer_amount: 0.0160,
        breathiness: 0.052,
        fry_tendency: 0.04,
        glottal_rd: 0.94,
        gravel: 0.005,
        subharmonic: 0.0,
        vocal_effort: 0.64,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.20,
        prosodic_dynamics: 1.22,
        neuromuscular_drift: 0.28,
        voicing_onset_softness: 0.26,
        phrase_final_creak_onset: 0.89,
        abduction_anticipation: 0.38,
        aspiration_softness: 0.34,
        breath_intake_level: 0.24,
        declination_slope: 0.86,
        accent_peak_alignment: -0.58,
        tempo_elasticity: 0.44,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "aria",
        display_name: "Aria",
        gender: CharacterGender::Female,
        age_years: 21,
        archetype: "Velvety soft airy intimate storyteller",
        tract_length_cm: 14.9,
        pharynx_ratio: 0.43,
        nasal_length_cm: 10.8,
        fold_mass_scale: 0.72,
        fold_stiffness_scale: 1.08,
        glottal_rest_area_cm2: 0.026,
        wall_damping: 0.0154,
        piriform_length_cm: 1.68,
        piriform_asymmetry_cm: 0.11,
        vallecula_depth_cm: 1.06,
        palatal_vault: 0.12,
        sibilant_sharpness: -0.19,
        nasal_coupling_bias: 0.18,
        lip_protrusion_bias: 0.18,
        chest_resonance: 0.29,
        tract_eigenmodes: [-0.06, 0.08, -0.16, 0.18],
        epilarynx_twang: 0.14,
        larynx_height: -0.06,
        asymmetry: 0.0,
        trachea_length_cm: 10.75,
        subglottal_coupling: 0.33,
        maxillary_sinus_hz: 895.0,
        nasal_tract_damping: 1.12,
        vowel_space_expansion: 0.95,
        tongue_fronting_bias: 0.06,
        incisor_gap_mm: 2.34,
        mucosal_ripple: 0.30,
        glottal_skew_bias: -0.21,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 204.0,
        f0_range_semitones: 7.7,
        speaking_rate: 0.92,
        articulator_stiffness_hz: 28.4,
        jitter_amount: 0.0061,
        shimmer_amount: 0.0188,
        breathiness: 0.105,
        fry_tendency: 0.05,
        glottal_rd: 1.18,
        gravel: 0.0,
        subharmonic: 0.0,
        vocal_effort: 0.38,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.28,
        prosodic_dynamics: 1.06,
        neuromuscular_drift: 0.34,
        voicing_onset_softness: 0.72,
        phrase_final_creak_onset: 0.82,
        abduction_anticipation: 0.82,
        aspiration_softness: 0.84,
        breath_intake_level: 0.66,
        declination_slope: 0.78,
        accent_peak_alignment: 0.52,
        tempo_elasticity: 0.80,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "elena",
        display_name: "Elena",
        gender: CharacterGender::Female,
        age_years: 30,
        archetype: "Clear resonant articulate broadcast narrator",
        tract_length_cm: 14.6,
        pharynx_ratio: 0.42,
        nasal_length_cm: 10.6,
        fold_mass_scale: 0.72,
        fold_stiffness_scale: 1.13,
        glottal_rest_area_cm2: 0.020,
        wall_damping: 0.0096,
        piriform_length_cm: 1.62,
        piriform_asymmetry_cm: 0.27,
        vallecula_depth_cm: 0.98,
        palatal_vault: 0.34,
        sibilant_sharpness: -0.05,
        nasal_coupling_bias: 0.02,
        lip_protrusion_bias: -0.12,
        chest_resonance: 0.30,
        tract_eigenmodes: [0.14, 0.04, 0.12, -0.06],
        epilarynx_twang: 0.23,
        larynx_height: 0.12,
        asymmetry: 0.0,
        trachea_length_cm: 10.6,
        subglottal_coupling: 0.27,
        maxillary_sinus_hz: 925.0,
        nasal_tract_damping: 0.91,
        vowel_space_expansion: 1.12,
        tongue_fronting_bias: 0.18,
        incisor_gap_mm: 1.36,
        mucosal_ripple: 0.17,
        glottal_skew_bias: 0.11,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 196.0,
        f0_range_semitones: 7.9,
        speaking_rate: 0.99,
        articulator_stiffness_hz: 36.4,
        jitter_amount: 0.0062,
        shimmer_amount: 0.0195,
        breathiness: 0.068,
        fry_tendency: 0.05,
        glottal_rd: 0.98,
        gravel: 0.008,
        subharmonic: 0.0,
        vocal_effort: 0.56,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.08,
        prosodic_dynamics: 1.18,
        neuromuscular_drift: 0.33,
        voicing_onset_softness: 0.34,
        phrase_final_creak_onset: 0.86,
        abduction_anticipation: 0.46,
        aspiration_softness: 0.48,
        breath_intake_level: 0.28,
        declination_slope: 1.02,
        accent_peak_alignment: -0.22,
        tempo_elasticity: 0.48,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "nadia",
        display_name: "Nadia",
        gender: CharacterGender::Female,
        age_years: 30,
        archetype: "Velvety husky intimate low-pitched contralto",
        tract_length_cm: 15.6,
        pharynx_ratio: 0.46,
        nasal_length_cm: 11.4,
        fold_mass_scale: 0.86,
        fold_stiffness_scale: 1.01,
        glottal_rest_area_cm2: 0.025,
        wall_damping: 0.0156,
        piriform_length_cm: 1.94,
        piriform_asymmetry_cm: 0.48,
        vallecula_depth_cm: 1.34,
        palatal_vault: -0.36,
        sibilant_sharpness: -0.21,
        nasal_coupling_bias: -0.08,
        lip_protrusion_bias: 0.36,
        chest_resonance: 0.38,
        tract_eigenmodes: [-0.19, 0.18, -0.14, 0.15],
        epilarynx_twang: 0.16,
        larynx_height: -0.28,
        asymmetry: 0.030,
        trachea_length_cm: 11.6,
        subglottal_coupling: 0.54,
        maxillary_sinus_hz: 735.0,
        nasal_tract_damping: 1.34,
        vowel_space_expansion: 0.92,
        tongue_fronting_bias: -0.32,
        incisor_gap_mm: 2.48,
        mucosal_ripple: 0.44,
        glottal_skew_bias: -0.14,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 174.0,
        f0_range_semitones: 6.7,
        speaking_rate: 0.90,
        articulator_stiffness_hz: 28.8,
        jitter_amount: 0.0070,
        shimmer_amount: 0.0220,
        breathiness: 0.096,
        fry_tendency: 0.19,
        glottal_rd: 1.14,
        gravel: 0.10,
        subharmonic: 0.025,
        vocal_effort: 0.46,
        tremor_amount: 0.0,
        fatigue_rate: 0.01,
        phonation_tension: -0.16,
        prosodic_dynamics: 0.96,
        neuromuscular_drift: 0.37,
        voicing_onset_softness: 0.58,
        phrase_final_creak_onset: 0.67,
        abduction_anticipation: 0.65,
        aspiration_softness: 0.78,
        breath_intake_level: 0.54,
        declination_slope: 1.30,
        accent_peak_alignment: 0.36,
        tempo_elasticity: 0.66,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "claire",
        display_name: "Claire",
        gender: CharacterGender::Female,
        age_years: 40,
        archetype: "Crisp fronted high-palate executive",
        tract_length_cm: 14.5,
        pharynx_ratio: 0.41,
        nasal_length_cm: 10.5,
        fold_mass_scale: 0.74,
        fold_stiffness_scale: 1.14,
        glottal_rest_area_cm2: 0.019,
        wall_damping: 0.0084,
        piriform_length_cm: 1.58,
        piriform_asymmetry_cm: 0.41,
        vallecula_depth_cm: 0.91,
        palatal_vault: 0.58,
        sibilant_sharpness: -0.04,
        nasal_coupling_bias: -0.20,
        lip_protrusion_bias: -0.38,
        chest_resonance: 0.26,
        tract_eigenmodes: [0.21, -0.12, 0.18, -0.16],
        epilarynx_twang: 0.24,
        larynx_height: 0.18,
        asymmetry: 0.005,
        trachea_length_cm: 10.5,
        subglottal_coupling: 0.19,
        maxillary_sinus_hz: 955.0,
        nasal_tract_damping: 0.81,
        vowel_space_expansion: 1.14,
        tongue_fronting_bias: 0.39,
        incisor_gap_mm: 1.10,
        mucosal_ripple: 0.15,
        glottal_skew_bias: 0.21,
        mic_profile: MicProfile::StudioCondenser,
        base_f0_hz: 188.0,
        f0_range_semitones: 6.9,
        speaking_rate: 1.00,
        articulator_stiffness_hz: 39.2,
        jitter_amount: 0.0060,
        shimmer_amount: 0.0188,
        breathiness: 0.050,
        fry_tendency: 0.07,
        glottal_rd: 0.95,
        gravel: 0.015,
        subharmonic: 0.0,
        vocal_effort: 0.62,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.26,
        prosodic_dynamics: 1.08,
        neuromuscular_drift: 0.32,
        voicing_onset_softness: 0.23,
        phrase_final_creak_onset: 0.83,
        abduction_anticipation: 0.34,
        aspiration_softness: 0.32,
        breath_intake_level: 0.20,
        declination_slope: 1.44,
        accent_peak_alignment: -0.64,
        tempo_elasticity: 0.40,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "simone",
        display_name: "Simone",
        gender: CharacterGender::Female,
        age_years: 40,
        archetype: "Smoky breathy resonant rich theater alto",
        tract_length_cm: 15.4,
        pharynx_ratio: 0.46,
        nasal_length_cm: 11.2,
        fold_mass_scale: 0.82,
        fold_stiffness_scale: 1.03,
        glottal_rest_area_cm2: 0.026,
        wall_damping: 0.0142,
        piriform_length_cm: 1.88,
        piriform_asymmetry_cm: 0.33,
        vallecula_depth_cm: 1.26,
        palatal_vault: -0.18,
        sibilant_sharpness: -0.12,
        nasal_coupling_bias: 0.20,
        lip_protrusion_bias: 0.34,
        chest_resonance: 0.38,
        tract_eigenmodes: [-0.14, 0.20, 0.08, 0.19],
        epilarynx_twang: 0.18,
        larynx_height: -0.22,
        asymmetry: 0.022,
        trachea_length_cm: 11.4,
        subglottal_coupling: 0.49,
        maxillary_sinus_hz: 780.0,
        nasal_tract_damping: 0.72,
        vowel_space_expansion: 1.16,
        tongue_fronting_bias: -0.18,
        incisor_gap_mm: 1.88,
        mucosal_ripple: 0.36,
        glottal_skew_bias: -0.12,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 182.0,
        f0_range_semitones: 8.5,
        speaking_rate: 0.93,
        articulator_stiffness_hz: 32.4,
        jitter_amount: 0.0065,
        shimmer_amount: 0.0205,
        breathiness: 0.102,
        fry_tendency: 0.09,
        glottal_rd: 1.16,
        gravel: 0.065,
        subharmonic: 0.015,
        vocal_effort: 0.52,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.20,
        prosodic_dynamics: 1.38,
        neuromuscular_drift: 0.35,
        voicing_onset_softness: 0.54,
        phrase_final_creak_onset: 0.84,
        abduction_anticipation: 0.68,
        aspiration_softness: 0.66,
        breath_intake_level: 0.60,
        declination_slope: 0.92,
        accent_peak_alignment: 0.28,
        tempo_elasticity: 0.82,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "eleanor",
        display_name: "Eleanor",
        gender: CharacterGender::Female,
        age_years: 60,
        archetype: "Distinguished clear warm matriarch",
        tract_length_cm: 15.1,
        pharynx_ratio: 0.44,
        nasal_length_cm: 11.1,
        fold_mass_scale: 0.82,
        fold_stiffness_scale: 1.03,
        glottal_rest_area_cm2: 0.025,
        wall_damping: 0.0124,
        piriform_length_cm: 1.79,
        piriform_asymmetry_cm: 0.22,
        vallecula_depth_cm: 1.19,
        palatal_vault: 0.26,
        sibilant_sharpness: -0.14,
        nasal_coupling_bias: 0.14,
        lip_protrusion_bias: 0.12,
        chest_resonance: 0.32,
        tract_eigenmodes: [0.10, 0.11, 0.10, -0.12],
        epilarynx_twang: 0.21,
        larynx_height: 0.02,
        asymmetry: 0.020,
        trachea_length_cm: 11.15,
        subglottal_coupling: 0.37,
        maxillary_sinus_hz: 845.0,
        nasal_tract_damping: 1.04,
        vowel_space_expansion: 1.08,
        tongue_fronting_bias: 0.10,
        incisor_gap_mm: 1.96,
        mucosal_ripple: 0.40,
        glottal_skew_bias: -0.08,
        mic_profile: MicProfile::StudioCondenser,
        base_f0_hz: 168.0,
        f0_range_semitones: 7.4,
        speaking_rate: 0.92,
        articulator_stiffness_hz: 31.8,
        jitter_amount: 0.0078,
        shimmer_amount: 0.0245,
        breathiness: 0.098,
        fry_tendency: 0.09,
        glottal_rd: 1.12,
        gravel: 0.035,
        subharmonic: 0.008,
        vocal_effort: 0.48,
        tremor_amount: 0.035,
        fatigue_rate: 0.02,
        phonation_tension: -0.12,
        prosodic_dynamics: 1.14,
        neuromuscular_drift: 0.42,
        voicing_onset_softness: 0.60,
        phrase_final_creak_onset: 0.75,
        abduction_anticipation: 0.62,
        aspiration_softness: 0.68,
        breath_intake_level: 0.56,
        declination_slope: 1.06,
        accent_peak_alignment: 0.18,
        tempo_elasticity: 0.72,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "marta",
        display_name: "Marta",
        gender: CharacterGender::Female,
        age_years: 60,
        archetype: "Weathered deep husky earthy mentor",
        tract_length_cm: 15.7,
        pharynx_ratio: 0.47,
        nasal_length_cm: 11.5,
        fold_mass_scale: 0.90,
        fold_stiffness_scale: 0.96,
        glottal_rest_area_cm2: 0.023,
        wall_damping: 0.0158,
        piriform_length_cm: 1.99,
        piriform_asymmetry_cm: 0.54,
        vallecula_depth_cm: 1.42,
        palatal_vault: -0.44,
        sibilant_sharpness: -0.22,
        nasal_coupling_bias: -0.10,
        lip_protrusion_bias: 0.42,
        chest_resonance: 0.37,
        tract_eigenmodes: [-0.21, 0.21, -0.18, 0.16],
        epilarynx_twang: 0.22,
        larynx_height: -0.34,
        asymmetry: 0.032,
        trachea_length_cm: 11.8,
        subglottal_coupling: 0.59,
        maxillary_sinus_hz: 715.0,
        nasal_tract_damping: 1.42,
        vowel_space_expansion: 0.91,
        tongue_fronting_bias: -0.34,
        incisor_gap_mm: 2.62,
        mucosal_ripple: 0.56,
        glottal_skew_bias: 0.07,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 160.0,
        f0_range_semitones: 6.4,
        speaking_rate: 0.90,
        articulator_stiffness_hz: 26.8,
        jitter_amount: 0.0086,
        shimmer_amount: 0.0272,
        breathiness: 0.076,
        fry_tendency: 0.12,
        glottal_rd: 1.02,
        gravel: 0.13,
        subharmonic: 0.03,
        vocal_effort: 0.54,
        tremor_amount: 0.035,
        fatigue_rate: 0.03,
        phonation_tension: 0.14,
        prosodic_dynamics: 0.94,
        neuromuscular_drift: 0.45,
        voicing_onset_softness: 0.40,
        phrase_final_creak_onset: 0.72,
        abduction_anticipation: 0.54,
        aspiration_softness: 0.76,
        breath_intake_level: 0.48,
        declination_slope: 1.28,
        accent_peak_alignment: 0.08,
        tempo_elasticity: 0.54,
        vot_scale: 1.0,
    },
    // --- 10 Male Base Characters (2 each at ages 18, 21, 30, 40, 60) ---
    CharacterSpec {
        id: "liam",
        display_name: "Liam",
        gender: CharacterGender::Male,
        age_years: 18,
        archetype: "Bright energetic youthful tenor",
        tract_length_cm: 16.4,
        pharynx_ratio: 0.47,
        nasal_length_cm: 11.6,
        fold_mass_scale: 0.94,
        fold_stiffness_scale: 1.11,
        glottal_rest_area_cm2: 0.014,
        wall_damping: 0.0088,
        piriform_length_cm: 1.91,
        piriform_asymmetry_cm: 0.19,
        vallecula_depth_cm: 1.11,
        palatal_vault: 0.42,
        sibilant_sharpness: 0.04,
        nasal_coupling_bias: 0.10,
        lip_protrusion_bias: -0.30,
        chest_resonance: 0.36,
        tract_eigenmodes: [0.18, -0.15, 0.17, -0.08],
        epilarynx_twang: 0.36,
        larynx_height: 0.32,
        asymmetry: 0.0,
        trachea_length_cm: 12.2,
        subglottal_coupling: 0.23,
        maxillary_sinus_hz: 760.0,
        nasal_tract_damping: 0.79,
        vowel_space_expansion: 1.05,
        tongue_fronting_bias: 0.34,
        incisor_gap_mm: 1.14,
        mucosal_ripple: 0.09,
        glottal_skew_bias: 0.10,
        mic_profile: MicProfile::StudioCondenser,
        base_f0_hz: 142.0,
        f0_range_semitones: 8.2,
        speaking_rate: 1.00,
        articulator_stiffness_hz: 36.2,
        jitter_amount: 0.0055,
        shimmer_amount: 0.0170,
        breathiness: 0.052,
        fry_tendency: 0.12,
        glottal_rd: 0.82,
        gravel: 0.0,
        subharmonic: 0.0,
        vocal_effort: 0.58,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.06,
        prosodic_dynamics: 1.30,
        neuromuscular_drift: 0.30,
        voicing_onset_softness: 0.30,
        phrase_final_creak_onset: 0.88,
        abduction_anticipation: 0.48,
        aspiration_softness: 0.36,
        breath_intake_level: 0.36,
        declination_slope: 0.72,
        accent_peak_alignment: -0.40,
        tempo_elasticity: 0.70,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "noah",
        display_name: "Noah",
        gender: CharacterGender::Male,
        age_years: 18,
        archetype: "Laid-back warm sleepy young baritone",
        tract_length_cm: 17.4,
        pharynx_ratio: 0.51,
        nasal_length_cm: 12.3,
        fold_mass_scale: 1.11,
        fold_stiffness_scale: 1.00,
        glottal_rest_area_cm2: 0.019,
        wall_damping: 0.0150,
        piriform_length_cm: 2.14,
        piriform_asymmetry_cm: 0.38,
        vallecula_depth_cm: 1.48,
        palatal_vault: -0.24,
        sibilant_sharpness: -0.10,
        nasal_coupling_bias: -0.04,
        lip_protrusion_bias: 0.28,
        chest_resonance: 0.46,
        tract_eigenmodes: [-0.13, 0.13, -0.11, 0.13],
        epilarynx_twang: 0.13,
        larynx_height: -0.14,
        asymmetry: 0.0,
        trachea_length_cm: 13.1,
        subglottal_coupling: 0.45,
        maxillary_sinus_hz: 655.0,
        nasal_tract_damping: 1.26,
        vowel_space_expansion: 0.88,
        tongue_fronting_bias: -0.22,
        incisor_gap_mm: 2.04,
        mucosal_ripple: 0.24,
        glottal_skew_bias: -0.19,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 126.0,
        f0_range_semitones: 6.6,
        speaking_rate: 0.90,
        articulator_stiffness_hz: 26.6,
        jitter_amount: 0.0058,
        shimmer_amount: 0.0182,
        breathiness: 0.098,
        fry_tendency: 0.16,
        glottal_rd: 0.97,
        gravel: 0.015,
        subharmonic: 0.0,
        vocal_effort: 0.46,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.18,
        prosodic_dynamics: 0.86,
        neuromuscular_drift: 0.33,
        voicing_onset_softness: 0.66,
        phrase_final_creak_onset: 0.77,
        abduction_anticipation: 0.72,
        aspiration_softness: 0.64,
        breath_intake_level: 0.46,
        declination_slope: 1.10,
        accent_peak_alignment: 0.48,
        tempo_elasticity: 0.56,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "ethan",
        display_name: "Ethan",
        gender: CharacterGender::Male,
        age_years: 21,
        archetype: "Crisp punchy high-energy host",
        tract_length_cm: 16.6,
        pharynx_ratio: 0.48,
        nasal_length_cm: 11.7,
        fold_mass_scale: 1.01,
        fold_stiffness_scale: 1.09,
        glottal_rest_area_cm2: 0.011,
        wall_damping: 0.0085,
        piriform_length_cm: 2.02,
        piriform_asymmetry_cm: 0.45,
        vallecula_depth_cm: 1.22,
        palatal_vault: 0.48,
        sibilant_sharpness: 0.07,
        nasal_coupling_bias: -0.16,
        lip_protrusion_bias: -0.36,
        chest_resonance: 0.37,
        tract_eigenmodes: [0.20, -0.09, 0.21, -0.15],
        epilarynx_twang: 0.46,
        larynx_height: 0.24,
        asymmetry: 0.0,
        trachea_length_cm: 12.45,
        subglottal_coupling: 0.29,
        maxillary_sinus_hz: 745.0,
        nasal_tract_damping: 0.88,
        vowel_space_expansion: 1.13,
        tongue_fronting_bias: 0.29,
        incisor_gap_mm: 0.94,
        mucosal_ripple: 0.14,
        glottal_skew_bias: 0.22,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 132.0,
        f0_range_semitones: 7.0,
        speaking_rate: 0.99,
        articulator_stiffness_hz: 39.4,
        jitter_amount: 0.0053,
        shimmer_amount: 0.0162,
        breathiness: 0.036,
        fry_tendency: 0.13,
        glottal_rd: 0.80,
        gravel: 0.01,
        subharmonic: 0.0,
        vocal_effort: 0.66,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.24,
        prosodic_dynamics: 1.18,
        neuromuscular_drift: 0.28,
        voicing_onset_softness: 0.24,
        phrase_final_creak_onset: 0.90,
        abduction_anticipation: 0.36,
        aspiration_softness: 0.26,
        breath_intake_level: 0.22,
        declination_slope: 0.84,
        accent_peak_alignment: -0.68,
        tempo_elasticity: 0.42,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "devon",
        display_name: "Devon",
        gender: CharacterGender::Male,
        age_years: 21,
        archetype: "Velvety low-key late-night podcast baritone",
        tract_length_cm: 17.8,
        pharynx_ratio: 0.52,
        nasal_length_cm: 12.6,
        fold_mass_scale: 1.22,
        fold_stiffness_scale: 0.97,
        glottal_rest_area_cm2: 0.020,
        wall_damping: 0.0155,
        piriform_length_cm: 2.28,
        piriform_asymmetry_cm: 0.31,
        vallecula_depth_cm: 1.64,
        palatal_vault: -0.32,
        sibilant_sharpness: -0.15,
        nasal_coupling_bias: 0.12,
        lip_protrusion_bias: 0.40,
        chest_resonance: 0.50,
        tract_eigenmodes: [-0.18, 0.16, -0.15, 0.18],
        epilarynx_twang: 0.11,
        larynx_height: -0.24,
        asymmetry: 0.005,
        trachea_length_cm: 13.7,
        subglottal_coupling: 0.57,
        maxillary_sinus_hz: 615.0,
        nasal_tract_damping: 1.38,
        vowel_space_expansion: 0.90,
        tongue_fronting_bias: -0.28,
        incisor_gap_mm: 2.28,
        mucosal_ripple: 0.32,
        glottal_skew_bias: -0.22,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 112.0,
        f0_range_semitones: 6.5,
        speaking_rate: 0.89,
        articulator_stiffness_hz: 26.2,
        jitter_amount: 0.0060,
        shimmer_amount: 0.0186,
        breathiness: 0.105,
        fry_tendency: 0.19,
        glottal_rd: 0.98,
        gravel: 0.025,
        subharmonic: 0.0,
        vocal_effort: 0.45,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.20,
        prosodic_dynamics: 0.88,
        neuromuscular_drift: 0.34,
        voicing_onset_softness: 0.70,
        phrase_final_creak_onset: 0.73,
        abduction_anticipation: 0.78,
        aspiration_softness: 0.80,
        breath_intake_level: 0.58,
        declination_slope: 1.26,
        accent_peak_alignment: 0.62,
        tempo_elasticity: 0.62,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "marcus",
        display_name: "Marcus",
        gender: CharacterGender::Male,
        age_years: 30,
        archetype: "Energetic bright commanding baritone",
        tract_length_cm: 17.5,
        pharynx_ratio: 0.50,
        nasal_length_cm: 12.4,
        fold_mass_scale: 1.18,
        fold_stiffness_scale: 1.03,
        glottal_rest_area_cm2: 0.011,
        wall_damping: 0.0090,
        piriform_length_cm: 2.19,
        piriform_asymmetry_cm: 0.51,
        vallecula_depth_cm: 1.52,
        palatal_vault: 0.31,
        sibilant_sharpness: 0.03,
        nasal_coupling_bias: -0.05,
        lip_protrusion_bias: -0.18,
        chest_resonance: 0.46,
        tract_eigenmodes: [0.15, 0.08, 0.14, -0.10],
        epilarynx_twang: 0.42,
        larynx_height: 0.06,
        asymmetry: 0.012,
        trachea_length_cm: 13.4,
        subglottal_coupling: 0.43,
        maxillary_sinus_hz: 690.0,
        nasal_tract_damping: 0.95,
        vowel_space_expansion: 1.06,
        tongue_fronting_bias: 0.15,
        incisor_gap_mm: 1.28,
        mucosal_ripple: 0.21,
        glottal_skew_bias: 0.16,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 114.0,
        f0_range_semitones: 7.4,
        speaking_rate: 0.98,
        articulator_stiffness_hz: 36.6,
        jitter_amount: 0.0060,
        shimmer_amount: 0.0188,
        breathiness: 0.038,
        fry_tendency: 0.16,
        glottal_rd: 0.81,
        gravel: 0.035,
        subharmonic: 0.01,
        vocal_effort: 0.65,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.20,
        prosodic_dynamics: 1.24,
        neuromuscular_drift: 0.32,
        voicing_onset_softness: 0.28,
        phrase_final_creak_onset: 0.78,
        abduction_anticipation: 0.42,
        aspiration_softness: 0.38,
        breath_intake_level: 0.30,
        declination_slope: 1.18,
        accent_peak_alignment: -0.34,
        tempo_elasticity: 0.50,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "julian",
        display_name: "Julian",
        gender: CharacterGender::Male,
        age_years: 30,
        archetype: "Silky warm soft-spoken tenor",
        tract_length_cm: 16.9,
        pharynx_ratio: 0.48,
        nasal_length_cm: 12.0,
        fold_mass_scale: 1.04,
        fold_stiffness_scale: 1.04,
        glottal_rest_area_cm2: 0.021,
        wall_damping: 0.0144,
        piriform_length_cm: 2.08,
        piriform_asymmetry_cm: 0.24,
        vallecula_depth_cm: 1.30,
        palatal_vault: 0.08,
        sibilant_sharpness: -0.07,
        nasal_coupling_bias: 0.16,
        lip_protrusion_bias: 0.22,
        chest_resonance: 0.38,
        tract_eigenmodes: [-0.07, -0.05, -0.09, 0.14],
        epilarynx_twang: 0.14,
        larynx_height: -0.08,
        asymmetry: 0.0,
        trachea_length_cm: 12.75,
        subglottal_coupling: 0.35,
        maxillary_sinus_hz: 725.0,
        nasal_tract_damping: 1.08,
        vowel_space_expansion: 0.98,
        tongue_fronting_bias: -0.04,
        incisor_gap_mm: 1.74,
        mucosal_ripple: 0.28,
        glottal_skew_bias: -0.17,
        mic_profile: MicProfile::CloseIntimate,
        base_f0_hz: 128.0,
        f0_range_semitones: 6.9,
        speaking_rate: 0.92,
        articulator_stiffness_hz: 29.8,
        jitter_amount: 0.0058,
        shimmer_amount: 0.0180,
        breathiness: 0.108,
        fry_tendency: 0.13,
        glottal_rd: 0.96,
        gravel: 0.005,
        subharmonic: 0.0,
        vocal_effort: 0.45,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: -0.20,
        prosodic_dynamics: 1.00,
        neuromuscular_drift: 0.30,
        voicing_onset_softness: 0.68,
        phrase_final_creak_onset: 0.85,
        abduction_anticipation: 0.75,
        aspiration_softness: 0.74,
        breath_intake_level: 0.62,
        declination_slope: 0.96,
        accent_peak_alignment: 0.32,
        tempo_elasticity: 0.76,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "david",
        display_name: "David",
        gender: CharacterGender::Male,
        age_years: 40,
        archetype: "Deep authoritative warm studio baritone",
        tract_length_cm: 17.2,
        pharynx_ratio: 0.49,
        nasal_length_cm: 12.2,
        fold_mass_scale: 1.26,
        fold_stiffness_scale: 0.98,
        glottal_rest_area_cm2: 0.014,
        wall_damping: 0.0114,
        piriform_length_cm: 2.16,
        piriform_asymmetry_cm: 0.43,
        vallecula_depth_cm: 1.38,
        palatal_vault: 0.20,
        sibilant_sharpness: 0.01,
        nasal_coupling_bias: 0.04,
        lip_protrusion_bias: 0.02,
        chest_resonance: 0.49,
        tract_eigenmodes: [0.11, 0.05, 0.06, -0.02],
        epilarynx_twang: 0.26,
        larynx_height: -0.04,
        asymmetry: 0.016,
        trachea_length_cm: 13.25,
        subglottal_coupling: 0.47,
        maxillary_sinus_hz: 670.0,
        nasal_tract_damping: 1.01,
        vowel_space_expansion: 1.09,
        tongue_fronting_bias: 0.08,
        incisor_gap_mm: 1.48,
        mucosal_ripple: 0.26,
        glottal_skew_bias: 0.06,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 104.0,
        f0_range_semitones: 7.6,
        speaking_rate: 0.94,
        articulator_stiffness_hz: 34.4,
        jitter_amount: 0.0068,
        shimmer_amount: 0.0218,
        breathiness: 0.068,
        fry_tendency: 0.19,
        glottal_rd: 0.90,
        gravel: 0.045,
        subharmonic: 0.015,
        vocal_effort: 0.54,
        tremor_amount: 0.0,
        fatigue_rate: 0.0,
        phonation_tension: 0.02,
        prosodic_dynamics: 1.16,
        neuromuscular_drift: 0.36,
        voicing_onset_softness: 0.44,
        phrase_final_creak_onset: 0.74,
        abduction_anticipation: 0.52,
        aspiration_softness: 0.52,
        breath_intake_level: 0.38,
        declination_slope: 1.22,
        accent_peak_alignment: 0.04,
        tempo_elasticity: 0.52,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "victor",
        display_name: "Victor",
        gender: CharacterGender::Male,
        age_years: 40,
        archetype: "Crisp edgy higher-twang dramatic baritone",
        tract_length_cm: 18.1,
        pharynx_ratio: 0.53,
        nasal_length_cm: 12.8,
        fold_mass_scale: 1.36,
        fold_stiffness_scale: 0.96,
        glottal_rest_area_cm2: 0.010,
        wall_damping: 0.0088,
        piriform_length_cm: 2.38,
        piriform_asymmetry_cm: 0.62,
        vallecula_depth_cm: 1.78,
        palatal_vault: -0.14,
        sibilant_sharpness: 0.06,
        nasal_coupling_bias: -0.22,
        lip_protrusion_bias: -0.22,
        chest_resonance: 0.42,
        tract_eigenmodes: [-0.09, 0.15, 0.22, -0.18],
        epilarynx_twang: 0.54,
        larynx_height: -0.26,
        asymmetry: 0.040,
        trachea_length_cm: 14.2,
        subglottal_coupling: 0.52,
        maxillary_sinus_hz: 595.0,
        nasal_tract_damping: 1.18,
        vowel_space_expansion: 1.03,
        tongue_fronting_bias: -0.15,
        incisor_gap_mm: 1.00,
        mucosal_ripple: 0.48,
        glottal_skew_bias: 0.23,
        mic_profile: MicProfile::StudioCondenser,
        base_f0_hz: 96.0,
        f0_range_semitones: 7.2,
        speaking_rate: 0.96,
        articulator_stiffness_hz: 38.0,
        jitter_amount: 0.0071,
        shimmer_amount: 0.0226,
        breathiness: 0.032,
        fry_tendency: 0.23,
        glottal_rd: 0.81,
        gravel: 0.17,
        subharmonic: 0.06,
        vocal_effort: 0.67,
        tremor_amount: 0.01,
        fatigue_rate: 0.02,
        phonation_tension: 0.29,
        prosodic_dynamics: 1.24,
        neuromuscular_drift: 0.38,
        voicing_onset_softness: 0.22,
        phrase_final_creak_onset: 0.71,
        abduction_anticipation: 0.30,
        aspiration_softness: 0.24,
        breath_intake_level: 0.26,
        declination_slope: 1.36,
        accent_peak_alignment: -0.52,
        tempo_elasticity: 0.38,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "arthur",
        display_name: "Arthur",
        gender: CharacterGender::Male,
        age_years: 60,
        archetype: "Refined clear gentlemanly elder",
        tract_length_cm: 17.6,
        pharynx_ratio: 0.50,
        nasal_length_cm: 12.5,
        fold_mass_scale: 1.21,
        fold_stiffness_scale: 0.97,
        glottal_rest_area_cm2: 0.021,
        wall_damping: 0.0118,
        piriform_length_cm: 2.24,
        piriform_asymmetry_cm: 0.35,
        vallecula_depth_cm: 1.58,
        palatal_vault: 0.28,
        sibilant_sharpness: -0.17,
        nasal_coupling_bias: 0.15,
        lip_protrusion_bias: 0.15,
        chest_resonance: 0.40,
        tract_eigenmodes: [0.12, 0.06, 0.09, 0.08],
        epilarynx_twang: 0.22,
        larynx_height: -0.02,
        asymmetry: 0.025,
        trachea_length_cm: 13.9,
        subglottal_coupling: 0.39,
        maxillary_sinus_hz: 635.0,
        nasal_tract_damping: 1.15,
        vowel_space_expansion: 1.11,
        tongue_fronting_bias: 0.12,
        incisor_gap_mm: 2.10,
        mucosal_ripple: 0.38,
        glottal_skew_bias: -0.10,
        mic_profile: MicProfile::StudioCondenser,
        base_f0_hz: 110.0,
        f0_range_semitones: 7.5,
        speaking_rate: 0.91,
        articulator_stiffness_hz: 32.8,
        jitter_amount: 0.0080,
        shimmer_amount: 0.0252,
        breathiness: 0.096,
        fry_tendency: 0.17,
        glottal_rd: 0.95,
        gravel: 0.04,
        subharmonic: 0.01,
        vocal_effort: 0.48,
        tremor_amount: 0.035,
        fatigue_rate: 0.02,
        phonation_tension: -0.14,
        prosodic_dynamics: 1.12,
        neuromuscular_drift: 0.43,
        voicing_onset_softness: 0.56,
        phrase_final_creak_onset: 0.76,
        abduction_anticipation: 0.64,
        aspiration_softness: 0.70,
        breath_intake_level: 0.52,
        declination_slope: 1.00,
        accent_peak_alignment: 0.22,
        tempo_elasticity: 0.78,
        vot_scale: 1.0,
    },
    CharacterSpec {
        id: "walter",
        display_name: "Walter",
        gender: CharacterGender::Male,
        age_years: 60,
        archetype: "Weathered gravelly subterranean bass",
        tract_length_cm: 18.8,
        pharynx_ratio: 0.55,
        nasal_length_cm: 13.3,
        fold_mass_scale: 1.48,
        fold_stiffness_scale: 0.88,
        glottal_rest_area_cm2: 0.016,
        wall_damping: 0.0156,
        piriform_length_cm: 2.56,
        piriform_asymmetry_cm: 0.68,
        vallecula_depth_cm: 1.96,
        palatal_vault: -0.48,
        sibilant_sharpness: -0.20,
        nasal_coupling_bias: -0.12,
        lip_protrusion_bias: 0.46,
        chest_resonance: 0.52,
        tract_eigenmodes: [-0.22, 0.22, -0.20, 0.20],
        epilarynx_twang: 0.30,
        larynx_height: -0.42,
        asymmetry: 0.055,
        trachea_length_cm: 14.8,
        subglottal_coupling: 0.68,
        maxillary_sinus_hz: 535.0,
        nasal_tract_damping: 1.48,
        vowel_space_expansion: 0.93,
        tongue_fronting_bias: -0.35,
        incisor_gap_mm: 2.74,
        mucosal_ripple: 0.62,
        glottal_skew_bias: 0.14,
        mic_profile: MicProfile::BroadcastDynamic,
        base_f0_hz: 88.0,
        f0_range_semitones: 6.2,
        speaking_rate: 0.86,
        articulator_stiffness_hz: 25.8,
        jitter_amount: 0.0089,
        shimmer_amount: 0.0282,
        breathiness: 0.072,
        fry_tendency: 0.22,
        glottal_rd: 0.87,
        gravel: 0.22,
        subharmonic: 0.10,
        vocal_effort: 0.58,
        tremor_amount: 0.045,
        fatigue_rate: 0.04,
        phonation_tension: 0.22,
        prosodic_dynamics: 0.84,
        neuromuscular_drift: 0.47,
        voicing_onset_softness: 0.36,
        phrase_final_creak_onset: 0.68,
        abduction_anticipation: 0.50,
        aspiration_softness: 0.60,
        breath_intake_level: 0.64,
        declination_slope: 1.40,
        accent_peak_alignment: 0.26,
        tempo_elasticity: 0.68,
        vot_scale: 1.0,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_text_roundtrip() {
        let mut orig = SpeakerProfile::crisp_narrator();
        orig.anatomy.timbre_eq_db = [2.5, -1.0, 0.0, 3.25, -4.5, 1.75, 0.5, -2.0];
        let serialized = orig.to_profile_text();
        let parsed = SpeakerProfile::from_profile_text(&serialized).expect("parse profile");
        assert_eq!(parsed.name, orig.name);
        assert!((parsed.anatomy.tract_length_cm - orig.anatomy.tract_length_cm).abs() < 1e-3);
        assert!((parsed.habits.base_f0_hz - orig.habits.base_f0_hz).abs() < 1e-2);
        assert!((parsed.habits.glottal_rd - orig.habits.glottal_rd).abs() < 1e-3);
        assert!((parsed.habits.gravel - orig.habits.gravel).abs() < 1e-3);
        assert!((parsed.habits.subharmonic - orig.habits.subharmonic).abs() < 1e-3);
        assert!((parsed.anatomy.piriform_length_cm - orig.anatomy.piriform_length_cm).abs() < 1e-3);
        assert!((parsed.anatomy.chest_resonance - orig.anatomy.chest_resonance).abs() < 1e-3);
        assert!((parsed.anatomy.room_mix - orig.anatomy.room_mix).abs() < 1e-3);
        for (got, expected) in parsed
            .anatomy
            .timbre_eq_db
            .iter()
            .zip(orig.anatomy.timbre_eq_db)
        {
            assert!(
                (got - expected).abs() < 1e-2,
                "got {got}, expected {expected}"
            );
        }

        // Verify backwards-compatible defaults when v2 fields are omitted.
        let legacy = "name=legacy\nbase_f0_hz=140.0\n";
        let legacy_parsed = SpeakerProfile::from_profile_text(legacy).expect("parse legacy");
        let defaults = SpeakerProfile::neutral_male();
        assert!((legacy_parsed.habits.gravel - defaults.habits.gravel).abs() < 1e-6);
        assert!((legacy_parsed.habits.subharmonic - defaults.habits.subharmonic).abs() < 1e-6);
        assert!(
            (legacy_parsed.anatomy.piriform_length_cm - defaults.anatomy.piriform_length_cm).abs()
                < 1e-6
        );
        assert!(
            (legacy_parsed.anatomy.chest_resonance - defaults.anatomy.chest_resonance).abs() < 1e-6
        );
        assert!((legacy_parsed.anatomy.room_mix - defaults.anatomy.room_mix).abs() < 1e-6);

        // Verify gravelly_veteran preset round-trip.
        let vet = SpeakerProfile::gravelly_veteran();
        let vet_parsed =
            SpeakerProfile::from_profile_text(&vet.to_profile_text()).expect("parse veteran");
        assert!((vet_parsed.habits.base_f0_hz - vet.habits.base_f0_hz).abs() < 1e-2);
        assert!((vet_parsed.habits.gravel - vet.habits.gravel).abs() < 1e-3);
        assert!((vet_parsed.habits.subharmonic - vet.habits.subharmonic).abs() < 1e-3);
        assert!(
            (vet_parsed.anatomy.piriform_length_cm - vet.anatomy.piriform_length_cm).abs() < 1e-3
        );
        assert!((vet_parsed.anatomy.chest_resonance - vet.anatomy.chest_resonance).abs() < 1e-3);
        assert!((vet_parsed.anatomy.room_mix - vet.anatomy.room_mix).abs() < 1e-3);
    }

    #[test]
    fn character_catalog_demographics_and_lookup() {
        use std::collections::HashSet;

        let catalog = SpeakerProfile::character_catalog();
        assert_eq!(catalog.len(), 20, "expected exactly 20 base characters");

        let female_count = catalog
            .iter()
            .filter(|c| c.gender == CharacterGender::Female)
            .count();
        let male_count = catalog
            .iter()
            .filter(|c| c.gender == CharacterGender::Male)
            .count();
        assert_eq!(female_count, 10, "expected 10 female characters");
        assert_eq!(male_count, 10, "expected 10 male characters");

        for age in [18_u8, 21, 30, 40, 60] {
            let f_age = catalog
                .iter()
                .filter(|c| c.gender == CharacterGender::Female && c.age_years == age)
                .count();
            let m_age = catalog
                .iter()
                .filter(|c| c.gender == CharacterGender::Male && c.age_years == age)
                .count();
            assert_eq!(f_age, 2, "expected 2 female characters at age {age}");
            assert_eq!(m_age, 2, "expected 2 male characters at age {age}");
        }

        let core_names: HashSet<&str> = [
            "male",
            "neutral-male",
            "neutral_male",
            "female",
            "neutral-female",
            "neutral_female",
            "narrator",
            "crisp-narrator",
            "crisp_narrator",
            "veteran",
            "gravelly-veteran",
            "gravelly_veteran",
            "giant",
            "giant-titan",
            "giant_titan",
            "titan",
            "syrinx",
            "syrinx-chorus",
            "syrinx_chorus",
            "morph",
        ]
        .into_iter()
        .collect();

        let mut ids = HashSet::new();
        for info in &catalog {
            assert!(ids.insert(info.id), "duplicate character id `{}`", info.id);
            assert!(
                !core_names.contains(info.id),
                "character id `{}` collides with a core preset",
                info.id
            );
            assert_ne!(info.display_name, "");
            assert_ne!(info.archetype, "");
            assert_eq!(info.profile.name, info.id);

            let resolved = SpeakerProfile::by_name(info.id)
                .unwrap_or_else(|| panic!("by_name failed for `{}`", info.id));
            assert_eq!(resolved, info.profile);

            let upper = format!("  {}  ", info.id.to_ascii_uppercase());
            assert_eq!(
                SpeakerProfile::by_name(&upper),
                Some(info.profile.clone()),
                "case-insensitive by_name failed for `{}`",
                info.id
            );
        }

        assert_eq!(CharacterGender::Female.label(), "Female");
        assert_eq!(CharacterGender::Female.short_label(), "F");
        assert_eq!(CharacterGender::Male.to_string(), "Male");
        assert_eq!(CharacterGender::Male.short_label(), "M");
    }

    #[test]
    fn character_catalog_bounds_and_distinct_fingerprints() {
        use std::collections::HashSet;

        let catalog = SpeakerProfile::character_catalog();
        let mut fingerprints = HashSet::new();
        let mut piriform_lens = HashSet::new();
        let mut piriform_asyms = HashSet::new();
        let mut valleculas = HashSet::new();
        let mut lip_biases = HashSet::new();
        let mut sibilants = HashSet::new();
        let mut vaults = HashSet::new();
        let mut eigenmodes = HashSet::new();

        for info in &catalog {
            let a = &info.profile.anatomy;
            let h = &info.profile.habits;

            assert!(a.nasal_length_cm.is_finite() && (9.5..=14.0).contains(&a.nasal_length_cm));
            assert!(a.fold_mass_scale.is_finite() && (0.5..=1.6).contains(&a.fold_mass_scale));
            assert!(
                a.fold_stiffness_scale.is_finite() && (0.8..=1.3).contains(&a.fold_stiffness_scale)
            );
            assert!(a.wall_damping.is_finite() && (0.008..=0.016).contains(&a.wall_damping));
            assert!((1.4..=2.8).contains(&a.piriform_length_cm));
            assert!((0.0..=0.9).contains(&a.piriform_asymmetry_cm));
            assert!((0.6..=2.4).contains(&a.vallecula_depth_cm));
            assert!((-1.0..=1.0).contains(&a.palatal_vault));
            assert!((-0.22..=0.08).contains(&a.sibilant_sharpness));
            assert!((-0.5..=0.5).contains(&a.nasal_coupling_bias));
            assert!((-1.0..=1.0).contains(&a.lip_protrusion_bias));
            assert!((0.0..=1.0).contains(&a.chest_resonance));
            assert!((0.0..=1.0).contains(&a.epilarynx_twang));
            assert!((-1.0..=1.0).contains(&a.larynx_height));
            assert!((0.0..=0.5).contains(&a.asymmetry));
            assert!((a.age_years - f32::from(info.age_years)).abs() < 1e-6);
            assert!(
                a.tract_eigenmodes
                    .iter()
                    .all(|&m| (-0.5..=0.5).contains(&m))
            );

            assert!((80.0..=260.0).contains(&h.base_f0_hz));
            assert!((5.0..=11.0).contains(&h.f0_range_semitones));
            assert!((0.84..=1.15).contains(&h.speaking_rate));
            assert!((25.0..=40.0).contains(&h.articulator_stiffness_hz));
            assert!((0.002..=0.02).contains(&h.jitter_amount));
            assert!((0.005..=0.04).contains(&h.shimmer_amount));
            assert!((0.03..=0.14).contains(&h.breathiness));
            assert!((0.0..=0.5).contains(&h.fry_tendency));
            assert!((0.0..=0.30).contains(&h.gravel));
            assert!((0.0..=0.20).contains(&h.subharmonic));
            assert!((0.35..=0.70).contains(&h.vocal_effort));
            assert!((0.0..=0.10).contains(&h.tremor_amount));
            assert!((-0.30..=0.30).contains(&h.phonation_tension));
            assert!((0.80..=1.40).contains(&h.prosodic_dynamics));
            assert!((0.28..=0.48).contains(&h.neuromuscular_drift));

            match info.gender {
                CharacterGender::Female => {
                    assert!((0.40..=0.47).contains(&a.pharynx_ratio));
                    assert!((14.1..=15.7).contains(&a.tract_length_cm));
                    assert!((0.94..=1.18).contains(&h.glottal_rd));
                    assert!((6.4..=8.6).contains(&h.f0_range_semitones));
                    assert!((-0.22..=-0.02).contains(&a.sibilant_sharpness));
                    assert!((0.14..=0.24).contains(&a.epilarynx_twang));
                    assert!((0.25..=0.38).contains(&a.chest_resonance));
                    assert!((0.019..=0.026).contains(&a.glottal_rest_area_cm2));
                    assert!((0.05..=0.105).contains(&h.breathiness));
                    assert!((0.90..=1.02).contains(&h.speaking_rate));
                }
                CharacterGender::Male => {
                    assert!((0.47..=0.55).contains(&a.pharynx_ratio));
                    assert!((16.4..=18.8).contains(&a.tract_length_cm));
                    assert!((0.80..=0.98).contains(&h.glottal_rd));
                    assert!((6.2..=8.2).contains(&h.f0_range_semitones));
                    assert!((0.36..=0.52).contains(&a.chest_resonance));
                    assert!((0.12..=0.28).contains(&h.fry_tendency));
                    assert!((0.86..=1.00).contains(&h.speaking_rate));
                }
            }

            let fp = (
                h.base_f0_hz.to_bits(),
                a.tract_length_cm.to_bits(),
                a.pharynx_ratio.to_bits(),
                a.tract_eigenmodes.map(f32::to_bits),
            );
            assert!(
                fingerprints.insert(fp),
                "duplicate fingerprint for `{}`",
                info.id
            );
            assert!(piriform_lens.insert(a.piriform_length_cm.to_bits()));
            assert!(piriform_asyms.insert(a.piriform_asymmetry_cm.to_bits()));
            assert!(valleculas.insert(a.vallecula_depth_cm.to_bits()));
            assert!(lip_biases.insert(a.lip_protrusion_bias.to_bits()));
            assert!(sibilants.insert(a.sibilant_sharpness.to_bits()));
            assert!(vaults.insert(a.palatal_vault.to_bits()));
            assert!(eigenmodes.insert(a.tract_eigenmodes.map(f32::to_bits)));
        }
    }

    #[test]
    fn mic_profile_catalog_parsing_and_display() {
        assert_eq!(MicProfile::default(), MicProfile::FlatReference);
        assert_eq!(MicProfile::all().len(), 5);
        for &mic in MicProfile::all() {
            assert_eq!(MicProfile::from_name(mic.as_str()), Some(mic));
            assert_eq!(MicProfile::from_name(mic.label()), Some(mic));
            assert_eq!(MicProfile::from_name(&mic.to_string()), Some(mic));
            let upper = format!("  {}  ", mic.as_str().to_ascii_uppercase());
            assert_eq!(MicProfile::from_name(&upper), Some(mic));
        }
        assert_eq!(
            MicProfile::from_name("flat"),
            Some(MicProfile::FlatReference)
        );
        assert_eq!(
            MicProfile::from_name("studio"),
            Some(MicProfile::StudioCondenser)
        );
        assert_eq!(
            MicProfile::from_name("sm7b"),
            Some(MicProfile::BroadcastDynamic)
        );
        assert_eq!(
            MicProfile::from_name("intimate"),
            Some(MicProfile::CloseIntimate)
        );
        assert_eq!(MicProfile::from_name("stage"), Some(MicProfile::StageRoom));
        assert_eq!(MicProfile::from_name("unknown-mic"), None);

        // Core presets remain strictly flat reference so canonical benchmarks stay invariant.
        for preset in [
            SpeakerProfile::neutral_male(),
            SpeakerProfile::neutral_female(),
            SpeakerProfile::crisp_narrator(),
            SpeakerProfile::gravelly_veteran(),
            SpeakerProfile::giant_titan(),
            SpeakerProfile::syrinx_chorus(),
        ] {
            assert_eq!(preset.anatomy.mic_profile, MicProfile::FlatReference);
        }

        let voiced = SpeakerProfile::neutral_male().with_mic_profile(MicProfile::BroadcastDynamic);
        assert_eq!(voiced.anatomy.mic_profile, MicProfile::BroadcastDynamic);
    }

    #[test]
    fn dna_18_axes_roundtrip_and_legacy_defaults() {
        let mut orig = SpeakerProfile::neutral_male();
        orig.anatomy.trachea_length_cm = 14.35;
        orig.anatomy.subglottal_coupling = 0.62;
        orig.anatomy.maxillary_sinus_hz = 865.5;
        orig.anatomy.nasal_tract_damping = 1.45;
        orig.anatomy.vowel_space_expansion = 1.18;
        orig.anatomy.tongue_fronting_bias = -0.42;
        orig.anatomy.incisor_gap_mm = 2.65;
        orig.anatomy.mucosal_ripple = 0.51;
        orig.anatomy.glottal_skew_bias = -0.17;
        orig.anatomy.mic_profile = MicProfile::StageRoom;
        orig.habits.voicing_onset_softness = 0.71;
        orig.habits.phrase_final_creak_onset = 0.66;
        orig.habits.abduction_anticipation = 0.83;
        orig.habits.aspiration_softness = 0.29;
        orig.habits.breath_intake_level = 0.64;
        orig.habits.declination_slope = 1.52;
        orig.habits.accent_peak_alignment = -0.63;
        orig.habits.tempo_elasticity = 0.88;

        let parsed =
            SpeakerProfile::from_profile_text(&orig.to_profile_text()).expect("parse 18-axis DNA");
        assert!((parsed.anatomy.trachea_length_cm - 14.35).abs() < 1e-3);
        assert!((parsed.anatomy.subglottal_coupling - 0.62).abs() < 1e-3);
        assert!((parsed.anatomy.maxillary_sinus_hz - 865.5).abs() < 1e-1);
        assert!((parsed.anatomy.nasal_tract_damping - 1.45).abs() < 1e-3);
        assert!((parsed.anatomy.vowel_space_expansion - 1.18).abs() < 1e-3);
        assert!((parsed.anatomy.tongue_fronting_bias + 0.42).abs() < 1e-3);
        assert!((parsed.anatomy.incisor_gap_mm - 2.65).abs() < 1e-3);
        assert!((parsed.anatomy.mucosal_ripple - 0.51).abs() < 1e-3);
        assert!((parsed.anatomy.glottal_skew_bias + 0.17).abs() < 1e-3);
        assert_eq!(parsed.anatomy.mic_profile, MicProfile::StageRoom);
        assert!((parsed.habits.voicing_onset_softness - 0.71).abs() < 1e-3);
        assert!((parsed.habits.phrase_final_creak_onset - 0.66).abs() < 1e-3);
        assert!((parsed.habits.abduction_anticipation - 0.83).abs() < 1e-3);
        assert!((parsed.habits.aspiration_softness - 0.29).abs() < 1e-3);
        assert!((parsed.habits.breath_intake_level - 0.64).abs() < 1e-3);
        assert!((parsed.habits.declination_slope - 1.52).abs() < 1e-3);
        assert!((parsed.habits.accent_peak_alignment + 0.63).abs() < 1e-3);
        assert!((parsed.habits.tempo_elasticity - 0.88).abs() < 1e-3);

        // Missing keys in legacy `.glottis` files default cleanly to spec defaults.
        let legacy = SpeakerProfile::from_profile_text("name=old\n").expect("parse legacy");
        assert!((legacy.anatomy.trachea_length_cm - 12.5).abs() < 1e-6);
        assert!((legacy.anatomy.subglottal_coupling - 0.30).abs() < 1e-6);
        assert!((legacy.anatomy.maxillary_sinus_hz - 720.0).abs() < 1e-6);
        assert!((legacy.anatomy.nasal_tract_damping - 1.0).abs() < 1e-6);
        assert!((legacy.anatomy.vowel_space_expansion - 1.0).abs() < 1e-6);
        assert!(legacy.anatomy.tongue_fronting_bias.abs() < 1e-6);
        assert!((legacy.anatomy.incisor_gap_mm - 1.5).abs() < 1e-6);
        assert!((legacy.anatomy.mucosal_ripple - 0.18).abs() < 1e-6);
        assert!(legacy.anatomy.glottal_skew_bias.abs() < 1e-6);
        assert_eq!(legacy.anatomy.mic_profile, MicProfile::FlatReference);
        assert!((legacy.habits.voicing_onset_softness - 0.35).abs() < 1e-6);
        assert!((legacy.habits.phrase_final_creak_onset - 0.78).abs() < 1e-6);
        assert!((legacy.habits.abduction_anticipation - 0.55).abs() < 1e-6);
        assert!((legacy.habits.aspiration_softness - 0.50).abs() < 1e-6);
        assert!((legacy.habits.breath_intake_level - 0.35).abs() < 1e-6);
        assert!((legacy.habits.declination_slope - 1.0).abs() < 1e-6);
        assert!(legacy.habits.accent_peak_alignment.abs() < 1e-6);
        assert!((legacy.habits.tempo_elasticity - 0.55).abs() < 1e-6);
    }

    #[test]
    fn dna_18_axes_clamping_and_validation() {
        let extreme_txt = "trachea_length_cm=99.0\nsubglottal_coupling=-2.0\n\
            maxillary_sinus_hz=200.0\nnasal_tract_damping=9.0\nvowel_space_expansion=0.1\n\
            tongue_fronting_bias=5.0\nincisor_gap_mm=0.0\nmucosal_ripple=4.0\n\
            glottal_skew_bias=-1.0\nvoicing_onset_softness=-1.0\nphrase_final_creak_onset=1.5\n\
            abduction_anticipation=2.0\naspiration_softness=-0.5\nbreath_intake_level=3.0\n\
            declination_slope=5.0\naccent_peak_alignment=-4.0\ntempo_elasticity=2.0\n";
        let clamped = SpeakerProfile::from_profile_text(extreme_txt).expect("parse extreme");
        assert!((clamped.anatomy.trachea_length_cm - 18.0).abs() < 1e-6);
        assert!(clamped.anatomy.subglottal_coupling.abs() < 1e-6);
        assert!((clamped.anatomy.maxillary_sinus_hz - 500.0).abs() < 1e-6);
        assert!((clamped.anatomy.nasal_tract_damping - 2.0).abs() < 1e-6);
        assert!((clamped.anatomy.vowel_space_expansion - 0.75).abs() < 1e-6);
        assert!((clamped.anatomy.tongue_fronting_bias - 1.0).abs() < 1e-6);
        assert!((clamped.anatomy.incisor_gap_mm - 0.5).abs() < 1e-6);
        assert!((clamped.anatomy.mucosal_ripple - 1.0).abs() < 1e-6);
        assert!((clamped.anatomy.glottal_skew_bias + 0.25).abs() < 1e-6);
        assert!(clamped.habits.voicing_onset_softness.abs() < 1e-6);
        assert!((clamped.habits.phrase_final_creak_onset - 0.95).abs() < 1e-6);
        assert!((clamped.habits.abduction_anticipation - 1.0).abs() < 1e-6);
        assert!(clamped.habits.aspiration_softness.abs() < 1e-6);
        assert!((clamped.habits.breath_intake_level - 1.0).abs() < 1e-6);
        assert!((clamped.habits.declination_slope - 1.8).abs() < 1e-6);
        assert!((clamped.habits.accent_peak_alignment + 1.0).abs() < 1e-6);
        assert!((clamped.habits.tempo_elasticity - 1.0).abs() < 1e-6);

        let mut manual = SpeakerProfile::neutral_male();
        manual.anatomy.trachea_length_cm = 4.0;
        manual.anatomy.maxillary_sinus_hz = 2500.0;
        manual.habits.declination_slope = 0.1;
        let fixed = manual.clamped();
        assert!((fixed.anatomy.trachea_length_cm - 9.0).abs() < 1e-6);
        assert!((fixed.anatomy.maxillary_sinus_hz - 1100.0).abs() < 1e-6);
        assert!((fixed.habits.declination_slope - 0.4).abs() < 1e-6);
        assert!(SpeakerProfile::from_profile_text("trachea_length_cm=NaN\n").is_err());
    }

    #[test]
    fn dna_18_axes_lerp_and_graft() {
        let chloe = SpeakerProfile::by_name("chloe").expect("chloe");
        let walter = SpeakerProfile::by_name("walter").expect("walter");
        let aria = SpeakerProfile::by_name("aria").expect("aria");

        let mid = chloe.lerp(&walter, 0.5);
        assert!(
            (mid.anatomy.trachea_length_cm
                - f32::midpoint(
                    chloe.anatomy.trachea_length_cm,
                    walter.anatomy.trachea_length_cm
                ))
            .abs()
                < 1e-5
        );
        assert!(
            (mid.anatomy.maxillary_sinus_hz
                - f32::midpoint(
                    chloe.anatomy.maxillary_sinus_hz,
                    walter.anatomy.maxillary_sinus_hz
                ))
            .abs()
                < 1e-4
        );
        assert!(
            (mid.habits.tempo_elasticity
                - f32::midpoint(
                    chloe.habits.tempo_elasticity,
                    walter.habits.tempo_elasticity
                ))
            .abs()
                < 1e-5
        );
        assert_eq!(
            chloe.lerp(&walter, 0.25).anatomy.mic_profile,
            chloe.anatomy.mic_profile
        );
        assert_eq!(mid.anatomy.mic_profile, walter.anatomy.mic_profile);

        let grafted = SpeakerProfile::graft(&chloe, &walter, &aria);
        assert!((grafted.anatomy.trachea_length_cm - chloe.anatomy.trachea_length_cm).abs() < 1e-6);
        assert!(
            (grafted.anatomy.maxillary_sinus_hz - chloe.anatomy.maxillary_sinus_hz).abs() < 1e-6
        );
        assert!((grafted.anatomy.incisor_gap_mm - chloe.anatomy.incisor_gap_mm).abs() < 1e-6);
        assert_eq!(grafted.anatomy.mic_profile, chloe.anatomy.mic_profile);
        assert!((grafted.anatomy.mucosal_ripple - walter.anatomy.mucosal_ripple).abs() < 1e-6);
        assert!(
            (grafted.anatomy.glottal_skew_bias - walter.anatomy.glottal_skew_bias).abs() < 1e-6
        );
        assert!(
            (grafted.habits.voicing_onset_softness - walter.habits.voicing_onset_softness).abs()
                < 1e-6
        );
        assert!(
            (grafted.habits.abduction_anticipation - walter.habits.abduction_anticipation).abs()
                < 1e-6
        );
        assert!(
            (grafted.habits.aspiration_softness - walter.habits.aspiration_softness).abs() < 1e-6
        );
        assert!(
            (grafted.habits.phrase_final_creak_onset - aria.habits.phrase_final_creak_onset).abs()
                < 1e-6
        );
        assert!(
            (grafted.habits.breath_intake_level - aria.habits.breath_intake_level).abs() < 1e-6
        );
        assert!((grafted.habits.declination_slope - aria.habits.declination_slope).abs() < 1e-6);
        assert!(
            (grafted.habits.accent_peak_alignment - aria.habits.accent_peak_alignment).abs() < 1e-6
        );
        assert!((grafted.habits.tempo_elasticity - aria.habits.tempo_elasticity).abs() < 1e-6);
    }

    #[test]
    fn character_catalog_female_calibration() {
        let expected_female_f0 = [
            ("chloe", 224.0_f32),
            ("maya", 194.0),
            ("zoe", 214.0),
            ("aria", 204.0),
            ("elena", 196.0),
            ("nadia", 174.0),
            ("claire", 188.0),
            ("simone", 182.0),
            ("eleanor", 168.0),
            ("marta", 160.0),
        ];

        for (id, f0) in expected_female_f0 {
            let p = SpeakerProfile::by_name(id).expect("female character");
            assert!(
                (p.habits.base_f0_hz - f0).abs() < 1e-6,
                "unexpected F0 for `{id}`: got {}, expected {f0}",
                p.habits.base_f0_hz
            );
            assert!((6.4..=8.6).contains(&p.habits.f0_range_semitones));
            assert!((0.94..=1.18).contains(&p.habits.glottal_rd));
            assert!((-0.22..=-0.02).contains(&p.anatomy.sibilant_sharpness));
            assert!((0.14..=0.24).contains(&p.anatomy.epilarynx_twang));
            assert!((0.25..=0.38).contains(&p.anatomy.chest_resonance));
            assert!((0.019..=0.026).contains(&p.anatomy.glottal_rest_area_cm2));
            assert!((0.05..=0.105).contains(&p.habits.breathiness));
            assert!((0.90..=1.02).contains(&p.habits.speaking_rate));
        }
    }

    #[test]
    fn character_catalog_male_calibration() {
        let expected_male_f0 = [
            ("liam", 142.0_f32),
            ("noah", 126.0),
            ("ethan", 132.0),
            ("devon", 112.0),
            ("marcus", 114.0),
            ("julian", 128.0),
            ("david", 104.0),
            ("victor", 96.0),
            ("arthur", 110.0),
            ("walter", 88.0),
        ];

        for (id, f0) in expected_male_f0 {
            let p = SpeakerProfile::by_name(id).expect("male character");
            assert!(
                (p.habits.base_f0_hz - f0).abs() < 1e-6,
                "unexpected F0 for `{id}`: got {}, expected {f0}",
                p.habits.base_f0_hz
            );
            assert!((0.80..=0.98).contains(&p.habits.glottal_rd));
            assert!((6.2..=8.2).contains(&p.habits.f0_range_semitones));
            assert!((0.36..=0.52).contains(&p.anatomy.chest_resonance));
            assert!((0.12..=0.28).contains(&p.habits.fry_tendency));
            assert!((0.86..=1.00).contains(&p.habits.speaking_rate));
        }
    }

    #[test]
    fn character_catalog_18_dna_distinctness() {
        use std::collections::HashSet;

        let catalog = SpeakerProfile::character_catalog();
        let mut sets: [HashSet<u32>; 17] = std::array::from_fn(|_| HashSet::new());
        let mut mic_counts = [0_usize; 3];

        for info in &catalog {
            let a = &info.profile.anatomy;
            let h = &info.profile.habits;

            match info.gender {
                CharacterGender::Female => {
                    assert!((10.2..=11.8).contains(&a.trachea_length_cm));
                }
                CharacterGender::Male => {
                    assert!((12.2..=14.8).contains(&a.trachea_length_cm));
                }
            }
            assert!((0.0..=1.0).contains(&a.subglottal_coupling));
            assert!((500.0..=1100.0).contains(&a.maxillary_sinus_hz));
            assert!((0.5..=2.0).contains(&a.nasal_tract_damping));
            assert!((0.75..=1.25).contains(&a.vowel_space_expansion));
            assert!((-1.0..=1.0).contains(&a.tongue_fronting_bias));
            assert!((0.5..=4.0).contains(&a.incisor_gap_mm));
            assert!((0.0..=1.0).contains(&a.mucosal_ripple));
            assert!((-0.25..=0.25).contains(&a.glottal_skew_bias));
            assert!((0.0..=1.0).contains(&h.voicing_onset_softness));
            assert!((0.55..=0.95).contains(&h.phrase_final_creak_onset));
            assert!((0.0..=1.0).contains(&h.abduction_anticipation));
            assert!((0.0..=1.0).contains(&h.aspiration_softness));
            assert!((0.0..=1.0).contains(&h.breath_intake_level));
            assert!((0.4..=1.8).contains(&h.declination_slope));
            assert!((-1.0..=1.0).contains(&h.accent_peak_alignment));
            assert!((0.0..=1.0).contains(&h.tempo_elasticity));

            match a.mic_profile {
                MicProfile::StudioCondenser => mic_counts[0] += 1,
                MicProfile::BroadcastDynamic => mic_counts[1] += 1,
                MicProfile::CloseIntimate => mic_counts[2] += 1,
                other => panic!(
                    "unexpected mic_profile `{other}` on base character `{}`",
                    info.id
                ),
            }

            let vals = [
                a.trachea_length_cm,
                a.subglottal_coupling,
                a.maxillary_sinus_hz,
                a.nasal_tract_damping,
                a.vowel_space_expansion,
                a.tongue_fronting_bias,
                a.incisor_gap_mm,
                a.mucosal_ripple,
                a.glottal_skew_bias,
                h.voicing_onset_softness,
                h.phrase_final_creak_onset,
                h.abduction_anticipation,
                h.aspiration_softness,
                h.breath_intake_level,
                h.declination_slope,
                h.accent_peak_alignment,
                h.tempo_elasticity,
            ];
            for (axis, (set, val)) in sets.iter_mut().zip(vals).enumerate() {
                assert!(
                    set.insert(val.to_bits()),
                    "duplicate DNA axis {axis} value {val} on character `{}`",
                    info.id
                );
            }
        }

        assert!(
            mic_counts.iter().all(|&c| c >= 5),
            "expected balanced mic profiles: {mic_counts:?}"
        );
    }

    #[test]
    fn by_name_preserves_all_six_core_presets_and_morph() {
        assert_eq!(
            SpeakerProfile::by_name("male"),
            Some(SpeakerProfile::neutral_male())
        );
        assert_eq!(
            SpeakerProfile::by_name("neutral-male"),
            Some(SpeakerProfile::neutral_male())
        );
        assert_eq!(
            SpeakerProfile::by_name("female"),
            Some(SpeakerProfile::neutral_female())
        );
        assert_eq!(
            SpeakerProfile::by_name("neutral_female"),
            Some(SpeakerProfile::neutral_female())
        );
        assert_eq!(
            SpeakerProfile::by_name("narrator"),
            Some(SpeakerProfile::crisp_narrator())
        );
        assert_eq!(
            SpeakerProfile::by_name("crisp-narrator"),
            Some(SpeakerProfile::crisp_narrator())
        );
        assert_eq!(
            SpeakerProfile::by_name("veteran"),
            Some(SpeakerProfile::gravelly_veteran())
        );
        assert_eq!(
            SpeakerProfile::by_name("gravelly-veteran"),
            Some(SpeakerProfile::gravelly_veteran())
        );
        assert_eq!(
            SpeakerProfile::by_name("giant"),
            Some(SpeakerProfile::giant_titan())
        );
        assert_eq!(
            SpeakerProfile::by_name("titan"),
            Some(SpeakerProfile::giant_titan())
        );
        assert_eq!(
            SpeakerProfile::by_name("syrinx"),
            Some(SpeakerProfile::syrinx_chorus())
        );
        assert_eq!(
            SpeakerProfile::by_name("syrinx-chorus"),
            Some(SpeakerProfile::syrinx_chorus())
        );
        assert_eq!(
            SpeakerProfile::by_name("morph"),
            Some(SpeakerProfile::neutral_male().lerp(&SpeakerProfile::neutral_female(), 0.5))
        );
        assert_eq!(SpeakerProfile::by_name("nonexistent-voice"), None);
    }

    #[test]
    fn character_catalog_biological_jitter_shimmer_and_drift_scale_with_age() {
        let catalog = SpeakerProfile::character_catalog();
        assert_eq!(catalog.len(), 20);

        let mut sums = [[0.0_f32; 3]; 3]; // [age_group][jitter, shimmer, drift]
        let mut counts = [0_usize; 3];

        for info in &catalog {
            let h = &info.profile.habits;
            assert!(
                h.jitter_amount < 0.012,
                "modal character `{}` jitter {} must stay strictly under 0.012",
                info.id,
                h.jitter_amount
            );
            let (grp, jit_rng, shim_rng, drift_rng) = match info.age_years {
                18 | 21 => (0, 0.0052..=0.0062, 0.016..=0.019, 0.28..=0.34),
                30 | 40 => (1, 0.0058..=0.0072, 0.018..=0.023, 0.30..=0.38),
                60 => (2, 0.0070..=0.0092, 0.022..=0.029, 0.38..=0.48),
                age => panic!("unexpected catalog age {age} on `{}`", info.id),
            };
            assert!(
                jit_rng.contains(&h.jitter_amount),
                "character `{}` jitter {} outside {jit_rng:?}",
                info.id,
                h.jitter_amount
            );
            assert!(
                shim_rng.contains(&h.shimmer_amount),
                "character `{}` shimmer {} outside {shim_rng:?}",
                info.id,
                h.shimmer_amount
            );
            assert!(
                drift_rng.contains(&h.neuromuscular_drift),
                "character `{}` drift {} outside {drift_rng:?}",
                info.id,
                h.neuromuscular_drift
            );
            sums[grp][0] += h.jitter_amount;
            sums[grp][1] += h.shimmer_amount;
            sums[grp][2] += h.neuromuscular_drift;
            counts[grp] += 1;
        }

        assert_eq!(counts, [8, 8, 4]);
        for metric in 0..3 {
            let y = sums[0][metric] / (counts[0] as f32);
            let m = sums[1][metric] / (counts[1] as f32);
            let s = sums[2][metric] / (counts[2] as f32);
            assert!(
                y < m && m < s,
                "metric {metric} means must increase with age: {y:.5} < {m:.5} < {s:.5}"
            );
        }

        for preset in [
            SpeakerProfile::neutral_male(),
            SpeakerProfile::neutral_female(),
            SpeakerProfile::crisp_narrator(),
        ] {
            let h = &preset.habits;
            assert!((0.0058..=0.0072).contains(&h.jitter_amount));
            assert!((0.018..=0.023).contains(&h.shimmer_amount));
            assert!((0.30..=0.38).contains(&h.neuromuscular_drift));
        }
        let vet = SpeakerProfile::gravelly_veteran();
        assert!((0.0070..=0.0092).contains(&vet.habits.jitter_amount));
        assert!((0.022..=0.029).contains(&vet.habits.shimmer_amount));
        assert!((0.38..=0.48).contains(&vet.habits.neuromuscular_drift));
    }

    #[test]
    fn exotic_gas_medium_presets_and_name_parsing() {
        let cases: [(&[&str], GasMedium, f32, f32); 4] = [
            (
                &["alien-dense", "alien", "  ALIEN-DENSE  "],
                GasMedium::alien_dense(),
                22_000.0,
                0.0045,
            ),
            (
                &["martian", "mars", "co2", "CO2"],
                GasMedium::martian_co2(),
                24_000.0,
                0.000_08,
            ),
            (
                &["cryo-methane", "titan", "methane"],
                GasMedium::cryo_methane(),
                44_500.0,
                0.0018,
            ),
            (
                &["hydrogen-helium", "h2he", "H2HE"],
                GasMedium::hydrogen_helium(),
                118_000.0,
                0.000_09,
            ),
        ];

        for (names, expected_gas, expected_c, expected_rho) in cases {
            assert!(matches!(expected_gas, GasMedium::Custom { .. }));
            let (c, rho) = expected_gas.physical_constants();
            assert!((c - expected_c).abs() < 1e-3);
            assert!((rho - expected_rho).abs() < 1e-7);

            for &alias in names {
                assert_eq!(GasMedium::from_name(alias), Some(expected_gas));
            }

            let voiced = SpeakerProfile::neutral_male().with_gas(expected_gas);
            assert!((voiced.anatomy.gas_sound_speed_cm_s - expected_c).abs() < 1e-3);
            assert!((voiced.anatomy.gas_density_g_cm3 - expected_rho).abs() < 1e-7);
        }
        assert_eq!(GasMedium::from_name("unobtainium"), None);
    }

    #[test]
    fn voice_algebra_four_way_composition_scaling_and_pitch_shift() {
        let chloe = SpeakerProfile::by_name("chloe").expect("chloe");
        let walter = SpeakerProfile::by_name("walter").expect("walter");
        let aria = SpeakerProfile::by_name("aria").expect("aria");
        let mut space = SpeakerProfile::neutral_male()
            .with_wall_material(WallMaterial::BrassHorn)
            .with_gas(GasMedium::cryo_methane())
            .with_mic_profile(MicProfile::StageRoom);
        space.anatomy.room_mix = 0.24;
        space.anatomy.chest_resonance = 0.61;
        space.anatomy.epilarynx_twang = 0.72;
        space.anatomy.timbre_eq_db = [1.5, -0.5, 0.2, 2.0, -1.2, 0.8, 0.4, -0.9];

        // 1. Neutral scale & pitch verifies exact 4-way orthogonal field routing.
        let composite = SpeakerProfile::compose_algebra(
            VoiceAlgebraSpec {
                skull_tract: &chloe,
                vocal_folds: &walter,
                motor_habits: &aria,
                acoustic_space: &space,
                age_override: None,
                size_scale: 1.0,
                pitch_shift_semitones: 0.0,
            },
            "hybrid-4way",
        );
        assert_eq!(composite.name, "hybrid-4way");
        // Axis 1: skull_tract
        assert!((composite.anatomy.tract_length_cm - chloe.anatomy.tract_length_cm).abs() < 1e-6);
        assert!((composite.anatomy.nasal_length_cm - chloe.anatomy.nasal_length_cm).abs() < 1e-6);
        assert!(
            (composite.anatomy.trachea_length_cm - chloe.anatomy.trachea_length_cm).abs() < 1e-6
        );
        assert!(
            (composite.anatomy.maxillary_sinus_hz - chloe.anatomy.maxillary_sinus_hz).abs() < 1e-6
        );
        assert_eq!(
            composite.anatomy.tract_eigenmodes.map(f32::to_bits),
            chloe.anatomy.tract_eigenmodes.map(f32::to_bits)
        );
        // Axis 2: vocal_folds
        assert!((composite.anatomy.fold_mass_scale - walter.anatomy.fold_mass_scale).abs() < 1e-6);
        assert!((composite.anatomy.mucosal_ripple - walter.anatomy.mucosal_ripple).abs() < 1e-6);
        assert!((composite.habits.glottal_rd - walter.habits.glottal_rd).abs() < 1e-6);
        assert!((composite.habits.gravel - walter.habits.gravel).abs() < 1e-6);
        assert!((composite.habits.subharmonic - walter.habits.subharmonic).abs() < 1e-6);
        assert!((composite.habits.breathiness - walter.habits.breathiness).abs() < 1e-6);
        // Axis 3: motor_habits
        assert!((composite.habits.base_f0_hz - aria.habits.base_f0_hz).abs() < 1e-6);
        assert!((composite.habits.speaking_rate - aria.habits.speaking_rate).abs() < 1e-6);
        assert!(
            (composite.anatomy.vowel_space_expansion - aria.anatomy.vowel_space_expansion).abs()
                < 1e-6
        );
        assert!(
            (composite.anatomy.tongue_fronting_bias - aria.anatomy.tongue_fronting_bias).abs()
                < 1e-6
        );
        assert!(
            (composite.habits.neuromuscular_drift - aria.habits.neuromuscular_drift).abs() < 1e-6
        );
        // Axis 4: acoustic_space
        assert_eq!(composite.anatomy.wall_material, WallMaterial::BrassHorn);
        assert_eq!(composite.anatomy.mic_profile, MicProfile::StageRoom);
        assert!((composite.anatomy.gas_sound_speed_cm_s - 44_500.0).abs() < 1e-3);
        assert!((composite.anatomy.room_mix - 0.24).abs() < 1e-6);
        assert!((composite.anatomy.chest_resonance - 0.61).abs() < 1e-6);
        assert!((composite.anatomy.epilarynx_twang - 0.72).abs() < 1e-6);
        assert_eq!(
            composite.anatomy.timbre_eq_db.map(f32::to_bits),
            space.anatomy.timbre_eq_db.map(f32::to_bits)
        );
    }

    #[test]
    fn voice_algebra_size_scale_pitch_shift_and_age_override() {
        let chloe = SpeakerProfile::by_name("chloe").expect("chloe");
        let walter = SpeakerProfile::by_name("walter").expect("walter");

        // Proportional size_scale (1.25x) and log-frequency pitch shift (-12 st = octave down).
        let scaled = SpeakerProfile::compose_algebra(
            VoiceAlgebraSpec {
                size_scale: 1.25,
                pitch_shift_semitones: -12.0,
                ..VoiceAlgebraSpec::uniform(&chloe)
            },
            "scaled-chloe",
        );
        assert!(
            (scaled.anatomy.tract_length_cm - chloe.anatomy.tract_length_cm * 1.25).abs() < 1e-4
        );
        assert!(
            (scaled.anatomy.nasal_length_cm - chloe.anatomy.nasal_length_cm * 1.25).abs() < 1e-4
        );
        assert!(
            (scaled.anatomy.piriform_length_cm - chloe.anatomy.piriform_length_cm * 1.25).abs()
                < 1e-4
        );
        assert!(
            (scaled.anatomy.trachea_length_cm - chloe.anatomy.trachea_length_cm * 1.25).abs()
                < 1e-4
        );
        assert!(
            (scaled.anatomy.maxillary_sinus_hz - chloe.anatomy.maxillary_sinus_hz / 1.25).abs()
                < 1e-2
        );
        assert!((scaled.habits.base_f0_hz - chloe.habits.base_f0_hz * 0.5).abs() < 1e-3);

        // age_override applies physiological aging while preserving caller profile name.
        let young = SpeakerProfile::compose_algebra(
            VoiceAlgebraSpec {
                age_override: Some(10.0),
                ..VoiceAlgebraSpec::uniform(&walter)
            },
            "young-walter",
        );
        assert_eq!(young.name, "young-walter");
        assert!((young.anatomy.age_years - 10.0).abs() < 1e-4);
        assert!(young.anatomy.tract_length_cm < walter.anatomy.tract_length_cm * 0.85);
        assert!(young.habits.base_f0_hz > walter.habits.base_f0_hz * 1.35);
    }

    #[test]
    fn morph_perceptual_interpolates_frequency_geometry_and_gas_in_log_space() {
        let mut child = SpeakerProfile::neutral_female().with_gas(GasMedium::Air);
        child.name = String::from("child");
        child.habits.base_f0_hz = 260.0;
        child.anatomy.tract_length_cm = 12.5;
        child.anatomy.nasal_length_cm = 9.5;
        child.anatomy.piriform_length_cm = 1.4;
        child.anatomy.trachea_length_cm = 9.2;
        child.anatomy.maxillary_sinus_hz = 1_000.0;

        let mut giant = SpeakerProfile::giant_titan().with_gas(GasMedium::Sf6);
        giant.name = String::from("giant");
        giant.habits.base_f0_hz = 58.0;
        giant.anatomy.tract_length_cm = 30.0;
        giant.anatomy.nasal_length_cm = 20.0;
        giant.anatomy.piriform_length_cm = 2.8;
        giant.anatomy.trachea_length_cm = 18.0;
        giant.anatomy.maxillary_sinus_hz = 520.0;

        // Exact endpoint preservation.
        let at_0 = child.morph_perceptual(&giant, 0.0);
        let at_1 = child.morph_perceptual(&giant, 1.0);
        assert!((at_0.habits.base_f0_hz - 260.0).abs() < 1e-5);
        assert!((at_1.habits.base_f0_hz - 58.0).abs() < 1e-5);
        assert!((at_0.anatomy.tract_length_cm - 12.5).abs() < 1e-5);
        assert!((at_1.anatomy.tract_length_cm - 30.0).abs() < 1e-5);

        // Midpoint t = 0.5 equals exact geometric mean sqrt(a * b) across all log-space axes.
        let mid = child.morph_perceptual(&giant, 0.5);
        let lin_mid = child.lerp(&giant, 0.5);
        assert!(
            (mid.habits.base_f0_hz - (260.0_f32 * 58.0).sqrt()).abs() < 1e-3,
            "expected log midpoint ~122.8 Hz, got {}",
            mid.habits.base_f0_hz
        );
        assert!(
            mid.habits.base_f0_hz < lin_mid.habits.base_f0_hz - 30.0,
            "log morph midpoint must avoid high-end linear bunching"
        );
        assert!((mid.anatomy.tract_length_cm - (12.5_f32 * 30.0).sqrt()).abs() < 1e-3);
        assert!((mid.anatomy.nasal_length_cm - (9.5_f32 * 20.0).sqrt()).abs() < 1e-3);
        assert!((mid.anatomy.piriform_length_cm - (1.4_f32 * 2.8).sqrt()).abs() < 1e-3);
        assert!((mid.anatomy.trachea_length_cm - (9.2_f32 * 18.0).sqrt()).abs() < 1e-3);
        assert!((mid.anatomy.maxillary_sinus_hz - (1_000.0_f32 * 520.0).sqrt()).abs() < 1e-1);
        assert!((mid.anatomy.gas_sound_speed_cm_s - (35_000.0_f32 * 13_400.0).sqrt()).abs() < 1.0);
        assert!((mid.anatomy.gas_density_g_cm3 - (0.001_14_f32 * 0.006_17).sqrt()).abs() < 1e-6);

        // Equal musical octave / formant-ratio increments across quarters t = 0, 0.25, 0.5, 0.75, 1.0.
        let q1 = child.morph_perceptual(&giant, 0.25);
        let q3 = child.morph_perceptual(&giant, 0.75);
        let r01 = q1.habits.base_f0_hz / at_0.habits.base_f0_hz;
        let r12 = mid.habits.base_f0_hz / q1.habits.base_f0_hz;
        let r23 = q3.habits.base_f0_hz / mid.habits.base_f0_hz;
        let r34 = at_1.habits.base_f0_hz / q3.habits.base_f0_hz;
        assert!((r01 - r12).abs() < 1e-4 && (r12 - r23).abs() < 1e-4 && (r23 - r34).abs() < 1e-4);

        let l01 = q1.anatomy.tract_length_cm / at_0.anatomy.tract_length_cm;
        let l12 = mid.anatomy.tract_length_cm / q1.anatomy.tract_length_cm;
        assert!((l01 - l12).abs() < 1e-4);
    }

    #[test]
    fn david_broadcast_clarity_f2_is_well_centered_and_unbacked() {
        use crate::biometrics::{ArticulatorySetting, BiometricState};
        use crate::formant::{FormantFrame, FormantTract};
        use crate::prosody::Phoneme;

        let david = SpeakerProfile::by_name("david").expect("david");
        assert!((17.1..=17.3).contains(&david.anatomy.tract_length_cm));
        assert!((0.48..=0.50).contains(&david.anatomy.pharynx_ratio));
        assert!(david.anatomy.tongue_fronting_bias >= 0.06);
        assert!(david.anatomy.epilarynx_twang >= 0.25);
        assert!((104.0..=108.0).contains(&david.habits.base_f0_hz));

        let bio = BiometricState::healthy();
        let accent = ArticulatorySetting::neutral();
        // Representative American English vowel inventory spanning front/central/back vowels.
        let vowels = [
            Phoneme::Ah,
            Phoneme::Ae,
            Phoneme::Eh,
            Phoneme::Ih,
            Phoneme::Ee,
            Phoneme::Uh,
            Phoneme::Oo,
            Phoneme::Oh,
            Phoneme::Schwa,
        ];
        let mean_f2: f32 = vowels
            .iter()
            .map(|&ph| {
                let frame = FormantFrame::canonical_for_phoneme(ph, false);
                let (f, _, _) =
                    FormantTract::resolve_formants(&frame, &david.anatomy, &bio, &accent, 44_100.0);
                f[1]
            })
            .sum::<f32>()
            / (vowels.len() as f32);
        assert!(
            (1_380.0..=1_620.0).contains(&mean_f2),
            "David mean American vowel F2 should sit in clear unbacked baritone range (1380..=1620 Hz), got {mean_f2:.1} Hz"
        );
    }

    #[test]
    fn same_age_same_sex_character_pairs_are_deeply_differentiated() {
        let pairs = [
            ("chloe", "maya"),
            ("zoe", "aria"),
            ("elena", "nadia"),
            ("claire", "simone"),
            ("eleanor", "marta"),
            ("liam", "noah"),
            ("ethan", "devon"),
            ("marcus", "julian"),
            ("david", "victor"),
            ("arthur", "walter"),
        ];

        for (a_id, b_id) in pairs {
            let a = SpeakerProfile::by_name(a_id).expect("first character");
            let b = SpeakerProfile::by_name(b_id).expect("second character");

            // 1. Distinct vocal-tract cavity geometry (tract length, palatal vault, lip bias,
            //    tongue fronting, wall damping, and 4-mode MRI eigenmodes).
            let eig_dist: f32 = a
                .anatomy
                .tract_eigenmodes
                .iter()
                .zip(b.anatomy.tract_eigenmodes)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt();
            let tract_sep = (a.anatomy.tract_length_cm - b.anatomy.tract_length_cm).abs() / 0.6
                + (a.anatomy.palatal_vault - b.anatomy.palatal_vault).abs() / 0.35
                + (a.anatomy.lip_protrusion_bias - b.anatomy.lip_protrusion_bias).abs() / 0.30
                + (a.anatomy.tongue_fronting_bias - b.anatomy.tongue_fronting_bias).abs() / 0.25
                + eig_dist / 0.20;
            assert!(
                tract_sep >= 5.5,
                "pair ({a_id}, {b_id}) vocal-tract separation too small: {tract_sep:.2}"
            );

            // 2. Distinct glottal source quality (Rd, breathiness, tension, skew, gravel/twang).
            let source_sep = (a.habits.glottal_rd - b.habits.glottal_rd).abs() / 0.10
                + (a.habits.phonation_tension - b.habits.phonation_tension).abs() / 0.18
                + (a.anatomy.glottal_skew_bias - b.anatomy.glottal_skew_bias).abs() / 0.14
                + (a.habits.breathiness - b.habits.breathiness).abs() / 0.03
                + (a.habits.gravel - b.habits.gravel).abs() / 0.08
                + (a.anatomy.epilarynx_twang - b.anatomy.epilarynx_twang).abs() / 0.12;
            assert!(
                source_sep >= 3.2,
                "pair ({a_id}, {b_id}) glottal source separation too small: {source_sep:.2}"
            );

            // 3. Distinct prosodic & articulatory motor habits.
            let prosody_sep = (a.habits.prosodic_dynamics - b.habits.prosodic_dynamics).abs()
                / 0.15
                + (a.habits.articulator_stiffness_hz - b.habits.articulator_stiffness_hz).abs()
                    / 4.0
                + (a.habits.accent_peak_alignment - b.habits.accent_peak_alignment).abs() / 0.30
                + (a.habits.voicing_onset_softness - b.habits.voicing_onset_softness).abs() / 0.20
                + (a.habits.tempo_elasticity - b.habits.tempo_elasticity).abs() / 0.15;
            assert!(
                prosody_sep >= 3.5,
                "pair ({a_id}, {b_id}) prosodic separation too small: {prosody_sep:.2}"
            );

            // 4. Same-age pairs should never share the same studio mic voicing when contrasted.
            assert_ne!(
                a.anatomy.mic_profile, b.anatomy.mic_profile,
                "pair ({a_id}, {b_id}) should have contrasting studio mic profiles"
            );
        }
    }
}
