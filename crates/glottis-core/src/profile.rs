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

    /// Parses a gas name (`air`, `helium`, `sf6`, `trimix`, `alpine`).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "air" | "earth" => Some(Self::Air),
            "helium" | "he" => Some(Self::Helium),
            "sf6" | "sulfur" => Some(Self::Sf6),
            "trimix" | "heliox" | "diving" => Some(Self::Trimix),
            "alpine" | "cold" | "cold-alpine" => Some(Self::ColdAlpine),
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

impl SpeakerProfile {
    /// Adult male reference profile (~17.5 cm tract, ~118 Hz base `F0`).
    #[must_use]
    pub fn neutral_male() -> Self {
        Self {
            name: String::from("neutral-male"),
            anatomy: Anatomy {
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
            },
            habits: SpeakingHabits {
                base_f0_hz: 118.0,
                f0_range_semitones: 6.8,
                speaking_rate: 1.0,
                articulator_stiffness_hz: 32.0,
                jitter_amount: 0.006,
                shimmer_amount: 0.015,
                breathiness: 0.06,
                fry_tendency: 0.12,
                glottal_rd: 0.62,
                gravel: 0.02,
                subharmonic: 0.01,
                vocal_effort: 0.50,
                tremor_amount: 0.0,
                vibrato_depth: 0.0,
                fatigue_rate: 0.0,
                phonation_tension: 0.04,
                prosodic_dynamics: 1.0,
                neuromuscular_drift: 0.35,
            },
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
                wall_damping: 0.011,
                piriform_length_cm: 1.7,
                piriform_asymmetry_cm: 0.24,
                vallecula_depth_cm: 1.05,
                palatal_vault: 0.14,
                sibilant_sharpness: 0.08,
                nasal_coupling_bias: 0.03,
                lip_protrusion_bias: -0.04,
                chest_resonance: 0.18,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [0.0; 4],
                epilarynx_twang: 0.22,
                larynx_height: 0.05,
                asymmetry: 0.0,
                age_years: 29.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
            },
            habits: SpeakingHabits {
                base_f0_hz: 210.0,
                f0_range_semitones: 8.2,
                speaking_rate: 1.02,
                articulator_stiffness_hz: 34.0,
                jitter_amount: 0.005,
                shimmer_amount: 0.014,
                breathiness: 0.11,
                fry_tendency: 0.06,
                glottal_rd: 0.72,
                gravel: 0.02,
                subharmonic: 0.01,
                vocal_effort: 0.50,
                tremor_amount: 0.0,
                vibrato_depth: 0.0,
                fatigue_rate: 0.0,
                phonation_tension: -0.06,
                prosodic_dynamics: 1.08,
                neuromuscular_drift: 0.35,
            },
        }
    }

    /// Crisp, deep narrator profile with firm articulation and low breathiness.
    #[must_use]
    pub fn crisp_narrator() -> Self {
        Self {
            name: String::from("crisp-narrator"),
            anatomy: Anatomy {
                tract_length_cm: 18.4,
                pharynx_ratio: 0.52,
                nasal_length_cm: 12.8,
                fold_mass_scale: 1.35,
                fold_stiffness_scale: 0.95,
                glottal_rest_area_cm2: 0.010,
                wall_damping: 0.012,
                piriform_length_cm: 2.3,
                piriform_asymmetry_cm: 0.38,
                vallecula_depth_cm: 1.40,
                palatal_vault: 0.10,
                sibilant_sharpness: 0.10,
                nasal_coupling_bias: 0.0,
                lip_protrusion_bias: 0.10,
                chest_resonance: 0.30,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [0.0; 4],
                epilarynx_twang: 0.28,
                larynx_height: -0.18,
                asymmetry: 0.02,
                age_years: 42.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
            },
            habits: SpeakingHabits {
                base_f0_hz: 96.0,
                f0_range_semitones: 7.5,
                speaking_rate: 0.98,
                articulator_stiffness_hz: 35.0,
                jitter_amount: 0.004,
                shimmer_amount: 0.011,
                breathiness: 0.05,
                fry_tendency: 0.16,
                glottal_rd: 0.56,
                gravel: 0.07,
                subharmonic: 0.04,
                vocal_effort: 0.55,
                tremor_amount: 0.0,
                vibrato_depth: 0.0,
                fatigue_rate: 0.0,
                phonation_tension: 0.10,
                prosodic_dynamics: 1.14,
                neuromuscular_drift: 0.30,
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
                pharynx_ratio: 0.53,
                nasal_length_cm: 13.0,
                fold_mass_scale: 1.45,
                fold_stiffness_scale: 0.90,
                glottal_rest_area_cm2: 0.014,
                wall_damping: 0.012,
                piriform_length_cm: 2.35,
                piriform_asymmetry_cm: 0.44,
                vallecula_depth_cm: 1.48,
                palatal_vault: -0.06,
                sibilant_sharpness: -0.08,
                nasal_coupling_bias: -0.03,
                lip_protrusion_bias: 0.10,
                chest_resonance: 0.48,
                room_mix: 0.04,
                timbre_eq_db: [0.0; 8],
                tract_eigenmodes: [0.08, 0.10, -0.04, 0.0],
                epilarynx_twang: 0.28,
                larynx_height: -0.35,
                asymmetry: 0.12,
                age_years: 56.0,
                gas_sound_speed_cm_s: 35_000.0,
                gas_density_g_cm3: 0.001_14,
                syrinx_ratio: 0.0,
                wall_material: WallMaterial::LivingMucosa,
            },
            habits: SpeakingHabits {
                base_f0_hz: 86.0,
                f0_range_semitones: 6.8,
                speaking_rate: 0.94,
                articulator_stiffness_hz: 31.0,
                jitter_amount: 0.008,
                shimmer_amount: 0.018,
                breathiness: 0.07,
                fry_tendency: 0.25,
                glottal_rd: 0.58,
                gravel: 0.34,
                subharmonic: 0.20,
                vocal_effort: 0.58,
                tremor_amount: 0.04,
                vibrato_depth: 0.0,
                fatigue_rate: 0.05,
                phonation_tension: 0.22,
                prosodic_dynamics: 1.20,
                neuromuscular_drift: 0.46,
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
            },
            habits: SpeakingHabits {
                base_f0_hz: 56.0,
                f0_range_semitones: 5.5,
                speaking_rate: 0.78,
                articulator_stiffness_hz: 19.0,
                jitter_amount: 0.009,
                shimmer_amount: 0.020,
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
                // Vocal-fold source properties grafted from `glottis_source`
                fold_mass_scale: glottis_source.anatomy.fold_mass_scale,
                fold_stiffness_scale: glottis_source.anatomy.fold_stiffness_scale,
                glottal_rest_area_cm2: glottis_source.anatomy.glottal_rest_area_cm2,
                asymmetry: glottis_source.anatomy.asymmetry,
                age_years: glottis_source.anatomy.age_years,
                syrinx_ratio: glottis_source.anatomy.syrinx_ratio,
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
                // Motor & prosodic delivery from `habits_source`
                f0_range_semitones: habits_source.habits.f0_range_semitones,
                speaking_rate: habits_source.habits.speaking_rate,
                articulator_stiffness_hz: habits_source.habits.articulator_stiffness_hz,
                vocal_effort: habits_source.habits.vocal_effort,
                tremor_amount: habits_source.habits.tremor_amount,
                vibrato_depth: habits_source.habits.vibrato_depth,
                prosodic_dynamics: habits_source.habits.prosodic_dynamics,
                neuromuscular_drift: habits_source.habits.neuromuscular_drift,
            },
        }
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
            out.anatomy.fold_mass_scale =
                (self.anatomy.fold_mass_scale * (1.0 - 0.45 * youth)).clamp(0.4, 3.0);
            out.habits.base_f0_hz =
                (self.habits.base_f0_hz * (1.0 + 0.78 * youth)).clamp(50.0, 420.0);
            out.anatomy.larynx_height = (self.anatomy.larynx_height + 0.45 * youth).clamp(-1.0, 1.0);
        } else if age > 55.0 {
            // Presbyphonia: glottal bowing/chink, subtle tremor, micro-asymmetry, slower articulators.
            let elder = (age - 55.0) / 40.0; // 0 at 55y -> 1 at 95y
            out.anatomy.glottal_rest_area_cm2 =
                (self.anatomy.glottal_rest_area_cm2 + 0.016 * elder).clamp(0.005, 0.065);
            out.anatomy.asymmetry = (self.anatomy.asymmetry + 0.14 * elder).clamp(0.0, 0.5);
            out.habits.breathiness = (self.habits.breathiness + 0.10 * elder).clamp(0.02, 0.45);
            out.habits.jitter_amount = (self.habits.jitter_amount + 0.007 * elder).clamp(0.002, 0.028);
            out.habits.shimmer_amount =
                (self.habits.shimmer_amount + 0.012 * elder).clamp(0.005, 0.05);
            out.habits.tremor_amount = (self.habits.tremor_amount + 0.30 * elder).clamp(0.0, 1.0);
            out.habits.speaking_rate = (self.habits.speaking_rate * (1.0 - 0.16 * elder)).clamp(0.55, 1.5);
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
            },
        }
    }

    /// Serializes this profile into a compact (`< 1 KB`), human-readable, zero-dependency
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
                v.parse::<f32>()
                    .map_err(|err| format!("line {}: invalid float for `{key}`: {err}", line_no + 1))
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
                    profile.anatomy.wall_material = WallMaterial::from_name(val)
                        .unwrap_or(WallMaterial::LivingMucosa);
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
        assert!(
            (parsed.anatomy.piriform_length_cm - orig.anatomy.piriform_length_cm).abs() < 1e-3
        );
        assert!((parsed.anatomy.chest_resonance - orig.anatomy.chest_resonance).abs() < 1e-3);
        assert!((parsed.anatomy.room_mix - orig.anatomy.room_mix).abs() < 1e-3);
        for (got, expected) in parsed
            .anatomy
            .timbre_eq_db
            .iter()
            .zip(orig.anatomy.timbre_eq_db)
        {
            assert!((got - expected).abs() < 1e-2, "got {got}, expected {expected}");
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
        assert!((vet_parsed.anatomy.piriform_length_cm - vet.anatomy.piriform_length_cm).abs() < 1e-3);
        assert!((vet_parsed.anatomy.chest_resonance - vet.anatomy.chest_resonance).abs() < 1e-3);
        assert!((vet_parsed.anatomy.room_mix - vet.anatomy.room_mix).abs() < 1e-3);
    }
}
