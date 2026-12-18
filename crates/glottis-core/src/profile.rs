//! Physical speaker anatomy and motor-habit profile definitions.

/// Physical dimensions and tissue properties of a speaker's vocal apparatus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anatomy {
    /// Total vocal tract length from glottis to lips in centimeters (typically 13.0–19.5 cm).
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
    /// Twin piriform fossa side-branch depth in centimeters (1.4–2.8 cm).
    pub piriform_length_cm: f32,
    /// Subglottal trachea and chest resonance coupling strength (0.0–1.0).
    pub chest_resonance: f32,
    /// Subtle warm vocal-booth early reflection and 35 ms tail mix (0.0–0.4).
    pub room_mix: f32,
    /// 8-band long-term average spectrum (LTAS) timbre EQ offsets in dB.
    pub timbre_eq_db: [f32; 8],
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
                pharynx_ratio: 0.48,
                nasal_length_cm: 12.2,
                fold_mass_scale: 1.15,
                fold_stiffness_scale: 1.0,
                glottal_rest_area_cm2: 0.015,
                wall_damping: 0.013,
                piriform_length_cm: 2.1,
                chest_resonance: 0.35,
                room_mix: 0.05,
                timbre_eq_db: [0.0; 8],
            },
            habits: SpeakingHabits {
                base_f0_hz: 118.0,
                f0_range_semitones: 6.5,
                speaking_rate: 1.0,
                articulator_stiffness_hz: 28.0,
                jitter_amount: 0.006,
                shimmer_amount: 0.015,
                breathiness: 0.08,
                fry_tendency: 0.12,
                glottal_rd: 0.78,
                gravel: 0.02,
                subharmonic: 0.01,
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
                pharynx_ratio: 0.43,
                nasal_length_cm: 10.8,
                fold_mass_scale: 0.72,
                fold_stiffness_scale: 1.12,
                glottal_rest_area_cm2: 0.022,
                wall_damping: 0.013,
                piriform_length_cm: 1.7,
                chest_resonance: 0.20,
                room_mix: 0.05,
                timbre_eq_db: [0.0; 8],
            },
            habits: SpeakingHabits {
                base_f0_hz: 210.0,
                f0_range_semitones: 8.0,
                speaking_rate: 1.02,
                articulator_stiffness_hz: 30.0,
                jitter_amount: 0.005,
                shimmer_amount: 0.014,
                breathiness: 0.14,
                fry_tendency: 0.08,
                glottal_rd: 0.80,
                gravel: 0.03,
                subharmonic: 0.02,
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
                pharynx_ratio: 0.50,
                nasal_length_cm: 12.8,
                fold_mass_scale: 1.35,
                fold_stiffness_scale: 0.95,
                glottal_rest_area_cm2: 0.010,
                wall_damping: 0.015,
                piriform_length_cm: 2.3,
                chest_resonance: 0.30,
                room_mix: 0.05,
                timbre_eq_db: [0.0; 8],
            },
            habits: SpeakingHabits {
                base_f0_hz: 96.0,
                f0_range_semitones: 7.5,
                speaking_rate: 0.98,
                articulator_stiffness_hz: 30.0,
                jitter_amount: 0.004,
                shimmer_amount: 0.010,
                breathiness: 0.05,
                fry_tendency: 0.18,
                glottal_rd: 0.72,
                gravel: 0.08,
                subharmonic: 0.05,
            },
        }
    }

    /// Deep, gravelly veteran profile (~18.8 cm tract, ~88 Hz base `F0`) with strong chest
    /// resonance, chaotic false-fold gravel, and period-doubling sub-harmonic diplophonia.
    #[must_use]
    pub fn gravelly_veteran() -> Self {
        Self {
            name: String::from("gravelly-veteran"),
            anatomy: Anatomy {
                tract_length_cm: 18.8,
                pharynx_ratio: 0.51,
                nasal_length_cm: 13.0,
                fold_mass_scale: 1.45,
                fold_stiffness_scale: 0.90,
                glottal_rest_area_cm2: 0.012,
                wall_damping: 0.013,
                piriform_length_cm: 2.35,
                chest_resonance: 0.35,
                room_mix: 0.05,
                timbre_eq_db: [0.0; 8],
            },
            habits: SpeakingHabits {
                base_f0_hz: 88.0,
                f0_range_semitones: 6.5,
                speaking_rate: 0.96,
                articulator_stiffness_hz: 28.0,
                jitter_amount: 0.006,
                shimmer_amount: 0.014,
                breathiness: 0.07,
                fry_tendency: 0.22,
                glottal_rd: 0.72,
                gravel: 0.18,
                subharmonic: 0.10,
            },
        }
    }

    /// Linearly interpolates between two speaker profiles (`t` in `[0.0, 1.0]`).
    #[must_use]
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
                chest_resonance: mix(self.anatomy.chest_resonance, other.anatomy.chest_resonance),
                room_mix: mix(self.anatomy.room_mix, other.anatomy.room_mix),
                timbre_eq_db: std::array::from_fn(|i| {
                    mix(self.anatomy.timbre_eq_db[i], other.anatomy.timbre_eq_db[i])
                }),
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
            },
        }
    }

    /// Serializes this profile into a human-readable, zero-dependency key-value text format.
    #[must_use]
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
             chest_resonance={:.4}\n\
             room_mix={:.4}\n\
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
            self.anatomy.chest_resonance,
            self.anatomy.room_mix,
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
                "chest_resonance" => profile.anatomy.chest_resonance = parse_f32(val)?,
                "room_mix" => profile.anatomy.room_mix = parse_f32(val)?,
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
